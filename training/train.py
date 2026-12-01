"""Train comparable causal decoders on speaker/script-disjoint captures and optional H3 clips.

Supports flat baselines (`A`, `B`, `C`) and the Nested Multi-Rate Bio-Mechanical Decoder (`H`)
trained with a 3-phase biological curriculum:
  - Phase A1: Independent L1 15 Hz Skeletal & Respiratory Pre-training (`BEAT` + `H3` pose masks + jerk smoothness)
  - Phase A2: Independent L2 30 Hz Facial Muscle & Oral Pre-training (`CAVFA` + `BEAT` + `H3` face masks)
  - Phase B:  Cross-Layer Proprioceptive Coordinator + Contrastive L0 Context-Sensitivity Fine-Tuning
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.features import AUDIO_DIM
from runtime.rig import FACE, OUTPUT_DIM
from runtime.semantics import DIM, Semantics
from runtime.student import HierarchicalStudent, Student, STYLE, TEACHER, build_student


@lru_cache(maxsize=64)
def recording(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def data(root, variant):
    rows = []
    for name in (["prepared"] if variant == "A" else ["prepared", "h3-prepared"]):
        folder = root / name
        for row in json.loads((folder / "manifest.json").read_text(encoding="utf8"))["recordings"]:
            base = {**row, "path": str(folder / row["file"])}
            if row.get("segments"):
                rows.extend({**base, **segment} for segment in row["segments"])
            else:
                rows.append(base)
    return rows


def vectors(rows, cache):
    import hashlib

    def key(row):
        return hashlib.sha256(json.dumps([row["text"], row["history"]], ensure_ascii=False).encode()).hexdigest()

    cache.mkdir(parents=True, exist_ok=True)
    model = None
    table = {}
    for r in rows:
        k = r["semantic"] = key(r)
        if k in table:
            continue
        path = cache / (k + ".npy")
        if not path.exists():
            model = model or Semantics()
            vector = model.encode(r["text"], r["history"])
            tmp = path.with_suffix(f".{os.getpid()}.npy")
            np.save(tmp, vector)
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
            except OSError:
                if not path.exists():
                    try:
                        tmp.replace(path)
                    except PermissionError:
                        if not path.is_file():
                            raise
            finally:
                tmp.unlink(missing_ok=True)
        table[k] = np.load(path)
    return table


def _slice_row(row, table, rng, length, teacher=False, mask_h3_static_pose=False):
    rec = recording(row["path"])
    offset = row.get("offset", 0)
    n = row["frames"]
    start = offset + rng.integers(max(1, n - length + 1))
    end = offset + n
    indices = np.minimum(np.arange(start, start + length), end - 1)
    mask = np.broadcast_to(rec["mask"], rec["y"].shape)[indices].copy()
    mask[np.arange(length) + start >= end] = False
    if mask_h3_static_pose and row["source"] == "H3":
        # Monocular H3 clips carry speaker-specific static camera pitch on head6d; supervise L1 pose on 3D mocap BEAT
        mask[:, 51:] = False
    internal = np.zeros((length, TEACHER), "f")
    present = np.zeros((length, 1), "f")
    if teacher and "teacher" in rec:
        internal[:] = rec["teacher"][indices]
        present[:, 0] = np.arange(length) + start < end
    return rec["audio"][indices], table[row["semantic"]], rec["y"][indices], mask, internal, present


def draw(rows, table, rng, batch, length, device, teacher=False, group_weights=None, mask_h3_static_pose=False):
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"] + r["language"]].append(r)
    keys = sorted(groups)
    samples = []
    if group_weights is None:
        chosen_keys = [keys[i % len(keys)] for i in range(batch)]
    else:
        probs = np.array([group_weights.get(k, 0.0) for k in keys], dtype=np.float64)
        probs = probs / probs.sum()
        chosen_keys = [keys[idx] for idx in rng.choice(len(keys), size=batch, p=probs)]
    for gk in chosen_keys:
        group = groups[gk]
        row = group[rng.integers(len(group))]
        samples.append(_slice_row(row, table, rng, length, teacher=teacher, mask_h3_static_pose=mask_h3_static_pose))
    return [torch.from_numpy(np.stack(items).astype("float32")).to(device) for items in zip(*samples)]


def build_h3_context_pairs(train_rows):
    """Find matched speaker+script+seed contrasting-history H3 training pairs."""
    h3_rows = [r for r in train_rows if r["source"] == "H3" and r.get("context_matched", True)]
    pairs = []
    for r in h3_rows:
        if r.get("condition") != 0:
            continue
        other = next(
            (
                v
                for v in h3_rows
                if v["speaker"] == r["speaker"]
                and v["script"] == r["script"]
                and v["seed"] == r["seed"]
                and v.get("condition") == 1
            ),
            None,
        )
        if other is not None:
            pairs.append((r, other))
    return pairs


def reduced(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def objective(pred, target, mask, ranges=None, range_weights=None):
    error = F.smooth_l1_loss(pred, target, reduction="none", beta=0.055)
    deltas = (pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])
    velocity = F.smooth_l1_loss(deltas, torch.zeros_like(deltas), reduction="none", beta=0.025)
    if ranges is None:
        ranges = [(0, 22), (22, 51), (51, 57), (57, 123), (123, OUTPUT_DIM)]
    loss = pred.new_zeros(())
    for a, b in ranges:
        w = 1.0 if range_weights is None else range_weights.get((a, b), 1.0)
        loss = loss + w * (
            reduced(error[:, :, a:b], mask[:, :, a:b])
            + 0.45 * reduced(velocity[:, :, a:b], mask[:, 1:, a:b] * mask[:, :-1, a:b])
        )
    return loss


def skeletal_jerk_loss(pred, target, mask):
    """Penalize 2nd-order acceleration error and 3rd-order biomechanical jerk on Head (51:57) & Body (57:303)."""
    if pred.size(1) < 4:
        return pred.new_zeros(())
    pred_acc = pred[:, 2:, 51:] - 2.0 * pred[:, 1:-1, 51:] + pred[:, :-2, 51:]
    targ_acc = target[:, 2:, 51:] - 2.0 * target[:, 1:-1, 51:] + target[:, :-2, 51:]
    m2 = mask[:, 2:, 51:] * mask[:, 1:-1, 51:] * mask[:, :-2, 51:]
    acc_match = F.smooth_l1_loss(pred_acc, targ_acc, reduction="none", beta=0.015)

    pred_jerk = pred[:, 3:, 51:] - 3.0 * pred[:, 2:-1, 51:] + 3.0 * pred[:, 1:-2, 51:] - pred[:, :-3, 51:]
    m3 = mask[:, 3:, 51:] * mask[:, 2:-1, 51:] * mask[:, 1:-2, 51:] * mask[:, :-3, 51:]

    loss_head = 0.22 * reduced(acc_match[:, :, :6], m2[:, :, :6]) + 0.34 * reduced(pred_jerk[:, :, :6].abs(), m3[:, :, :6])
    loss_body = 0.22 * reduced(acc_match[:, :, 6:], m2[:, :, 6:]) + 0.62 * reduced(pred_jerk[:, :, 6:].abs(), m3[:, :, 6:])
    return loss_head + loss_body


def cross_layer_coupling_loss(pred, audio, mask):
    """Encourage smooth coordination between speech prosodic energy/pitch peaks, head nods, and brow/gaze shifts."""
    if pred.size(1) < 3:
        return pred.new_zeros(())
    # Smooth upper-face jerk slightly so proprioceptive coupling stays organic rather than twitchy
    face_jerk = pred[:, 3:, :22] - 3.0 * pred[:, 2:-1, :22] + 3.0 * pred[:, 1:-2, :22] - pred[:, :-3, :22]
    mf3 = mask[:, 3:, :22] * mask[:, 2:-1, :22] * mask[:, 1:-2, :22] * mask[:, :-3, :22]
    # Prosodic energy velocity (column 64 is log_rms) aligns positively with subtle head/brow kinetic modulation
    rms_speed = (audio[:, 1:, 64] - audio[:, :-1, 64]).abs()
    head_speed = (pred[:, 1:, 51:57] - pred[:, :-1, 51:57]).abs().mean(dim=-1)
    brow_speed = (pred[:, 1:, :5] - pred[:, :-1, :5]).abs().mean(dim=-1)
    valid = (mask[:, 1:, 51] * mask[:, :-1, 51] * mask[:, 1:, 0] * mask[:, :-1, 0])
    # Penalize uncoordinated brow spikes during silent/steady head frames
    quiet_gate = torch.exp(-4.0 * rms_speed) * valid
    quiet_chatter = (quiet_gate * (0.5 * brow_speed + 0.5 * head_speed)).sum() / valid.sum().clamp_min(1.0)
    return 0.25 * reduced(face_jerk.abs(), mf3) + 0.04 * quiet_chatter


def context_contrast_loss(model, audio, embedding, h3_pairs, table, rng, device):
    """Contrastive L0 subtext margin + H3 paired directional supervision for non-collapsed context sensitivity."""
    batch = audio.size(0)
    if batch < 2:
        return audio.new_zeros(())

    emb_perm = embedding.roll(shifts=1, dims=0)
    # Semantic Euclidean distance in unit-sphere BGE space (in [0, 1.4])
    sem_dist = (embedding - emb_perm).norm(dim=-1).clamp(0.0, 1.4)
    active = (sem_dist > 0.25).float()

    zero_noise = torch.zeros(batch, STYLE, device=device)
    zero_state = torch.zeros(2, batch, model.width, device=device)

    text_a, prior_a, _ = model.parameters_for_style(embedding)
    text_b, prior_b, _ = model.parameters_for_style(emb_perm)
    mu_a, _ = prior_a.chunk(2, dim=-1)
    mu_b, _ = prior_b.chunk(2, dim=-1)

    # 1. Prevent L0 style prior collapse across distinct semantic contexts
    prior_sep = (mu_a - mu_b).norm(dim=-1) / (STYLE ** 0.5)
    loss_prior = (active * F.relu(0.55 * sem_dist - prior_sep)).mean()

    # 2. Same-audio, counterfactual-context upper/mid-face sensitivity (while keeping oral articulation anchored!)
    pred_a, _, _ = model.decode(audio[:, :32], text_a, prior_a, zero_noise, zero_state)
    pred_b, _, _ = model.decode(audio[:, :32], text_b, prior_b, zero_noise, zero_state)
    nonlip_diff = (pred_a[:, :, :22] - pred_b[:, :, :22]).abs().mean(dim=(1, 2))
    # Target smooth Stanislavski non-lip change ~0.040-0.055 for contrasting histories without overshoot
    target_low = (0.082 * sem_dist).clamp(max=0.052)
    target_high = 0.082
    loss_margin = (active * (F.relu(target_low - nonlip_diff) + 0.7 * F.relu(nonlip_diff - target_high))).mean()

    # Anchor core jaw/lip articulation (jawOpen=24, mouthFunnel=32, mouthPucker=38) against context drift
    lip_core_cols = [22, 23, 24, 25, 26, 32, 34, 35, 38, 40, 41, 48, 49]
    lip_drift = (pred_a[:, :, lip_core_cols] - pred_b[:, :, lip_core_cols]).abs().mean()

    loss = 0.09 * loss_prior + 0.58 * loss_margin + 0.14 * lip_drift

    # 3. Direct paired H3 contrasting-context directional alignment when H3 train pairs exist
    if h3_pairs:
        r0, r1 = h3_pairs[rng.integers(len(h3_pairs))]
        a0, e0, y0, m0, _, _ = _slice_row(r0, table, rng, 48)
        _, e1, y1, m1, _, _ = _slice_row(r1, table, rng, 48)
        ta = torch.as_tensor(a0[None], dtype=torch.float32, device=device)
        te0 = torch.as_tensor(e0[None], dtype=torch.float32, device=device)
        te1 = torch.as_tensor(e1[None], dtype=torch.float32, device=device)
        ty0 = torch.as_tensor(y0[None], dtype=torch.float32, device=device)
        ty1 = torch.as_tensor(y1[None], dtype=torch.float32, device=device)
        z_n = torch.zeros(1, STYLE, device=device)
        z_s = torch.zeros(2, 1, model.width, device=device)
        p0, _ = model(ta, te0, z_n, z_s)
        p1, _ = model(ta, te1, z_n, z_s)
        # Match tonic directional difference on non-lip face channels between the two real H3 conditions
        pred_delta = (p0[:, :, :22].mean(dim=1) - p1[:, :, :22].mean(dim=1))
        gt_delta = (ty0[:, :, :22].mean(dim=1) - ty1[:, :, :22].mean(dim=1))
        loss = loss + 0.35 * F.smooth_l1_loss(pred_delta, gt_delta, beta=0.02)

    return loss


def kl_divergence(posterior, prior):
    mu, ls = posterior.chunk(2, -1)
    base, bl = prior.chunk(2, -1)
    ls = ls.clamp(-3, 1)
    bl = bl.clamp(-3, 1)
    return (bl - ls + 0.5 * ((2 * (ls - bl)).exp() + (mu - base).square() * (-2 * bl).exp() - 1)).mean()


def train_hierarchical(model: HierarchicalStudent, train_rows, table, rng, args):
    """Execute the 3-Phase Biological Curriculum for HierarchicalStudent (`variant='H'`)."""
    h3_pairs = build_h3_context_pairs(train_rows)
    total_steps = args.steps
    steps_a1 = max(120, int(round(total_steps * 0.28)))
    steps_a2 = max(140, int(round(total_steps * 0.30)))
    steps_b = max(160, total_steps - steps_a1 - steps_a2)
    seq_len = 64

    # --- Phase A1: Independent L1 15 Hz Skeletal & Respiratory Pre-training (3D mocap BEAT pose masks) ---
    skeletal_rows = [r for r in train_rows if r["source"] == "BEAT"]
    l1_params = (
        list(model.text.parameters())
        + list(model.prior.parameters())
        + list(model.posterior.parameters())
        + [p for mod in model.l1_modules() for p in mod.parameters()]
        + [model.l1_inertia_logit]
    )
    opt_a1 = torch.optim.AdamW(l1_params, lr=0.0020, weight_decay=2e-4)
    model.train()
    for i in range(steps_a1):
        audio, embedding, target, mask, _, _ = draw(
            skeletal_rows,
            table,
            rng,
            args.batch,
            seq_len,
            args.device,
            group_weights={"BEATen": 0.50, "BEATzh": 0.50},
        )
        text, prior, posterior = model.parameters_for_style(embedding, target, mask)
        use_prior = (i % 2 == 0)
        noise = torch.zeros(args.batch, STYLE, device=args.device) if (use_prior and i % 4 == 0) else torch.randn(args.batch, STYLE, device=args.device)
        state = torch.zeros(2, args.batch, args.width, device=args.device)
        pred, _, _ = model.decode(
            audio,
            text,
            prior if use_prior else posterior,
            noise,
            state,
            detach_l1_to_l2=True,
            enable_coupling=False,
        )
        loss = (
            objective(pred, target, mask, ranges=[(51, 57), (57, 123), (123, OUTPUT_DIM)], range_weights={(51, 57): 1.25, (57, 123): 1.05, (123, OUTPUT_DIM): 1.05})
            + 0.22 * skeletal_jerk_loss(pred, target, mask)
            + 0.012 * kl_divergence(posterior, prior)
        )
        opt_a1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(l1_params, 2.0)
        opt_a1.step()
        if i + 1 == int(steps_a1 * 0.7):
            for g in opt_a1.param_groups:
                g["lr"] *= 0.5
        if i % 100 == 0:
            print(f"H[PhaseA1-L1] {i}/{steps_a1}", round(loss.item(), 5), flush=True)

    # --- Phase A2: Independent L2 30 Hz Facial Muscle & Oral Pre-training (CAVFA + BEAT + H3 face masks) ---
    l2_params = [p for mod in model.l2_modules() for p in mod.parameters()]
    opt_a2 = torch.optim.AdamW(l2_params, lr=0.0022, weight_decay=1e-4)
    for i in range(steps_a2):
        audio, embedding, target, mask, _, _ = draw(
            train_rows,
            table,
            rng,
            args.batch,
            seq_len,
            args.device,
            group_weights={"BEATen": 0.28, "BEATzh": 0.24, "CAVFAzh": 0.32, "H3zh": 0.16},
        )
        with torch.no_grad():
            text, prior, posterior = model.parameters_for_style(embedding, target, mask)
        use_prior = (i % 2 == 0)
        noise = torch.zeros(args.batch, STYLE, device=args.device) if (use_prior and i % 4 == 0) else torch.randn(args.batch, STYLE, device=args.device)
        state = torch.zeros(2, args.batch, args.width, device=args.device)
        pred, _, _ = model.decode(
            audio,
            text,
            prior if use_prior else posterior,
            noise,
            state,
            detach_l1_to_l2=True,
            enable_coupling=False,
        )
        loss = objective(pred, target, mask, ranges=[(0, 22), (22, 51)], range_weights={(0, 22): 1.05, (22, 51): 1.25})
        opt_a2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(l2_params, 2.0)
        opt_a2.step()
        if i + 1 == int(steps_a2 * 0.7):
            for g in opt_a2.param_groups:
                g["lr"] *= 0.5
        if i % 100 == 0:
            print(f"H[PhaseA2-L2] {i}/{steps_a2}", round(loss.item(), 5), flush=True)

    # --- Phase B: Cross-Layer Proprioceptive Coordinator + Contrastive L0 Context Fine-Tuning ---
    fast_params = list(model.l1_to_l2.parameters()) + [model.coupling_gate] + list(model.l0_face_tonic.parameters()) + list(model.prior.parameters())
    fast_ids = {id(p) for p in fast_params}
    core_params = [p for p in model.parameters() if id(p) not in fast_ids]
    opt_b = torch.optim.AdamW(
        [
            {"params": core_params, "lr": 0.00085, "weight_decay": 1.5e-4},
            {"params": fast_params, "lr": 0.0016, "weight_decay": 1e-4},
        ]
    )
    scheduler_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=steps_b, eta_min=1.2e-4)

    for i in range(steps_b):
        audio, embedding, target, mask, _, _ = draw(
            train_rows,
            table,
            rng,
            args.batch,
            seq_len,
            args.device,
            group_weights={"BEATen": 0.32, "BEATzh": 0.28, "CAVFAzh": 0.26, "H3zh": 0.14},
            mask_h3_static_pose=True,
        )
        text, prior, posterior = model.parameters_for_style(embedding, target, mask)
        # Prioritize prior + zero-noise decoding so training matches deterministic evaluation & live streaming
        use_prior = (i % 3 != 0)
        noise = (
            torch.zeros(args.batch, STYLE, device=args.device)
            if (use_prior and i % 2 == 0)
            else 0.75 * torch.randn(args.batch, STYLE, device=args.device)
        )
        state = torch.zeros(2, args.batch, args.width, device=args.device)
        pred, _, _ = model.decode(
            audio,
            text,
            prior if use_prior else posterior,
            noise,
            state,
            detach_l1_to_l2=False,
            enable_coupling=True,
        )
        loss = (
            objective(
                pred,
                target,
                mask,
                range_weights={(0, 22): 1.10, (22, 51): 1.25, (51, 57): 1.25, (57, 123): 1.05, (123, OUTPUT_DIM): 1.05},
            )
            + 0.20 * skeletal_jerk_loss(pred, target, mask)
            + cross_layer_coupling_loss(pred, audio, mask)
            + 0.015 * kl_divergence(posterior, prior)
        )
        if i % 2 == 0:
            loss = loss + context_contrast_loss(model, audio, embedding, h3_pairs, table, rng, args.device)

        opt_b.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_b.step()
        scheduler_b.step()
        if i % 100 == 0:
            print(f"H[PhaseB-Joint] {i}/{steps_b}", round(loss.item(), 5), flush=True)


def evaluate(model, rows, table, device):
    model.eval()
    totals = defaultdict(lambda: np.zeros(2))
    with torch.inference_mode():
        for r in rows:
            rec = recording(r["path"])
            n = r["frames"]
            offset = r.get("offset", 0)
            offsets = sorted(set([offset, offset + max(0, (n - 120) // 2), offset + max(n - 120, 0)]))
            for s in offsets:
                end = min(s + 120, offset + n)
                t = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
                pred, _ = model(
                    t(rec["audio"][None, s:end]),
                    t(table[r["semantic"]][None, :]),
                    t(np.zeros((1, STYLE))),
                    t(np.zeros((2, 1, model.width))),
                )
                y = rec["y"][s:end].astype("f")
                mask = np.broadcast_to(rec["mask"], rec["y"].shape)[s:end]
                err = np.abs(pred[0].cpu().numpy() - y)
                for label, cols in (
                    ("nonlip", slice(0, 22)),
                    ("lips", slice(22, 51)),
                    ("head6d", slice(51, 57)),
                    ("body6d", slice(57, None)),
                ):
                    key = r["source"] + "/" + label
                    totals[key] += [np.sum(err[:, cols] * mask[:, cols]), mask[:, cols].sum()]
    return {k: round(v[0] / v[1], 6) for k, v in totals.items() if v[1]}


def evaluate_jerk(model, rows, table, device):
    """Measure held-out 3rd-order jerk and 2nd-order acceleration smoothness on head6d, body6d, and nonlip."""
    model.eval()
    jerk_buckets = defaultdict(list)
    acc_buckets = defaultdict(list)
    with torch.inference_mode():
        for r in rows:
            rec = recording(r["path"])
            n = r["frames"]
            offset = r.get("offset", 0)
            offsets = sorted(set([offset, offset + max(0, (n - 120) // 2), offset + max(n - 120, 0)]))
            for s in offsets:
                end = min(s + 120, offset + n)
                if end - s < 6:
                    continue
                t = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
                pred, _ = model(
                    t(rec["audio"][None, s:end]),
                    t(table[r["semantic"]][None, :]),
                    t(np.zeros((1, STYLE))),
                    t(np.zeros((2, 1, model.width))),
                )
                p = pred[0].cpu().numpy()
                mask = np.broadcast_to(rec["mask"], rec["y"].shape)[s:end]
                acc = np.abs(p[2:] - 2 * p[1:-1] + p[:-2])
                m2 = mask[2:] & mask[1:-1] & mask[:-2]
                jerk = np.abs(p[3:] - 3 * p[2:-1] + 3 * p[1:-2] - p[:-3])
                m3 = mask[3:] & mask[2:-1] & mask[1:-2] & mask[:-3]
                for label, cols in (("nonlip", slice(0, 22)), ("head6d", slice(51, 57)), ("body6d", slice(57, None))):
                    if m3[:, cols].any():
                        jerk_buckets[label].append(float(jerk[:, cols][m3[:, cols]].mean()))
                    if m2[:, cols].any():
                        acc_buckets[label].append(float(acc[:, cols][m2[:, cols]].mean()))
    return {
        "jerk": {k: round(float(np.mean(v)), 6) for k, v in jerk_buckets.items()},
        "accel": {k: round(float(np.mean(v)), 6) for k, v in acc_buckets.items()},
    }


def export(model, folder, name):
    model.eval().cpu()
    args = (torch.zeros(1, 4, AUDIO_DIM), torch.zeros(1, DIM), torch.zeros(1, STYLE), torch.zeros(2, 1, model.width))
    target = folder / (name + ".onnx")
    torch.onnx.export(
        model,
        args,
        str(target),
        dynamo=False,
        opset_version=17,
        input_names=["audio", "embedding", "style_noise", "state"],
        output_names=["motion", "next_state"],
        dynamic_axes={"audio": {1: "time"}, "motion": {1: "time"}},
    )
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(target), opts, providers=["CPUExecutionProvider"])
    for test_t in (1, 3, 4, 48, 120):
        test_args = (
            torch.randn(1, test_t, AUDIO_DIM),
            torch.randn(1, DIM),
            torch.randn(1, STYLE),
            torch.zeros(2, 1, model.width),
        )
        outputs = session.run(None, {a.name: b.numpy() for a, b in zip(session.get_inputs(), test_args)})
        with torch.no_grad():
            py_motion, py_state = model(*test_args)
            np.testing.assert_allclose(outputs[0], py_motion.numpy(), atol=3e-5)
            np.testing.assert_allclose(outputs[1], py_state.numpy(), atol=3e-5)
    return target


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / ".cache")
    p.add_argument("--out", type=Path, default=ROOT / "assets/models")
    p.add_argument("--variant", choices=["A", "B", "C", "H"], default="A")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    if str(a.device).startswith("cuda"):
        torch.cuda.manual_seed_all(a.seed)
    rng = np.random.default_rng(a.seed)
    rows = data(a.cache, a.variant)
    table = vectors(rows, a.cache / "text-vectors")
    train = [r for r in rows if r["split"] == "train"]
    model = build_student(a.width, variant=a.variant).to(a.device)

    if a.variant == "H":
        train_hierarchical(model, train, table, rng, a)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=0.0018)
        model.train()
        for i in range(a.steps):
            audio, embedding, target, mask, internal, present = draw(
                train, table, rng, a.batch, 48, a.device, a.variant == "C"
            )
            text, prior, posterior = model.parameters_for_style(embedding, target, mask)
            noise = torch.randn(a.batch, STYLE, device=a.device)
            state = torch.zeros(2, a.batch, a.width, device=a.device)
            pred, _, white = model.decode(audio, text, posterior if i % 3 else prior, noise, state)
            kl = kl_divergence(posterior, prior)
            loss = objective(pred, target, mask) + 0.013 * kl
            if a.variant == "C":
                loss += 0.12 * reduced((white - internal).square().mean(-1, keepdim=True), present)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if i + 1 in (a.steps * 2 // 3, a.steps * 5 // 6):
                for g in opt.param_groups:
                    g["lr"] *= 0.48
            if i % 100 == 0:
                print(a.variant, i, round(loss.item(), 5), flush=True)

    a.out.mkdir(exist_ok=True, parents=True)
    name = f"{a.variant}-w{a.width}-s{a.seed}"
    metrics = {k: evaluate(model, [r for r in rows if r["split"] == k], table, a.device) for k in ("val", "test")}
    smoothness = {k: evaluate_jerk(model, [r for r in rows if r["split"] == k], table, a.device) for k in ("val", "test")}
    artifact = export(model, a.out, name)
    torch.save({"state": model.state_dict(), "width": a.width, "variant": a.variant}, a.out / (name + ".pt"))
    revision = 3 if a.variant == "H" else 2
    report = dict(
        name=name,
        revision=revision,
        variant=a.variant,
        width=a.width,
        seed=a.seed,
        steps=a.steps,
        training_device=str(a.device),
        parameters=sum(v.numel() for v in model.parameters()),
        metrics=metrics,
        smoothness=smoothness,
        onnx=artifact.name,
    )
    (a.out / (name + ".json")).write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
