"""Fourth-round losses and paired sampling of real short inputs."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import bootstrap as b
import round2_contrast as prior
import trainer as t


CUES = ("browDown", "eyeSquint", "browInnerUp", "mouthFrown")
CUE_COLUMNS = [[i for i, channel in enumerate(t.CHANNELS) if t.FACE[channel].startswith(name)] for name in CUES]
REGION_COLUMNS = [[i for i, channel in enumerate(t.CHANNELS) if t.FACE[channel].startswith(name)]
                  for name in ("brow", "eye", "mouth")]
if not all(CUE_COLUMNS + REGION_COLUMNS):
    raise ValueError("The face projection lacks a registered expression channel")


def facial_groups(projected):
    return torch.stack([projected[:, cols].mean(1) for cols in CUE_COLUMNS], dim=1)


def face_output(net, projector, audio, affect):
    outputs = t.decompose(net, audio, affect, False)
    return outputs, projector(outputs["m_total"], outputs["tmj"])


@lru_cache(maxsize=480)
def short_track(source, new):
    parent = b.LOCAL / "round4/short/tracks" if new else t.TRACKS
    with np.load(parent / (source + ".npz"), allow_pickle=False) as data:
        audio, face, valid = data["audio"], data["face"][:, t.CHANNELS], np.flatnonzero(data["speech"][16:]) + 16
    if len(valid) < 12:
        raise ValueError("Unexpected short-window support " + source)
    return audio, face, valid


def short_windows(records, count, device, seed, epoch):
    audio, target, affect = [], [], []
    for r in records:
        sound, face, valid = short_track(r["source_id"], r["new_source"])
        valid = valid[:r["short_positions"]]
        rng = np.random.default_rng(t.stable_key(f"{seed}/{epoch}/{r['id']}"))
        indices = rng.choice(valid, count, replace=False)
        audio.append(sound[indices[:, None] + np.arange(-16, 1)])
        target.append(face[indices])
        affect.append(np.broadcast_to(t.VECTORS[r["visual_label"]], (count, 14)))
    return tuple(torch.from_numpy(np.concatenate(parts)).to(device) for parts in (audio, target, affect))


def timing_penalty(net, projector, rows, seed, epoch, device):
    ordered = sorted(rows, key=lambda r: t.stable_key(f"time/{seed}/{epoch}/{r['id']}"))
    sounds, affects, targets = [], [], []
    for r in ordered:
        sound, face, valid = t.track(r["id"])
        adjacent = valid[1:][np.diff(valid) == 1]
        if len(adjacent) < 6:
            continue
        rng = np.random.default_rng(t.stable_key(f"velocity/{seed}/{epoch}/{r['id']}"))
        ix = np.sort(rng.choice(adjacent, 6, replace=False))
        paired = np.stack((ix - 1, ix), axis=1).ravel()
        sounds.append(sound[paired[:, None] + np.arange(-32, 1)])
        affects.append(np.broadcast_to(t.VECTORS[r["visual_label"]], (len(paired), 14)))
        targets.append(30 * (face[ix] - face[ix - 1]))
        if len(targets) == 4:
            break
    if not targets:
        return None
    audio, affect, true = [torch.from_numpy(x).to(device) for x in
                           (np.concatenate(sounds), np.concatenate(affects), np.stack(targets))]
    _, pred = face_output(net, projector, audio, affect)
    pred = 30 * (pred[1::2] - pred[::2]).reshape(len(targets), 6, -1)
    parts = []
    for cols in REGION_COLUMNS:
        p, y = pred[:, :, cols], true[:, :, cols]
        cp, cy = p - p.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
        ym = cy.square().sum((1, 2))
        correlation = (cp * cy).sum((1, 2)) / (cp.square().sum((1, 2)).add(1e-5) * ym.add(1e-5)).sqrt()
        corr_loss = ((1 - correlation) * (ym > 1e-5)).mean()
        amp = F.smooth_l1_loss(p.square().mean((1, 2)).add(1e-6).sqrt(), y.square().mean((1, 2)).add(1e-6).sqrt(), beta=.3)
        parts.append(.035 * corr_loss + .015 * amp)
    return torch.stack(parts).mean()


def objective(arm, targets):
    zero = np.zeros(len(t.CHANNELS), dtype="f4")

    def update(net, teacher, projector, opt, records, weights, scales, seed, epoch, device, mixed):
        if mixed:
            raise ValueError("This comparison was registered in FP32")
        count = t.CONFIG["windows_per_clip"]
        denom = sum(weights[r["visual_label"]] for r in records) * count
        total = 0.
        opt.zero_grad(set_to_none=True)
        for is_short in (False, True):
            batch = [r for r in records if ("source_id" in r) == is_short]
            if not batch:
                continue
            sample = short_windows if is_short else t.windows
            audio, truth, affect = sample(batch, count, device, seed, epoch)
            keys = [(r["speaker"], r["visual_label"]) for r in batch]
            goal = torch.from_numpy(np.stack([targets.get(k, zero) for k in keys])).to(device).repeat_interleave(count, 0)
            use = torch.tensor([k in targets for k in keys], device=device).repeat_interleave(count)
            weights_gpu = torch.tensor([weights[k[1]] for k in keys], device=device).repeat_interleave(count)
            intents = torch.tensor([{"neutral": 1, "anger": 2, "sadness": 3}.get(k[1], 0)
                                    for k in keys], device=device).repeat_interleave(count)
            neutral = torch.from_numpy(t.VECTORS["neutral"]).to(device).expand(len(audio), -1)
            for start in range(0, len(audio), 32):
                s = slice(start, start + 32)
                sound, condition, w = audio[s], intents[s], weights_gpu[s]
                with torch.no_grad():
                    base, base_face = face_output(teacher, projector, sound, affect[s])
                out, pred = face_output(net, projector, sound, affect[s])
                face = F.smooth_l1_loss(pred, truth[s], beta=.06, reduction="none").mean(1)
                drift = (out["m_vol"][..., t.fit.MUSCLES] - base["m_vol"][..., t.fit.MUSCLES]).square().mean((1, 2))
                protected = ((t.protected(out) - t.protected(base)) / scales).square().mean((1, 2))
                loss = ((face + t.CONFIG["drift"] * drift + t.CONFIG["protected"] * protected) * w).sum()
                active = use[s] | (condition >= 2)
                if active.any():
                    _, blank = face_output(net, projector, sound[active], neutral[s][active])
                    diff = pred[active] - blank
                    included = use[s][active]
                    if included.any():
                        contrast = F.smooth_l1_loss(diff[included], goal[s][active][included], beta=.06, reduction="none").mean(1)
                        loss = loss + prior.LAMBDA * (contrast * w[active][included]).sum()
                    focused = condition[active] >= 2
                    if focused.any():
                        with torch.no_grad():
                            _, old_blank = face_output(teacher, projector, sound[active][focused], neutral[s][active][focused])
                            floor = .75 * facial_groups(base_face[active][focused] - old_blank).clamp_min(0)
                        margin = facial_groups(diff[focused])
                        select = (condition[active][focused] == 2)[:, None]
                        below = (torch.where(select, floor[:, :2] - margin[:, :2], floor[:, 2:] - margin[:, 2:])).relu()
                        hinge = F.smooth_l1_loss(below, torch.zeros_like(below), beta=.06, reduction="none").mean(1)
                        loss = loss + (hinge * w[active][focused]).sum()
                neutral_rows = condition == 1
                if neutral_rows.any():
                    anchor = F.smooth_l1_loss(facial_groups(pred[neutral_rows]), facial_groups(base_face[neutral_rows]),
                                              beta=.06, reduction="none").mean(1)
                    loss = loss + .5 * (anchor * w[neutral_rows]).sum()
                loss = loss / denom
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite fourth-round facial loss")
                loss.backward()
                total += loss.item()
        if arm == "timing":
            dynamic = timing_penalty(net, projector, records, seed, epoch, device)
            if dynamic is not None:
                dynamic.backward()
                total += dynamic.item()
        if any(p.grad is None for p in net.parameters() if p.requires_grad):
            raise ValueError("Full parameter coverage failed")
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .6, error_if_nonfinite=True)
        opt.step()
        return total, float(norm)
    return update
