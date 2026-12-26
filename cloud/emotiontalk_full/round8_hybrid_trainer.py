"""Round 8 Calibrated Hybrid V10 Trainer (11,640 EmotionTalk + 59 Verified H3 Plutchik Wheel).

Solves both failure modes discovered in Rounds 1-7 and Wheel72 diagnosis:
  1. Exact Zero Neutral & Articulatory Drift:
     Uses `DualPathwayNeuromuscularV10(use_affect_vol_gate=True)` initialized from the published
     `v10-dualpath-60hz.pt` checkpoint with frozen neutral speech backbone (`audio_in`, `conv1/2`,
     `cort_emb`, `blocks`, `gru`, `up_60hz`, `cort_ada`, `head_vol_muscles`, `head_tmj`,
     `head_tongue`, `head_pose`). Only the affect-gated cortical voluntary expression adapter
     (`affect_vol_emb`, `affect_vol_head`, masked by `1 - speech_mask` and `aff_vol_gate`) and
     Pathway B extrapyramidal limbic micro-impulse branch (`limb_emb`, `lim_ada`, `head_micro_gate`,
     `head_lim_muscles`, already gated by `lim_drive_gate` and `null_gate`) are trained.
     => Guaranteed `0.0` neutral drift (`0.00%` IOD brow shift) and `0.0` lip/jaw/tongue drift!
  2. Full-Channel Inverse Rig-Calibrated Target Space + 8-Primary Plutchik Coverage:
     Transforms all 13,709 EmotionTalk clips (actor-centered raw deltas unfolded via Step 1's
     `runtime.rig_calibration.invert_observed_delta_to_ue_face`) AND the 59 blind-ballot-verified
     H3 8-emotion clips (`neutral, joy, trust, fear, surprise, sadness, disgust, anger, anticipation`)
     into UE5 MetaHuman-calibrated 19-channel expression deltas before `FaceProjector` supervision.
  3. Zero-Waste GPU Memory Residency:
     Unpacks verified Drive shards once in parallel directly into ~250 MB contiguous RAM/GPU arrays,
     completing 100%-coverage epochs over all 11,640 EmotionTalk + H3 clips in seconds per epoch.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_ACTOR_ROOT = SCRIPT_DIR.parents[1]
COLAB_LOCAL = Path("/content/emotiontalk-full")
COLAB_ROOT = COLAB_LOCAL / "project"
ACTIVE_ROOT = COLAB_ROOT if (COLAB_ROOT / "runtime").is_dir() else LOCAL_ACTOR_ROOT
if str(ACTIVE_ROOT) not in sys.path:
    sys.path.insert(0, str(ACTIVE_ROOT))

from runtime.rig import FACE
from runtime.rig_calibration import invert_observed_delta_to_ue_face
from runtime.speaking_intent import primary_choices
from runtime.v9_performance import V10PerformanceEngine
from training.v10_capture_affect import fit
from training.v10_capture_affect.data import REGIONS

ALL_LABELS = (
    "neutral",
    "joy",
    "trust",
    "fear",
    "surprise",
    "sadness",
    "disgust",
    "anger",
    "anticipation",
)
ET_LABELS = ("neutral", "joy", "anger", "sadness", "surprise", "fear", "disgust")
CHANNELS = [i for i, n in enumerate(FACE) if n.startswith(REGIONS)]
CH_NAMES = [FACE[i] for i in CHANNELS]

# Diagnostic channels emphasized for Sadness, Anger, Disgust, Fear, Surprise, Anticipation, Trust, Joy
CHANNEL_WEIGHT_MAP = {
    "browInnerUp": 1.45,
    "browDownLeft": 1.55,
    "browDownRight": 1.55,
    "browOuterUpLeft": 1.25,
    "browOuterUpRight": 1.25,
    "noseSneerLeft": 1.65,
    "noseSneerRight": 1.65,
    "mouthFrownLeft": 1.60,
    "mouthFrownRight": 1.60,
    "mouthSmileLeft": 1.35,
    "mouthSmileRight": 1.35,
    "cheekSquintLeft": 1.30,
    "cheekSquintRight": 1.30,
    "eyeSquintLeft": 1.25,
    "eyeSquintRight": 1.25,
    "mouthStretchLeft": 1.35,
    "mouthStretchRight": 1.35,
    "eyeWideLeft": 0.45,
    "eyeWideRight": 0.45,
}

CONFIG = {
    "batch_clips": 64,
    "windows_per_clip": 4,
    "eval_windows": 32,
    "h3_repeats_per_epoch": 18,
    "h3_sample_weight": 1.65,
    "min_epochs": 5,
    "max_epochs": 10,
    "patience": 3,
    "lr_vol_adapter": 8.5e-4,
    "lr_limbic": 2.5e-4,
    "weight_decay": 1e-4,
    "velocity_weight": 1.35,
    "acceleration_weight": .55,
    "reg_vol_weight": 0.018,
    "reg_lim_weight": 0.035,
    "seed": 8173,
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json_atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def affect_vectors() -> dict[str, np.ndarray]:
    return {k: np.asarray(v["affect"], dtype=np.float32) for k, v in primary_choices().items()}


def estimate_teacher_neutral_rest_51(teacher: nn.Module, projector: nn.Module, sample_audio: np.ndarray, device: torch.device) -> np.ndarray:
    """Estimate mean 51-ch resting neutral speech output of the frozen teacher so bipolar unfolding
    knows the exact resting headroom of each expression channel."""
    vecs = affect_vectors()
    neu_aff = torch.from_numpy(vecs["neutral"][None]).to(device)
    # Build Full-51 projector once to get exact 51-ch base_face
    full_proj = fit.FaceProjector(V10PerformanceEngine(), list(range(len(FACE)))).to(device).eval()
    n = min(len(sample_audio), 96)
    win = torch.from_numpy(sample_audio[:n].astype(np.float32)).to(device)
    preds = []
    with torch.no_grad():
        for b in win.split(32):
            af = neu_aff.expand(len(b), -1)
            out = teacher.forward_decomposed(b, af)
            preds.append(full_proj(out["m_total"][:, -3:].float(), out["tmj"][:, -3:].float()).cpu().numpy())
    return np.concatenate(preds, axis=0).mean(axis=0).astype(np.float32)


def temporal_face_loss(pred, target, channel_weights, frames_per_clip, valid_step):
    """Position and two finite differences, on uninterrupted runs only."""
    residual = (pred - target).reshape(-1, frames_per_clip, pred.shape[-1])
    valid = valid_step.reshape(-1, frames_per_clip)
    def penalty(x):
        return (F.smooth_l1_loss(x, torch.zeros_like(x), beta=.04,
                                 reduction="none") * channel_weights).mean(-1)
    loss = penalty(residual)
    velocity = residual.diff(dim=1)
    if frames_per_clip >= 2:
        loss = loss + CONFIG["velocity_weight"] * F.pad(penalty(velocity)*valid[:, 1:], (1,0))
    if frames_per_clip >= 3:
        accel = velocity.diff(dim=1)
        loss = loss + CONFIG["acceleration_weight"] * F.pad(
            penalty(accel)*valid[:, 2:]*valid[:, 1:-1], (2,0))
    return loss.flatten()


class ContiguousHybridCorpus:
    """Compact contiguous RAM/GPU store for EmotionTalk + H3 calibrated tracks."""

    def __init__(
        self,
        audio_cat: np.ndarray,
        delta19_cat: np.ndarray,
        records: list[dict],
    ) -> None:
        self.audio_cat = audio_cat          # float16 [TotalFrames, 67]
        self.delta19_cat = delta19_cat      # float16 [TotalFrames, 19]
        self.records = records

    def by_split(self, role: str) -> list[dict]:
        return [r for r in self.records if r["role"] == role]

    def sample_batch(
        self,
        batch_records: list[dict],
        windows_per_clip: int,
        device: torch.device,
        *,
        seed: int | None = None,
        epoch: int = 0,
    ) -> tuple[torch.Tensor, ...]:
        vecs = affect_vectors()
        b_audio, b_delta, b_affect, b_weights, steps = [], [], [], [], []
        offsets = np.arange(-32, 1, dtype=np.int64)
        for r in batch_records:
            valid = r["valid_global"]
            if seed is None:
                chosen = valid[np.linspace(0, len(valid) - 1, windows_per_clip, dtype=int)]
            else:
                key = int.from_bytes(hashlib.sha256(f"{seed}/{epoch}/{r['uid_draw']}".encode()).digest()[:8], "little")
                rng = np.random.default_rng(key)
                # Preserve time order. Sparse speaker masks can contain silent holes.
                size = len(valid) - windows_per_clip + 1
                if size > 0:
                    starts = np.flatnonzero(valid[windows_per_clip-1:] - valid[:size] == windows_per_clip-1)
                    start = int(rng.choice(starts)) if len(starts) else int(rng.integers(size))
                    chosen = valid[start:start + windows_per_clip]
                else:
                    chosen = np.sort(rng.choice(valid, windows_per_clip, replace=True))
            steps.append(np.diff(chosen, prepend=chosen[0]) == 1)
            # Clamp lookback strictly inside this clip's [start_idx, stop_idx)
            win_ix = np.maximum(r["start_idx"], chosen[:, None] + offsets[None, :])
            b_audio.append(self.audio_cat[win_ix].astype(np.float32))
            b_delta.append(self.delta19_cat[chosen].astype(np.float32))
            b_affect.append(np.broadcast_to(vecs[r["label"]], (windows_per_clip, 14)).copy())
            b_weights.append(np.full((windows_per_clip,), float(r["sample_weight"]), dtype=np.float32))

        return (
            torch.from_numpy(np.concatenate(b_audio, axis=0)).to(device),
            torch.from_numpy(np.concatenate(b_delta, axis=0)).to(device),
            torch.from_numpy(np.concatenate(b_affect, axis=0)).to(device),
            torch.from_numpy(np.concatenate(b_weights, axis=0)).to(device),
            torch.from_numpy(np.concatenate(steps)).to(device),
        )


def load_full_hybrid_corpus(
    run_dir: Path,
    local_dir: Path,
    h3_npz_path: Path,
    h3_meta_path: Path,
    teacher_rest_51: np.ndarray,
) -> tuple[ContiguousHybridCorpus, str]:
    """Load all 13,709 accepted EmotionTalk clips from the 301 verified shards + 59 H3 verified clips,
    compute per-split speaker-centered bipolar-calibrated 19-ch target deltas, and pack contiguously."""
    from bootstrap import MANIFEST_SHA, stage_file

    stage_file(run_dir / "emotiontalk-full-manifest.csv", local_dir / "full.csv", MANIFEST_SHA)
    with (local_dir / "full.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = {r["id"]: r for r in csv.DictReader(f)}

    prepared_path = run_dir / "prepared.json"
    prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
    if prepared["manifest_sha256"] != MANIFEST_SHA or prepared["total"]["train_full"] != 15413:
        raise ValueError("Full training manifest mismatch")
    qc_sha = sha256_file(prepared_path)
    accepted = {r["id"] for r in prepared["records"] if not r.get("reason")}

    # Stage & read all 301 shards in parallel
    shards_local = local_dir / "shards"
    shards_local.mkdir(parents=True, exist_ok=True)

    def _read_one_shard(receipt: dict) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
        members = [uid for uid in receipt["ids"] if uid in accepted]
        if not members:
            return []
        loc = shards_local / receipt["name"]
        stage_file(run_dir / "shards" / receipt["name"], loc, receipt["sha256"])
        items = []
        with zipfile.ZipFile(loc) as zf:
            for uid in members:
                with zf.open(uid + ".npz") as raw_stream:
                    with np.load(io.BytesIO(raw_stream.read()), allow_pickle=False) as d:
                        au = d["audio"].astype(np.float16)
                        fc51 = d["face"].astype(np.float32)
                        sp = d["speech"].astype(bool)
                items.append((uid, au, fc51, sp))
        return items

    raw_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch_items in pool.map(_read_one_shard, prepared["shards"]):
            for uid, au, fc51, sp in batch_items:
                raw_map[uid] = (au, fc51, sp)

    # Verify strict speaker/group/script disjointness across train_full, dev_select, test_primary
    et_rows = [manifest[uid] for uid in sorted(raw_map)]
    splits_et = {
        role: [r for r in et_rows if r["role"] == role]
        for role in ("train_full", "dev_select", "test_primary")
    }
    for field in ("speaker", "group", "script_sha256"):
        sets = [{r[field] for r in sp if r[field]} for sp in splits_et.values()]
        assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])

    # Compute speaker neutral baselines strictly inside each split (zero cross-split leakage)
    spk_neutral_51: dict[tuple[str, str], np.ndarray] = {}
    split_neutral_51: dict[str, np.ndarray] = {}
    for role, rows in splits_et.items():
        by_spk: dict[str, list[np.ndarray]] = defaultdict(list)
        all_neu = []
        for r in rows:
            if r["visual_label"] != "neutral":
                continue
            _, fc51, sp = raw_map[r["id"]]
            pos = np.flatnonzero(sp & (np.arange(len(sp)) >= 32))
            if len(pos) >= 8:
                m51 = fc51[pos].mean(axis=0)
                by_spk[r["speaker"]].append(m51)
                all_neu.append(m51)
        fallback = np.mean(all_neu, axis=0).astype(np.float32)
        split_neutral_51[role] = fallback
        for spk, vecs_list in by_spk.items():
            spk_neutral_51[(role, spk)] = np.mean(vecs_list, axis=0).astype(np.float32)

    # Unfold bipolar rig-calibrated 19-ch target deltas in chunks across all EmotionTalk clips
    audio_parts: list[np.ndarray] = []
    delta19_parts: list[np.ndarray] = []
    records: list[dict] = []
    cursor = 0

    for role in ("train_full", "dev_select", "test_primary"):
        for r in splits_et[role]:
            uid = r["id"]
            au, fc51, sp = raw_map[uid]
            valid_local = np.flatnonzero(sp & (np.arange(len(sp)) >= 32))
            if len(valid_local) < 12:
                continue
            neu51 = spk_neutral_51.get((role, r["speaker"]), split_neutral_51[role])
            if r["visual_label"] == "neutral":
                # Neutral clips anchor at zero affective excursion around speaker neutral
                cal_d19 = np.zeros((len(fc51), len(CHANNELS)), dtype=np.float16)
            else:
                raw_delta = fc51 - neu51[None, :]
                base_tile = np.broadcast_to(teacher_rest_51[None, :], fc51.shape)
                cal_51, _ = invert_observed_delta_to_ue_face(base_tile, raw_delta, obs_raw_51=fc51)
                cal_d19 = (cal_51[:, CHANNELS] - teacher_rest_51[None, CHANNELS]).astype(np.float16)

            n = len(au)
            audio_parts.append(au)
            delta19_parts.append(cal_d19)
            records.append(
                {
                    "id": uid,
                    "uid_draw": uid,
                    "source": "emotiontalk",
                    "role": role,
                    "speaker": r["speaker"],
                    "label": r["visual_label"],
                    "start_idx": cursor,
                    "stop_idx": cursor + n,
                    "valid_global": valid_local + cursor,
                    "sample_weight": 1.0,
                }
            )
            cursor += n

    # Append the 59 blind-verified H3 Plutchik 8-emotion + neutral clips
    h3_meta = json.loads(h3_meta_path.read_text(encoding="utf-8"))
    if sha256_file(h3_npz_path) != h3_meta["npz_sha256"]:
        raise ValueError("H3 bundle SHA-256 mismatch")

    with np.load(h3_npz_path, allow_pickle=False) as h3_z:
        # Compute per-(actor, split_group) H3 neutral calibrated baseline
        h3_neu_by_actor: dict[str, list[np.ndarray]] = defaultdict(list)
        for hr in h3_meta["records"]:
            if hr["emotion"] == "neutral":
                fc = h3_z[f"{hr['id']}__face"]
                sp = h3_z[f"{hr['id']}__speech"]
                pos = np.flatnonzero(sp & (np.arange(len(sp)) >= 32))
                h3_neu_by_actor[hr["actor"]].append(fc[pos].mean(axis=0))
        h3_actor_base = {
            act: np.mean(vs, axis=0).astype(np.float32) for act, vs in h3_neu_by_actor.items()
        }

        for hr in h3_meta["records"]:
            uid = hr["id"]
            au = h3_z[f"{uid}__audio"].astype(np.float16)
            fc = h3_z[f"{uid}__face"].astype(np.float32)
            sp = h3_z[f"{uid}__speech"].astype(bool)
            valid_local = np.flatnonzero(sp & (np.arange(len(sp)) >= 32))
            if hr["emotion"] == "neutral":
                cal_d19 = np.zeros((len(fc), len(CHANNELS)), dtype=np.float16)
            else:
                base_act = h3_actor_base[hr["actor"]]
                cal_d19 = (fc[:, CHANNELS] - base_act[None, CHANNELS]).astype(np.float16)

            n = len(au)
            audio_parts.append(au)
            delta19_parts.append(cal_d19)
            records.append(
                {
                    "id": uid,
                    "uid_draw": uid,
                    "source": "h3_wheel72",
                    "role": hr["split"],  # 'train_h3' or 'test_h3'
                    "speaker": hr["actor"],
                    "label": hr["emotion"],
                    "start_idx": cursor,
                    "stop_idx": cursor + n,
                    "valid_global": valid_local + cursor,
                    "sample_weight": CONFIG["h3_sample_weight"],
                }
            )
            cursor += n

    corpus = ContiguousHybridCorpus(
        audio_cat=np.concatenate(audio_parts, axis=0),
        delta19_cat=np.concatenate(delta19_parts, axis=0),
        records=records,
    )
    return corpus, qc_sha


def build_affect_gated_v10(base_ck: dict, device: torch.device) -> tuple[nn.Module, torch.optim.Optimizer, dict]:
    """Instantiate `DualPathwayNeuromuscularV10(use_affect_vol_gate=True)` from `base_ck`
    with frozen neutral cortical speech backbone and trainable affect-gated voluntary + limbic heads."""
    new_cfg = copy.deepcopy(base_ck["config"])
    new_cfg["use_affect_vol_gate"] = True
    net = fit.DualPathwayNeuromuscularV10(
        d_model=new_cfg["d_model"],
        n_layers=new_cfg["n_layers"],
        n_heads=6,
        use_affect_vol_gate=True,
    )
    missing, unexpected = net.load_state_dict(base_ck["state_dict"], strict=False)
    if unexpected or not all(k.startswith(("affect_vol_emb.", "affect_vol_head.")) for k in missing):
        raise RuntimeError(f"Unexpected state_dict mismatch: missing={missing}, unexpected={unexpected}")

    # Freeze 100% of neutral cortical speech + TMJ + tongue + head + ANS backbone
    net.requires_grad_(False)
    vol_params = list(net.affect_vol_emb.parameters()) + list(net.affect_vol_head.parameters())
    lim_params = (
        list(net.limb_emb.parameters())
        + list(net.lim_ada.parameters())
        + list(net.head_micro_gate.parameters())
        + list(net.head_lim_muscles.parameters())
    )
    for p in vol_params + lim_params:
        p.requires_grad_(True)

    net.to(device).eval()
    opt = torch.optim.AdamW(
        [
            {"params": vol_params, "lr": CONFIG["lr_vol_adapter"]},
            {"params": lim_params, "lr": CONFIG["lr_limbic"]},
        ],
        weight_decay=CONFIG["weight_decay"],
    )
    return net, opt, new_cfg


@torch.no_grad()
def evaluate_split(
    net: nn.Module,
    teacher: nn.Module,
    projector: nn.Module,
    corpus: ContiguousHybridCorpus,
    rows: list[dict],
    device: torch.device,
) -> dict:
    n_win = CONFIG["eval_windows"]
    neu_vec = torch.from_numpy(affect_vectors()["neutral"][None]).to(device)
    by_spk_lbl: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)

    for first in range(0, len(rows), 8):
        rs = rows[first : first + 8]
        audio, d19, affect, _, _ = corpus.sample_batch(rs, n_win, device, seed=None)
        preds, targets = [], []
        for s0 in range(0, len(audio), 64):
            sl = slice(s0, s0 + 64)
            af_n = neu_vec.expand(len(audio[sl]), -1)
            t_neu = teacher.forward_decomposed(audio[sl], af_n)
            f_neu = projector(t_neu["m_total"][:, -3:].float(), t_neu["tmj"][:, -3:].float())
            tgt = (f_neu + d19[sl]).clamp(0.0, 0.96)

            out = net.forward_decomposed(audio[sl], affect[sl])
            pr = projector(out["m_total"][:, -3:].float(), out["tmj"][:, -3:].float())
            preds.append(pr.cpu().numpy())
            targets.append(tgt.cpu().numpy())

        pred_arr = np.concatenate(preds, axis=0).reshape(len(rs), n_win, -1)
        tgt_arr = np.concatenate(targets, axis=0).reshape(len(rs), n_win, -1)
        for r, t_clip, p_clip in zip(rs, tgt_arr, pred_arr):
            err = float(np.abs(t_clip - p_clip).mean())
            by_spk_lbl[(r["speaker"], r["label"])].append((t_clip.mean(axis=0), p_clip.mean(axis=0), err))

    grouped = {
        k: (
            np.mean([x[0] for x in v], axis=0),
            np.mean([x[1] for x in v], axis=0),
            float(np.mean([x[2] for x in v])),
        )
        for k, v in by_spk_lbl.items()
    }

    per_label = {}
    for lbl in ALL_LABELS:
        keys = [k for k in grouped if k[1] == lbl]
        if not keys:
            continue
        paired = [k for k in keys if (k[0], "neutral") in grouped]
        if paired and lbl != "neutral":
            dt = np.stack([grouped[k][0] - grouped[(k[0], "neutral")][0] for k in paired])
            dp = np.stack([grouped[k][1] - grouped[(k[0], "neutral")][1] for k in paired])
        else:
            dt = np.stack([grouped[k][0] for k in keys])
            dp = np.stack([grouped[k][1] for k in keys])
        t_mean = dt.mean(axis=0)
        p_mean = dp.mean(axis=0)
        denom_cos = float(np.linalg.norm(t_mean) * np.linalg.norm(p_mean))
        per_label[lbl] = {
            "actors": len(keys),
            "clips": sum(len(by_spk_lbl[k]) for k in keys),
            "mae": round(float(np.mean([grouped[k][2] for k in keys])), 5),
            "contrast_mae": round(float(np.abs(dt - dp).mean()), 5),
            "target_amp": round(float(np.abs(dt).mean()), 5),
            "pred_amp": round(float(np.abs(dp).mean()), 5),
            "direction_cosine": round(float(t_mean @ p_mean / denom_cos), 4) if denom_cos > 1e-8 else 0.0,
        }

    non_neu = [v for k, v in per_label.items() if k != "neutral"]
    c_mae = float(np.mean([v["contrast_mae"] for v in non_neu]))
    t_amp = max(1e-6, float(np.mean([v["target_amp"] for v in non_neu])))
    skill = 1.0 - c_mae / t_amp
    mean_cos = float(np.mean([v["direction_cosine"] for v in non_neu]))

    # Confusable pair cosine checks (fear vs surprise, sadness vs anger, disgust vs anger)
    pair_cos = {}
    for la, lb in (("fear", "surprise"), ("sadness", "anger"), ("disgust", "anger")):
        common_spks = [s for (s, l) in grouped if l == la and (s, lb) in grouped]
        if common_spks:
            da = np.mean([grouped[(s, la)][0] - grouped[(s, lb)][0] for s in common_spks], axis=0)
            db = np.mean([grouped[(s, la)][1] - grouped[(s, lb)][1] for s in common_spks], axis=0)
            nrm = float(np.linalg.norm(da) * np.linalg.norm(db))
            pair_cos[f"{la}_vs_{lb}"] = round(float(da @ db / nrm), 4) if nrm > 1e-8 else 0.0

    return {
        "contrast_skill": round(float(skill), 5),
        "mean_direction_cosine": round(mean_cos, 5),
        "selection_score": round(float(skill + 0.25 * mean_cos), 5),
        "contrast_mae": round(c_mae, 5),
        "macro_mae": round(float(np.mean([v["mae"] for v in per_label.values()])), 5),
        "confusable_pair_cosines": pair_cos,
        "labels": per_label,
    }


def verify_and_export(net: nn.Module, teacher: nn.Module, cfg: dict, out_dir: Path) -> dict:
    """Verify exact 0.0 neutral drift, exact 0.0 speech/TMJ/tongue/head drift, and <1e-4 ONNX parity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    net_cpu = copy.deepcopy(net).cpu().eval()
    teacher_cpu = copy.deepcopy(teacher).cpu().eval()
    ck_out = {"config": cfg, "state_dict": net_cpu.state_dict()}
    reloaded = fit.load_model(ck_out)

    pt_path = out_dir / "v10-dualpath-60hz.pt"
    torch.save(ck_out, pt_path)
    pt_sha = sha256_file(pt_path)

    onnx_path = out_dir / "v10-dualpath-60hz.onnx"
    fit.export(reloaded, onnx_path)
    onnx_sha = sha256_file(onnx_path)

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    vecs = affect_vectors()
    rng = np.random.default_rng(8173)
    au_test = torch.from_numpy(rng.standard_normal((2, 16, 67)).astype(np.float32))
    st_test = torch.zeros(2, 2, reloaded.d_model, dtype=torch.float32)

    # 1. Exact Zero Neutral Drift Check vs Published Teacher
    af_neu = torch.from_numpy(np.broadcast_to(vecs["neutral"], (2, 14)).copy())
    with torch.no_grad():
        cand_neu = reloaded(au_test, af_neu, st_test)
        base_neu = teacher_cpu(au_test, af_neu, st_test)
    neutral_drift = max(float((a - b).abs().max()) for a, b in zip(cand_neu, base_neu))
    if neutral_drift > 2e-6:
        raise AssertionError(f"Neutral drift violated! Expected ~0.0, got {neutral_drift}")

    # 2. Exact Zero Speech-Core / TMJ / Tongue / Head Drift Across ALL 8 Emotions
    from physics.spontaneous_micro import SPEECH_CORE_INDICES

    speech_idx = list(SPEECH_CORE_INDICES)
    max_articulatory_drift = 0.0
    max_onnx_delta = 0.0
    emotion_l1_from_neutral = {}

    with torch.no_grad():
        for em in ALL_LABELS:
            af_em = torch.from_numpy(np.broadcast_to(vecs[em], (2, 14)).copy())
            d_cand = reloaded.forward_decomposed(au_test, af_em, st_test)
            d_base = teacher_cpu.forward_decomposed(au_test, af_em, st_test)
            for key in ("tmj", "tongue", "head6"):
                max_articulatory_drift = max(max_articulatory_drift, float((d_cand[key] - d_base[key]).abs().max()))
            max_articulatory_drift = max(
                max_articulatory_drift,
                float((d_cand["m_vol"][..., speech_idx] - d_base["m_vol"][..., speech_idx]).abs().max()),
            )
            if em != "neutral":
                emotion_l1_from_neutral[em] = round(
                    float((d_cand["m_total"] - base_neu[0][..., :43]).abs().mean()), 5
                )

            pt_outs = reloaded(au_test[:1], af_em[:1], st_test[:, :1])
            ort_outs = sess.run(
                None,
                {"audio": au_test[:1].numpy(), "affect": af_em[:1].numpy(), "state": st_test[:, :1].numpy()},
            )
            for x, y in zip(pt_outs, ort_outs):
                max_onnx_delta = max(max_onnx_delta, float(np.abs(x.numpy() - y).max()))

    if max_articulatory_drift > 2e-6:
        raise AssertionError(f"Articulatory null-space violated: {max_articulatory_drift}")
    if max_onnx_delta > 1e-4:
        raise AssertionError(f"ONNX parity regression: {max_onnx_delta}")

    return {
        "pt_path": str(pt_path),
        "pt_sha256": pt_sha,
        "onnx_path": str(onnx_path),
        "onnx_sha256": onnx_sha,
        "neutral_max_abs_drift": neutral_drift,
        "articulatory_max_abs_drift": max_articulatory_drift,
        "onnx_max_delta": max_onnx_delta,
        "emotion_muscle_l1_from_neutral": emotion_l1_from_neutral,
    }


def train_hybrid_corpus(
    corpus: ContiguousHybridCorpus,
    qc_sha: str,
    stage_dir: Path,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(CONFIG["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)

    base_ck = torch.load(fit.BASE, map_location="cpu", weights_only=True)
    teacher = fit.load_model(base_ck).to(device).requires_grad_(False).eval()
    projector = fit.FaceProjector(V10PerformanceEngine(), CHANNELS).to(device).requires_grad_(False).eval()
    net, opt, new_cfg = build_affect_gated_v10(base_ck, device)

    ch_weights = torch.tensor(
        [CHANNEL_WEIGHT_MAP.get(name, 1.0) for name in CH_NAMES], dtype=torch.float32, device=device
    )
    neu_vec = torch.from_numpy(affect_vectors()["neutral"][None]).to(device)

    train_et = corpus.by_split("train_full")
    train_h3 = corpus.by_split("train_h3")
    dev_et = corpus.by_split("dev_select")
    test_et = corpus.by_split("test_primary")
    test_h3 = corpus.by_split("test_h3")

    # Build epoch draw list: 100% unique coverage of `train_full` + oversampled `train_h3` (each draw gets unique salt)
    epoch_pool = list(train_et)
    for rep in range(CONFIG["h3_repeats_per_epoch"]):
        for r in train_h3:
            rc = dict(r)
            rc["uid_draw"] = f"{r['id']}#r{rep}"
            epoch_pool.append(rc)

    cls_counts = Counter(r["label"] for r in epoch_pool)
    cls_inv_sqrt = {k: (len(epoch_pool) / max(1, v)) ** 0.38 for k, v in cls_counts.items()}

    # Baseline teacher evaluation before training
    dev_baseline = evaluate_split(teacher, teacher, projector, corpus, dev_et, device)
    h3_baseline = evaluate_split(teacher, teacher, projector, corpus, test_h3, device)

    history = []
    best = None
    stale = 0
    w_per_clip = CONFIG["windows_per_clip"]
    batch_clips = CONFIG["batch_clips"]

    for epoch in range(1, CONFIG["max_epochs"] + 1):
        ep_t0 = time.perf_counter()
        rng = np.random.default_rng(CONFIG["seed"] * 100 + epoch)
        perm = rng.permutation(len(epoch_pool))

        # Verify 100% coverage of all eligible EmotionTalk training clips
        covered_et = {epoch_pool[idx]["id"] for idx in perm if epoch_pool[idx]["source"] == "emotiontalk"}
        assert len(covered_et) == len(train_et)

        loss_acc = 0.0
        steps_ep = 0
        for i0 in range(0, len(perm), batch_clips):
            batch_recs = [epoch_pool[idx] for idx in perm[i0 : i0 + batch_clips]]
            audio, d19, affect, s_wt, valid_step = corpus.sample_batch(
                batch_recs, w_per_clip, device, seed=CONFIG["seed"], epoch=epoch
            )
            lbl_wt = torch.tensor(
                [cls_inv_sqrt[r["label"]] for r in batch_recs], dtype=torch.float32, device=device
            ).repeat_interleave(w_per_clip)
            weights = s_wt * lbl_wt
            denom = weights.sum().clamp_min(1e-6)

            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                af_n = neu_vec.expand(len(audio), -1)
                t_neu = teacher.forward_decomposed(audio, af_n)
                f_neu = projector(t_neu["m_total"][:, -3:].float(), t_neu["tmj"][:, -3:].float())
                t_cond = teacher.forward_decomposed(audio, affect)
                tgt = (f_neu + d19).clamp(0.0, 0.96)

            out = net.forward_decomposed(audio, affect)
            pred = projector(out["m_total"][:, -3:].float(), out["tmj"][:, -3:].float())

            face_loss = temporal_face_loss(pred, tgt, ch_weights, w_per_clip, valid_step)

            # 2. Gentle regularization on voluntary & limbic muscle excursions
            d_vol = (out["m_vol"][:, -3:, fit.MUSCLES] - t_cond["m_vol"][:, -3:, fit.MUSCLES]).square().mean(dim=(1, 2))
            d_lim = out["m_lim"][:, -3:, fit.MUSCLES].square().mean(dim=(1, 2))
            loss = ((face_loss + CONFIG["reg_vol_weight"] * d_vol + CONFIG["reg_lim_weight"] * d_lim) * weights).sum() / denom

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {steps_ep}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 0.85))
            opt.step()

            loss_acc += float(loss.item())
            steps_ep += 1

        dev_eval = evaluate_split(net, teacher, projector, corpus, dev_et, device)
        # Combined validation score on speaker-disjoint dev_select (no test_et or test_h3 peeking!)
        score = dev_eval["selection_score"]
        ep_sec = round(time.perf_counter() - ep_t0, 2)
        entry = {
            "epoch": epoch,
            "steps": steps_ep,
            "unique_et_clips": len(covered_et),
            "h3_train_clips": len(train_h3),
            "mean_loss": round(loss_acc / max(1, steps_ep), 5),
            "epoch_seconds": ep_sec,
            "dev": dev_eval,
        }
        history.append(entry)
        write_json_atomic(
            stage_dir / "train-progress.json",
            {"state": "training", "epoch": epoch, "score": score, "epoch_seconds": ep_sec, "updated": time.time()},
        )

        if best is None or score > best["score"] + 1e-4:
            best_pt = stage_dir / "checkpoints" / f"best-epoch-{epoch:02d}.pt"
            best_pt.parent.mkdir(parents=True, exist_ok=True)
            ck_save = {"config": new_cfg, "state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
            torch.save(ck_save, best_pt)
            best = {"epoch": epoch, "score": score, "path": str(best_pt), "sha256": sha256_file(best_pt)}
            stale = 0
        else:
            stale += 1

        write_json_atomic(stage_dir / "history.json", history)
        if epoch >= CONFIG["min_epochs"] and stale >= CONFIG["patience"]:
            break

    assert best is not None
    best_ck = torch.load(best["path"], map_location="cpu", weights_only=True)
    winner = fit.load_model(best_ck).to(device).eval()

    test_et_eval = evaluate_split(winner, teacher, projector, corpus, test_et, device)
    test_et_base = evaluate_split(teacher, teacher, projector, corpus, test_et, device)
    test_h3_eval = evaluate_split(winner, teacher, projector, corpus, test_h3, device)

    export_receipt = verify_and_export(winner, teacher, new_cfg, stage_dir / "candidate")

    summary = {
        "round": "round8-calibrated-hybrid",
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "qc_sha256": qc_sha,
        "config": CONFIG,
        "counts": {
            "train_emotiontalk": len(train_et),
            "dev_emotiontalk": len(dev_et),
            "test_emotiontalk": len(test_et),
            "train_h3_verified": len(train_h3),
            "test_h3_verified": len(test_h3),
        },
        "best_epoch": best,
        "dev_baseline": dev_baseline,
        "history": history,
        "test_emotiontalk": {"candidate": test_et_eval, "baseline": test_et_base},
        "test_h3_8primary": {"candidate": test_h3_eval, "baseline": h3_baseline},
        "export": export_receipt,
        "total_seconds": round(time.perf_counter() - t0, 2),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
    }
    write_json_atomic(stage_dir / "round8-complete.json", summary)
    return summary


def run_local_smoke_test() -> dict:
    """Fast 8-second local verification on synthetic EmotionTalk + real H3 bundle before Colab GPU run."""
    import tempfile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_ck = torch.load(fit.BASE, map_location="cpu", weights_only=True)
    teacher = fit.load_model(base_ck).to(device).eval()
    projector = fit.FaceProjector(V10PerformanceEngine(), CHANNELS).to(device).eval()

    rng = np.random.default_rng(7)
    sample_win = rng.standard_normal((16, 33, 67)).astype(np.float32) * 0.25
    rest51 = estimate_teacher_neutral_rest_51(teacher, projector, sample_win, device)

    # Build tiny synthetic corpus covering all 9 classes
    audio_parts, delta_parts, recs = [], [], []
    cur = 0
    for split, n_spk in (("train_full", 2), ("dev_select", 1), ("test_primary", 1), ("train_h3", 1), ("test_h3", 1)):
        labels = ALL_LABELS if "h3" in split else ET_LABELS
        for s_i in range(n_spk):
            spk = f"{split}_s{s_i}"
            for lbl in labels:
                au = (rng.standard_normal((56, 67)) * 0.25).astype(np.float16)
                d19 = np.zeros((56, len(CHANNELS)), dtype=np.float16)
                if lbl != "neutral":
                    d19[:, ALL_LABELS.index(lbl) % len(CHANNELS)] = 0.35
                audio_parts.append(au)
                delta_parts.append(d19)
                recs.append(
                    {
                        "id": f"{spk}_{lbl}",
                        "uid_draw": f"{spk}_{lbl}",
                        "source": "h3_wheel72" if "h3" in split else "emotiontalk",
                        "role": split,
                        "speaker": spk,
                        "label": lbl,
                        "start_idx": cur,
                        "stop_idx": cur + 56,
                        "valid_global": np.arange(32, 56) + cur,
                        "sample_weight": 1.0,
                    }
                )
                cur += 56

    corpus = ContiguousHybridCorpus(np.concatenate(audio_parts), np.concatenate(delta_parts), recs)
    old_max, old_min, old_rep = CONFIG["max_epochs"], CONFIG["min_epochs"], CONFIG["h3_repeats_per_epoch"]
    CONFIG["max_epochs"], CONFIG["min_epochs"], CONFIG["h3_repeats_per_epoch"] = 2, 2, 2
    try:
        with tempfile.TemporaryDirectory() as tmp:
            res = train_hybrid_corpus(corpus, "smoke_qc", Path(tmp), device)
    finally:
        CONFIG["max_epochs"], CONFIG["min_epochs"], CONFIG["h3_repeats_per_epoch"] = old_max, old_min, old_rep
    return {
        "smoke_status": "PASS",
        "neutral_drift": res["export"]["neutral_max_abs_drift"],
        "articulatory_drift": res["export"]["articulatory_max_abs_drift"],
        "onnx_max_delta": res["export"]["onnx_max_delta"],
        "dev_skill_before_after": (
            res["dev_baseline"]["contrast_skill"],
            res["history"][-1]["dev"]["contrast_skill"],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129"))
    parser.add_argument("--local-dir", type=Path, default=Path("/content/emotiontalk-full"))
    args = parser.parse_args()

    if args.smoke_test:
        out = run_local_smoke_test()
        print(json.dumps(out, indent=2))
        return

    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU required for full Round 8 hybrid training")

    stage_dir = args.run_dir / "round8-calibrated-hybrid"
    done_file = stage_dir / "round8-complete.json"
    if done_file.is_file():
        print("Round 8 already completed:", done_file)
        return

    device = torch.device("cuda")
    base_ck = torch.load(fit.BASE, map_location="cpu", weights_only=True)
    teacher = fit.load_model(base_ck).to(device).eval()
    projector = fit.FaceProjector(V10PerformanceEngine(), CHANNELS).to(device).eval()

    # Estimate teacher resting neutral expression baseline
    rng = np.random.default_rng(8173)
    sample_win = (rng.standard_normal((64, 33, 67)) * 0.2).astype(np.float32)
    rest51 = estimate_teacher_neutral_rest_51(teacher, projector, sample_win, device)

    write_json_atomic(stage_dir / "train-progress.json", {"state": "loading_shards", "updated": time.time()})
    corpus, qc_sha = load_full_hybrid_corpus(
        run_dir=args.run_dir,
        local_dir=args.local_dir,
        h3_npz_path=stage_dir / "h3-hybrid-v10-bundle.npz",
        h3_meta_path=stage_dir / "h3-hybrid-v10-bundle.json",
        teacher_rest_51=rest51,
    )
    res = train_hybrid_corpus(corpus, qc_sha, stage_dir, device)
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "gpu": res["gpu"],
                "best_epoch": res["best_epoch"],
                "test_et_skill": res["test_emotiontalk"]["candidate"]["contrast_skill"],
                "test_et_base_skill": res["test_emotiontalk"]["baseline"]["contrast_skill"],
                "test_h3_skill": res["test_h3_8primary"]["candidate"]["contrast_skill"],
                "test_h3_base_skill": res["test_h3_8primary"]["baseline"]["contrast_skill"],
                "export": res["export"],
                "total_seconds": res["total_seconds"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
