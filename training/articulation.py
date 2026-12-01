"""Train 29-channel Mandarin oral coarticulation Temporal ConvNet on speaker-disjoint CAVFA captures."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.features import AUDIO_DIM, FPS
from runtime.rig import FACE
from training.train import data, recording

OFFSETS = np.array([-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4], dtype=np.int64)
CENTER_IDX = int(np.where(OFFSETS == 0)[0][0])
ORAL_SLICE = slice(22, 51)
ORAL_NAMES = FACE[ORAL_SLICE]
ORAL_DIM = len(ORAL_NAMES)

JAW_IDX = ORAL_NAMES.index("jawOpen")
CLOSE_IDX = ORAL_NAMES.index("mouthClose")
FUNNEL_IDX = ORAL_NAMES.index("mouthFunnel")
PUCKER_IDX = ORAL_NAMES.index("mouthPucker")
LOWER_L_IDX = ORAL_NAMES.index("mouthLowerDownLeft")
LOWER_R_IDX = ORAL_NAMES.index("mouthLowerDownRight")
UPPER_L_IDX = ORAL_NAMES.index("mouthUpperUpLeft")
UPPER_R_IDX = ORAL_NAMES.index("mouthUpperUpRight")
STRETCH_L_IDX = ORAL_NAMES.index("mouthStretchLeft")
STRETCH_R_IDX = ORAL_NAMES.index("mouthStretchRight")
PRESS_L_IDX = ORAL_NAMES.index("mouthPressLeft")
PRESS_R_IDX = ORAL_NAMES.index("mouthPressRight")
ROLL_L_IDX = ORAL_NAMES.index("mouthRollLower")
ROLL_U_IDX = ORAL_NAMES.index("mouthRollUpper")

PRIMARY_ARTIC_INDICES = [
    JAW_IDX, CLOSE_IDX, FUNNEL_IDX, PUCKER_IDX,
    LOWER_L_IDX, LOWER_R_IDX, UPPER_L_IDX, UPPER_R_IDX,
    STRETCH_L_IDX, STRETCH_R_IDX, PRESS_L_IDX, PRESS_R_IDX,
    ROLL_L_IDX, ROLL_U_IDX, ORAL_NAMES.index("jawForward"),
]


class ResDSConvBlock(nn.Module):
    """1D Residual Depthwise-Separable Dilated Temporal Conv Block."""

    def __init__(self, width: int, dilation: int, dropout: float = 0.08):
        super().__init__()
        self.dw = nn.Conv1d(width, width, kernel_size=3, padding=dilation, dilation=dilation, groups=width, bias=False)
        self.gn1 = nn.GroupNorm(8, width)
        self.pw1 = nn.Conv1d(width, width, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(8, width)
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Conv1d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.dw(x)))
        h = self.drop(F.silu(self.gn2(self.pw1(h))))
        return x + self.pw2(h)


class OralCoarticulationNet(nn.Module):
    """Lightweight 1D Residual Depthwise-Separable Temporal ConvNet (~209K params, <1MB ONNX) -> 29 oral channels."""

    def __init__(self, n_frames: int = len(OFFSETS), audio_dim: int = AUDIO_DIM, width: int = 136, out_dim: int = ORAL_DIM):
        super().__init__()
        self.n_frames = n_frames
        self.audio_dim = audio_dim
        in_channels = audio_dim * 3  # raw + 1st-order acoustic velocity + window-centered spectral contrast
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, width, kernel_size=1, bias=False),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            ResDSConvBlock(width, dilation=1, dropout=0.08),
            ResDSConvBlock(width, dilation=2, dropout=0.08),
            ResDSConvBlock(width, dilation=1, dropout=0.08),
            ResDSConvBlock(width, dilation=2, dropout=0.08),
        )
        # Position-preserving 11-tap depthwise FIR filter + exact offset=0 center readout
        self.temporal_fir = nn.Conv1d(width, width, kernel_size=n_frames, groups=width)
        self.head = nn.Sequential(
            nn.Linear(width * 2, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        x = windows.view(-1, self.n_frames, self.audio_dim)
        # First-order temporal acoustic velocity across the 11-frame window
        v0 = x[:, 1:2, :] - x[:, 0:1, :]
        vm = 0.5 * (x[:, 2:, :] - x[:, :-2, :])
        v1 = x[:, -1:, :] - x[:, -2:-1, :]
        vel = torch.cat([v0, vm, v1], dim=1)
        # Window-mean-centered features for cross-speaker vocal-tract & gain invariance
        dev = x - x.mean(dim=1, keepdim=True)
        feat = torch.cat([x, vel, dev], dim=-1).transpose(1, 2)  # [T, 201, 11]
        h = self.blocks(self.stem(feat))
        center = h[:, :, CENTER_IDX]                             # [T, width] at exact offset=0
        fir = self.temporal_fir(h).squeeze(-1)                   # [T, width] full-window FIR
        return self.head(torch.cat([center, fir], dim=-1))


def load_split_clips(rows: list[dict], split: str, min_frames: int = 24):
    """Load all CAVFA clips for a split, preserving strict clip boundaries."""
    eligible = [r for r in rows if r["source"] == "CAVFA" and r["split"] == split and r["frames"] >= min_frames]
    audios = []
    targets = []
    masks = []
    bounds = []
    cursor = 0
    for r in eligible:
        rec = recording(r["path"])
        n = int(r["frames"])
        offset = int(r.get("offset", 0))
        a = rec["audio"][offset:offset + n].astype(np.float32)
        y = rec["y"][offset:offset + n, ORAL_SLICE].astype(np.float32)
        if split == "train":
            if y[:, JAW_IDX].std() < 0.025:
                continue
            low_mean = 0.5 * (y[:, LOWER_L_IDX] + y[:, LOWER_R_IDX])
            if low_mean.std() > 0.02 and np.corrcoef(y[:, JAW_IDX], low_mean)[0, 1] < 0.20:
                continue
        m_raw = rec["mask"]
        m = (m_raw[ORAL_SLICE] if m_raw.ndim == 1 else m_raw[offset:offset + n, ORAL_SLICE])
        m = np.broadcast_to(m, y.shape).astype(np.float32)
        audios.append(a)
        targets.append(y)
        masks.append(m)
        bounds.append((cursor, n))
        cursor += n
    return (
        np.concatenate(audios, axis=0),
        np.concatenate(targets, axis=0),
        np.concatenate(masks, axis=0),
        np.array(bounds, dtype=np.int64),
        len(bounds),
    )


def sample_sequence_batch(
    audio_gpu: torch.Tensor,
    target_gpu: torch.Tensor,
    mask_gpu: torch.Tensor,
    bounds: np.ndarray,
    offsets_gpu: torch.Tensor,
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
):
    """Sample [B, S, 11*67] contiguous clip windows on GPU without crossing clip boundaries."""
    clip_ids = rng.integers(0, len(bounds), size=batch_size)
    starts = bounds[clip_ids, 0]
    lengths = bounds[clip_ids, 1]
    rel_s = np.array([int(rng.integers(0, max(1, int(L) - seq_len + 1))) for L in lengths], dtype=np.int64)

    # Frame positions [B, S] clamped to [clip_start, clip_start + clip_len - 1]
    t_grid = starts[:, None] + np.minimum(rel_s[:, None] + np.arange(seq_len)[None, :], lengths[:, None] - 1)
    t_gpu = torch.as_tensor(t_grid, device=audio_gpu.device, dtype=torch.long)
    c_start = torch.as_tensor(starts[:, None, None], device=audio_gpu.device, dtype=torch.long)
    c_end = torch.as_tensor((starts + lengths - 1)[:, None, None], device=audio_gpu.device, dtype=torch.long)

    win_idx = (t_gpu[:, :, None] + offsets_gpu[None, None, :]).clamp(c_start, c_end)  # [B, S, 11]
    windows = audio_gpu[win_idx].view(batch_size, seq_len, len(OFFSETS), AUDIO_DIM).clone()
    y = target_gpu[t_gpu]
    m = mask_gpu[t_gpu]

    # Mild speaker-gain invariance augmentation (preserves exact F1/F2/F3 formant ratios!)
    gain_jitter = torch.empty((batch_size, 1, 1, 1), device=windows.device).uniform_(-0.08, 0.08)
    windows[:, :, :, :65] = windows[:, :, :, :65] + gain_jitter
    windows = windows + 0.014 * torch.randn_like(windows)
    return windows.reshape(batch_size * seq_len, -1), y, m


def compute_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, ch_weights: torch.Tensor, corr_weights: torch.Tensor) -> torch.Tensor:
    """Combined Smooth-L1 position + temporal velocity + within-clip Pearson correlation + bilabial closure loss."""
    # 1. Masked channel-weighted Smooth-L1 position loss
    pos_err = F.smooth_l1_loss(pred, target, reduction="none", beta=0.035) * ch_weights
    pos_loss = (pos_err * mask).sum() / mask.sum().clamp_min(1.0)

    # 2. Temporal velocity & acceleration Smooth-L1 loss (eliminates jitter & sharpens plosives)
    dp = pred[:, 1:] - pred[:, :-1]
    dt = target[:, 1:] - target[:, :-1]
    vmask = mask[:, 1:] * mask[:, :-1]
    vel_err = F.smooth_l1_loss(dp, dt, reduction="none", beta=0.020) * ch_weights
    vel_loss = (vel_err * vmask).sum() / vmask.sum().clamp_min(1.0)

    ddp = dp[:, 1:] - dp[:, :-1]
    ddt = dt[:, 1:] - dt[:, :-1]
    amask = vmask[:, 1:] * vmask[:, :-1]
    acc_loss = (F.smooth_l1_loss(ddp, ddt, reduction="none", beta=0.015) * amask).sum() / amask.sum().clamp_min(1.0)

    # 3. Within-clip per-channel Pearson correlation loss across sequence axis dim=1
    p_sel = pred[:, :, PRIMARY_ARTIC_INDICES]
    t_sel = target[:, :, PRIMARY_ARTIC_INDICES]
    p_cent = p_sel - p_sel.mean(dim=1, keepdim=True)
    t_cent = t_sel - t_sel.mean(dim=1, keepdim=True)
    t_std = t_cent.square().mean(dim=1).sqrt()
    p_std = p_cent.square().mean(dim=1).sqrt()
    valid = (t_std > 0.02).float()
    r = (p_cent * t_cent).mean(dim=1) / (p_std * t_std + 1e-5)
    corr_loss = ((1.0 - r) * valid * corr_weights).sum() / (valid * corr_weights).sum().clamp_min(1.0)

    # 4. Physical bilabial closure consistency penalty:
    # When ground-truth speech has closed lips (jawOpen > 0.08 and mouthClose >= jawOpen * 0.85),
    # penalize under-predicting mouthClose relative to detached pred jawOpen and target mouthClose!
    t_jaw = target[:, :, JAW_IDX]
    t_mc = target[:, :, CLOSE_IDX]
    p_jaw = pred[:, :, JAW_IDX]
    p_mc = pred[:, :, CLOSE_IDX]

    bi_mask = ((t_jaw > 0.08) & (t_mc >= t_jaw * 0.85)).float() * mask[:, :, CLOSE_IDX]
    gap_violation = F.relu(p_jaw.detach() * 0.90 - p_mc) + 0.85 * F.relu(t_mc - p_mc)
    bi_loss = (gap_violation * bi_mask).sum() / bi_mask.sum().clamp_min(1.0)

    # Guard against over-closing mouthClose during wide open vowels
    open_mask = ((t_jaw > 0.22) & (t_mc < t_jaw * 0.40)).float() * mask[:, :, CLOSE_IDX]
    open_guard = (F.relu(p_mc - p_jaw.detach() * 0.48) * open_mask).sum() / open_mask.sum().clamp_min(1.0)

    return pos_loss + 0.70 * vel_loss + 0.15 * acc_loss + 0.16 * corr_loss + 0.28 * bi_loss + 0.10 * open_guard


@torch.inference_mode()
def evaluate_split(model: nn.Module, audio: np.ndarray, target: np.ndarray, bounds: np.ndarray, device: torch.device) -> dict:
    """Evaluate full unseen-speaker clips across all 29 oral channels, timing lag, rounding, and bilabial closure."""
    model.eval()
    preds = []
    for start, length in bounds:
        clip_a = audio[start:start + length]
        idx = (np.arange(length)[:, None] + OFFSETS[None, :]).clip(0, length - 1)
        win = torch.from_numpy(clip_a[idx].reshape(length, -1)).to(device)
        out = model(win).cpu().numpy()
        preds.append(out)
    pred_all = np.concatenate(preds, axis=0)

    # Per-clip correlation & lag on jawOpen (matching legacy measure() protocol on clips >= 24 frames)
    jaw_corrs = []
    jaw_lags = []
    ch_corrs = {i: [] for i in range(ORAL_DIM)}

    for (start, length), p_clip in zip(bounds, preds):
        y_clip = target[start:start + length]
        if length >= 25 and y_clip[:, JAW_IDX].std() >= 0.025:
            scores = []
            for offset in range(-6, 7):
                a = y_clip[8:-8, JAW_IDX]
                b = p_clip[8 + offset:length - 8 + offset, JAW_IDX]
                scores.append(float(np.corrcoef(a, b)[0, 1]) if b.std() > 1e-6 else 0.0)
            jaw_corrs.append(scores[6])
            jaw_lags.append(int(np.argmax(scores) - 6))

        for ch in range(ORAL_DIM):
            yc = y_clip[:, ch]
            pc = p_clip[:, ch]
            if yc.std() >= 0.02 and pc.std() > 1e-6:
                ch_corrs[ch].append(float(np.corrcoef(yc, pc)[0, 1]))

    abs_err = np.abs(pred_all - target)
    per_ch_mae = {ORAL_NAMES[i]: round(float(abs_err[:, i].mean()), 6) for i in range(ORAL_DIM)}
    per_ch_corr = {
        ORAL_NAMES[i]: round(float(np.mean(ch_corrs[i])), 6) if ch_corrs[i] else 0.0
        for i in range(ORAL_DIM)
    }

    # Bilabial closure hit rate on ground-truth speech closure frames
    t_jaw = target[:, JAW_IDX]
    t_mc = target[:, CLOSE_IDX]
    p_jaw = pred_all[:, JAW_IDX]
    p_mc = pred_all[:, CLOSE_IDX]
    bi_gt = (t_jaw > 0.08) & (t_mc >= t_jaw * 0.85)
    # Physical lip contact occurs when mouthClose >= 0.80 * jawOpen OR net aperture (jawOpen - mouthClose) <= 0.035
    bi_hit = (p_mc >= p_jaw * 0.80) | ((p_jaw - p_mc) <= 0.035)
    bi_hit_rate = float(bi_hit[bi_gt].mean()) if bi_gt.any() else 0.0
    bi_strict_rate = float((p_mc >= p_jaw * 0.85)[bi_gt].mean()) if bi_gt.any() else 0.0

    rounding_corr = float(np.mean([per_ch_corr["mouthFunnel"], per_ch_corr["mouthPucker"]]))
    lower_lip_corr = float(np.mean([per_ch_corr["mouthLowerDownLeft"], per_ch_corr["mouthLowerDownRight"]]))
    upper_lip_corr = float(np.mean([per_ch_corr["mouthUpperUpLeft"], per_ch_corr["mouthUpperUpRight"]]))
    stretch_corr = float(np.mean([per_ch_corr["mouthStretchLeft"], per_ch_corr["mouthStretchRight"]]))

    return {
        "jaw_mae": float(abs_err[:, JAW_IDX].mean()),
        "mean_correlation": float(np.mean(jaw_corrs)),
        "median_absolute_lag_ms": float(np.median(np.abs(jaw_lags)) * 1000.0 / FPS),
        "mean_signed_lag_ms": float(np.mean(jaw_lags) * 1000.0 / FPS),
        "oral_29ch_mae": float(abs_err.mean()),
        "lip_rounding_correlation": rounding_corr,
        "mouth_close_correlation": per_ch_corr["mouthClose"],
        "lower_lip_correlation": lower_lip_corr,
        "upper_lip_correlation": upper_lip_corr,
        "mouth_stretch_correlation": stretch_corr,
        "bilabial_closure_hit_rate": bi_hit_rate,
        "bilabial_strict_ratio_rate": bi_strict_rate,
        "bilabial_frames": int(bi_gt.sum()),
        "windows": len(jaw_corrs),
        "frames": int(len(target)),
        "per_channel_mae": per_ch_mae,
        "per_channel_correlation": per_ch_corr,
    }


def main():
    t0 = time.perf_counter()
    torch.manual_seed(181)
    np.random.seed(181)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)

    rows = data(ROOT / ".cache", "A")
    tr_audio, tr_y, tr_m, tr_bounds, n_tr_clips = load_split_clips(rows, "train")
    va_audio, va_y, _, va_bounds, n_va_clips = load_split_clips(rows, "val")
    te_audio, te_y, _, te_bounds, n_te_clips = load_split_clips(rows, "test")

    print(
        f"Loaded CAVFA on {device}: train={n_tr_clips} clips ({len(tr_y)} frames), "
        f"val={n_va_clips} clips ({len(va_y)} frames), test={n_te_clips} clips ({len(te_y)} frames)",
        flush=True,
    )

    audio_gpu = torch.from_numpy(tr_audio).to(device)
    target_gpu = torch.from_numpy(tr_y).to(device)
    mask_gpu = torch.from_numpy(tr_m).to(device)
    offsets_gpu = torch.from_numpy(OFFSETS).to(device)

    model = OralCoarticulationNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"OralCoarticulationNet parameters: {n_params:,}", flush=True)

    ch_weights = torch.ones(ORAL_DIM, device=device)
    for idx in PRIMARY_ARTIC_INDICES:
        ch_weights[idx] = 1.85
    ch_weights[JAW_IDX] = 2.4
    ch_weights[CLOSE_IDX] = 2.2

    corr_weights = torch.ones(len(PRIMARY_ARTIC_INDICES), device=device)
    corr_weights[0] = 2.6  # jawOpen
    corr_weights[1] = 1.8  # mouthClose
    corr_weights[2] = 1.7  # mouthFunnel
    corr_weights[3] = 1.7  # mouthPucker

    steps = 2000
    batch_size = 32
    seq_len = 96
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1.2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    rng = np.random.default_rng(181)

    best_state = None
    best_score = -1e9

    model.train()
    for step in range(1, steps + 1):
        windows, y_seq, m_seq = sample_sequence_batch(
            audio_gpu, target_gpu, mask_gpu, tr_bounds, offsets_gpu, rng, batch_size, seq_len
        )
        pred = model(windows).view(batch_size, seq_len, ORAL_DIM)
        loss = compute_loss(pred, y_seq, m_seq, ch_weights, corr_weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (500, 1000, 1400, 1750, steps):
            val_metrics = evaluate_split(model, va_audio, va_y, va_bounds, device)
            composite = (
                val_metrics["mean_correlation"]
                + 0.45 * val_metrics["lip_rounding_correlation"]
                + 0.35 * val_metrics["mouth_close_correlation"]
                + 0.25 * val_metrics["bilabial_closure_hit_rate"]
                - 0.003 * val_metrics["median_absolute_lag_ms"]
                - 1.5 * val_metrics["oral_29ch_mae"]
            )
            print(
                f"step={step:4d} loss={loss.item():.4f} | val jaw_corr={val_metrics['mean_correlation']:.4f} "
                f"lag={val_metrics['median_absolute_lag_ms']:.1f}ms round_corr={val_metrics['lip_rounding_correlation']:.4f} "
                f"bi_hit={val_metrics['bilabial_closure_hit_rate']:.3f} mae29={val_metrics['oral_29ch_mae']:.4f}",
                flush=True,
            )
            if composite > best_score:
                best_score = composite
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    model.load_state_dict(best_state)
    model.to(device).eval()

    val_full = evaluate_split(model, va_audio, va_y, va_bounds, device)
    test_full = evaluate_split(model, te_audio, te_y, te_bounds, device)

    # Compact summary for assets/articulation.json (backward-compatible keys + multi-channel summary)
    def compact_metrics(m: dict) -> dict:
        return {k: v for k, v in m.items() if k not in ("per_channel_mae", "per_channel_correlation")}

    enabled = bool(
        val_full["median_absolute_lag_ms"] <= 100.0
        and val_full["mean_correlation"] >= 0.45
    )

    onnx_path = ROOT / "assets/articulation.onnx"
    onnx_bytes = 0
    if enabled:
        cpu_model = OralCoarticulationNet().cpu()
        cpu_model.load_state_dict(best_state)
        cpu_model.eval()
        dummy = torch.zeros(4, len(OFFSETS) * AUDIO_DIM, dtype=torch.float32)
        torch.onnx.export(
            cpu_model,
            dummy,
            str(onnx_path),
            opset_version=17,
            dynamo=False,
            input_names=["windows"],
            output_names=["oral"],
            dynamic_axes={"windows": {0: "time"}, "oral": {0: "time"}},
        )
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        ort_out = sess.run(["oral"], {"windows": dummy.numpy()})[0]
        with torch.inference_mode():
            pt_out = cpu_model(dummy).numpy()
        np.testing.assert_allclose(ort_out, pt_out, atol=2e-5)
        onnx_bytes = int(onnx_path.stat().st_size)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "architecture": "OralCoarticulationNet-1D-ResDSDilatedConv",
        "offsets": OFFSETS.tolist(),
        "output_name": "oral",
        "oral_slice": [ORAL_SLICE.start, ORAL_SLICE.stop],
        "channels": ORAL_NAMES,
        "parameters": n_params,
        "onnx_bytes": onnx_bytes,
        "training_device": str(device),
        "training_seconds": elapsed,
        "train_clips": n_tr_clips,
        "train_frames": int(len(tr_y)),
        "metrics": {
            "val": compact_metrics(val_full),
            "test": compact_metrics(test_full),
        },
        "enabled": enabled,
    }
    (ROOT / "assets/articulation.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    detailed = {
        **report,
        "detailed_split_metrics": {
            "val": val_full,
            "test": test_full,
        },
    }
    (ROOT / "evidence/oral-coarticulation.json").write_text(json.dumps(detailed, indent=2, ensure_ascii=False), encoding="utf8")
    print("Saved assets/articulation.json:", json.dumps(report["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
