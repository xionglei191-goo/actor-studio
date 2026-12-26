"""Fit a two-timescale facial motion prior on distinct sessions with the original quality gates."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov
from scipy.ndimage import gaussian_filter1d
from torch import nn
from torch.nn import functional as F

from runtime.expression_state import (
    MEMORY,
    NAMES,
    PAIRS,
    SCALE,
    SLOTS,
    WIDTH,
    SpeakerReference,
    fingerprint,
)
from training.fit_personal_motion import save
from training.long_motion_data import intervals, offset_map

SEQ, BURN, BATCH = 270, 60, 32
SEED = 41


def decompose(signal, valid):
    """Smooth within contiguous reliable spans only. Joint reconstruction retains plateaus."""
    level = np.zeros_like(signal)
    detail = np.zeros_like(signal)
    for a, b in intervals(valid):
        v = gaussian_filter1d(signal[a:b], 1.4, axis=0, mode="nearest")
        level[a:b] = gaussian_filter1d(v, 10.0, axis=0, mode="nearest")
        detail[a:b] = v - level[a:b]
    return level, detail


def labels(raw, mask):
    """Median is a per-session tracking reference, never an input feature."""
    m = np.repeat(mask[:, 0:1], 16, axis=1)
    m[:, 2:4] = mask[:, 1:2]
    neutral = np.array([np.median(q[ok]) for q, ok in zip(raw.T, m.T, strict=True)])
    scaled = np.clip((raw - neutral) / SCALE, -4.0, 4.0)
    level, detail = np.zeros_like(raw), np.zeros_like(raw)
    for ids in ([0, 1, *range(4, 16)], [2, 3]):
        level[:, ids], detail[:, ids] = decompose(scaled[:, ids], m[:, ids[0]])
    # The head pivot is a local directional change. Do not transfer camera pitch or seated posture.
    level[:, 13:] = 0.0
    smile = (level[:, :2] + detail[:, :2]).mean(1) * SCALE[0]
    slope = np.zeros_like(smile)
    for a, b in intervals(m[:, 0]):
        if b - a > 9:
            slope[a + 9 : b] = smile[a + 9 : b] - smile[a : b - 9]
    events = np.column_stack([smile > 0.12, slope > 0.08, slope < -0.08])
    return level, detail, events, m, neutral


def load_take(folder, key):
    with np.load(folder / f"{key}-ready.npz") as a:
        z, tt, mask, quiet = [a[k] for k in ("z", "time", "m", "quiet")]
        # The former alignment already rejected pose jumps, hand occlusions and low-sync regions.
        head = a["raw"][:, 3:]
        old = a["target"]
    with np.load(folder / "tracks" / f"{key}.npz") as q:
        t = q["t"]
        shift, _ = offset_map(json.loads((folder / f"{key}-offsets.json").read_bytes()), t)
        t = t + shift
        valid = q["valid"]
        f = q["face"][:, SLOTS]
        face = np.column_stack([np.interp(tt, t[valid], row[valid]) for row in f.T])
    if not np.isfinite(face[mask[:, 0]]).all():
        raise ValueError("Non-finite face observations")
    level, detail, events, m, center = labels(np.c_[face, head], mask)
    print(key, "seconds", round(m[:, 0].sum() / 30, 2), "event frames", events.sum(0), flush=True)
    return {
        "z": z,
        "y": np.c_[level, detail, events].astype("f"),
        "m": m,
        "quiet": quiet,
        "center": center,
        "old": old,
        "mask": mask,
    }


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = nn.GRU(15, WIDTH, batch_first=True)
        self.state = nn.GRU(WIDTH, MEMORY, batch_first=True)
        with torch.no_grad():
            self.state.bias_ih_l0[MEMORY : 2 * MEMORY].fill_(2.8)
        self.fast = nn.Linear(WIDTH, 16)
        self.slow = nn.Linear(MEMORY, 16)
        self.events = nn.Linear(WIDTH + MEMORY, 3)
        nn.init.constant_(self.events.bias, -2.0)

    def forward(self, x, h=(None, None)):
        a, h1 = self.detail(x, h[0])
        b, h2 = self.state(a, h[1])
        out = torch.cat([self.slow(b), self.fast(a), self.events(torch.cat([a, b], -1))], -1)
        return out, (h1, h2)


def objective(p, y, m):
    p, y, m = [q[:, BURN:] for q in (p, y, m)]
    ps, pf, pe = p.split((16, 16, 3), -1)
    ys, yf, ye = y.split((16, 16, 3), -1)

    def robust(x, mask):
        return (mask * (torch.sqrt(0.005 + x.square()) - 0.005**0.5)).sum() / mask.sum().clamp_min(1)

    err = ps + pf - ys - yf
    hold = robust(ps - ys, m)
    fast = robust(pf - yf, m)
    left, right = zip(*PAIRS)
    asym = robust(err[:, :, left] - err[:, :, right], m[:, :, left])
    good = m[:, 1:] * m[:, :-1]
    velocity = robust(err.diff(dim=1), good)
    # Per-tick recruitment, sustained state and release are rare relative to speech.
    event = (
        F.binary_cross_entropy_with_logits(pe, ye, reduction="none") * (1 + 6 * ye) * m[:, :, :1]
    ).sum() / (3 * m[:, :, 0].sum().clamp_min(1))

    # Center within each window. Flat, median-only trajectories cannot maximize concordance.
    def centered(a):
        return m * (a - (m * a).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1))

    a, b = centered(ps + pf), centered(ys + yf)
    ccc = (2 * (a * b).sum(1) / (a.square().sum(1) + b.square().sum(1) + 0.28)).mean()
    return hold + 1.3 * fast + 0.5 * asym + 1.3 * velocity + 0.13 * event - 0.42 * ccc


def matrix(t, conf):
    x = np.clip((t["z"] - conf["mean"]) / conf["std"], -4.0, 4.0)
    return np.c_[x, t["y"], t["m"]].astype("f")


def fit(takes, dev, steps, device, augment=False):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    net = Motion().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.012)
    z = np.vstack([t["z"][t["m"][:, 0]] for t in takes])
    cfg = {"mean": z.mean(0), "std": z.std(0).clip(0.03)}
    starts = []
    offsets = []
    pieces = []
    pos = 0
    for t in takes:
        q = matrix(t, cfg)
        valid = t["m"][:, 0]
        # No window may cross a recording. Resample windows containing a rare transition.
        counts = np.r_[0, valid.cumsum()]
        on = np.r_[0, (valid & (t["y"][:, -2] > 0)).cumsum()]
        ids = np.flatnonzero(counts[SEQ:] - counts[BURN : len(q) + 1 - SEQ + BURN] >= 0.55 * (SEQ - BURN))
        starts.append(pos + ids)
        offsets.append(pos + ids[on[ids + SEQ] - on[ids + BURN] > 2])
        pieces.append(q)
        pos += len(q)
    starts, offsets = map(np.concatenate, [starts, offsets])
    full = torch.from_numpy(np.vstack(pieces)).to(device)
    val = matrix(dev, cfg)
    ix = np.arange(0, len(val) - SEQ + 1, SEQ - BURN)[:, None] + np.arange(SEQ)
    checks = torch.from_numpy(val[ix]).to(device).split(96)

    def loss(batch):
        x, y, m = batch.split((15, 35, 16), -1)
        return objective(net(x)[0], y, m)

    best, history = None, []
    for i in range(1, steps + 1):
        rare = 4 if len(offsets) else 0
        ids = np.r_[rng.choice(starts, BATCH - rare), rng.choice(offsets, rare)]
        batch = full[torch.as_tensor(ids[:, None] + np.arange(SEQ), device=device)]
        if augment:
            # Vary the acoustic range and voice quality once per window, not at each tick.
            gain = (1.0 + 0.18 * torch.randn(BATCH, 1, 15, device=device)).clamp(0.55, 1.45)
            bias = 0.13 * torch.randn(BATCH, 1, 15, device=device)
            batch[:, :, :15] = (batch[:, :, :15] * gain + bias).clamp(-4.0, 4.0)
        opt.zero_grad(set_to_none=True)
        train = loss(batch)
        train.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if i in (20, 50, 100, steps) or i % 100 == 0:
            with torch.no_grad():
                score = float(sum(loss(chunk) * len(chunk) for chunk in checks) / len(ix))
            history.append({"step": i, "validation": score, "train_batch": float(train.detach())})
            if best is None or score < best[0]:
                best = (
                    score,
                    i,
                    {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()},
                )
            print(i, round(score, 6), "best", best[1], flush=True)
    return {**cfg, **best[2]}, {
        "steps": steps,
        "selected": best[1],
        "curve": history,
        "params": sum(t.numel() for t in net.parameters()),
    }


@torch.no_grad()
def forward(w, t, device):
    net = Motion()
    net.load_state_dict({k: torch.from_numpy(w[k].copy()) for k in net.state_dict()})
    net.to(device).eval()
    x = torch.from_numpy(matrix(t, w)[:, :15].copy()).to(device)
    h = (None, None)
    outputs = []
    for chunk in x.split(1500):
        pred, h = net(chunk[None], h)
        outputs.append(pred[0].cpu().numpy())
    return np.vstack(outputs)


def dynamics(takes, predictions, quiet):
    """5 Hz residual transitions with channel coupling. Split at every missing or blinking interval."""
    samples = []
    for t, p in zip(takes, predictions, strict=True):
        err = t["y"][:, :16] + t["y"][:, 16:32] - p[:, :16] - p[:, 16:32]
        for a, b in intervals(t["m"].all(1) & (t["quiet"] == quiet)):
            n = (b - a) // 6
            if n >= 3:
                block = err[a : a + n * 6].reshape(n, 6, 16).mean(1)
                samples.append(np.c_[block[1:-1], block[:-2], block[2:]])
    if not samples:
        raise ValueError("Insufficient clean transitions")
    rows = np.vstack(samples).astype(float)
    unit = np.maximum(rows.reshape(-1, 16).std(0), 1e-4)
    x = np.clip(rows[:, :32] / np.tile(unit, 2), -3.0, 3.0)
    y = np.clip(rows[:, 32:] / unit, -3.0, 3.0)
    for lam in (0.02, 0.05, 0.12, 0.25, 0.5, 1.0, 2.0):
        A = np.linalg.solve(x.T @ x + len(x) * lam * np.eye(32), x.T @ y)
        companion = np.vstack([A.T, np.eye(16, 32)])
        radius = float(np.max(abs(np.linalg.eigvals(companion))))
        if radius < 0.975:
            break
    if radius >= 0.975:
        raise ValueError("Unstable dynamics")
    B = np.linalg.cholesky(np.cov((y - x @ A).T) + np.eye(16) * 1e-6)
    Q = np.zeros((32, 32))
    Q[:16, :16] = B @ B.T
    sd = np.sqrt(np.diag(solve_discrete_lyapunov(companion, Q))[:16])
    return {"A": A, "B": B, "scale": unit / sd}, {
        "transitions": len(x),
        "segments": len(samples),
        "radius": radius,
        "std": unit,
    }


def style(takes):
    # Estimate signed paired excursion on strong movements, independent of a static face asymmetry.
    data = np.vstack([t["y"][t["m"].all(1), :16] for t in takes])
    skews = []
    for a, b in PAIRS:
        both = data[:, a] + data[:, b]
        ok = both > max(0.1, np.percentile(both, 90))
        skews.append(
            float(np.clip(np.median((data[ok, a] - data[ok, b]) / both[ok]), -0.16, 0.16))
            if ok.any()
            else 0.0
        )
    durations = []
    for ids in ([0, 1], [2, 3], [4, 5, 6]):
        lengths = []
        for t in takes:
            ok = t["m"][:, ids[0]]
            intensity = np.abs(t["y"][:, ids].mean(1))
            threshold = max(0.15, float(np.percentile(intensity[ok], 78)))
            for a, b in intervals(ok & (intensity >= threshold)):
                if a > 0 and b < len(ok) and ok[a - 1] and ok[b] and 6 <= b - a <= 120:
                    lengths.append((b - a) / 30)
        durations.append(float(np.median(lengths)) if lengths else 0.5)
    return {"skew": np.array(skews), "release": np.array(durations)}


def split_sessions(sessions):
    if (
        len({r["id"] for r in sessions.values()}) != len(sessions)
        or len({r["channel_id"] for r in sessions.values()}) != 1
    ):
        raise ValueError("Expected separate recordings from one presenter channel")
    keys = [k for k, r in sessions.items() if r["role"] == "train"]
    (dev,) = [k for k, r in sessions.items() if r["role"] == "validation"]
    (test,) = [k for k, r in sessions.items() if r["role"] == "test"]
    if not keys or len(keys) + 2 != len(sessions):
        raise ValueError("Invalid split")
    return keys, dev, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "sessions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--absolute", action="store_true")
    mode.add_argument("--augment", action="store_true")
    parser.add_argument("--steps", type=int, default=1400)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    keys, devkey, testkey = split_sessions(json.loads(args.sessions.read_bytes()))
    takes = [load_take(args.folder, k) for k in keys]
    dev = load_take(args.folder, devkey)
    if not args.absolute:
        for t in [*takes, dev]:
            t["z"] = SpeakerReference().apply(t["z"], args.augment)
    w, info = fit(takes, dev, args.steps, args.device, args.augment)
    info["augment"] = w["augment"] = args.augment
    w["relative"] = not args.absolute
    info["relative"] = not args.absolute
    predictions = [forward(w, t, args.device) for t in takes]
    for key in ("speech", "pause"):
        params, info[key] = dynamics(takes, predictions, key == "pause")
        w.update({key + "_" + k: v for k, v in params.items()})
    personal = style(takes)
    info.update(
        personal,
        seed=SEED,
        seq=SEQ,
        burn=BURN,
        batch=BATCH,
        train=keys,
        validation=devkey,
        test_excluded=testkey,
        seconds=sum(int(t["m"][:, 0].sum()) for t in takes) / 30,
        channels=NAMES,
    )
    np.savez_compressed(
        args.output / "expression-state.npz",
        **w,
        **personal,
        version=1,
        names=NAMES,
        base_hash=fingerprint(),
    )
    save(args.output / "fit.json", info)
    print("selected", info["selected"], "params", info["params"], "style", personal, flush=True)


if __name__ == "__main__":
    main()
