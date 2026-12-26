"""Supervised, single-speaker adaptation on one audio-aligned, fixed-camera take.

Run python -m training.fit_personal_motion --help. The training, development and
test spans are in audio seconds. Measure A/V delay separately before fitting.
Only train and development data influence the exported personal profile.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.linalg import solve_discrete_lyapunov
from scipy.ndimage import gaussian_filter1d
from torch import nn

from runtime.features import offline
from runtime.performance_motion import Dynamics
from runtime.personal_motion import context_rows
from runtime.rig import ROOT


def digest(q):
    return hashlib.sha256(q.read_bytes()).hexdigest()


def save(file, data):
    file.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=lambda v: v.tolist()),
        encoding="utf8",
    )


def extract_track(video, path):
    import time

    import cv2
    from scipy.spatial.transform import Rotation

    from tools.measure_emotional_speech import face_geometry
    from tools.solo_performance_study.tracking import TASK, detect, detector

    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened():
        raise ValueError("Video failed to open")
    if (
        abs(cap.get(cv2.CAP_PROP_FRAME_WIDTH) / max(1, cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) - 16 / 9)
        > 0.015
    ):
        cap.release()
        raise ValueError("Expected a 16:9 video for tracking at 960x540")
    rows = []
    times = []
    t0 = time.monotonic()

    with detector(TASK, video=True) as tracker:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            frame = len(rows)
            s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1e3
            im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
            v = detect(im, tracker, round(s * 1000))
            if v is None:
                v = (np.full((478, 2), np.nan), np.full(51, np.nan), np.full((3, 3), np.nan))
            rows.append(v)
            times.append(s)
            if frame % 500 == 0:
                print(
                    frame,
                    s,
                    round(time.monotonic() - t0, 1),
                    "detected",
                    np.isfinite(v[1][0]),
                    flush=True,
                )
    cap.release()
    if not rows:
        raise ValueError("No video frames")
    xy, face, rot = map(np.array, zip(*rows))
    valid = np.isfinite(face[:, 0])
    rv = np.full((len(face), 3), np.nan)
    rv[valid] = Rotation.from_matrix(rot[valid]).as_rotvec()
    geom = face_geometry(xy, mediapipe=True)
    np.savez_compressed(path, face=face.astype("f"), t=times, valid=valid, rv=rv, geom=geom, fps=fps)


names = ["smile", "cheek_eye", "brow", "pitch", "yaw", "roll"]
scale = np.array([0.10, 0.075, 0.06, 1.1, 0.65, 1.2], dtype="f")


def prepare(track, audio, split, offset, folder):
    with np.load(track, allow_pickle=False) as source:
        f = {key: source[key] for key in ("face", "t", "valid", "rv", "geom")}
    pts = f["t"] + offset
    raw, s = sf.read(audio, dtype="float32")
    if s != 24000 or raw.ndim != 1 or not np.isfinite(raw).all() or not np.all(np.diff(pts) > 0):
        raise ValueError("Require 24 kHz mono audio and strictly increasing video timestamps")
    rows = {}
    counts = {}
    for key, (start, end) in split.items():
        # Split the recording before filtering or calculating targets. No context crosses a gap.
        sel = (pts >= start - 1e-7) & (pts < end - 1e-7) & f["valid"]
        xs = pts[sel] - start
        data = raw[start * s : end * s]
        if (
            len(data) != (end - start) * s
            or len(xs) < 3
            or max(np.diff(np.r_[0.0, xs, end - start])) > 0.20
        ):
            raise ValueError("Missing or discontinuous audio or face data in " + key)
        x = offline(data, s)
        tt = np.arange(len(x)) / 30.0
        y = f["face"][sel]
        observed = np.column_stack(
            [
                y[:, [43, 44]].mean(1),
                y[:, [6, 7, 18, 19]].mean(1),
                y[:, [2, 3, 4]].mean(1),
                np.rad2deg(f["rv"][sel]),
            ]
        )
        yy = np.column_stack([np.interp(tt, xs, col) for col in observed.T])
        # Matched to the frozen speech dynamics' local motion definition.
        target = np.clip(
            (gaussian_filter1d(yy, 1.35, axis=0) - gaussian_filter1d(yy, 22.0, axis=0)) / scale, -2.5, 2.5
        )
        base = Dynamics().predict(x)[:, :3]
        g = np.column_stack([np.interp(tt, xs, col) for col in f["geom"][sel].T])
        rms = 10 * np.log10(1e-10 + (data.reshape(-1, 800) ** 2).mean(1))
        mask = (tt > 1.0) & (tt < tt[-1] - 0.75)
        blink = g[:, 3] < 0.15
        weights = np.repeat(mask[:, None], 6, axis=1)
        weights[blink, 1] = False
        if min(weights.sum(0)) < 60 or not np.isfinite(yy).all() or not np.isfinite(g).all():
            raise ValueError("Insufficient valid training samples in " + key)
        for k, v in {
            "x": x,
            "raw": yy,
            "target": target,
            "base": base,
            "valid": weights,
            "db": rms,
        }.items():
            rows[key + "_" + k] = v.astype("f")
        counts[key] = {
            "audio_seconds": [start, end],
            "video_seconds": [start - offset, end - offset],
            "raw_frames": int(sel.sum()),
            "samples": len(x),
            "usable": weights.sum(0),
            "quiet_samples": int((rms < -41).sum()),
        }
        print(key, len(x), int(sel.sum()), flush=True)
    np.savez_compressed(folder / "splits.npz", **rows)
    save(
        folder / "split.json",
        {"shifts_seconds": offset, "channels": names, "scales": scale, "partitions": counts},
    )


def fit_tempo(raw, pred, scale):
    # Learn residual motion at 5 Hz. Ignore static camera angle and local jaw articulation.
    ids = np.array([0, 1, 3, 4, 5])
    residual = raw[:, ids] - pred[:, ids] * scale[ids]
    smooth = gaussian_filter1d(residual, 5.4, axis=0, mode="nearest")
    drift = gaussian_filter1d(residual, 66, axis=0, mode="nearest")
    y = (smooth - drift)[3::6]
    unit = np.maximum(np.std(y, axis=0), 1.0e-4)
    m = (y - y.mean(0)) / unit
    X = np.c_[m[1:-1], m[:-2]]
    # Use a small multivariate autoregression to capture phase and cross-channel covariance.
    for alpha in (0.007, 0.025, 0.1, 0.35, 1.0):
        A = np.linalg.solve(X.T @ X + alpha * len(X) * np.eye(10), X.T @ m[2:])
        M = np.vstack([A.T, np.column_stack([np.eye(5), np.zeros((5, 5))])])
        if max(abs(np.linalg.eigvals(M))) < 0.97:
            break
    if max(abs(np.linalg.eigvals(M))) >= 0.97:
        raise ValueError("Unstable temporal model")
    noise = np.cov((m[2:] - X @ A).T)
    B = np.linalg.cholesky(noise + 1.0e-6 * np.eye(5))
    Q = np.zeros((10, 10))
    Q[:5, :5] = B @ B.T
    variance = solve_discrete_lyapunov(M, Q)
    # Match learned marginal variance even with shrinkage of transition weights.
    ratio = np.sqrt(np.diag(variance)[:5])
    return {
        "var_A": A,
        "var_B": B,
        "var_scale": unit / ratio,
        "var_ids": ids,
        "actor_sd": unit,
        "tempo_hz": 5.0,
        "var_radius": np.max(abs(np.linalg.eigvals(M))),
    }


def context(x):
    return context_rows(x, Dynamics().predict(x))


def arrays(rows, role):
    triplet = tuple(rows[role + "_" + k] for k in ("x", "target", "valid"))
    x, y, m = triplet
    z = context(x)
    return z, y, m


def summary(y, p, m):
    def stats(k):
        a, b = y[m[:, k] > 0, k], p[m[:, k] > 0, k]
        return {
            "r": float(np.corrcoef(a, b)[0, 1]) if np.std(b) > 1e-6 and np.std(a) > 1e-6 else 0.0,
            "mae": float(abs(a - b).mean()),
            "rms": float(np.sqrt(np.mean((a - b) ** 2))),
            "target_std": float(a.std()),
            "pred_std": float(b.std()),
        }

    scores = {name: stats(i) for i, name in enumerate(names)}
    return {
        "channels": scores,
        "face_mae": np.mean([scores[n]["mae"] for n in names[:3]]).item(),
        "head_mae": np.mean([scores[n]["mae"] for n in names[3:]]).item(),
    }


def objective(y, p, m):
    # Penalize changes over 100, 300 and 600 ms as well as the pose itself.
    def score(err, mask):
        return (((err.square() + 0.025).sqrt() - 0.025) * mask).sum() / (mask.sum() + 0.0001)

    error = p - y
    value = score(error, m)
    for lag, weight in ((3, 0.28), (9, 0.28), (18, 0.14)):
        value += weight * score(error[:, lag:] - error[:, :-lag], m[:, lag:] * m[:, :-lag])
    return value


class Adapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gru = nn.GRU(15, width, batch_first=True)
        self.out = nn.Linear(width, 6)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        return self.out(self.gru(x)[0])


def predict(net, x):
    with torch.no_grad():
        return net(torch.from_numpy(x)[None])[0].numpy()


def calibrate(z, y, m):
    a = []
    b = []
    for i in range(3):
        a1, b1 = np.polyfit(z[m[:, i] > 0, i], y[m[:, i] > 0, i], 1)
        a.append(np.clip(a1, 0, 3))
        b.append(b1)
    return np.array(a, dtype="f"), np.array(b, dtype="f")


def fit(folder):
    rec = dict(np.load(folder / "splits.npz", allow_pickle=False))
    z, y, m = arrays(rec, "train")
    v, vy, vm = arrays(rec, "dev")
    mu = z.mean(0)
    sd = np.maximum(z.std(0), 0.03)
    sy = np.maximum(np.array([y[m[:, i] > 0, i].std() for i in range(6)]), 0.04)
    gain, bias = calibrate(z, y, m)

    def prior(t):
        out = np.zeros((len(t), 6), dtype="f")
        out[:, :3] = t[:, :3] * gain + bias
        return out

    def input_of(t):
        return ((t - mu) / sd).clip(-4.0, 4.0).astype("f")

    def loss(y, p, m):
        return float(
            objective(*[torch.tensor(a, dtype=torch.float32)[None] for a in (y / sy, p / sy, m)])
        )

    x = input_of(z)
    vx = input_of(v)
    truth = (y - prior(z)) / sy
    tr = [torch.from_numpy(u.astype("f")) for u in (x, truth, m)]
    best = None
    curves = []
    versions = []
    for width in (10, 20):
        torch.manual_seed(23)
        rng = np.random.default_rng(23)
        net = Adapter(width)
        opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.015)
        local = None
        for epoch in range(1, 41):
            net.train()
            for _ in range(5):
                ix = rng.integers(0, len(x) - 152, (14, 1)) + np.arange(152)
                tx, ty, tm = [u[ix] for u in tr]
                tm[:, :24] = 0.0
                pred = net(tx)
                err = objective(ty, pred, tm)
                opt.zero_grad()
                err.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.9)
                opt.step()
            net.eval()
            p = prior(v) + predict(net, vx) * sy
            dev = loss(vy, p, vm)
            curves.append([width, epoch, float(err.detach()), dev])
            if local is None or dev < local[0]:
                local = (dev, epoch, width, {k: v.detach().clone() for k, v in net.state_dict().items()})
        versions.append(list(local[:3]))
        if best is None or local[0] < best[0]:
            best = local
        print("best by dev", local[:3], flush=True)
    dev, epoch, width, params = best
    net = Adapter(width)
    net.load_state_dict(params)
    net.eval()
    vp = prior(v)
    delta = predict(net, vx) * sy
    # Select shrinkage on validation only; zero disables unsupported residuals.
    weights = []
    for j in range(6):

        def merit(a, j=j):
            return loss(
                vy[:, j : j + 1].repeat(6, axis=1),
                (vp[:, j : j + 1] + a * delta[:, j : j + 1]).repeat(6, axis=1),
                vm[:, j : j + 1].repeat(6, axis=1),
            )

        weights.append(min((0.0, 0.25, 0.5, 0.75, 1.0), key=merit))
    weights = np.array(weights, dtype="f")
    print("residual weights", weights, flush=True)
    state = {k: v.detach().numpy() for k, v in params.items()}
    record = dict(
        version=1,
        names=names,
        scale=scale,
        xm=mu,
        xs=sd,
        ys=sy,
        gain=gain,
        bias=bias,
        weights=weights,
        base_hash=digest(ROOT / "assets/expression-dynamics.npz"),
        **state,
    )
    pred = prior(z) + predict(net, input_of(z)) * sy * weights
    tempo = fit_tempo(rec["train_raw"], pred, scale)
    np.savez_compressed(folder / "personal-motion.npz", **record, **tempo)
    save(
        folder / "temporal-profile.json",
        dict(fit_seconds=len(pred) / 30, channels=[names[i] for i in tempo["var_ids"]], **tempo),
    )
    report = {
        "seed": 23,
        "channels": names,
        "dev_candidates": versions,
        "width": width,
        "best_epoch": epoch,
        "params": sum(p.numel() for p in net.parameters()),
        "residual_weights": weights,
        "linear_gain": gain,
        "linear_bias": bias,
        "base": record["base_hash"],
        "regions": {},
    }
    for part in ("train", "dev", "test"):
        z, y, m = arrays(rec, part)
        unadapted = np.column_stack((z[:, :3], np.zeros_like(z[:, :3])))
        motion = predict(net, input_of(z)) * sy
        out = {"frozen": unadapted, "amplitude": prior(z), "personal": prior(z) + motion * weights}
        metrics = {k: summary(y, p, m) for k, p in out.items()}
        report["regions"][part] = metrics
        np.savez_compressed(folder / (part + "-out.npz"), target=y, valid=m, **out)
        print(
            part,
            {k: np.round([val["face_mae"], val["head_mae"]], 4).tolist() for k, val in metrics.items()},
            flush=True,
        )
    save(folder / "model-eval.json", report)
    save(folder / "learning-curve.json", curves)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--track", type=Path, help="Previously measured landmarks, face coefficients and timestamps"
    )
    g.add_argument(
        "--video",
        type=Path,
        help="Fixed camera 16:9 portrait, same clock as the audio file before adjustment",
    )
    p.add_argument("--audio", type=Path, required=True, help="Original 24 kHz mono WAV")
    p.add_argument(
        "--audio-delay-ms", type=float, required=True, help="Positive if sound follows the picture"
    )
    p.add_argument(
        "--spans",
        type=int,
        nargs=6,
        default=[5, 140, 144, 174, 178, 213],
        help="Training, validation and test start/end pairs in whole audio seconds",
    )
    p.add_argument("--output", type=Path, required=True, help="New experiment folder")
    a = p.parse_args()
    split = dict(zip(("train", "dev", "test"), zip(a.spans[::2], a.spans[1::2])))
    if a.spans[0] < 0 or np.any(np.diff(a.spans) < 1) or any(b - a < 6 for a, b in split.values()):
        p.error("Need three ordered disjoint intervals, each >= 6 s, with gaps >= 1 s")
    if not np.isfinite(a.audio_delay_ms):
        p.error("Invalid A/V offset")
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=False)
    if a.video:
        a.track = a.output / "track.npz"
        extract_track(a.video, a.track)
    prepare(a.track, a.audio, split, a.audio_delay_ms / 1000, a.output)
    fit(a.output)


if __name__ == "__main__":
    main()
