"""One held-out recording. Keep the audio predictor separate from sampling and script direction."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

from runtime.expression_state import NAMES, PROFILE, SCALE, Predictor, SpeakerReference
from training.fit_expression_state import forward, load_take, split_sessions
from training.fit_personal_motion import digest, save, scale
from training.long_motion_data import intervals


def stats(y, p, valid):
    x = np.asarray(y[valid], dtype=float)
    v = np.asarray(p[valid], dtype=float)
    if not len(x):
        return None
    r = float(np.corrcoef(x, v)[0, 1]) if min(x.std(), v.std()) > 1.0e-8 else None
    return {
        "ticks": len(x),
        "r": r,
        "mae": float(np.mean(abs(v - x))),
        "target_std": float(x.std()),
        "predict_std": float(v.std()),
    }


def rank(y, score, mask):
    target = y[mask].astype(float)
    n = target.sum()
    if not n:
        return None
    values = score[mask]
    order = np.argsort(-values, kind="stable")
    end = np.r_[values[order][1:] != values[order][:-1], True]
    true = np.cumsum(target[order])[end]
    precision = true / (np.flatnonzero(end) + 1)
    return {
        "positives": int(n),
        "base_rate": n / len(target),
        "AP": float(np.diff(np.r_[0.0, true]) @ precision / n),
    }


def summary(t, p, older):
    mask = t["m"]
    real = (t["y"][:, :16] + t["y"][:, 16:32]) * SCALE
    pred = (p[:, :16] + p[:, 16:32]) * SCALE
    scores = expit(p[:, 32:])
    ok = mask[:, 0]
    target = real[:, :2].mean(1)
    smile = pred[:, :2].mean(1)
    result = {"raw": {}, "events": {}, "common": {}}
    for part, take in [("all", ok), ("quiet", ok & t["quiet"]), ("speech", ok & ~t["quiet"])]:
        result["raw"][part] = {
            name: stats(real[:, j], pred[:, j], mask[:, j] & take) for j, name in enumerate(NAMES)
        }
    for j, key in enumerate(("held", "rising", "falling")):
        result["events"][key] = rank(t["y"][:, 32 + j], scores[:, j], ok)
    result["smile_new"] = stats(target, smile, ok)
    result["asymmetry_new"] = stats(real[:, 0] - real[:, 1], pred[:, 0] - pred[:, 1], ok)
    result["asymmetry_tied"] = stats(real[:, 0] - real[:, 1], np.zeros(len(real)), ok)
    # Only compare on old directly observable channels. Do not treat absent cheek controls as tracked.
    projected = np.c_[smile, pred[:, 2:4].mean(1) * 0.5, pred[:, 4:7].mean(1), pred[:, 13:]]
    # The former labels were a difference of two Gaussian smoothers. Project the new level back
    # to that band only for this test. The old model already predicts in the short-change domain.
    val = (gaussian_filter1d(projected, 1.35, axis=0) - gaussian_filter1d(projected, 22, axis=0)) / scale
    for j, key in enumerate(("smile", "squint_and_cheek", "brow", "pitch", "yaw", "roll")):
        keep = t["mask"][:, j]
        result["common"][key] = {"new": stats(t["old"][:, j], val[:, j], keep)}
        if older is not None:
            result["common"][key]["previous"] = stats(t["old"][:, j], older[:, j], keep)
    if older is not None:
        result["rank_from_old_short_smile"] = rank(t["y"][:, 32], older[:, 0], ok)
    # Midpoint retention and timing for actual multi-frame smiles at a fixed physical scale.
    segments = []
    for a, b in intervals(ok & (target > 0.12)):
        if b - a >= 15:
            mid = (a + b) // 2
            segments.append(
                {
                    "time": a / 30,
                    "duration": (b - a) / 30,
                    "target": float(target[mid]),
                    "predicted": float(smile[mid]),
                }
            )
    result["smiles_over_half_second"] = segments
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "sessions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="Original long-motion heldout.npz")
    parser.add_argument("--model", type=Path, default=PROFILE)
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    _, _, key = split_sessions(json.loads(a.sessions.read_bytes()))
    t = load_take(a.folder, key)
    net = Predictor(a.model)
    with np.load(a.folder / f"{key}-ready.npz") as raw:
        emitted = net.predict(raw["x"][:900])
    if bool(net.w["relative"]):
        t["z"] = SpeakerReference().apply(t["z"], bool(net.w["augment"]))
    pred = forward(net.w, t, a.device)
    sample = pred[: len(emitted)].copy()
    sample[:, 32:] = expit(sample[:, 32:])
    difference = float(abs(sample - emitted).max())
    if difference > 1.0e-4:
        raise ValueError(f"Streaming parity mismatch: {difference}")
    previous = None
    if a.previous:
        with np.load(a.previous) as old:
            previous = old["long"]
        if previous.shape != t["old"].shape:
            raise ValueError("Wrong test session in previous model cache")
    report = summary(t, pred, previous)
    report.update(
        session=key,
        model=digest(a.model),
        stream_max_error=difference,
        previous_sha256=digest(a.previous) if a.previous else None,
    )
    save(a.output, report)
    print(key, report["smile_new"], report["events"], difference)


if __name__ == "__main__":
    main()
