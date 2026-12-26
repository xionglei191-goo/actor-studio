"""Fit joint trajectories for quiet attention from the existing paired InterAct captures.

The incoming speaker supplies *when* to respond. The low rank dictionary supplies
*how*: relative movement of the brow, eyelid tension, lips, neck and shoulders.
Only the two training sessions contribute poses or scale estimates.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import dct, idct
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.optimize import isotonic_regression
from scipy.spatial.transform import Rotation

from runtime.features import offline
from runtime.listener_coordination import BROW_BINS, BROW_GROUPS, FILE, MUSCLES, STEPS, VERSION
from runtime.rig import FACE
from training.fetch_reactions import CACHE, SESSIONS
from training.prepare_reactions import body_rotations


def paired_files(root):
    groups = defaultdict(list)
    for path in sorted((root / "face_arkit").glob("*.npy")):
        day, _, scene = path.stem.split("_")
        if day in SESSIONS and (day, scene) != ("20231119", "062"):
            # 062 has unequal clocks in the source release.
            groups[day, scene].append(path)
    speakers, scenes = defaultdict(set), defaultdict(set)
    for (day, scene), pair in groups.items():
        if len(pair) != 2:
            raise ValueError(f"Unpaired capture {day} {scene}")
        speakers[SESSIONS[day]].update(p.stem.split("_")[1] for p in pair)
        scenes[SESSIONS[day]].add(scene)
    for ids in (speakers, scenes):
        if sum(map(len, ids.values())) != len(set().union(*ids.values())):
            raise ValueError("Overlapping sessions")
    return [(SESSIONS[day], paths) for (day, _), paths in groups.items()]


def _dominant(levels):
    relative = levels - np.percentile(levels, 90, axis=1, keepdims=True)
    return (relative > -.88) & (relative - relative[::-1] > .32)


def exchanges(levels, tracks):
    """Fit a release only where one speaker yields to another on the same clock."""
    voice = _dominant(levels)
    for active, partner, (_, face, _) in zip(voice, voice[::-1], tracks, strict=True):
        # One offset per take. A naturally high brow must not become a long reaction.
        f = face[:len(active)]
        brow = np.column_stack([f[:, [FACE.index(name) for name in group]].mean(axis=1)
                                for group in BROW_GROUPS])
        lo, mid, hi = np.percentile(brow, [20, 50, 90], axis=0)
        z = np.clip((brow - mid) / np.maximum(.065, hi - lo), -1.4, 1.4)
        turns = maximum_filter1d(active, 15)
        edges = np.diff(np.r_[0, turns, 0])
        for start, end in zip(np.flatnonzero(edges > 0), np.flatnonzero(edges < 0), strict=True):
            k = end - 7  # remove the right padding of the activity filter
            if k < 30 or end - start < 29 or active[k-30:k].sum() < 8 or partner[k-3:k+36].sum() < 8:
                continue
            again = np.flatnonzero(active[k:])
            length = int(again[0]) if len(again) else len(active) - k
            if length < 14:
                continue
            # Approximate the broadcaster's 240 ms moving average at the turn boundary.
            prior = np.average(z[k-30:k], weights=np.exp(np.arange(-29, 1) / (30 * .240)), axis=0)
            future = np.full((len(BROW_BINS), len(BROW_GROUPS)), np.nan)
            for j, t in enumerate(BROW_BINS):
                if length >= t + 3:  # discard the whole bin if speech resumes within it
                    future[j] = z[k+t-3:k+t+3].mean(axis=0)
            yield np.vstack((prior, future))


def fit_release(data):
    """Monotone least squares through zero. Later bins contain fewer uninterrupted turns."""
    x, y = data[:, :1], data[:, 1:]
    weight = (x*x*np.isfinite(y)).sum(axis=0)
    if not np.all(np.isfinite(weight)) or np.min(weight) <= 0.:
        raise ValueError("Missing paired turn evidence")
    slopes = np.nansum(x*y, axis=0) / weight
    gain = np.stack([isotonic_regression(c, weights=w, increasing=False).x
                     for c, w in zip(slopes.T, weight.T, strict=True)], axis=1)
    return np.clip(gain, 0., 1.).astype("f")


def measure_release(data, gain):
    x, y = data[:, :1], data[:, 1:]
    def error(prediction):
        return np.sqrt(np.nanmean((prediction - y)**2, axis=(0, 1))).round(6).tolist()
    # Compare only the predicted deviation. The renderer separately limits range
    # and combines this with the reaction currently visible on the listening rig.
    return dict(turns=len(data), bins=np.sum(np.isfinite(y[:, :, 0]), axis=0).tolist(),
                median_rmse=error(0.), release_rmse=error(gain*x), hold_rmse=error(x),
                exp_rmse=error(x*(.60*np.exp(-np.asarray(BROW_BINS)/30/1.85))[:, None]))


def listener_windows(levels):
    """Offline labelling only. Bleed can make a quiet person appear to speak.

    Estimate sustained dominance on the two microphones after per-track level
    normalization. Bridge unvoiced consonants and exclude the edges of a reply.
    """
    speaking = maximum_filter1d(_dominant(levels).astype("B"), 11, axis=1)
    incoming = minimum_filter1d(maximum_filter1d(speaking[::-1], 19, axis=1), 17, axis=1)
    return (incoming > 0) & (maximum_filter1d(speaking, 9, axis=1) == 0)


def windows(root, paths, *, handoffs=None):
    tracks = []
    channels = [FACE.index(name) for name in MUSCLES]
    for path in paths:
        samples, rate = sf.read(root / "wav" / (path.stem + ".wav"), dtype="float32")
        body = body_rotations(root / "bvhs" / (path.stem + ".bvh"))
        face = np.load(path, allow_pickle=False)
        tracks.append((offline(samples, rate)[:, 64], face, body))
    lengths = [len(x) for track in tracks for x in track]
    if max(lengths) - min(lengths) > 6:
        raise ValueError(f"Misaligned capture {paths[0]}")
    n = min(lengths)
    levels = np.stack([t[0][:n] for t in tracks])
    if handoffs is not None:
        handoffs.extend(exchanges(levels, tracks))
    masks = listener_windows(levels)
    for (_, face, body), listening in zip(tracks, masks, strict=True):
        # Use exactly the head/neck convention of FrameMixer, with local
        # rotations relative to the initial pose rather than the camera.
        head = Rotation.from_rotvec(body[:, 3:6]) * Rotation.from_rotvec(body[:, :3])
        joints = np.column_stack((head.as_rotvec(), body[:, 6:15]))
        z = gaussian_filter1d(np.c_[face[:n, channels], joints[:n]], 2.6, axis=0)
        jaw = gaussian_filter1d(face[:n, FACE.index("jawOpen")], 2.)
        jaw_max = np.median(jaw) + .13
        edges = np.diff(np.r_[0, listening, 0])
        for begin, end in zip(np.flatnonzero(edges > 0), np.flatnonzero(edges < 0), strict=True):
            for i in range(begin, end - STEPS + 1, STEPS - 9):
                span = slice(i, i + STEPS)
                if np.ptp(jaw[span]) > .16 or jaw[span].max() > jaw_max:
                    continue
                value = z[span].copy()
                pose = Rotation.from_rotvec(value[:, len(channels):].reshape(-1, 3))
                first = pose[:4]
                relative = (Rotation.from_quat(np.tile(first.as_quat(), (STEPS, 1))).inv() * pose)
                value[:, len(channels):] = np.degrees(relative.as_rotvec()).reshape(STEPS, -1)
                yield value - value[:4].mean(axis=0)


def fit(data):
    # Balance the rig coordinates, then fit a low-frequency basis jointly.
    # Large outliers (turns toward the room) must not set the portrait scale.
    scale = np.maximum(.01, np.percentile(np.ptp(data, axis=1), 75, axis=0))
    norm = 1.6 * np.tanh(data / (1.6 * scale))
    modes = dct(norm, axis=1, norm="ortho")[:, :7].reshape(len(data), -1)
    center = modes.mean(axis=0)
    _, spectrum, basis = np.linalg.svd(modes - center, full_matrices=False)
    keep = min(24, len(spectrum))
    basis = basis[:keep]
    codes = (modes - center) @ basis.T
    recovered = reconstruct(center, basis, codes)
    # Ignore almost stationary windows and movements that would turn the head
    # beyond a comfortable portrait range. Keep small and quiet examples.
    face = len(MUSCLES)
    excursion = np.ptp(recovered, axis=1)
    head = np.linalg.norm(np.ptp(data[:, :, face:face+3], axis=1), axis=1)
    good = (head < 18.) & (excursion[:, :face].max(axis=1) >= .36)
    if good.sum() < 24 or not np.isfinite(recovered).all():
        raise ValueError("Insufficient usable trajectories")
    return dict(version=VERSION, names=np.array(MUSCLES), scale=scale.astype("f"),
                modes=basis.astype("f"),
                center=center.astype("f"), codes=codes[good].astype("f")), scale, spectrum


def reconstruct(center, basis, codes):
    coeff = (center + codes @ basis).reshape(len(codes), -1, len(MUSCLES) + 12)
    return idct(coeff, n=STEPS, axis=1, norm="ortho")


def measure(data, weights, scale):
    norm = 1.6 * np.tanh(data / (1.6 * scale))
    center, basis = weights["center"], weights["modes"]
    x = dct(norm, axis=1, norm="ortho")[:, :7].reshape(len(data), -1)
    mean = reconstruct(center, basis, np.zeros((1, len(basis))))
    pred = reconstruct(center, basis, (x - center) @ basis.T)
    def error(y):
        return float(np.sqrt(np.mean((y - norm)**2)))
    # This measures representation, not prediction of held-out reactions.
    i, j = [MUSCLES.index(name) for name in ("mouthRollLower", "mouthShrugLower")]
    d = (data[:, 10:] - data[:, :-10]).reshape(-1, data.shape[2])
    return dict(windows=len(norm), mean_rmse=error(mean), projection_rmse=error(pred),
                lift_roll_change_correlation=float(np.corrcoef(d[:, i], d[:, j])[0, 1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=FILE)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    groups = paired_files(args.root)
    def collect(name):
        turns = []
        data = [z for split, pair in groups if split == name
                for z in windows(args.root, pair, handoffs=turns)]
        return np.stack(data), np.stack(turns)
    train, exchanges_train = collect("train")
    weights, scale, spectrum = fit(train)
    weights["brow_release"] = fit_release(exchanges_train)
    retained = (spectrum[:len(weights["modes"])]**2).sum() / (spectrum**2).sum()
    result = dict(records=Counter(k for k, _ in groups), examples=len(weights["codes"]),
                  dimensions=len(weights["modes"]), retained_variance=float(retained),
                  train=measure(train, weights, scale),
                  brow=dict(groups=BROW_GROUPS, offset_frames=BROW_BINS, fps=30,
                            train=measure_release(exchanges_train, weights["brow_release"])))
    for split in ("val", "test"):
        if any(key == split for key, _ in groups):
            data, turns = collect(split)
            result[split] = measure(data, weights, scale)
            result["brow"][split] = measure_release(turns, weights["brow_release"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **weights)
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
