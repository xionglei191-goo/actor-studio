"""Fit the studio's four tongue controls to synchronized SAIT-EMA speech and coil motion.

Run from the studio root with python -m training.train_mandarin_tongue MEDIA GRIDS MATERIALS OUTPUT.
The same speakers and prompts never cross the three partitions. Test data is scored once after selection.
"""
import argparse
import copy
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch
from torch import nn

from runtime.features import FPS, offline
from runtime.mandarin_kinematics import acoustic_evidence
from runtime.mandarin_tongue import MandarinTongueMotion
from runtime.phonetics import OFFSETS, PhoneticCoarticulator, TONGUE_NAMES, _hydrostat_constrain
from tools.measure_mandarin_ema import phone_intervals, read_position_file

PARTITIONS = {"train": ("F001", "F002", "F003", "M001", "M002", "M003"),
              "development": ("F004", "M004"), "test": ("F005", "M005", "A_F001", "A_M001")}
# One-based nose, left and right mastoids, tongue tip, blade, dorsum, lower incisor.
CHANNELS = {"A_F001": (11, 12, 13, 16, 10, 14, 7), "L_F003": (1, 5, 3, 12, 10, 11, 7),
            "L_M002": (11, 12, 13, 6, 5, 14, 7), "L_M003": (11, 12, 13, 6, 5, 14, 7)}


def sensor_coordinates(file, speaker, *, include_jaw=False):
    rate, data = read_position_file(file)
    channels = CHANNELS.get(speaker, (1, 2, 3, 6, 5, 4, 7))
    sensors = data[:, np.array(channels) - 1, :3]
    nose, left, right, tip, blade, dorsum, jaw = sensors.transpose(1, 0, 2)
    good = np.isfinite(sensors).all(axis=(1, 2)) & (np.linalg.norm(sensors, axis=2) > 1.).all(axis=1)
    lateral = left - right
    width = np.linalg.norm(lateral, axis=1)
    good &= (width > 70.) & (width < 220.)
    lateral = lateral / np.maximum(width[:, None], 1.e-6)
    forward = nose - .5 * (left + right)
    forward -= lateral * (forward * lateral).sum(axis=1, keepdims=True)
    length = np.linalg.norm(forward, axis=1)
    good &= (length > 40.) & (length < 200.)
    forward /= np.maximum(length[:, None], 1.e-6)
    up = np.cross(forward, lateral)
    # The AG frame's Z points up. Resolve a possible left/right naming reversal.
    up *= np.sign(up[:, 2:3])
    def project(points, direction):
        return ((points - jaw) * direction).sum(axis=1)
    xyz = np.column_stack((project(tip, up), project(blade, up),
                           -project(dorsum, forward), -project(dorsum, up)))
    good &= (abs(xyz).max(axis=1) < 105.)
    # Discard both endpoints of a tracking spike (> 1.5 m/s).
    jump = np.max(abs(np.diff(xyz, axis=0)), axis=1) * rate > 1500.
    good[1:] &= ~jump
    good[:-1] &= ~jump
    if include_jaw:
        # Lower-incisor height in the same head-fixed axis as the jaw-relative tongue tip.
        xyz = np.column_stack((xyz, ((jaw-nose)*up).sum(axis=1)))
    xyz[~good] = np.nan
    return rate, xyz


def aligned_recording(file, speaker, grid):
    intervals = phone_intervals(grid)
    if not intervals:
        return
    start, end = intervals[0][0], intervals[-1][1]
    rate, track = sensor_coordinates(file, speaker)
    sr, pcm = wavfile.read(file.with_suffix(".wav"))
    if abs(len(track) / rate - len(pcm) / sr) > .05 or pcm.ndim != 1:
        return
    rest = track[max(0, round((start-.45)*rate)):max(0, round((start-.12)*rate))]
    rest = rest[np.isfinite(rest).all(axis=1)]
    if len(rest) < .10 * rate:
        return
    track = track - np.median(rest, axis=0)
    common = int(np.gcd(sr, 24000))
    pcm = resample_poly(pcm.astype("f") / 32768., 24000 // common, sr // common)
    audio = offline(pcm, 24000)
    i = np.arange(len(audio))
    # A drive frame uses the audio ending at (i+1)/FPS. Measure its matching sensor bin.
    bins = np.minimum((np.arange(len(track)) * FPS) // rate, len(audio))
    valid = np.isfinite(track).all(axis=1)
    counts = np.bincount(bins[valid], minlength=len(audio)+1)[:-1]
    xyz = np.column_stack([np.bincount(bins[valid], weights=track[valid, k],
                           minlength=len(audio)+1)[:-1] for k in range(4)]) / np.maximum(counts[:, None], 1)
    keep = ((i+.5)/FPS >= start) & ((i+.5)/FPS <= end) & (counts >= .75 * rate/FPS)
    if keep.sum() < 5:
        return
    return audio, i[keep], xyz[keep].astype("f")


def recording(file, speaker, grid, text, with_priors):
    aligned = aligned_recording(file, speaker, grid)
    if aligned is None:
        return
    audio, frames, positions = aligned
    i = np.arange(len(audio))
    obs = []
    for causal in (False, True):
        slots = np.minimum(OFFSETS, 0) if causal else OFFSETS
        win = audio[(i[:, None]+slots).clip(0, len(audio)-1)]
        evidence = acoustic_evidence(win)[frames]
        if with_priors:
            phon = PhoneticCoarticulator("" if causal else text).step_windows(win.reshape(len(win), -1))
            obs.append((evidence, phon["tongue4"][frames], phon["speech_gate"][frames, None]))
        else:
            obs.append((evidence, None, None))
    return dict(speaker=speaker, frames=frames, target=positions, obs=obs)


def collect(args):
    materials = dict(re.findall(r"^(\d+)\s+([^\s]+)", args.materials.read_text("utf-8-sig"), re.M))
    rows, ids = {}, {}
    with zipfile.ZipFile(args.grids) as z:
        for split, speakers in PARTITIONS.items():
            rows[split], ids[split] = [], set()
            for s in speakers:
                files = sorted((args.media / s).glob("*.pos"))
                if not files:
                    raise ValueError(f"Missing {s} in {args.media}")
                for f in files:
                    ids[split].add(f.stem)
                    grid = z.read(f"TextGrids/{s}/{f.stem}.TextGrid").decode("utf-8-sig")
                    row = recording(f, s, grid, materials[f.stem], split != "train")
                    if row is not None:
                        rows[split].append(row)
            print(split, len(rows[split]), "valid recordings", flush=True)
    if any(ids[a] & ids[b] for a,b in (("train", "development"), ("train", "test"), ("development", "test"))):
        raise ValueError("A prompt appears in more than one partition")
    return rows


def target(row, units):
    return _hydrostat_constrain((row["target"] / units).clip(0., 1.)).astype("f")


def summarize(rows, units, model, causal):
    by_speaker = defaultdict(list)
    for row in rows:
        x, prior, gate = row["obs"][causal]
        y = target(row, units)
        new = model.from_evidence(x, prior, gate)
        # Only score 100 ms displacement when no intervening sample is missing.
        adjacent = row["frames"][3:] - row["frames"][:-3] == 3
        measures = []
        for pose in (prior, new):
            delta_y = (y[3:] - y[:-3])[adjacent]
            delta_p = (pose[3:] - pose[:-3])[adjacent]
            measures.append((abs(pose-y), delta_y, delta_p))
        by_speaker[row["speaker"]].append(measures)
    def metrics(groups, version):
        errors, actual, predicted = (np.concatenate([g[version][k] for g in groups]) for k in range(3))
        corr = [np.corrcoef(actual[:,c], predicted[:,c])[0,1] for c in range(4)]
        return np.stack((errors.mean(axis=0), corr))
    out = {}
    for v, name in enumerate(("rule", "adjusted")):
        values = np.mean([metrics(group, v) for group in by_speaker.values()], axis=0)
        out[name] = dict(mae=values[0].round(4).tolist(), change_r=values[1].round(4).tolist())
    return out


def train(args):
    torch.manual_seed(212)
    torch.set_num_threads(3)
    rows = collect(args)
    trains = rows["train"]
    units = np.maximum(1., np.percentile(np.concatenate([r["target"] for r in trains]), 95, axis=0)).astype("f")
    def tensors(part):
        x = np.concatenate([r["obs"][c][0] for r in part for c in range(2)])
        y = np.concatenate([target(r, units) for r in part for c in range(2)])
        return torch.from_numpy(x), torch.from_numpy(y)
    x, y = tensors(trains)
    mean, scale = x.mean(dim=0), x.std(dim=0).clamp(min=.08)
    x = ((x-mean)/scale).clamp(-5., 5.)
    xd, yd = tensors(rows["development"])
    xd = ((xd-mean)/scale).clamp(-5., 5.)
    net = nn.Sequential(nn.Linear(209, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=.0016, weight_decay=.001)
    best, best_loss, best_epoch = None, np.inf, 0
    for epoch in range(1, 41):
        for batch in torch.randperm(len(x)).split(384):
            pred = net(x[batch])
            loss = nn.functional.smooth_l1_loss(pred, y[batch], beta=.22)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            mae = (net(xd).clamp(0., 1.) - yd).abs().mean().item()
        if mae < best_loss:
            best, best_loss, best_epoch = copy.deepcopy(net.state_dict()), mae, epoch
        if epoch - best_epoch >= 8:
            break
    net.load_state_dict(best)
    weights = dict(mean=mean.numpy(), scale=scale.numpy(), version=1, channels=np.asarray(TONGUE_NAMES))
    for i, layer in enumerate((net[0], net[2], net[4]), 1):
        weights["w"+str(i)] = layer.weight.detach().numpy().T.copy()
        weights["b"+str(i)] = layer.bias.detach().numpy()
    np.savez_compressed(args.output, **weights)
    model = MandarinTongueMotion(args.output)
    report = dict(channels=TONGUE_NAMES, positive_excursion_mm_at_p95=units.tolist(), epoch=best_epoch,
                  counts={s: dict(takes=len(v), frames=sum(len(r["frames"]) for r in v),
                                  speakers=dict(Counter(r["speaker"] for r in v))) for s,v in rows.items()},
                  scores={s: {mode: summarize(rows[s], units, model, c)
                              for c, mode in enumerate(("speech", "observed"))} for s in ("development", "test")})
    print(json.dumps(report, indent=2), flush=True)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("media", "grids", "materials", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--report", type=Path)
    train(parser.parse_args())
