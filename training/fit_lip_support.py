"""Fit the lower lip's vertical travel relative to the mandible on synchronized SAIT-EMA takes.

Run from the project root with python -m training.fit_lip_support MEDIA OUTPUT.npz.
The four replay speakers and all six replay texts stay out of fitting.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch import nn

from runtime.features import FPS, offline
from runtime.mandarin_kinematics import acoustic_evidence
from runtime.phonetics import OFFSETS
from tools.measure_mandarin_ema import sensor_track


TRAIN = ("F002", "M003", "A_F001", "A_M001", "F005", "M005")
DEV = ("F004", "M004")
REPLAY_TEXTS = {"0700", "0713", "0770", "0703", "0736", "0745"}
CHANNELS = ("lower_above_jaw", "support_travel")


def supervision(rate, track, count):
    # Both measurements share the same upper lip coil. Subtracting the gap
    # removes it, leaving just the lower lip with respect to the jaw coil.
    support = track[:, 3] - track[:, 2]
    valid = np.isfinite(support) & (abs(support) < 40.)
    valid[1:] &= abs(np.diff(support)) * rate < 850.
    if count < 15 or valid.mean() < .98:
        return None
    t = np.arange(len(track)) / rate
    support = np.interp(t, t[valid], support[valid])
    sample = (np.arange(count) + .5) / FPS
    h = np.interp(sample, t, gaussian_filter1d(support, .021 * rate))
    # Coil mounting offsets vary by speaker and session. Limit gain on quiet takes.
    scale = max(1., h.std())
    h = np.clip((h - h.mean()) / scale, -3., 3.)
    return np.column_stack((h, 2. * np.gradient(h))).astype("f")


def takes(media, speakers):
    for speaker in speakers:
        for path in sorted((media / speaker).glob("*.pos")):
            wav = path.with_suffix(".wav")
            if path.stem in REPLAY_TEXTS or not wav.exists():
                continue
            pcm, sr = sf.read(wav, dtype="float32")
            hz, track = sensor_track(path, speaker)
            if pcm.ndim != 1 or abs(len(pcm) / sr - len(track) / hz) > .05:
                continue
            divisor = int(np.gcd(24000, sr))
            audio = offline(resample_poly(pcm, 24000 // divisor, sr // divisor), 24000)
            y = supervision(hz, track, len(audio))
            if y is None:
                continue
            indices = np.arange(len(audio))[:, None] + OFFSETS
            x = acoustic_evidence(audio[indices.clip(0, len(audio)-1)])
            yield x, y


def fit(training, development):
    torch.manual_seed(2618)
    x, y = (np.vstack(column) for column in zip(*training))
    mean, std = x.mean(0), x.std(0).clip(.02)
    def inputs(values):
        return torch.from_numpy(((values - mean) / std).clip(-4., 4.))
    samples = inputs(x)
    targets = torch.from_numpy(y)
    dev_x, dev_y = (np.vstack(column) for column in zip(*development))
    check, truth = inputs(dev_x), torch.from_numpy(dev_y)
    net = nn.Sequential(nn.Linear(x.shape[1], 96), nn.Tanh(), nn.Linear(96, len(CHANNELS)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.015)
    best = float("inf")
    chosen = None
    for epoch in range(28):
        if epoch in (14, 22):
            optimizer.param_groups[0]["lr"] *= .35
        for ix in torch.randperm(len(samples)).split(512):
            error = net(samples[ix]) - targets[ix]
            loss = error.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred = net(check)
            dev_loss = float((pred - truth).square().mean())
            if dev_loss < best:
                best = dev_loss
                w, b, out, bias = (p.detach().numpy().copy() for p in net.parameters())
                chosen = dict(version=1, channels=CHANNELS, mean=mean, std=std,
                              hidden=w.T, bias=b, output=out.T, offset=bias)
                corr = [np.corrcoef(a, b)[0, 1] for a, b in zip(pred.numpy().T, dev_y.T)]
                print(epoch + 1, round(best, 5), np.round(corr, 4), flush=True)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train = list(takes(args.media, TRAIN))
    dev = list(takes(args.media, DEV))
    if not train or not dev:
        raise ValueError("Need synchronized training and development takes")
    for name, rows in (("train", train), ("dev", dev)):
        print(name, len(rows), sum(len(x) for x, _ in rows), flush=True)
    np.savez_compressed(args.output, **fit(train, dev))


if __name__ == "__main__":
    main()
