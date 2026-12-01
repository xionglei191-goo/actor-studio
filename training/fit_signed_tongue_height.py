"""Fit jaw-relative Mandarin tongue-tip height from the original SAIT-EMA WAV, POS and TextGrid files.

Run from the studio root with python -m training.fit_signed_tongue_height MEDIA GRIDS BASE_CHECKPOINT OUTPUT.
"""
import argparse
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from runtime.mandarin_kinematics import acoustic_evidence
from runtime.phonetics import OFFSETS
from training.train_mandarin_tongue import aligned_recording

TRAIN_SPEAKERS = ("F001", "F002", "M001", "M002")
SELECTION_SPEAKERS = ("A_F001", "A_M001", "F005", "M005")
PLAYBACK_PROMPTS = {"0759", "0771", "0779", "0782", "0785", "0788", "0789", "0790", "0793", "0794"}
UNITS_MM = np.array([6., 5.], dtype=np.float32)


def recordings(media, grids, speakers):
    features, targets, pairs = [], [], []
    row_count = count = 0
    for speaker in speakers:
        files = sorted((media / speaker).glob("*.pos"))
        if not files:
            raise ValueError(f"Missing position files for {speaker}")
        for file in files:
            if file.stem in PLAYBACK_PROMPTS:
                continue
            grid = grids.read(f"TextGrids/{speaker}/{file.stem}.TextGrid").decode("utf-8-sig")
            recording = aligned_recording(file, speaker, grid)
            if recording is None:
                continue
            audio, frames, xyz = recording
            if len(frames) < 8:
                continue
            time = np.arange(len(audio))[:, None]
            # Keep 100 ms pairs inside the same recording and acoustic context.
            ends = np.flatnonzero(frames[3:] - frames[:-3] == 3) + 3
            for offsets in (OFFSETS, np.minimum(OFFSETS, 0)):
                windows = audio[(time + offsets).clip(0, len(audio)-1)]
                features.append(acoustic_evidence(windows)[frames])
                targets.append(xyz[:, :2])
                pairs.append(ends + row_count)
                row_count += len(frames)
            count += 1
    if not pairs or not sum(map(len, pairs)):
        raise ValueError("No valid aligned 100 ms pairs")
    return np.concatenate(features), np.concatenate(targets), np.concatenate(pairs), count


def fit(train, selection):
    torch.manual_seed(23)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    mean = train[0].mean(axis=0)
    scale = train[0].std(axis=0).clip(.04)

    def tensors(rows):
        audio, mm, ends, _ = rows
        return (torch.from_numpy(((audio-mean)/scale).clip(-5., 5.)),
                torch.from_numpy((mm/UNITS_MM).astype(np.float32)), torch.from_numpy(ends))

    x, y, ends = tensors(train)
    sx, sy, se = tensors(selection)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.0018)
    best = float("inf")
    for epoch in range(1, 33):
        net.train()
        for batch in torch.randperm(len(ends)).split(512):
            end = ends[batch]
            start = end-3
            pred_start, pred_end = net(torch.cat((x[start], x[end]))).chunk(2)
            level = F.smooth_l1_loss(pred_end, y[end], beta=.45)
            motion = F.smooth_l1_loss(pred_end-pred_start, y[end]-y[start], beta=.25)
            optimizer.zero_grad()
            (.55*level + 1.4*motion).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            pred = net(sx)
            delta = ((pred[se]-pred[se-3])-(sy[se]-sy[se-3])).abs().mean(0).numpy()*UNITS_MM
            mae = (pred-sy).abs().mean(0).numpy()*UNITS_MM
            score = delta[0] + .20*delta[1] + .10*mae[0]
            if score < best-.001:
                best, best_epoch = score, epoch
                weights = {"signed_mean": mean, "signed_scale": scale}
                for index, layer in enumerate((net[0], net[2]), 1):
                    weights[f"signed_w{index}"] = layer.weight.detach().numpy().T.copy()
                    weights[f"signed_b{index}"] = layer.bias.detach().numpy().copy()
                # The blade supervises the shared representation. Only tip height drives the character.
                weights["signed_w3"] = net[4].weight.detach().numpy()[0].copy()*UNITS_MM[0]
                weights["signed_b3"] = net[4].bias.detach().numpy()[0]*UNITS_MM[0]
    print(f"{train[3]} training takes, {selection[3]} selection takes, selected epoch {best_epoch}")
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("media", "grids", "base", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.grids) as grids:
        train = recordings(args.media, grids, TRAIN_SPEAKERS)
        selection = recordings(args.media, grids, SELECTION_SPEAKERS)
    signed = fit(train, selection)
    with np.load(args.base, allow_pickle=False) as base:
        result = {k: base[k] for k in base.files}
    result.update(signed)
    with args.output.open("wb") as output:
        np.savez_compressed(output, **result)


if __name__ == "__main__":
    main()
