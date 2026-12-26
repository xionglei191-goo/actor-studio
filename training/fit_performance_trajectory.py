"""Learn facial and head trajectories from the RAVDESS speech and OpenFace archives.

Run with python -m training.fit_performance_trajectory --output <scratch directory>.
Input features are the current 30 Hz causal speech features and a supplied emotion
and intensity. Held-out actors never determine normalization, weights or epochs.
The primary temporal metric removes each clip's mean before computing errors.
"""

import argparse
import copy
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from runtime.features import offline
from runtime.rig import ROOT
from tools.measure_emotional_speech import actor_split

names = [
    "AU01_r",
    "AU04_r",
    "AU06_r",
    "AU07_r",
    "AU12_r",
    "AU15_r",
    "pose_Rx",
    "pose_Ry",
    "pose_Rz",
    "gaze_angle_x",
    "gaze_angle_y",
]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def collect(db, w):
    records = {}
    excluded = []
    with (
        ZipFile(db / "FacialTracking_Actors_01-24.zip") as fa,
        ZipFile(db / "Audio_Speech_Actors_01-24.zip") as au,
    ):
        for item in sorted(fa.namelist()):
            uid = Path(item).stem
            k = uid.split("-")
            if len(k) != 7 or k[:2] != ["01", "01"]:
                continue
            path = f"Actor_{k[-1]}/03-" + uid[3:] + ".wav"
            samples, sr = sf.read(BytesIO(au.read(path)), dtype="float32", always_2d=True)
            pcm = resample_poly(samples.mean(1), 24000, sr)
            with fa.open(item) as stream:
                t = pd.read_csv(
                    stream, usecols=["timestamp", "confidence", *names], skipinitialspace=True
                )
            seconds = t.timestamp.to_numpy()
            if abs(seconds[-1] - len(pcm) / 24000) > 0.13 or np.any(np.diff(seconds) <= 0):
                excluded.append([uid, "time"])
                continue
            x = offline(pcm, 24000)
            n = len(x)
            # First visual frame is at video time zero. Audio starts at about the second frame.
            pos = (1 + np.arange(n)) / 30
            y = np.column_stack([np.interp(pos, seconds, t[col]) for col in names])
            ok = (
                (pos <= seconds[-1])
                & (np.interp(pos, seconds, t.confidence) >= 0.85)
                & np.isfinite(y).all(1)
            )
            if ok.sum() < 0.7 * n:
                excluded.append([uid, "confidence"])
                continue
            records[uid] = np.column_stack([x, np.nan_to_num(y), ok]).astype("f")
            if len(records) % 200 == 0:
                print(len(records), flush=True)
    np.savez_compressed(w / "trajectories.npz", **records)
    save(w / "data.json", dict(channels=names, excluded=excluded, selected=len(records)))
    print(len(records), len(excluded))


def batch(w, exclude_actors=()):
    groups = {s: [] for s in ("train", "development", "heldout")}
    with np.load(w / "trajectories.npz") as f:
        for uid in f.files:
            a = f[uid]
            actor = int(uid[-2:])
            if actor in exclude_actors:
                continue
            code = uid.split("-")
            tag = np.r_[np.eye(8)[int(code[2]) - 1], float(int(code[3]) == 2)]
            inp = np.column_stack(
                (a[:, :64].reshape(len(a), 8, 8).mean(2), a[:, 64:67], np.tile(tag, (len(a), 1)))
            )
            groups[actor_split(actor)].append(
                (
                    uid,
                    torch.tensor(inp, dtype=torch.float),
                    torch.from_numpy(a[:, 67:-1]),
                    torch.from_numpy(a[:, [-1]]),
                )
            )
    group = {}
    info = {}
    for partition, rows in groups.items():
        ids, x, y, mask = zip(*rows)
        x, y, mask = [pad_sequence(a, batch_first=True) for a in (x, y, mask)]
        if partition == "train":
            yes = mask[:, :, 0] > 0
            mu = y[yes].mean(0)
            sd = y[yes].std(0).clamp_min(0.001)
            xm = x[yes].mean(0)
            xs = x[yes].std(0).clamp_min(0.05)
        group[partition] = ((x - xm) / xs, (y - mu) / sd, mask)
        info[partition] = dict(
            actors=sorted({int(uid[-2:]) for uid in ids}),
            clips=len(rows),
            frames=int(mask.sum()),
            ids=ids,
        )
    return group, info, dict(mu=mu, sd=sd, xm=xm, xs=xs)


class Trajectory(nn.Module):
    def __init__(self, sequence):
        super().__init__()
        self.sequence = sequence
        self.encoder = nn.Linear(20, 24)
        self.layer = (
            nn.GRU(24, 24, batch_first=True)
            if sequence
            else nn.Sequential(nn.Linear(24, 59), nn.Tanh(), nn.Linear(59, 24), nn.Tanh())
        )
        self.output = nn.Linear(24, 11)

    def forward(self, x):
        u = self.layer(torch.tanh(self.encoder(x)))
        return self.output(u[0] if self.sequence else u)


def scores(y, h, mask):
    # Score the within-clip residual apart from sustained posture and appearance.
    def center(v):
        return v - (v * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)

    def avg(v):
        return (v * mask).sum((0, 1)) / mask.sum()

    dy, dh = center(y), center(h)
    mse = avg((y - h).square())
    ratio = avg((dy - dh).square()) / avg(dy.square()).clamp_min(1e-8)
    corr = avg(dy * dh) / torch.sqrt(avg(dy.square()) * avg(dh.square())).clamp_min(1e-7)
    return dict(
        mse=float(mse.mean()),
        centered_ratio=float(ratio.mean()),
        channels_centered_ratio=ratio.tolist(),
        corr=corr.tolist(),
        sd_ratio=torch.sqrt(avg(dh.square()) / avg(dy.square()).clamp_min(1e-8)).tolist(),
    )


def loss(y, p, m):
    err = (y - p) * m
    mean = err.sum(1, keepdim=True) / m.sum(1, keepdim=True)
    slope = (err[:, 1:] - err[:, :-1]) * m[:, 1:] * m[:, :-1]
    return ((err.square() + 2.5 * ((err - mean) * m).square()).sum() + 0.8 * slope.square().sum()) / (
        m.sum() * 11.0
    )


def train(w, exclude_actors=()):
    data = json.loads((w / "data.json").read_bytes())
    batches, splits, norm = batch(w, exclude_actors)
    report = dict(
        seed=23, channels=data["channels"], excluded=data["excluded"], splits=splits, results={}
    )
    report["excluded_actors"] = sorted(set(exclude_actors))
    trainx, trainy, trainm = batches["train"]
    vx, vy, vm = batches["development"]
    tx, ty, tm = batches["heldout"]
    for name, seq in [("frame", False), ("recurrent", True)]:
        torch.manual_seed(23)
        net = Trajectory(seq)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0035)
        best = None
        gen = torch.Generator().manual_seed(611)
        for epoch in range(22):
            net.train()
            for ix in torch.randperm(len(trainx), generator=gen).split(64):
                opt.zero_grad()
                l = loss(trainy[ix], net(trainx[ix]), trainm[ix])
                l.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            with torch.no_grad():
                net.eval()
                val = float(loss(vy, net(vx), vm))
                if best is None or val < best[0]:
                    best = (val, epoch + 1, copy.deepcopy(net.state_dict()))
            if epoch % 5 == 0:
                print(name, epoch + 1, val, flush=True)
        net.load_state_dict(best[-1])
        with torch.no_grad():
            m = scores(ty, net(tx), tm)
            dev = scores(vy, net(vx), vm)
            a = net(tx[:2])[:, :27]
            b = net(tx[:2, :27])
            diff = float(abs(a - b).max())
            assert diff < 2e-5
        report["results"][name] = dict(
            epoch=best[1],
            validation=dev,
            test=m,
            parameters=sum(p.numel() for p in net.parameters()),
            prefix_error=diff,
        )
        np.savez_compressed(
            w / (name + "-weights.npz"), **{k: v.numpy() for k, v in {**norm, **net.state_dict()}.items()}
        )
        print(name, m["mse"], m["centered_ratio"], np.round(m["corr"], 3), flush=True)
    save(w / "trajectory-validation.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / ".cache/affect-motion-reference")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--exclude-actor",
        type=int,
        action="append",
        default=[],
        help="Reserve all takes from this actor for a separate visual demonstration",
    )
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    collect(args.input, args.output)
    train(args.output, args.exclude_actor)
