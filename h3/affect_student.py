"""Train a causal 13-channel facial-expression residual using actor-disjoint Mandarin recordings."""

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cloud.emotiontalk_full.bootstrap import RUN
from cloud.emotiontalk_full.round8_restore import LOCAL, QC, stage
from runtime.rig import FACE


LABELS = ("neutral", "joy", "anger", "sadness", "surprise", "fear", "disgust")
PREFIX = ("browDown", "browInnerUp", "browOuterUp", "eyeSquint", "eyeWide", "mouthFrown", "mouthSmile")
CHANNELS = [i for i, name in enumerate(FACE) if name.startswith(PREFIX)]
STORE = RUN / "round8"
CONFIG = dict(width=64, dilations=[1, 2, 4, 8], window=33, batch_clips=32, windows_per_clip=4,
              epochs=12, learning_rate=0.00035, velocity_weight=0.25, synthetic_weight=0.5, feature_weight=0.05)


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        width = CONFIG["width"]
        self.input = nn.Linear(67, width)
        self.convs = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d) for d in CONFIG["dilations"])
        self.affect = nn.Embedding(len(LABELS), width)
        self.context = nn.Linear(width, width)
        self.base = nn.Linear(width, len(CHANNELS))
        self.expression = nn.Linear(width, len(CHANNELS))
        self.feature_head = nn.Linear(width, 256)

    def forward(self, sound, label):
        h = self.input(sound).transpose(1, 2)
        for conv in self.convs:
            h = h + F.silu(conv(F.pad(h, (conv.dilation[0]*2, 0))))
        h = h.transpose(1, 2)
        shared = self.context(h)
        feature = torch.tanh(shared + self.affect(label)[:, None, :])
        neutral = torch.tanh(shared + self.affect.weight[0])
        delta = self.expression(feature) - self.expression(neutral)
        return self.base(h) + delta, delta, feature


class Tracks:
    def __init__(self, rows, synthetic=False):
        self.rows, self.tracks, neutral = rows, [], defaultdict(list)
        for r in rows:
            ident = r["id"]
            with np.load(Path(r["path"]) if synthetic else LOCAL/"tracks"/(ident+".npz"), allow_pickle=False) as data:
                sound = data["audio"].astype("f4")
                if synthetic:
                    full_mask = data["mask"][:, CHANNELS].all(1)
                    face = data["y"][:, CHANNELS].astype("f4")
                    speech = full_mask & (sound[:,64] > 2 + np.log10(0.005))
                    teacher = data["teacher"].astype("f4")
                    if teacher.shape != (len(sound), 256):
                        raise ValueError("Teacher feature length or width differs from the audio clock")
                else:
                    face, speech, teacher = data["face"][:, CHANNELS].astype("f4"), data["speech"], None
            valid = np.flatnonzero(speech & (np.arange(len(speech)) >= CONFIG["window"]-1))
            if not len(valid) or sound.shape != (len(face), 67) or not np.isfinite(sound).all() or not np.isfinite(face).all():
                raise ValueError("Unusable trajectory " + ident)
            self.tracks.append((sound, face, speech, valid, teacher))
            if r["visual_label"] == "neutral":
                neutral[r["speaker"]].append(np.median(face[valid], axis=0))
        self.centers = {actor: np.median(values, axis=0).astype("f4") for actor, values in neutral.items()}
        if set(self.centers) != {r["speaker"] for r in rows}:
            raise ValueError("Each actor needs real neutral supervision within this split")
        self.frequency = Counter(r["visual_label"] for r in rows)

    def batch(self, indices, device, seed=None, count=4):
        rng = np.random.default_rng(seed) if seed is not None else None
        audio, labels, targets, valid_pair, features = [], [], [], [], []
        for idx in indices:
            r = self.rows[idx]
            sound, face, speech, valid, hidden = self.tracks[idx]
            ends = (rng.choice(valid, count, replace=len(valid)<count) if rng is not None else
                    valid[np.linspace(0, len(valid)-1, count, dtype=int)])
            clocks = ends[:, None] + np.arange(1-CONFIG["window"], 1)
            audio.append(sound[clocks])
            labels.extend([LABELS.index(r["visual_label"])] * count)
            targets.append(face[clocks[:, -2:]] - self.centers[r["speaker"]])
            valid_pair.append(speech[ends-1])
            if hidden is not None:
                features.append(hidden[ends])
        tensor = lambda x: torch.as_tensor(x, device=device)
        return (tensor(np.concatenate(audio)), tensor(labels), tensor(np.concatenate(targets)), tensor(np.concatenate(valid_pair)),
                tensor(np.concatenate(features)) if features else None)


def reconstruction(net, data, weights):
    audio, labels, targets, valid, _ = data
    predicted, _, hidden = net(audio, labels)
    values = predicted[:, -2:]
    level = F.smooth_l1_loss(values[:,1], targets[:,1], reduction="none", beta=.04).mean(-1)
    change = F.smooth_l1_loss(values[:,1]-values[:,0], targets[:,1]-targets[:,0], reduction="none", beta=.02).mean(-1)
    w = weights[labels]
    total = (level*w).sum()/w.sum() + CONFIG["velocity_weight"]*(change*w*valid).sum()/(w*valid).sum().clamp_min(1e-6)
    return total, hidden[:, -1]


@torch.no_grad()
def evaluate(net, tracks, device):
    net.eval()
    errors = defaultdict(list)
    for start in range(0, len(tracks.rows), CONFIG["batch_clips"]):
        indices = list(range(start, min(start+CONFIG["batch_clips"], len(tracks.rows))))
        audio, labels, target, _, _ = tracks.batch(indices, device, count=8)
        predicted, delta, _ = net(audio, labels)
        err = (predicted[:,-1]-target[:,-1]).abs().mean(-1).reshape(len(indices), 8).mean(-1).cpu().tolist()
        if (labels == 0).any() and delta[labels == 0].abs().max().item() > 1e-6:
            raise ValueError("Neutral should have zero additional facial motion")
        for i, value in zip(indices, err, strict=True):
            errors[tracks.rows[i]["visual_label"]].append(value)
    by_class = {k:float(np.mean(v)) for k,v in errors.items()}
    return {"macro_mae":float(np.mean(list(by_class.values()))), "by_class":by_class, "clips":len(tracks.rows)}


def train(arm, seed, prepared):
    if len(CHANNELS) != 13 or not torch.cuda.is_available():
        raise RuntimeError("This experiment needs a CUDA GPU and the registered 13 facial channels")
    device = torch.device("cuda")
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    real = Tracks([r for r in prepared if r["role"] == "train_full"])
    dev = Tracks([r for r in prepared if r["role"] == "dev_select"])
    net = Student().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=CONFIG["learning_rate"])
    folder = STORE/"student"/f"{arm}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    synthetic = None
    extra_sha = None
    if arm != "real":
        exp = STORE/"expanded/eligible.json"
        extra_sha = hashlib.sha256(exp.read_bytes()).hexdigest()
        extra = json.loads(exp.read_bytes())
        if not extra["teacher_and_ue_passed"] or any(r["purpose"] != "student_train" for r in extra["records"]):
            raise ValueError("A held-out teacher trial is not a student training clip")
        synthetic = Tracks(extra["records"], synthetic=True)
    params = sum(p.numel() for p in net.parameters())
    ident = {"config":CONFIG, "seed":seed, "arm":arm, "real_qc":QC, "expanded":extra_sha,
             "source":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "channels":[FACE[i] for i in CHANNELS], "classes":list(LABELS)}
    signature = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    write(folder/"config.json", dict(ident, parameters=params, real_train=len(real.rows), development=len(dev.rows)))
    steps = math.ceil(len(real.rows)/CONFIG["batch_clips"])
    weights = torch.tensor([1/math.sqrt(real.frequency[k]) for k in LABELS], device=device)
    epoch = offset = 0
    best = float("inf")
    last = folder/"latest.pt"
    def persist(next_epoch, next_batch):
        tmp = last.with_suffix(".partial")
        torch.save(dict(signature=signature, epoch=next_epoch, batch=next_batch, best=best,
                        model=net.state_dict(), optimizer=opt.state_dict()), tmp)
        tmp.replace(last)
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=True)
        if ck["signature"] != signature:
            raise ValueError("Checkpoint belongs to a different experiment")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        epoch, offset, best = ck["epoch"], ck["batch"], ck["best"]
    def progress(state, step, **info):
        receipt=dict(stage=state,arm=arm,seed=seed,step=step,target_steps=steps*CONFIG["epochs"],epoch=min(epoch+1,CONFIG["epochs"]),
                     real_train=len(real.rows),development=len(dev.rows),gpu=torch.cuda.get_device_name(),
                     parameters=params,utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**info)
        write(folder/"progress.json", receipt)
        print("STUDENT", json.dumps(receipt,ensure_ascii=False), flush=True)
    while epoch < CONFIG["epochs"]:
        order = np.random.default_rng(seed+epoch).permutation(len(real.rows))
        net.train()
        for batch in range(offset, steps):
            begin = batch*CONFIG["batch_clips"]
            indices = order[begin:begin+CONFIG["batch_clips"]]
            key = seed*1000000 + epoch*steps + batch
            data = real.batch(indices, device, seed=key, count=CONFIG["windows_per_clip"])
            loss, _ = reconstruction(net, data, weights)
            if synthetic:
                syn_ix = np.random.default_rng(key+1).integers(len(synthetic.rows), size=len(indices))
                syn_data = synthetic.batch(syn_ix, device, seed=key+2, count=2)
                syn_loss, hidden = reconstruction(net, syn_data, torch.ones_like(weights))
                loss = loss + CONFIG["synthetic_weight"]*syn_loss
                if arm == "features":
                    loss = loss + CONFIG["feature_weight"]*F.smooth_l1_loss(net.feature_head(hidden), syn_data[-1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step = epoch*steps + batch + 1
            if step == 1 or step % 50 == 0:
                progress("正在训练",step,loss=float(loss.detach()),gradient_norm=float(norm))
            if (step == 1 or step%100 == 0) and batch+1 < steps:
                persist(epoch, batch+1)
        scores = evaluate(net, dev, device)
        if scores["macro_mae"] < best:
            best = scores["macro_mae"]
            tmp = folder/"best.partial"
            torch.save(dict(config=CONFIG, signature=signature, model=net.state_dict(),channels=ident["channels"],
                            classes=list(LABELS), epoch=epoch+1, scores=scores), tmp)
            tmp.replace(folder/"best.pt")
        coverage = hashlib.sha256("\n".join(real.rows[i]["id"] for i in order).encode()).hexdigest()
        write(folder/f"epoch-{epoch+1:02}.json",dict(epoch=epoch+1,metrics=scores,coverage_sha256=coverage,
              unique_real_clips=len(np.unique(order)),steps=steps,best_macro_mae=best))
        persist(epoch+1, 0)
        progress("完成全量轮次", (epoch+1)*steps, development_macro_mae=scores["macro_mae"])
        epoch += 1
        offset = 0
    progress("训练完成",steps*CONFIG["epochs"],best_development_macro_mae=best)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("real","visible","features"))
    p.add_argument("--seed",type=int,default=8173)
    args = p.parse_args()
    run_folder = STORE/"student"/f"{args.arm}-{args.seed}"
    run_folder.mkdir(exist_ok=True, parents=True)
    LOCAL.mkdir(exist_ok=True)
    with (LOCAL/f"{args.arm}-{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(run_folder/"progress.json",dict(stage="恢复全量真人轨迹",arm=args.arm,utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())))
        try:
            train(args.arm, args.seed, stage())
        except Exception as error:
            write(run_folder/"failure.json",dict(error=type(error).__name__,detail=str(error)[-400:]))
            raise
