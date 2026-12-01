"""Train and compare the two causal decoders on identical paired-recording windows."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from runtime.reaction_model import ReactionModel, SIZES
from runtime.reaction_spec import BODY_DIM, CONTEXT, FACE_DIM
from runtime.rig import ROOT

GROUPS = (slice(0, BODY_DIM), slice(BODY_DIM, BODY_DIM + FACE_DIM), slice(BODY_DIM + FACE_DIM, None))
NAMES = ("body", "face", "micro")


def read_records(directory):
    raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    records = {"train": [], "val": [], "test": []}
    actors, scenes = {}, {}
    for row in manifest["records"]:
        part = row["split"]
        for actor in row["actors"]:
            if actors.setdefault(actor, part) != part:
                raise ValueError(f"Actor leakage: {actor}")
        if scenes.setdefault(row["scenario"], part) != part:
            raise ValueError(f"Scenario leakage: {row['scenario']}")
        path = directory / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Capture checksum mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            for role in (0, 1):
                item = tuple(torch.from_numpy(data[f"{key}{role}"].astype("f"))
                             for key in ("x", "pose", "gate", "duration"))
                if len(item[0]) < CONTEXT:
                    raise ValueError(f"Capture shorter than one window: {path.name}")
                records[part].append((row["id"], item))
    return records, manifest, hashlib.sha256(raw).hexdigest()


def batch(records, rng, count, device):
    windows = []
    for idx in rng.integers(len(records), size=count):
        _, track = records[idx]
        start = rng.integers(len(track[0]) - CONTEXT + 1)
        windows.append([v[start:start + CONTEXT] for v in track])
    return [torch.stack(values).to(device) for values in zip(*windows)]


def loss_for(outputs, target, events, remaining):
    pose, logits, duration, spread = outputs
    mae = torch.stack([(pose[..., group] - target[..., group]).abs().mean(-1) for group in GROUPS], -1)
    delta = F.smooth_l1_loss(pose.diff(dim=1), target.diff(dim=1), beta=0.05)
    duration_loss = ((duration - remaining).abs() * events).sum() / events.sum().clamp_min(1)
    return (mae.mean() + 0.10 * (mae / spread + spread.log()).mean() + 0.35 * delta
            + 0.25 * F.binary_cross_entropy_with_logits(logits, events) + 0.12 * duration_loss)


@torch.inference_mode()
def evaluate(model, records, device):
    model.eval()
    reports = {}
    for name, (x, target, events, _) in records:
        # All held-out frames get one prediction after at most CONTEXT observed samples.
        indices = torch.arange(len(x))[:, None] + torch.arange(1-CONTEXT, 1)
        # Early frames have genuinely shorter context, matching the online decoder.
        predictions, probabilities = [], []
        for i in range(min(CONTEXT-1, len(x))):
            outputs = model(x[None, :i+1].to(device))
            predictions.append(outputs[0][0, -1:].cpu())
            probabilities.append(outputs[1][0, -1:].sigmoid().cpu())
        for frames in indices[CONTEXT-1:].split(64):
            outputs = model(x[frames].to(device))
            predictions.append(outputs[0][:, -1].cpu())
            probabilities.append(outputs[1][:, -1].sigmoid().cpu())
        err = (torch.cat(predictions) - target).abs()
        gates = torch.cat(probabilities) > 0.5
        truth = events > 0.5
        row = [float(err[:, g].mean()) for g in GROUPS]
        row += [float((2 * (gates[:, i] & truth[:, i]).sum()) /
                      (gates[:, i].sum() + truth[:, i].sum()).clamp_min(1)) for i in range(3)]
        reports.setdefault(name, []).append(row)
    per_scene = {k: np.mean(v, axis=0).tolist() for k, v in reports.items()}
    keys = [n+"_mae" for n in NAMES] + [n+"_gate_f1" for n in NAMES]
    means = np.mean(list(per_scene.values()), axis=0)
    return {"mean": dict(zip(keys, means.tolist())), "per_scene": per_scene, "columns": keys}


def write_json(path, value):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(size, args, records, digest, device, time_budget=None):
    torch.manual_seed(args.seed)
    model = ReactionModel(size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00028, weight_decay=0.015)
    path = args.out / (size + ".pt")
    def snapshot(step):
        return dict(format=1, size=size, weights=model.state_dict(), step=step, data_sha256=digest,
                    seed=args.seed, batch=args.batch, context=CONTEXT)
    elapsed = 0.0
    matched = None
    for step in range(1, args.steps+1):
        sync(device)
        start = time.perf_counter()
        data = batch(records["train"], np.random.default_rng([args.seed, step]), args.batch, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type=="cuda" and torch.cuda.is_bf16_supported()):
            loss = loss_for(model(data[0]), *data[1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sync(device)
        elapsed += time.perf_counter() - start
        if time_budget and elapsed >= time_budget and matched is None:
            save(args.out / (size+"-time-matched.pt"), snapshot(step))
            matched = {"step":step, "wall_s":elapsed}
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(size, step, round(float(loss.detach()),4), round(elapsed,2), flush=True)
    save(path, snapshot(args.steps))
    report = dict(size=size, parameters=sum(p.numel() for p in model.parameters()), steps=args.steps,
                  training_wall_s=elapsed, windows_seen=args.steps*args.batch, device=str(device),
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(), equal_time=matched)
    for part in ("val","test"):
        report[part] = evaluate(model, records[part], device)
    if matched:
        model.load_state_dict(torch.load(args.out/(size+"-time-matched.pt"), map_location=device, weights_only=True)["weights"])
        matched["test"] = evaluate(model, records["test"], device)
    write_json(args.out / (size+".json"), report)
    return elapsed


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    records, manifest, digest = read_records(args.data)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    budget = None
    for size in args.sizes:
        seconds = train(size, args, records, digest, device, budget)
        if size == "small":
            budget = seconds
    write_json(args.out / "run.json", dict(data_sha256=digest, seed=args.seed, steps=args.steps, batch=args.batch,
        source=manifest["source"], revision=manifest["revision"], word_cues=manifest["word_cues"],
        splits=dict(Counter(r["split"] for r in manifest["records"])), device=str(device),
        hardware=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU", torch=str(torch.__version__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/".cache/reaction-prepared")
    parser.add_argument("--out", type=Path, default=ROOT/"assets/reactions/models")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--sizes", nargs="+", choices=list(SIZES), default=list(SIZES))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
