"""Change the training duration while keeping the same three sessions, budget and validation rule."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training.fit_long_motion import (
    choose,
    forward,
    load_take,
    prior,
    run_fit,
    save,
    summary,
)

LENGTHS = (135, 900, 3600)


def centered(take, seconds):
    usable = np.flatnonzero(take["m"][:, 0])
    length = seconds * 30
    if length > len(usable):
        raise ValueError("Insufficient valid data for a centered window")
    first = (len(usable) - length) // 2
    start = usable[first]
    end = usable[first + length - 1] + 1
    return {k: v[start:end] for k, v in take.items()}, [float(start / 30), float(end / 30)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--sessions", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--phase", choices=["fit", "test"], required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    items = json.loads(a.sessions.read_bytes())
    keys = [k for k, r in items.items() if r["role"] == "train"]
    (devkey,) = [k for k, r in items.items() if r["role"] == "validation"]
    (testkey,) = [k for k, r in items.items() if r["role"] == "test"]
    if len(keys) != 3 or len({v["id"] for v in items.values()}) != len(items):
        raise ValueError(
            "Three independent training recordings and disjoint validation and test takes required"
        )
    if a.phase == "fit":
        takes = [load_take(a.folder, key) for key in keys]
        dev = load_take(a.folder, devkey)
        for seconds in LENGTHS:
            target = a.output / f"{seconds}.npz"
            print("duration", seconds, flush=True)
            pairs = [centered(t, seconds // len(takes)) for t in takes]
            train = [t for t, b in pairs]
            cfg, states = run_fit(train, a.device)
            (score, step, state, weights), _ = choose(cfg, states, dev, a.device)
            np.savez(target, **cfg, **state, weights=weights)
            save(
                a.output / f"{seconds}.json",
                {
                    "duration": seconds,
                    "spans_s": {key: pair[1] for key, pair in zip(keys, pairs, strict=True)},
                    "step": step,
                    "weights": weights,
                    "validation": score,
                },
            )
            print("selected", seconds, step, score, flush=True)
    else:
        results = []
        test = load_take(a.folder, testkey)
        for seconds in LENGTHS:
            meta = json.loads((a.output / f"{seconds}.json").read_bytes())
            cfg = dict(np.load(a.output / f"{seconds}.npz"))
            state = {k: v for k, v in cfg.items() if k.startswith(("gru.", "out."))}
            z = test["z"]
            prediction = prior(z, cfg) + forward(state, z, cfg, a.device) * cfg["weights"]
            metrics = summary(test["target"], prediction, test["m"])
            results.append({**meta, "test": metrics})
            print("test", seconds, metrics["face_mae"], metrics["head_mae"], flush=True)
        save(a.output / "duration.json", results)


if __name__ == "__main__":
    main()
