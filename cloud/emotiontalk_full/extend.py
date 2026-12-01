"""Continue improving 12-epoch trials on validation only, preserving their original releases."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import bootstrap


def signature(config, trial, qc_hash, weights_hash, code_hash):
    fields = [config, trial["arm"], trial["seed"], "full", qc_hash, weights_hash, code_hash]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def seed_extension(t, trial, history, source, folder, qc_hash, base_config, weights_hash, code_hash):
    import torch

    parent = source / trial["folder"]
    original = signature(base_config, trial, qc_hash, weights_hash, code_hash)
    extended = signature(t.CONFIG, trial, qc_hash, weights_hash, code_hash)
    if original != trial["signature"] or t.read_json(parent / "complete.json") != trial:
        raise ValueError("Original trial signature mismatch: " + trial["folder"])
    marker = folder / "origin.json"
    resume = folder / "resume.pt"
    if marker.is_file():
        origin = t.read_json(marker)
        if origin["original_signature"] != original or origin["extension_signature"] != extended or not resume.is_file():
            raise ValueError("Invalid extension origin: " + trial["folder"])
        return
    parent_resume = parent / "resume.pt"
    parent_sha = bootstrap.digest(parent_resume)
    saved = torch.load(parent_resume, map_location="cpu", weights_only=True)
    state = saved["progress"]
    if (saved["signature"] != original or state["history"] != history or state["step"] != trial["steps"]
            or state["epoch"] != trial["epochs"] or state["cursor"] != 0 or state["stale"] != 0):
        raise ValueError("Original checkpoint does not match its completed epoch")
    best = trial["best"]
    bootstrap.stage_file(parent / best["file"], folder / best["file"], best["sha256"])
    # Data, code, parameters, optimizer state and sample order are identical. Only the epoch limit changes.
    saved["signature"] = extended
    t.save_weights(saved, resume)
    t.write_json(marker, {"original_signature": original, "extension_signature": extended,
                          "original_checkpoint_sha256": parent_sha, "starting_epoch": state["epoch"],
                          "starting_step": state["step"]})


def run():
    import torch
    import trainer as t

    root = bootstrap.RUN
    extension = root / "extensions"
    output = extension / "trials"
    official = t.read_json(root / "training-complete.json")
    if (extension / "complete.json").is_file():
        t.write_json(extension / "train-progress.json", {"state": "complete", "updated": time.time()})
        return
    t.write_json(extension / "train-progress.json", {"state": "restoring_verified_shards", "updated": time.time()})
    rows, qc_hash = t.restore_tracks()
    if qc_hash != official["selection"]["qc_sha256"]:
        raise ValueError("Official and continuation data differ")
    train = [r for r in rows if r["role"] == "train_full"]
    dev = [r for r in rows if r["role"] == "dev_select"]
    train_ids = {r["id"] for r in train}
    source = root / "training"
    original_config = t.CONFIG.copy()
    cap = original_config["max_epochs"]
    histories, eligible = {}, []
    for trial in official["full_trials"]:
        history = t.read_json(source / trial["folder"] / "history.json")
        histories[trial["folder"]] = history
        scores = [e["dev"]["contrast_skill"] for e in history]
        if trial["epochs"] == cap and scores[-1] >= max(scores[:-1]) + original_config["gain"]:
            eligible.append(trial)
    plan = {"initial_cap": cap, "maximum_extra_epochs": 4, "patience": original_config["patience"],
            "minimum_gain": original_config["gain"], "eligible": [r["folder"] for r in eligible],
            "qc_sha256": qc_hash}
    t.write_json(extension / "plan.json", plan)
    t.RUN, t.OUTPUT = extension, output
    t.CONFIG = dict(original_config, max_epochs=cap + plan["maximum_extra_epochs"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    ck = torch.load(t.fit.BASE, map_location="cpu", weights_only=True)
    teacher = t.fit.load_model(ck).to(device).requires_grad_(False).eval()
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).requires_grad_(False).eval()
    scales = t.protection_scale(teacher, train, device, False)
    steps = math.ceil(len(train) / t.CONFIG["batch_clips"])
    weights_hash, code_hash = bootstrap.digest(t.fit.BASE), bootstrap.digest(Path(t.__file__))
    results = []
    for trial in eligible:
        name = trial["folder"]
        folder, history = output / name, histories[name]
        seed_extension(t, trial, history, source, folder, qc_hash, original_config, weights_hash, code_hash)
        result = t.training_trial(trial["arm"], trial["seed"], "full", train, dev, steps, qc_hash,
                                  ck, teacher, projector, scales, device, False)
        curve = t.read_json(folder / "history.json")
        if curve[:cap] != history or not cap < result["epochs"] <= t.CONFIG["max_epochs"]:
            raise ValueError("Extension history does not continue its original trial")
        for epoch in range(cap + 1, result["epochs"] + 1):
            ids = t.read_json(folder / f"epoch-{epoch:02d}-ids.json")
            if len(ids) != len(train_ids) or set(ids) != train_ids:
                raise ValueError("Incomplete extension epoch coverage")
        results.append({"folder": name, "epochs": result["epochs"], "added_epochs": result["epochs"] - cap,
                        "added_steps": result["steps"] - trial["steps"], "clips_per_epoch": len(train_ids),
                        "initial_best": trial["best"]["score"], "best": result["best"],
                        "validation_curve": [e["dev"]["contrast_skill"] for e in curve[cap:]]})
    t.write_json(extension / "complete.json", {"plan": plan, "results": results, "finished": time.time()})
    t.write_json(extension / "train-progress.json", {"state": "complete", "full_trials": len(results),
                                                    "updated": time.time()})


if __name__ == "__main__":
    if "--env-ready" not in sys.argv:
        bootstrap.setup()
        os.execv(str(bootstrap.PYTHON), [str(bootstrap.PYTHON), "-u", __file__, "--env-ready"])
    run()
