"""Paired validation of the full-data contrast experiment on real, held-out audio and motion."""

from collections import defaultdict
import csv
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import torch

import bootstrap
import trainer as t


STAGE = bootstrap.RUN / "round2-contrast"
LOCAL = bootstrap.LOCAL / "round2"
REGIONS = {"brows": ("brow",), "eyes": ("eye",), "mouth_corners": ("mouth",)}


@torch.inference_mode()
def predict(net, projector, audio, affect):
    values = []
    for start in range(0, len(audio), 64):
        part = slice(start, start + 64)
        motion = t.decompose(net, audio[part], affect[part], False)
        values.append(projector(motion["m_total"], motion["tmj"]).cpu().numpy())
    return np.concatenate(values)


def conditions(net, projector, dev, device):
    modes = {name: [] for name in ("correct", "neutral", "shuffled")}
    labels = [r["visual_label"] for r in dev]
    shuffled = np.random.default_rng(8173).permutation(labels)
    count = t.CONFIG["eval_windows"]
    for start in range(0, len(dev), 4):
        batch = dev[start:start + 4]
        audio, true, correct = t.windows(batch, count, device)
        obs = true.cpu().numpy().reshape(len(batch), count, -1)
        neutral = torch.from_numpy(t.VECTORS["neutral"]).to(device).expand(len(audio), -1)
        alt = np.stack([t.VECTORS[k] for k in shuffled[start:start + len(batch)]])
        swaps = torch.from_numpy(alt).to(device).repeat_interleave(count, 0)
        for mode, affect in (("correct", correct), ("neutral", neutral), ("shuffled", swaps)):
            predictions = predict(net, projector, audio, affect).reshape(len(batch), count, -1)
            for r, truth, estimate in zip(batch, obs, predictions):
                modes[mode].append((r, truth.mean(0), estimate.mean(0), float(np.abs(truth - estimate).mean())))
    return {k: t.aggregate(summaries) for k, summaries in modes.items()}


def speeds(models, projector, dev, device):
    groups = {r: [i for i, c in enumerate(t.CHANNELS) if t.FACE[c].startswith(prefix)]
              for r, prefix in REGIONS.items()}
    if any(not indices for indices in groups.values()):
        raise ValueError("Missing facial movement region")
    sums = defaultdict(list)
    pairs = 0
    usable = 0
    for row in dev:
        sound, face, valid = t.track(row["id"])
        # Only genuinely consecutive usable 30-Hz frames, including the 32-frame warm-up.
        consecutive = valid[1:][np.diff(valid) == 1]
        if not len(consecutive):
            continue
        chosen = consecutive[np.linspace(0, len(consecutive) - 1, min(24, len(consecutive)), dtype=int)]
        both = np.stack((chosen - 1, chosen), axis=1).reshape(-1)
        audio = torch.from_numpy(sound[both[:, None] + np.arange(-32, 1)]).to(device)
        affect = torch.from_numpy(t.VECTORS[row["visual_label"]]).to(device).expand(len(audio), -1)
        truth = 30 * (face[chosen] - face[chosen - 1])
        outputs = {"static": np.zeros_like(truth)}
        for name, net in models.items():
            pred = predict(net, projector, audio, affect)
            outputs[name] = 30 * (pred[1::2] - pred[::2])
        for region, columns in groups.items():
            observed = truth[:, columns]
            for name, estimate in outputs.items():
                vs = estimate[:, columns]
                sums[name, region, row["visual_label"], row["speaker"]].append(
                    [float(np.abs(vs - observed).mean()), float(np.abs(vs).mean()), float(np.abs(observed).mean())])
        pairs += len(chosen)
        usable += 1
    if usable == 0:
        raise ValueError("No consecutive voiced frames")
    results = {}
    for name in (*models, "static"):
        regions = {}
        for region in groups:
            classes = defaultdict(list)
            for (model, part, label, _), values in sums.items():
                if (model, part) == (name, region):
                    classes[label].append(np.mean(values, axis=0))
            mean = np.mean([np.mean(items, axis=0) for items in classes.values()], axis=0)
            regions[region] = dict(zip(("signed_velocity_mae", "model_speed", "reference_speed"), mean.tolist()))
        results[name] = {"regions": regions, "macro_velocity_mae": float(np.mean([v["signed_velocity_mae"] for v in regions.values()]))}
    return {"eligible_clips": usable, "total_dev_clips": len(dev), "adjacent_pairs": pairs,
            "face_fps": 30, "max_unique_pairs_per_clip": 24, "units": "facial-coefficient change per second",
            "weighting": "pairs and channels first, then clips, actors within label, labels, and the three regions",
            "models": results}


def run():
    LOCAL.mkdir(parents=True, exist_ok=True)
    lock = (LOCAL / "evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (STAGE / "evaluation.json").is_file():
        return
    while not (STAGE / "trained.json").is_file():
        time.sleep(15)
    learned = t.read_json(STAGE / "trained.json")
    prepared = bootstrap.RUN / "prepared.json"
    if bootstrap.digest(prepared) != learned["qc_sha256"]:
        raise ValueError("QC changed")
    accepted = {r["id"] for r in t.read_json(prepared)["records"] if r["role"] == "dev_select" and not r.get("reason")}
    with (bootstrap.LOCAL / "full.csv").open(encoding="utf-8-sig", newline="") as src:
        dev = sorted((r for r in csv.DictReader(src) if r["id"] in accepted), key=lambda r: r["id"])
    if len(dev) != 598 or len(accepted) != len(dev):
        raise ValueError("Incomplete dev split")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).eval()
    nets, checks, conditions_by_model = {}, {}, {}
    for name in ("original", "contrast"):
        trial = learned["trials"][name + "-8173"]
        best = trial["best"]
        path = STAGE / name / "trials" / trial["folder"] / best["file"]
        local = bootstrap.stage_file(path, LOCAL / (name + "-8173-locked.pt"), best["sha256"])
        ck = torch.load(local, map_location="cpu", weights_only=True)
        nets[name] = t.fit.load_model(ck).to(device).eval()
        checks[name] = best
        t.write_json(STAGE / "evaluation-progress.json", {"state": "conditions", "model": name, "updated": time.time()})
        result = conditions(nets[name], projector, dev, device)
        if abs(result["correct"]["contrast_skill"] - best["score"]) > .00005:
            raise ValueError("Cannot reproduce selected validation checkpoint")
        conditions_by_model[name] = result
    t.write_json(STAGE / "evaluation-progress.json", {"state": "adjacent_frame_speeds", "updated": time.time()})
    motion = speeds(nets, projector, dev, device)
    nominal = motion["models"]["original"]["macro_velocity_mae"]
    new_error = motion["models"]["contrast"]["macro_velocity_mae"]
    scores = {k: v["contrast_skill"] for k, v in conditions_by_model["contrast"].items()}
    responds = scores["correct"] > max(scores["neutral"], scores["shuffled"])
    speed_passed = new_error <= 1.05 * nominal
    promote = bool(learned["score_gate"] and responds and speed_passed)
    result = {"gpu": torch.cuda.get_device_name(0), "checkpoint": checks, "trials": learned["pairs"],
              "same_audio": conditions_by_model, "movement": motion, "score_gate": learned["score_gate"],
              "condition_gate": responds, "movement_gate": speed_passed, "advance_to_blind_review": promote,
              "source_sha256": bootstrap.digest(Path(__file__)), "finished": time.time()}
    if promote:
        t.write_json(STAGE / "evaluation-progress.json", {"state": "exporting", "updated": time.time()})
        result["export"] = t.export_checked(nets["contrast"].cpu(), ck, STAGE / "review-candidate", "full")
    t.write_json(STAGE / "evaluation.json", result)
    t.write_json(STAGE / "evaluation-progress.json", {"state": "complete", "updated": time.time()})
    print(json.dumps({"score_gate": result["score_gate"], "condition_gate": responds, "movement_gate": speed_passed,
                      "advance": promote}), flush=True)


if __name__ == "__main__":
    run()
