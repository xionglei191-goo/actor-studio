"""Compare an actor-matched emotion contrast loss with the frozen full-data V10 control."""

from collections import Counter, defaultdict
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import bootstrap
import trainer as t


ROOT = bootstrap.RUN
STAGE = ROOT / "round2-contrast"
SCRATCH = bootstrap.LOCAL / "round2"
SEEDS = (8173, 8174, 8175)
EPOCHS = 12
LAMBDA = 0.25
GAIN = 0.002
ORIGINAL_UPDATE = t.update


def actor_targets(rows):
    groups = defaultdict(list)
    for row in rows:
        _, face, valid = t.track(row["id"])
        chosen = valid[np.linspace(0, len(valid) - 1, t.CONFIG["eval_windows"], dtype=int)]
        groups[row["speaker"], row["visual_label"]].append(face[chosen].mean(0))
    means = {key: np.mean(values, axis=0) for key, values in groups.items()}
    targets = {key: mean - means[key[0], "neutral"] for key, mean in means.items()
               if (key[0], "neutral") in means and key[1] != "neutral"}
    counts = Counter((r["speaker"], r["visual_label"]) for r in rows)
    support = {"train_clips": len(rows), "speakers": len({r["speaker"] for r in rows}),
               "non_neutral_with_reference": sum(counts[k] for k in targets),
               "non_neutral_without_reference": sum(n for k, n in counts.items()
                                                       if k[1] != "neutral" and k not in targets),
               "clips_per_actor_label": {f"{s}/{label}": n for (s, label), n in counts.items()}}
    if not targets or any(not np.isfinite(v).all() for v in targets.values()):
        raise ValueError("Invalid training-only facial contrasts")
    return targets, support


def contrast_update(targets):
    zero = np.zeros(len(t.CHANNELS), dtype=np.float32)

    def update(net, teacher, projector, opt, records, weights, scales, seed, epoch, device, mixed):
        count = t.CONFIG["windows_per_clip"]
        audio, truth, affect = t.windows(records, count, device, seed, epoch)
        keys = [(r["speaker"], r["visual_label"]) for r in records]
        goal = torch.from_numpy(np.stack([targets.get(key, zero) for key in keys])).to(device).repeat_interleave(count, 0)
        mask = torch.tensor([key in targets for key in keys], device=device).repeat_interleave(count)
        neutral = torch.from_numpy(t.VECTORS["neutral"]).to(device).expand(len(audio), -1)
        sample_weights = torch.tensor([weights[key[1]] for key in keys], device=device).repeat_interleave(count)
        denom = sample_weights.sum()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for first in range(0, len(audio), 32):
            s = slice(first, first + 32)
            with torch.no_grad():
                base = t.decompose(teacher, audio[s], affect[s], mixed)
            out = t.decompose(net, audio[s], affect[s], mixed)
            pred = projector(out["m_total"], out["tmj"])
            face = F.smooth_l1_loss(pred, truth[s], beta=.06, reduction="none").mean(1)
            drift = (out["m_vol"][..., t.fit.MUSCLES] - base["m_vol"][..., t.fit.MUSCLES]).square().mean((1, 2))
            protected = ((t.protected(out) - t.protected(base)) / scales).square().mean((1, 2))
            loss = ((face + t.CONFIG["drift"] * drift + t.CONFIG["protected"] * protected) * sample_weights[s]).sum()
            eligible = mask[s]
            if eligible.any():
                counter = t.decompose(net, audio[s][eligible], neutral[s][eligible], mixed)
                same_audio_neutral = projector(counter["m_total"], counter["tmj"])
                difference = pred[eligible] - same_audio_neutral
                error = F.smooth_l1_loss(difference, goal[s][eligible], beta=.06, reduction="none").mean(1)
                loss = loss + LAMBDA * (error * sample_weights[s][eligible]).sum()
            loss = loss / denom
            if not torch.isfinite(loss):
                raise ValueError("Non-finite contrast training loss")
            loss.backward()
            total_loss += loss.item()
        missing = [name for name, p in net.named_parameters() if p.requires_grad and p.grad is None]
        if missing:
            raise ValueError("Disconnected gradient: " + ", ".join(missing))
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .6, error_if_nonfinite=True)
        opt.step()
        return total_loss, float(norm)

    return update


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir(parents=True, exist_ok=True)
    lock = (SCRATCH / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (STAGE / "trained.json").is_file():
        return
    hardware = torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    device = torch.device("cuda")
    source_hash = bootstrap.digest(Path(__file__))
    plan = {"train_clips": 11640, "dev_clips": 598, "seeds": list(SEEDS), "full_parameters": 17070343,
            "epochs": EPOCHS, "steps_per_epoch": 364, "contrast_weight": LAMBDA,
            "matched_target": "training actor+label clip mean minus same actor neutral clip mean; equal-weight clips",
            "repeated_control": "8173 on L4; if largest absolute difference in its 12-epoch dev curve exceeds 0.002, repeat both other controls on L4",
            "gate": "mean paired best validation skill gain >=0.002 and at least 2/3 positive; provisionally advance fixed seed 8173 only if it responds to conditions and its mean three-region adjacent-speed MAE is within 5% of its matched control",
            "test_access": "no test evaluation; prior test was inspected before this experiment",
            "source_sha256": source_hash, "original_trainer_sha256": bootstrap.digest(Path(t.__file__))}
    plan_path = STAGE / "plan.json"
    if plan_path.exists() and t.read_json(plan_path) != plan:
        raise ValueError("Existing preregistration differs")
    t.write_json(plan_path, plan)
    t.write_json(STAGE / "queue.json", {"state": "restoring", "gpu": hardware, "updated": time.time()})
    with (SCRATCH / "restore.lock").open("a") as prep:
        fcntl.flock(prep, fcntl.LOCK_EX)
        rows, qc_hash = t.restore_tracks()
    train = [r for r in rows if r["role"] == "train_full"]
    dev = [r for r in rows if r["role"] == "dev_select"]
    if (len(train), len(dev)) != (plan["train_clips"], plan["dev_clips"]):
        raise ValueError("Frozen split counts changed")
    for key in ("speaker", "group", "script_sha256"):
        if {r[key] for r in train if r[key]} & {r[key] for r in dev if r[key]}:
            raise ValueError("Split overlap: " + key)
    locked = t.read_json(ROOT / "training/locked-selection.json")
    if qc_hash != locked["qc_sha256"]:
        raise ValueError("QC manifest differs from first round")
    t.write_json(STAGE / "queue.json", {"state": "preparing_training_targets", "gpu": hardware, "updated": time.time()})
    targets, support = actor_targets(train)
    t.write_json(STAGE / "target-support.json", support)
    ck = torch.load(t.fit.BASE, map_location="cpu", weights_only=True)
    teacher = t.fit.load_model(ck).to(device).requires_grad_(False).eval()
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).requires_grad_(False).eval()
    scales = t.protection_scale(teacher, train, device, False)
    original_config = dict(t.CONFIG)
    steps = math.ceil(len(train) / original_config["batch_clips"])
    ids = {r["id"] for r in train}
    histories = {}
    for seed in SEEDS:
        folder = ROOT / "training" / f"full-full-{seed}"
        result = t.read_json(folder / "complete.json")
        if (result["epochs"], result["steps"], result["trainable"]) != (EPOCHS, EPOCHS * steps, plan["full_parameters"]):
            raise ValueError("Incomparable historical control")
        histories[seed] = t.read_json(folder / "history.json")

    outcomes = {}
    def run(arm, seed):
        t.RUN = STAGE / arm
        t.OUTPUT = t.RUN / "trials"
        t.CONFIG = dict(original_config, min_epochs=EPOCHS, max_epochs=EPOCHS, objective=arm, round2_sha256=source_hash)
        t.update = contrast_update(targets) if arm == "contrast" else ORIGINAL_UPDATE
        t.write_json(STAGE / "queue.json", {"state": "training", "arm": arm, "seed": seed, "gpu": hardware,
                                          "completed": sorted(outcomes), "updated": time.time()})
        result = t.training_trial("full", seed, "full", train, dev, steps, qc_hash, ck, teacher, projector, scales, device, False)
        folder = t.OUTPUT / result["folder"]
        if (result["epochs"], result["steps"], result["trainable"]) != (EPOCHS, steps * EPOCHS, plan["full_parameters"]):
            raise ValueError("Incomplete training budget")
        for epoch in range(1, EPOCHS + 1):
            path = f"epoch-{epoch:02d}-ids.json"
            coverage = t.read_json(folder / path)
            original = t.read_json(ROOT / "training" / result["folder"] / path)
            if coverage != original or len(coverage) != len(ids) or set(coverage) != ids:
                raise ValueError("Unmatched epoch sampling: " + path)
        if bootstrap.digest(folder / result["best"]["file"]) != result["best"]["sha256"]:
            raise IOError("Best checkpoint checksum mismatch")
        outcomes[f"{arm}-{seed}"] = result
        return t.read_json(folder / "history.json")

    run("contrast", SEEDS[0])
    repeated = run("original", SEEDS[0])
    replay_delta = max(abs(a["dev"]["contrast_skill"] - b["dev"]["contrast_skill"])
                       for a, b in zip(repeated, histories[SEEDS[0]]))
    for seed in SEEDS[1:]:
        run("contrast", seed)
        if replay_delta > GAIN:
            run("original", seed)
    pairs = []
    for seed in SEEDS:
        new = outcomes[f"contrast-{seed}"]
        control = outcomes.get(f"original-{seed}")
        prior = histories[seed]
        control_curve = (t.read_json(STAGE / "original/trials" / control["folder"] / "history.json")
                         if control else prior)
        new_curve = t.read_json(STAGE / "contrast/trials" / new["folder"] / "history.json")
        baseline = max(e["dev"]["contrast_skill"] for e in control_curve)
        pairs.append({"seed": seed, "original_device": hardware if control else "T4",
                      "original_best": baseline, "contrast_best": new["best"]["score"],
                      "paired_gain": new["best"]["score"] - baseline, "best_epoch": new["best"]["epoch"],
                      "at_epoch_12": {k: curve[-1]["dev"]["contrast_skill"]
                                      for k, curve in (("original", control_curve), ("contrast", new_curve))}})
    mean_gain = float(np.mean([x["paired_gain"] for x in pairs]))
    receipt = {"gpu": hardware, "qc_sha256": qc_hash, "pairs": pairs, "mean_gain": mean_gain,
               "score_gate": mean_gain >= GAIN and sum(x["paired_gain"] > 0 for x in pairs) >= 2,
               "control_curve_max_delta": replay_delta, "trials": outcomes, "finished": time.time()}
    t.write_json(STAGE / "trained.json", receipt)
    t.write_json(STAGE / "queue.json", {"state": "trained", "completed": sorted(outcomes), "updated": time.time()})
    print(json.dumps(pairs), flush=True)


if __name__ == "__main__":
    main()
