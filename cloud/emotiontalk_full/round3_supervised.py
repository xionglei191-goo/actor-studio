"""Compare annotation weighting and adjacent-frame supervision in matched full-data V10 trials."""

from collections import Counter, defaultdict
import fcntl
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import bootstrap
import round2_contrast as prior
import round2_evaluate as assessment
import trainer as t


ROOT = bootstrap.RUN
STAGE = ROOT / "round3-supervised"
LOCAL = bootstrap.LOCAL / "round3"
ARMS = ("agreement", "velocity")
EPOCHS, SEEDS = 12, (8173, 8174, 8175)
TRAINER_CONFIG = dict(t.CONFIG)
ORIGINAL_UPDATE = t.update


def reliability(rows):
    counts = Counter()
    mass = Counter()
    result = {}
    for r in rows:
        key = (r["speaker"], r["visual_label"])
        counts[key] += 1
        if r["labels_agree"] not in ("0", "1"):
            raise ValueError("Unexpected label-agreement flag")
        mass[key] += 1. if r["labels_agree"] == "1" else .5
    for r in rows:
        key = (r["speaker"], r["visual_label"])
        result[r["id"]] = (1. if r["labels_agree"] == "1" else .5) * counts[key] / mass[key]
    check = defaultdict(float)
    for r in rows:
        check[r["speaker"], r["visual_label"]] += result[r["id"]]
    if min(result.values()) <= 0 or any(abs(check[k] - n) > 1e-6 for k, n in counts.items()):
        raise ValueError("Effective weight changed a speaker/emotion group's total mass")
    return result


def previous_windows(rows, count, seed, epoch, device):
    sounds, truths, masks, indices = [], [], [], []
    for row in rows:
        audio, face, valid = t.track(row["id"])
        rng = np.random.default_rng(t.stable_key(f"{seed}/{epoch}/{row['id']}"))
        selected = rng.choice(valid, count, replace=len(valid) < count)
        adjacent = np.isin(selected - 1, valid)
        prev = selected - adjacent.astype(int)
        sounds.append(audio[prev[:, None] + np.arange(-32, 1)])
        truths.append(face[prev])
        masks.append(adjacent)
        indices.append(selected)
    return tuple(torch.from_numpy(np.concatenate(items)).to(device) for items in (sounds, truths, masks)), indices


def objective(arm, targets, confidence):
    def update(net, teacher, projector, opt, rows, weights, scales, seed, epoch, device, mixed):
        count = t.CONFIG["windows_per_clip"]
        audio, truth, affect = t.windows(rows, count, device, seed, epoch)
        base_weight = torch.tensor([weights[r["visual_label"]] for r in rows], device=device).repeat_interleave(count)
        fit_weight = base_weight
        if arm == "agreement":
            factor = torch.tensor([confidence[r["id"]] for r in rows], device=device).repeat_interleave(count)
            fit_weight = base_weight * factor
        if arm == "velocity":
            (older_audio, older_truth, consecutive), _ = previous_windows(rows, count, seed, epoch, device)
        if targets is not None:
            zero = np.zeros(len(t.CHANNELS), dtype=np.float32)
            keys = [(r["speaker"], r["visual_label"]) for r in rows]
            goal = torch.from_numpy(np.stack([targets.get(k, zero) for k in keys])).to(device).repeat_interleave(count, 0)
            applicable = torch.tensor([k in targets for k in keys], device=device).repeat_interleave(count)
            neutral = torch.from_numpy(t.VECTORS["neutral"]).to(device).expand(len(audio), -1)
        denominator, total = base_weight.sum(), 0.
        opt.zero_grad(set_to_none=True)
        for start in range(0, len(audio), 32):
            s = slice(start, start + 32)
            with torch.no_grad():
                old = t.decompose(teacher, audio[s], affect[s], mixed)
            out = t.decompose(net, audio[s], affect[s], mixed)
            pred = projector(out["m_total"], out["tmj"])
            face = F.smooth_l1_loss(pred, truth[s], beta=.06, reduction="none").mean(1)
            drift = (out["m_vol"][..., t.fit.MUSCLES] - old["m_vol"][..., t.fit.MUSCLES]).square().mean((1, 2))
            protected = ((t.protected(out) - t.protected(old)) / scales).square().mean((1, 2))
            regularizer = t.CONFIG["drift"] * drift + t.CONFIG["protected"] * protected
            if arm == "agreement":
                loss = (face * fit_weight[s] + regularizer * base_weight[s]).sum()
            else:
                loss = ((face + t.CONFIG["drift"] * drift + t.CONFIG["protected"] * protected) * base_weight[s]).sum()
            if targets is not None and applicable[s].any():
                ix = applicable[s]
                blank = t.decompose(net, audio[s][ix], neutral[s][ix], mixed)
                difference = pred[ix] - projector(blank["m_total"], blank["tmj"])
                error = F.smooth_l1_loss(difference, goal[s][ix], beta=.06, reduction="none").mean(1)
                loss = loss + prior.LAMBDA * (error * fit_weight[s][ix]).sum()
            if arm == "velocity" and consecutive[s].any():
                # Both windows follow the deterministic control forward path.
                previous = t.decompose(net, older_audio[s], affect[s], mixed)
                previous_face = projector(previous["m_total"], previous["tmj"])
                ix = consecutive[s]
                error = F.smooth_l1_loss(30 * (pred[ix] - previous_face[ix]), 30 * (truth[s][ix] - older_truth[s][ix]),
                                         beta=.30, reduction="none").mean(1)
                loss = loss + .10 * (error * base_weight[s][ix]).sum()
            loss = loss / denominator
            if not torch.isfinite(loss):
                raise ValueError("Non-finite supervised loss")
            loss.backward()
            total += loss.item()
        if any(p.grad is None for p in net.parameters() if p.requires_grad):
            raise ValueError("Missing full-parameter gradient")
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), .6, error_if_nonfinite=True)
        opt.step()
        return total, float(grad)
    return update


def validate_implementation(train, ck, teacher, projector, scales, targets, confidence, device):
    batch = sorted(train, key=lambda r: t.stable_key("round3-check/" + r["id"]))[:8]
    count = t.CONFIG["windows_per_clip"]
    (_, previous_truth, adjacent), indices = previous_windows(batch, count, SEEDS[0], 1, device)
    _, truth, _ = t.windows(batch, count, device, SEEDS[0], 1)
    expected = np.concatenate([t.track(r["id"])[1][ix] for r, ix in zip(batch, indices)])
    if not torch.equal(truth.cpu(), torch.from_numpy(expected)) or not adjacent.any():
        raise ValueError("Training and neighbor sampler disagree")
    if not torch.isfinite(previous_truth).all():
        raise ValueError("Nonfinite adjacent frame")
    counts = Counter(r["visual_label"] for r in train)
    weights = {k: v**-.5 for k, v in counts.items()}
    ref = prior.contrast_update(targets) if targets is not None else ORIGINAL_UPDATE
    models, losses = [], []
    for func in (ref, objective("unchanged", targets, confidence)):
        torch.manual_seed(SEEDS[0])
        model, opt = t.make_arm(ck, "full", device)
        if any(block.training for block in model.blocks) or model.gru.dropout:
            raise ValueError("Paired training requires the deterministic control forward path")
        losses.append(func(model, teacher, projector, opt, batch, weights, scales, SEEDS[0], 1, device, False)[0])
        models.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        del model, opt
    delta = max(float((v.to(torch.float64)-models[1][k].to(torch.float64)).abs().max()) for k, v in models[0].items())
    if delta > 3e-6 or abs(losses[0] - losses[1]) > 2e-6:
        raise ValueError(f"Unmodified objective cannot reproduce the baseline: parameter delta={delta}, losses={losses}")
    return {"one_step_parameter_max_delta": delta, "one_step_losses": losses, "checked_windows": len(truth),
            "adjacent_windows": int(adjacent.sum()), "agreement_weight_min": min(confidence.values()),
            "agreement_weight_max": max(confidence.values())}


def baseline_dir(use_contrast, seed):
    name = f"full-full-{seed}"
    if use_contrast:
        return prior.STAGE / "contrast/trials" / name
    on_l4 = prior.STAGE / "original/trials" / name
    return on_l4 if (on_l4 / "complete.json").is_file() else ROOT / "training" / name


def best_net(folder, local_name, device):
    best = t.read_json(folder / "complete.json")["best"]
    file = bootstrap.stage_file(folder / best["file"], LOCAL / (local_name + "-best.pt"), best["sha256"])
    return t.fit.load_model(torch.load(file, map_location="cpu", weights_only=True)).to(device).eval(), best


def span(model):
    return float(np.mean([abs(r["model_speed"] - r["reference_speed"]) for r in model["regions"].values()]))


def assess(arm, seed, folder, baseline, dev, projector, device):
    file = folder / "paired-evaluation.json"
    if file.is_file():
        return t.read_json(file)
    nets, fixed = {}, {}
    for name, path in (("baseline", baseline), ("candidate", folder)):
        nets[name], fixed[name] = best_net(path, f"{arm}-{seed}-{name}", device)
    cond = assessment.conditions(nets["candidate"], projector, dev, device)
    score = cond["correct"]["contrast_skill"]
    if abs(score - fixed["candidate"]["score"]) > 5e-5:
        raise ValueError("Cannot reproduce the selected candidate on the 598 development clips")
    move = assessment.speeds(nets, projector, dev, device)
    a, b = (move["models"][k] for k in ("baseline", "candidate"))
    speed_gain = 1 - b["macro_velocity_mae"] / a["macro_velocity_mae"]
    skill_gain = score - fixed["baseline"]["score"]
    gap_delta = span(b) - span(a)
    responds = score > max(cond[k]["contrast_skill"] for k in ("neutral", "shuffled"))
    numeric = skill_gain >= .002 and speed_gain >= -.05 if arm == "agreement" else speed_gain >= .02 and skill_gain >= -.002 and gap_delta <= 0
    result = dict(seed=seed, arm=arm, selected=fixed, paired_skill_gain=skill_gain, relative_velocity_error_reduction=speed_gain,
                  amplitude_gap_change=gap_delta, conditions_pass=responds, single_seed_gate=bool(responds and numeric),
                  conditions=cond, movement=move)
    t.write_json(file, result)
    return result


def full_trial(arm, seed, train, dev, qc, ck, teacher, projector, scales, device, targets, confidence, source_sha):
    t.RUN = STAGE / arm
    t.OUTPUT = t.RUN / "trials"
    t.CONFIG = dict(TRAINER_CONFIG, min_epochs=EPOCHS, max_epochs=EPOCHS, objective=arm, round3_sha256=source_sha,
                    baseline="contrast" if targets is not None else "original")
    trial_name = f"full-full-{seed}"
    folder = t.OUTPUT / trial_name
    t.update = objective(arm, targets, confidence)
    try:
        learned = t.training_trial("full", seed, "full", train, dev, math.ceil(len(train)/t.CONFIG["batch_clips"]),
                                   qc, ck, teacher, projector, scales, device, False)
    finally:
        t.update = ORIGINAL_UPDATE
    ids = {r["id"] for r in train}
    if (learned["steps"], learned["epochs"], learned["trainable"]) != (4368, 12, 17070343):
        raise ValueError("Incomplete trial or parameter set")
    for epoch in range(1, EPOCHS+1):
        name = f"epoch-{epoch:02d}-ids.json"
        order = t.read_json(folder / name)
        if len(order) != len(ids) or set(order) != ids or order != t.read_json(ROOT / "training" / trial_name / name):
            raise ValueError("Coverage or order differs from the paired full-data control")
    return folder


def qualified(arm, rows):
    if len(rows) != 3 or not all(r["conditions_pass"] for r in rows):
        return False
    skill = np.array([r["paired_skill_gain"] for r in rows])
    speed = np.array([r["relative_velocity_error_reduction"] for r in rows])
    amplitude = np.mean([r["amplitude_gap_change"] for r in rows])
    if arm == "agreement":
        return bool(skill.mean() >= .002 and (skill > 0).sum() >= 2 and speed.mean() >= -.05)
    return bool(speed.mean() >= .02 and (speed > 0).sum() >= 2 and skill.mean() >= -.002 and amplitude <= 0)


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    lock = (LOCAL / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (STAGE / "result.json").is_file():
        return
    closed = t.read_json(prior.STAGE / "batch-complete.json")
    if closed.get("silent_ratings") != 168 or not closed.get("audio_review_finished") or not closed.get("phonetics_finished"):
        raise ValueError("Second round is still in progress")
    previous = t.read_json(prior.STAGE / "evaluation.json")
    if closed["evaluation_sha256"] != bootstrap.digest(prior.STAGE / "evaluation.json"):
        raise ValueError("Second-round evaluation changed after closure")
    sha = bootstrap.digest(Path(__file__))
    use_contrast = previous["advance_to_blind_review"]
    signature = {"source_sha256": sha, "round2_evaluation": closed["evaluation_sha256"],
                 "baseline": "contrast" if use_contrast else "original",
                 "trainer_sha256": bootstrap.digest(Path(t.__file__)), "review_code_sha256": bootstrap.digest(Path(assessment.__file__)),
                 "arms": list(ARMS), "seeds": list(SEEDS), "epochs": EPOCHS, "parameters": 17070343, "agreement_disputed": .5,
                 "velocity_weight": .10, "velocity_beta": .30}
    plan = STAGE / "plan.json"
    if plan.is_file() and t.read_json(plan) != signature:
        raise ValueError("Conflicting prior third-round release")
    t.write_json(plan, signature)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    t.RUN = ROOT
    rows, qc = t.restore_tracks()
    train = [r for r in rows if r["role"] == "train_full"]
    dev = [r for r in rows if r["role"] == "dev_select"]
    if (len(train), len(dev), qc) != (11640, 598, t.read_json(ROOT / "training/locked-selection.json")["qc_sha256"]):
        raise ValueError("Frozen data or coverage changed")
    for key in ("speaker", "group", "script_sha256"):
        if {r[key] for r in train if r[key]} & {r[key] for r in dev if r[key]}:
            raise ValueError("Train/dev overlap in " + key)
    targets = prior.actor_targets(train)[0] if use_contrast else None
    confidence = reliability(train)
    ck = torch.load(t.fit.BASE, map_location="cpu", weights_only=True)
    teacher = t.fit.load_model(ck).to(device).eval().requires_grad_(False)
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).eval().requires_grad_(False)
    scales = t.protection_scale(teacher, train, device, False)
    t.write_json(STAGE / "implementation-check.json", validate_implementation(train, ck, teacher, projector, scales, targets, confidence, device))
    results = {a: [] for a in ARMS}
    def signal(state, arm, seed):
        t.write_json(STAGE / "queue.json", dict(state=state, arm=arm, seed=seed, gpu=torch.cuda.get_device_name(),
                     completed=[f"{k}-{r['seed']}" for k, items in results.items() for r in items], updated=time.time()))
    for seed in SEEDS:
        for arm in ARMS:
            if seed != SEEDS[0] and not results[arm][0]["single_seed_gate"]:
                continue
            signal("training", arm, seed)
            folder = full_trial(arm, seed, train, dev, qc, ck, teacher, projector, scales, device, targets, confidence, sha)
            signal("paired_validation", arm, seed)
            results[arm].append(assess(arm, seed, folder, baseline_dir(use_contrast, seed), dev, projector, device))
    passing = [arm for arm in ARMS if qualified(arm, results[arm])]
    selected = None
    if passing:
        avg = {a: np.mean([r["selected"]["candidate"]["score"] for r in results[a]]) for a in passing}
        tied = [a for a in passing if max(avg.values()) - avg[a] < .002]
        selected = min(tied, key=lambda a: np.mean([r["movement"]["models"]["candidate"]["macro_velocity_mae"] for r in results[a]]))
    result = dict(baseline=signature["baseline"], passing=passing, selected=selected, qc_sha256=qc,
                  evaluations={a: [{k:r[k] for k in ("seed","paired_skill_gain","relative_velocity_error_reduction",
                                    "amplitude_gap_change","conditions_pass","single_seed_gate","selected")} for r in res]
                               for a, res in results.items()}, finished=time.time())
    if selected:
        folder = STAGE / selected / "trials" / f"full-full-{SEEDS[0]}"
        net, _ = best_net(folder, "selected", torch.device("cpu"))
        result["export"] = t.export_checked(net, ck, STAGE / "candidate", "full")
    t.write_json(STAGE / "result.json", result)
    signal("complete", selected, None)


if __name__ == "__main__":
    main()
