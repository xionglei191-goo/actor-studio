"""Verify the development endpoints on the registered checkpoints and identical target frames."""

from collections import defaultdict
import csv
import fcntl
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

import bootstrap as b
import round2_evaluate as review
import round2_temporal_diagnostic as temporal
import round3_supervised as previous
import round4_objective as loss
import round4_train as run
import trainer as t


def status(phase, model):
    t.write_json(run.STAGE / "assessment-progress.json", dict(phase=phase, model=model, updated=time.time()))


def inputs(dev, count):
    for start in range(0, len(dev), 4):
        yield dev[start:start + 4], t.windows(dev[start:start + 4], count, torch.device("cuda"))


@torch.inference_mode()
def contexts(model, projector, dev, expected):
    n = t.CONFIG["eval_windows"]
    summaries = defaultdict(list)
    indices_sha = hashlib.sha256()
    for rows, (audio, truth, affect) in inputs(dev, n):
        obs = truth.cpu().numpy().reshape(len(rows), n, -1)
        for r in rows:
            valid = t.track(r["id"])[2]
            ix = valid[np.linspace(0, len(valid) - 1, n, dtype=int)]
            indices_sha.update(r["id"].encode() + b"\0" + ix.astype("<i4").tobytes())
        for k in (32, 16):
            pred = review.predict(model, projector, audio[:, -(k + 1):], affect).reshape(len(rows), n, -1)
            for r, y, p in zip(rows, obs, pred):
                summaries[str(k)].append((r, y.mean(0), p.mean(0), float(np.abs(y - p).mean())))
    scores = {k: t.aggregate(v) for k, v in summaries.items()}
    if abs(scores["32"]["contrast_skill"] - expected) > 5e-5:
        raise ValueError("Standard input failed to reproduce selected checkpoint")
    return dict(scores=scores, frame_sha256=indices_sha.hexdigest(), clips=len(dev), windows=n * len(dev))


@torch.inference_mode()
def cues(model, teacher, projector, dev):
    n = 12
    groups = defaultdict(list)
    for rows, (audio, _, _) in inputs(dev, n):
        shifts = {}
        for label in ("neutral", "anger", "sadness"):
            affect = torch.from_numpy(t.VECTORS[label]).cuda().expand(len(audio), -1)
            pred = review.predict(model, projector, audio, affect)
            feat = np.stack([pred[:, cols].mean(1) for cols in loss.CUE_COLUMNS], axis=1).reshape(len(rows), n, -1)
            if label == "neutral":
                neutral = feat
                ref = review.predict(teacher, projector, audio, affect)
                old = np.stack([ref[:, cols].mean(1) for cols in loss.CUE_COLUMNS], axis=1).reshape(len(rows), n, -1)
                shifts["neutral_absolute"] = neutral.mean(1)
                shifts["neutral_mae_from_teacher"] = np.abs(neutral - old).mean(1)
            else:
                shifts[label + "_minus_neutral"] = (feat - neutral).mean(1)
        for key, estimates in shifts.items():
            for r, value in zip(rows, estimates):
                groups[key, r["speaker"]].append(value)
    speakers = sorted({r["speaker"] for r in dev})
    means = {}
    for key in sorted({k for k, _ in groups}):
        balanced = np.mean([np.mean(groups[key, person], axis=0, dtype=np.float64) for person in speakers], axis=0)
        means[key] = dict(zip(loss.CUES, map(float, balanced)))
    return dict(clips=len(dev), speakers=len(speakers), windows=len(dev) * n, speaker_balanced=means)


@torch.inference_mode()
def motion(models, projector, dev):
    regions = dict(zip(("brows", "eyes", "mouth_corners"), loss.REGION_COLUMNS))
    accum, amp = defaultdict(list), defaultdict(list)
    identity = hashlib.sha256()
    clips = pairs = 0
    for row in dev:
        audio, face, valid = t.track(row["id"])
        adjacent = valid[1:][np.diff(valid) == 1]
        if len(adjacent) < 6:
            continue
        ix = adjacent[np.linspace(0, len(adjacent) - 1, min(24, len(adjacent)), dtype=int)]
        identity.update(row["id"].encode() + b"\0" + ix.astype("<i4").tobytes())
        both = np.stack((ix - 1, ix), axis=1).ravel()
        sounds = torch.from_numpy(audio[both[:, None] + np.arange(-32, 1)]).cuda()
        affect = torch.from_numpy(t.VECTORS[row["visual_label"]]).cuda().expand(len(sounds), -1)
        y = 30 * (face[ix] - face[ix - 1])
        for tag, net in models.items():
            p = review.predict(net, projector, sounds, affect)
            v = 30 * (p[1::2] - p[::2])
            for region, channels in regions.items():
                target, estimate = y[:, channels], v[:, channels]
                rms_error = abs(float(np.sqrt(np.mean(estimate**2))) - float(np.sqrt(np.mean(target**2))))
                key = (tag, region, row["visual_label"], row["speaker"])
                amp[key].append(rms_error)
                for control, val in (("aligned", estimate), ("rotated", np.roll(estimate, len(ix) // 2, axis=0))):
                    accum[tag, region, control].append((row["visual_label"], row["speaker"], temporal.values(target, val)))
        clips += 1
        pairs += len(ix)
    if identity.hexdigest() != "130f161ba2732ac60c1b73bbf6966711774820832fe2f625f55d68362c2a73b6":
        raise IOError("Temporal benchmark pairs differ from the original real trajectories")
    result = {}
    for name in models:
        group_results = {}
        for region in regions:
            by_label = defaultdict(list)
            for (model, area, label, _), values in amp.items():
                if model == name and area == region:
                    by_label[label].append(float(np.mean(values)))
            group_results[region] = {c: temporal.aggregate(accum[name, region, c]) for c in ("aligned", "rotated")}
            group_results[region]["rms_amplitude_mae"] = float(np.mean([np.mean(vs) for vs in by_label.values()]))
        result[name] = dict(regions=group_results,
            aligned_minus_rotated=float(np.mean([g["aligned"]["correlation"] - g["rotated"]["correlation"] for g in group_results.values()])),
            aligned_skill_over_zero=float(np.mean([g["aligned"]["skill_over_zero_velocity"] for g in group_results.values()])),
            rms_amplitude_mae=float(np.mean([g["rms_amplitude_mae"] for g in group_results.values()])))
    return dict(models=result, clips=clips, pairs=pairs, pairs_sha256=identity.hexdigest())


def main():
    guard = (run.LOCAL / "assess.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    final = run.STAGE / "assessment.json"
    if final.is_file():
        return
    completed = t.read_json(run.STAGE / "trained.json")
    if completed["steps"] != 17640 or b.digest(b.RUN / "prepared.json") != run.QC:
        raise ValueError("Incomplete training or wrong data")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    eligible = {r["id"] for r in t.read_json(b.RUN / "prepared.json")["records"] if r["role"] == "dev_select" and not r.get("reason")}
    with (b.LOCAL / "full.csv").open(encoding="utf-8-sig", newline="") as f:
        dev = sorted((r for r in csv.DictReader(f) if r["id"] in eligible), key=lambda r: r["id"])
    if len(dev) != 598:
        raise ValueError("Wrong development set")
    teacher = t.fit.load_model(torch.load(t.fit.BASE, map_location="cpu", weights_only=True)).cuda().eval()
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).cuda().eval()
    nets = {}
    scores, cues_by_model = {}, {}
    previous.LOCAL.mkdir(exist_ok=True, parents=True)
    baseline, stamp = previous.best_net(previous.baseline_dir(True, run.SEED), "r4-r2", torch.device("cuda"))
    for name in ("published", "round2", *run.ARMS):
        if name == "published":
            net, best = teacher, None
        elif name == "round2":
            net, best = baseline, stamp
        else:
            net, best = run.load_best(name, torch.device("cuda"))
        status("development", name)
        if name in ("published", "round2", "cue", "timing"):
            cues_by_model[name] = cues(net, teacher, projector, dev)
        if best is not None:
            scores[name] = contexts(net, projector, dev, best["score"])
        if name in ("cue", "timing"):
            nets[name] = net
    if len({v["frame_sha256"] for v in scores.values()}) != 1:
        raise ValueError("Short context comparison used different target frames")
    status("paired_timing", "cue/timing")
    dynamics = motion(nets, projector, dev)
    base, timed = (dynamics["models"][a] for a in ("cue", "timing"))
    timing_gate = timed["aligned_minus_rotated"] > max(0, base["aligned_minus_rotated"]) and timed["rms_amplitude_mae"] <= base["rms_amplitude_mae"]
    control, fresh = (scores[k]["scores"] for k in ("context-control", "context-new"))
    short_mae_gain = control["16"]["labels"]["surprise"]["contrast"] - fresh["16"]["labels"]["surprise"]["contrast"]
    long_gain = fresh["32"]["contrast_skill"] - control["32"]["contrast_skill"]
    pairs = t.read_json(run.STAGE / "pairs.json")
    result = dict(trials=completed["trials"], contexts=scores, cues=cues_by_model, temporal=dynamics, timing_gate=bool(timing_gate),
                  short_surprise_mae_reduction=short_mae_gain, short_full_skill_difference=long_gain,
                  short_gate=bool(short_mae_gain > 0 and long_gain >= -.002),
                  matching={k: pairs[k] for k in ("same_actor", "same_agreement", "shortened_to_match")},
                  program_sha256=b.digest(Path(__file__)), training_sha256=b.digest(run.STAGE / "trained.json"), finished=time.time())
    t.write_json(final, result)
    status("complete", None)


if __name__ == "__main__":
    main()
