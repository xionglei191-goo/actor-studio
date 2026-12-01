"""Compare emitted onset/offset decisions against disjoint real motion captures."""
import argparse
import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
import soundfile as sf
import torch

from runtime.features import offline
from runtime.reaction_control import ReactionController, load_decoder
from runtime.reaction_spec import CONTEXT, STRIDE, energy_voice
from runtime.reaction_timing import ListeningClock, TIMING_PATH
from training.prepare_reactions import paired_features
from training.train_listener_timing import BASE_MODEL, CACHE, EVIDENCE, PREPARED, WORK, fit, read_tracks
from training.train_reactions import write_json

SEEDS = (23, 47, 89)
TOLERANCE = 6  # +/-200 ms, one reference can match only one prediction.


@torch.inference_mode()
def prefix_outputs(model, x):
    device = next(model.parameters()).device
    tensor = torch.from_numpy(x).to(device)
    output = []
    for end in range(min(CONTEXT-1, len(x))):
        values = model(tensor[None, :end+1])
        output.append([v[:, -1].cpu().numpy() for v in values])
    indices = torch.arange(CONTEXT-1, len(tensor), device=device)[:, None] + torch.arange(
        1-CONTEXT, 1, device=device)
    for batch in indices.split(32):
        if len(batch):
            output.append([v[:, -1].cpu().numpy() for v in model(tensor[batch])])
    pose, logits, duration, spread = [np.concatenate(v) for v in zip(*output)]
    return pose, 1/(1+np.exp(-logits)), duration, spread


class CachedDecoderControl(ReactionController):
    """Replay the normal controller while sharing identical causal network results across seeds."""
    def __init__(self, model, values, seed):
        super().__init__(model, seed=seed)
        self.values = values

    def predict(self):
        self.apply_proposal(*(v[self.ticks // STRIDE] for v in self.values))


def baseline(part, tracks):
    manifest = json.loads((PREPARED / "manifest.json").read_bytes())
    model = load_decoder("small")
    result = {}
    for row in manifest["records"]:
        if row["split"] != part:
            continue
        waves = [sf.read(CACHE/"wav"/f"{row['day']}_{actor}_{row['scenario']}.wav", dtype="float32")
                 for actor in row["actors"]]
        features = [offline(w, rate) for w, rate in waves]
        with np.load(PREPARED / row["file"]) as z:
            words = [json.loads(str(z[f"words{i}"])) for i in (0, 1)]
        cues = [{v["frame"]:v["affect"] for v in events} for events in words]
        for role in (0, 1):
            track = next(t for t in tracks if t.name == row["id"] and t.role == role)
            n = len(track.flags)
            partner, own = features[1-role][:n], features[role][:n]
            prefix = paired_features(partner, own, words[1-role], words[role])[::STRIDE]
            values = prefix_outputs(model, prefix)
            for seed in SEEDS:
                ctrl = CachedDecoderControl(model, values, seed)
                starts = []
                for i, (other, self_audio) in enumerate(zip(partner, own)):
                    before = ctrl.micro_events
                    ctrl.observe(other, self_audio, cues[1-role].get(i), cues[role].get(i))
                    ctrl.sample(2*i+2)
                    ctrl.sample(2*i+3)
                    if ctrl.micro_events > before and i + 1 < n:
                        starts.append([i+1, min(n, i+1+int(ctrl.hold[2]))])
                    if starts and ctrl.appraisal.self_speaking:
                        starts[-1][1] = min(starts[-1][1], i+1)
                result[f"{track.name}/{role}/{seed}"] = starts
        print(part, row["id"], flush=True)
    return result


@lru_cache(maxsize=120)
def original_voice(scene, role):
    manifest = json.loads((PREPARED / "manifest.json").read_bytes())
    row = next(r for r in manifest["records"] if r["id"] == scene)
    path = CACHE / "wav" / f"{row['day']}_{row['actors'][role]}_{row['scenario']}.wav"
    levels = offline(*sf.read(path, dtype="float32"))[:, 64]
    flags = np.empty(len(levels), bool)
    prev = False
    for i, level in enumerate(levels):
        prev = flags[i] = energy_voice(level, prev)
    return flags


def simulate(track, config, seed, anchors=()):
    clock = ListeningClock(config, seed)
    events = []
    anchor_hops = {start - 1 for start, _ in anchors}
    speaking = original_voice(track.name, track.role) if config.get("policy") == "original-onset" else track.flags[:,1]
    for i in range(len(track.flags)):
        if speaking[i]:
            clock.cancel(i)
            if events:
                events[-1][1] = min(events[-1][1], i+1)
        if i % STRIDE == 0 and i+1 < len(track.flags):
            j = i // STRIDE
            if clock.propose(i, track.features[j], track.eligible[j], i in anchor_hops):
                events.append([i+1, min(len(track.flags), clock.end+1)])
    return events


def match_onsets(reference, predicted, tolerance=TOLERANCE):
    d = np.abs(reference[:, None] - predicted[None, :])
    a, b = linear_sum_assignment(np.where(d <= tolerance, d, 100000))
    ok = d[a, b] <= tolerance
    return a[ok], b[ok]


def counts(track, predicted):
    p = np.asarray(predicted, dtype=int).reshape(-1, 2)
    ref = track.events[:, [0, 2]].astype(int)
    a, b = match_onsets(ref[:,0], p[:,0])
    quiet = track.quiet & ~track.flags[:, 1]
    unmatched = np.ones(len(p), bool)
    unmatched[b] = False
    # Verified quiet means low local motion in all 15 channels and an idle character microphone.
    return np.asarray([len(ref),len(p),len(a),quiet[p[unmatched,0]].sum(),quiet.sum(),len(quiet),
                       abs(ref[a, 0]-p[b, 0]).sum(),abs(ref[a, 1]-p[b, 1]).sum(),
                       track.flags[p[:, 0].clip(0,len(quiet)-1),1].sum()], dtype="d")


def metrics(sums):
    truth, pred, tp, false_quiet, quiet, frames, onset, offset, own = map(float, sums)
    # Subgroup counts can be fractional when averaged across the fixed replay seeds.
    def count(value):
        return int(value) if value.is_integer() else value
    return dict(reference_events=count(truth),predicted_events=count(pred),matches=count(tp),
                precision=tp/max(pred,1),recall=tp/max(truth,1),f1=2*tp/max(truth+pred,1),
                false_starts_per_min=(pred-tp)*1800/max(frames,1),
                quiet_false_starts_per_min=false_quiet*1800/max(quiet,1),
                quiet_false_starts=count(false_quiet), quiet_minutes=quiet/1800,
                onset_mae_ms=1000*onset/(30*tp) if tp else None,
                offset_mae_ms=1000*offset/(30*tp) if tp else None,
                starts_during_detected_own_speech=count(own))


@lru_cache(maxsize=1)
def actor_for_track():
    manifest = json.loads((PREPARED/"manifest.json").read_bytes())
    return {(row["id"], role):actor for row in manifest["records"] for role,actor in enumerate(row["actors"])}


def opportunity_coverage(tracks):
    """Count reference reactions for which the voice gate allowed at least one decoder slot."""
    result = {}
    actors = actor_for_track()
    for t in tracks:
        n = len(t.flags)
        peer = original_voice(t.name, 1-t.role)[:n]
        own = original_voice(t.name, t.role)[:n]
        old_slots = np.flatnonzero((peer & ~own)[::STRIDE]) * STRIDE + 1
        new_slots = np.flatnonzero(t.eligible) * STRIDE + 1
        by_actor = result.setdefault(actors[t.name,t.role], dict(reference=0, original_gate=0, duplex_gate=0))
        onsets = t.events[:,0]
        by_actor["reference"] += len(onsets)
        for label, slots in (("original_gate",old_slots), ("duplex_gate",new_slots)):
            valid = slots[slots < n]
            nearby = np.abs(onsets[:,None] - valid[None,:]) <= TOLERANCE
            by_actor[label] += int(nearby.any(axis=1).sum())
    return result


def score(tracks, config=None, saved=None, anchors=None):
    totals = []
    for seed in SEEDS:
        rows = []
        for t in tracks:
            key = f"{t.name}/{t.role}/{seed}"
            events = saved[key] if saved is not None else simulate(t, config, seed, anchors[key] if anchors else ())
            rows.append(counts(t, events))
        totals.append(np.asarray(rows))
    summed = np.sum(totals, axis=1)
    report = metrics(np.mean(summed, axis=0))
    # Integer counts in the aggregate correspond to the first fixed seed only below;
    # the mean rates use all seeds on exactly the same recordings.
    for name in ("reference_events","predicted_events","matches","quiet_false_starts","starts_during_detected_own_speech"):
        report.pop(name)
    report["per_seed"] = {str(seed):metrics(v) for seed,v in zip(SEEDS,summed)}
    mean_counts = np.mean(totals, axis=0)
    actors = actor_for_track()
    for label, keys in (("per_scene", [t.name for t in tracks]),
                        ("per_actor", [actors[t.name,t.role] for t in tracks])):
        report[label] = {key:metrics(mean_counts[np.asarray(keys) == key].sum(axis=0)) for key in sorted(set(keys))}
    return report


def evaluate(reuse=False, validation_only=False, install=False):
    torch.set_num_threads(2)
    parts = read_tracks()
    config = fit(parts["train"])
    manifest_hash = hashlib.sha256((PREPARED/"manifest.json").read_bytes()).hexdigest()
    def run_baseline(name):
        file = WORK / f"old-{name}.json"
        if reuse and file.exists():
            cache = json.loads(file.read_bytes())
            if cache["manifest"] == manifest_hash and cache["model"] == config["small_sha256"] and cache["seeds"] == list(SEEDS):
                return cache["events"]
        values = baseline(name, parts[name])
        write_json(file, dict(manifest=manifest_hash, model=config["small_sha256"], seeds=SEEDS, events=values))
        return values
    val = parts["val"]
    proposals = run_baseline("val")
    previous = score(val, saved=proposals)
    candidates = []
    for wait in (0, 8, 16):
        for gain in (0., .25, .55, .9):
            for threshold in (0., .65, .9):
                model = dict(config, gain=gain, rest_frames=7, contrast=3.,
                             wait_frames=wait, anchor_min=threshold)
                report = score(val, config=model, anchors=proposals)
                candidates.append((model,report))
    # Select on validation only. Penalize missed events through F1 and constrain false starts in still periods.
    cap = previous["quiet_false_starts_per_min"]
    allowed = [(m,r) for m,r in candidates if r["quiet_false_starts_per_min"] <= cap]
    if not allowed:
        allowed = [min(candidates, key=lambda pair: pair[1]["quiet_false_starts_per_min"])]
    chosen, validation = max(allowed, key=lambda pair: pair[1]["f1"])
    write_json(WORK / "selected.json", chosen)
    write_json(WORK / "val-operating-points.json", [
        {**{k:m[k] for k in ("gain","rest_frames","contrast","wait_frames","anchor_min")},
         **{k:r[k] for k in ("precision","recall","f1","quiet_false_starts_per_min","offset_mae_ms")}}
        for m,r in candidates])
    print("validation", "old", previous["f1"], cap, "new", validation["f1"],
          validation["quiet_false_starts_per_min"], "gain", chosen["gain"], "rest", chosen["rest_frames"], flush=True)
    if validation_only:
        return
    test = parts["test"]
    same_rate = dict(chosen, weights=np.zeros_like(chosen["weights"]).tolist(),
                     bias=float(np.log(config["train_positive_fraction"]/(1-config["train_positive_fraction"]))))
    retained = dict(chosen, policy="original-onset")
    selected_policy = "duplex" if (validation["f1"] >= previous["f1"] and
        validation["recall"] >= previous["recall"] and validation["quiet_false_starts_per_min"] <= cap) else "original-onset"
    test_proposals = run_baseline("test")
    old_test = score(test, saved=test_proposals)
    full_test = score(test, config=chosen, anchors=test_proposals)
    retained_test = score(test, config=retained, anchors=test_proposals)
    primary_test = full_test if selected_policy == "duplex" else retained_test
    accepted = (primary_test["f1"] >= old_test["f1"] and primary_test["recall"] >= old_test["recall"]
                and primary_test["quiet_false_starts_per_min"] <= old_test["quiet_false_starts_per_min"]
                and primary_test["offset_mae_ms"] < old_test["offset_mae_ms"])
    release = dict(chosen, policy=selected_policy, default=accepted)
    result = dict(source="InterAct", seeds=SEEDS, base_sha256=config["small_sha256"],
                  manifest_sha256=manifest_hash, matching_tolerance_ms=TOLERANCE*1000/30,
                  label_source="30 Hz motion capture observed onset, peak, return; automatic, not human-rated",
                  operating_point={k:chosen[k] for k in ("gain","rest_frames","contrast","wait_frames","anchor_min")},
                  aggregation="Rates pool capture time across roles and scenes. Per-scene and per-actor counts are means over fixed seeds.",
                  voice_opportunities=dict(definition="Reference onsets with an eligible voice-gated inference slot within +/-200 ms; a slot permits a proposal and does not imply a correct response.",
                                           validation=opportunity_coverage(val), test=opportunity_coverage(test)),
                  validation_selection="Maximize validation event F1 subject to baseline quiet false-start rate",
                  selected_on_validation=selected_policy, accepted_for_default=accepted,
                  validation=dict(previous=previous, duplex=validation, original_onset=score(val, config=retained, anchors=proposals)),
                  test=dict(previous=old_test, duplex=full_test, original_onset=retained_test,
                            fixed_training_prior=score(test, config=same_rate, anchors=test_proposals)))
    write_json(EVIDENCE/"listener-timing.json", result)
    write_json(WORK/"release.json", release)
    if install:
        write_json(TIMING_PATH, release)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-baseline", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--install", action="store_true", help="Install the evaluated settings beside the original weights")
    args = parser.parse_args()
    evaluate(args.reuse_baseline, args.validation_only, args.install)
