"""Compare face-directed and averted dwell durations with entirely held-out dyads."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from runtime.speaking_gaze import SpeakingGaze, recall_timing
from runtime.speaking_intent import primary_choices
from training.fit_recall_gaze import corpus, partition


def simulate(calibration, fps=30, seeds=48, seconds=65.0):
    affect = primary_choices()["neutral"]["affect"]
    dwells = defaultdict(list)
    for seed in range(seeds):
        gaze = SpeakingGaze()
        gaze.recall_durations = calibration
        current, since = None, 0.0
        for i in range(round(fps * seconds)):
            now = i / fps
            gaze.sample(now, affect, {"gaze_recall": True}, 0.2, seed, speech_active=True)
            region = "away" if gaze.target == "recall" else "partner"
            if region != current:
                # First and last dwells are cut by the recording boundary in both datasets.
                if since > 0.0:
                    dwells[current].append(now - since)
                current, since = region, now
    return {k: np.array(v) for k, v in dwells.items()}


def compare(part, simulated):
    out = {}
    for state in ("partner", "away"):
        by_person = defaultdict(list)
        for r in part:
            if r["kind"] == state:
                by_person[r["person"]].append(r["seconds"])
        people = {p: v for p, v in by_person.items() if len(v) >= 3}
        levels = [0.25, 0.50, 0.75]
        truth = np.array([np.quantile(v, levels) for v in people.values()])
        result = dict(
            people=list(people),
            intervals=sum(map(len, people.values())),
            human_median_quartiles_s=np.median(truth, axis=0).round(4).tolist(),
        )
        for name, driver in simulated.items():
            generated = np.quantile(driver[state], levels)
            result[name] = dict(
                quartiles_s=generated.round(4).tolist(),
                person_balanced_quartile_mae_s=float(np.mean(abs(truth - generated)).round(4)),
            )
        out[state] = result
    return out


def review(archive, model):
    rows = corpus(archive)
    training, held = partition(rows)
    predicted = {"previous": simulate(None), "current": simulate(model)}
    out = dict(
        training_pairs=sorted(training),
        testing_pairs=sorted(held),
        games={},
        training_intervals=sum(r["pair"] in training for r in rows),
    )
    for game, obs in (("20q", rows), ("headsup", corpus(archive, "headsup"))):
        heldout = [r for r in obs if r["pair"] in held]
        out["games"][game] = compare(heldout, predicted)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "model", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    calibration = recall_timing(args.model)
    if calibration is None:
        raise FileNotFoundError(args.model)
    report = review(args.archive, calibration)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["games"])
