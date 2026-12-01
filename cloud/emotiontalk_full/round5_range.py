"""Explore the local anger-eye response at larger inputs on the four calibration-fitting voices."""

import json
from pathlib import Path
import sys

import numpy as np

from round5_calibration import Driver, GROUPS, MANIFEST, PUBLISHED, save, sha


def main(root):
    experiment = json.loads((root / "round5-driver-response.json").read_bytes())
    voices = root / "driver-calibration/voices"
    if sha(voices / "voices.json") != MANIFEST or list(GROUPS) != experiment["groups"]:
        raise ValueError("Different calibration input")
    fit = [r for r in json.loads((voices / "voices.json").read_bytes())["voices"] if r["role"] == "fit"]
    if len(fit) != 4:
        raise ValueError("Expected four fitting speakers")
    runner = Driver(root, None)
    if sha(runner.model) != PUBLISHED:
        raise ValueError("Baseline model changed")
    rows = []
    cache = root / "driver-calibration/runs"
    for voice in fit:
        for label in ("neutral","anger"):
            def previous(i):
                rec = json.loads((cache / f"{voice['source_id']}-{label}-{i:02d}.json").read_bytes())
                if rec["signature"] != experiment["signature"]:
                    raise ValueError("Perturbation reference changed")
                return rec["observation"]
            reference = previous(0)
            for amount in (.05,.10,.20,.35):
                change = np.array([0., amount, 0., 0.])
                obs = previous(3) if amount == .05 else runner.measure(voices, voice, label, change)
                if obs["voiced_frames"] != reference["voiced_frames"]:
                    raise ValueError("Mismatched voiced samples")
                rows.append(dict(speaker=voice["speaker"], label=label, requested=amount, applied=obs["raw_delta"][1],
                                 final_delta=obs["final"][1]-reference["final"][1]))
    means = {}
    for label in ("neutral", "anger"):
        means[label] = []
        for amount in (.05,.10,.20,.35):
            block = [r for r in rows if r["label"] == label and r["requested"] == amount]
            means[label].append(dict(requested=amount, applied=np.mean([r["applied"] for r in block]),
                                     final_delta=np.mean([r["final_delta"] for r in block])))
    save(root / "driver-range-exploration.json", dict(calibration_sha256=sha(root / "round5-driver-response.json"),
         design="post-hoc range diagnostic on the four fit speakers only; no weight fitting or selection",
         existing_runs=8, additional_replays=24, means=means, observations=rows))
    print(json.dumps(means), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
