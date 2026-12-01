"""Compare the two fixed-seed third-round trials on the same within-clip timing control as round two."""

from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

import bootstrap
import round2_evaluate as review
from round2_temporal_diagnostic import aggregate, values
import round3_supervised as trial
import trainer as t


@torch.inference_mode()
def main():
    stage = trial.STAGE
    selection = t.read_json(stage / "result.json")
    reference = t.read_json(review.STAGE / "postselection-temporal.json")
    if (stage / "postselection-temporal.json").is_file():
        return
    quality = t.read_json(bootstrap.RUN / "prepared.json")
    keep = {row["id"] for row in quality["records"] if row["role"] == "dev_select" and not row.get("reason")}
    with (bootstrap.LOCAL / "full.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = sorted((row for row in csv.DictReader(stream) if row["id"] in keep), key=lambda row: row["id"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).eval()
    regions = {name: [i for i, ch in enumerate(t.CHANNELS) if t.FACE[ch].startswith(prefix)] for name, prefix in review.REGIONS.items()}
    output, checkpoints = {}, {}
    for arm in trial.ARMS:
        recorded = next(row for row in selection["evaluations"][arm] if row["seed"] == 8173)
        folder = stage / arm / "trials/full-full-8173"
        model, best = trial.best_net(folder, arm + "-time-8173", device)
        if best != recorded["selected"]["candidate"]:
            raise ValueError("The diagnostic must use the checkpoint selected by the registered experiment")
        checkpoints[arm] = best
        groups = defaultdict(list)
        identity = hashlib.sha256()
        pairs = clips = 0
        for row in records:
            audio, face, valid = t.track(row["id"])
            adjacent = valid[1:][np.diff(valid) == 1]
            if len(adjacent) < 6:
                continue
            ix = adjacent[np.linspace(0, len(adjacent) - 1, min(24, len(adjacent)), dtype=int)]
            identity.update(row["id"].encode() + b"\0" + ix.astype("<i4").tobytes())
            observed = 30 * (face[ix] - face[ix - 1])
            both = np.stack((ix - 1, ix), axis=1).reshape(-1)
            speech = torch.from_numpy(audio[both[:, None] + np.arange(-32, 1)]).to(device)
            affect = torch.from_numpy(t.VECTORS[row["visual_label"]]).to(device).expand(len(speech), -1)
            predicted = review.predict(model, projector, speech, affect)
            velocity = 30 * (predicted[1::2] - predicted[::2])
            rotated = np.roll(velocity, len(ix) // 2, axis=0)
            for name, estimate in (("aligned", velocity), ("rotated", rotated)):
                for region, channels in regions.items():
                    groups[name, region].append((row["visual_label"], row["speaker"], values(observed[:, channels], estimate[:, channels])))
            clips += 1
            pairs += len(ix)
        if (identity.hexdigest(), clips, pairs) != (reference["pairs_sha256"], reference["clips"], reference["pairs"]):
            raise ValueError("The sampled clips and times differ from the second-round reference")
        output[arm] = {}
        for name in ("aligned", "rotated"):
            parts = {region: aggregate(groups[name, region]) for region in regions}
            output[arm][name] = dict(regions=parts, mean_correlation=float(np.mean([x["correlation"] for x in parts.values()])),
                                     mean_skill_over_zero=float(np.mean([x["skill_over_zero_velocity"] for x in parts.values()])))
        del model
    t.write_json(stage / "postselection-temporal.json", dict(scores=output, second_round_scores=reference["scores"],
        clips=reference["clips"], pairs=reference["pairs"], fps=reference["fps"], pairs_sha256=reference["pairs_sha256"], checkpoints=checkpoints,
        selection_sha256=bootstrap.digest(stage / "result.json"), reference_sha256=bootstrap.digest(review.STAGE / "postselection-temporal.json"),
        code_sha256=bootstrap.digest(Path(__file__)), seed=8173, finished=time.time(),
        scope="Descriptive same-development comparison of timing; does not alter selection, export, or production decisions."))


if __name__ == "__main__":
    main()
