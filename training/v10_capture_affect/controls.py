"""Score the same recorded frames with a face held at the training-set mean throughout the line."""

from collections import defaultdict

import numpy as np
import torch

from runtime.rig import FACE
from training.v10_capture_affect.data import CACHE, LABELS, REPORT, read, write
from training.v10_capture_affect.fit import aggregate


def check():
    rows = read(REPORT / "prepared.json")
    fields = [FACE.index(n) for n in read(REPORT / "fit.json")["channels"]]
    truth, ids = [], []
    descriptors = []
    by_person_label = defaultdict(list)
    for i, row in enumerate(rows):
        with np.load(CACHE / "prepared" / row["file"]) as rec:
            options = np.flatnonzero(rec["speech"] & (np.arange(len(rec["speech"])) >= 32))
            sample = options[np.linspace(0, len(options) - 1, 48, dtype=int)]
            values = rec["face"][sample][:, fields]
        truth.extend(values)
        ids.extend([i] * len(sample))
        descriptors.append(np.r_[values.mean(0), values.std(0)])
        if row["part"] == "train":
            by_person_label[row["label"], row["speaker"]].append(values.mean(0))
    by_label = defaultdict(list)
    for (label, person), records in by_person_label.items():
        by_label[label].append(np.mean(records, axis=0))
    constant = np.mean([np.mean(actors, axis=0) for actors in by_label.values()], axis=0)
    truth = np.asarray(truth)
    data = dict(truth=torch.from_numpy(truth), record=torch.tensor(ids))
    face = np.broadcast_to(constant, truth.shape)
    result = {part: aggregate(rows, data, face, part) for part in ("dev", "test")}
    write(
        REPORT / "constant-face.json",
        dict(
            method="fixed mean, equal classes, actors, recordings using fit partition only",
            face=constant.tolist(),
            **result,
        ),
    )
    # Can capture features alone retrieve the performed label on an unfamiliar actor and script?
    # Use one vector per recording. The probe never receives speaker ID, audio, text, or a target vector.
    x = np.stack(descriptors)
    fit = np.array([r["part"] == "train" for r in rows])
    labels = np.array([r["label"] for r in rows])
    normalized = (x - x[fit].mean(0)) / x[fit].std(0).clip(0.005)
    centroids = np.stack([normalized[fit & (labels == k)].mean(0) for k in LABELS])
    predicted = np.asarray(LABELS)[((normalized[:, None] - centroids[None]) ** 2).mean(2).argmin(1)]
    measurements = {}
    for group in ("dev", "test"):
        mask = np.array([r["part"] == group for r in rows])
        confusion = [[int(np.sum(mask & (labels == a) & (predicted == b))) for b in LABELS] for a in LABELS]
        recalls = [float(np.diag(confusion)[i] / sum(row)) for i, row in enumerate(confusion) if sum(row)]
        measurements[group] = dict(
            clips=int(mask.sum()),
            correct=int(np.sum(mask & (predicted == labels))),
            macro_recall=float(np.mean(recalls)),
            neutral_only_correct=int(np.sum(mask & (labels == "neutral"))),
            confusion=confusion,
        )
    write(
        REPORT / "capture-readout.json",
        dict(
            labels=LABELS,
            method="train-only standardized nearest centroid; 19 channel means and standard deviations per take",
            **measurements,
        ),
    )
    print([(part, result[part]["macro_mae"], result[part]["contrast_mae"]) for part in result])


if __name__ == "__main__":
    check()
