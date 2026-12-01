"""Measure how well real face and audio tracks predict the official visual labels."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from bootstrap import LOCAL, MANIFEST_SHA, ROOT, RUN, digest

sys.path.insert(0, str(ROOT))
from runtime.rig import FACE
from training.v10_capture_affect.data import LABELS, REGIONS


def summarize(truth, prediction):
    matrix = confusion_matrix(truth, prediction, labels=LABELS)
    counts = matrix.sum(axis=1)
    hits = matrix.diagonal()
    recall = [int(hit) / int(count) if count else None for hit, count in zip(hits, counts)]
    observed = [value for value in recall if value is not None]
    return {
        "clips": int(counts.sum()),
        "macro_recall": float(np.mean(observed)) if observed else None,
        "accuracy": float(hits.sum() / counts.sum()) if counts.sum() else None,
        "confusion_true_rows": matrix.tolist(),
        "recall": dict(zip(LABELS, recall)),
    }


def descriptors(rows):
    face_indices = [i for i, name in enumerate(FACE) if name.startswith(REGIONS)]
    face, audio = [], []
    for row in rows:
        path = LOCAL / "tracks" / (row["id"] + ".npz")
        with np.load(path, allow_pickle=False) as track:
            voiced = np.flatnonzero(track["speech"])
            usable = voiced[voiced >= 32]
            if len(usable) < 12:
                raise ValueError("Missing eligible voiced frames in " + row["id"])
            frames = usable[np.linspace(0, len(usable) - 1, 48, dtype=int)]
            movements = track["face"][frames][:, face_indices]
            sound = track["audio"][frames]
            face.append(np.r_[movements.mean(0), movements.std(0)])
            audio.append(np.r_[sound.mean(0), sound.std(0)])
    return np.stack(face), np.stack(audio)


def main():
    output = RUN / "training"
    manifest = LOCAL / "full.csv"
    qc_file = RUN / "prepared.json"
    qc = json.loads(qc_file.read_text())
    lock = json.loads((output / "locked-selection.json").read_text())
    if digest(manifest) != MANIFEST_SHA or digest(qc_file) != lock["qc_sha256"]:
        raise ValueError("Data differ from the locked model evaluation")
    accepted = {r["id"] for r in qc["records"] if not r.get("reason")}
    roles = ("train_full", "dev_select", "test_primary")
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["id"] in accepted and r["role"] in roles]
    role = np.array([r["role"] for r in rows])
    truth = np.array([r["visual_label"] for r in rows])
    agree = np.array([r["labels_agree"] == "1" for r in rows])
    speaker = np.array([r["speaker"] for r in rows])
    counts = {key: int((role == key).sum()) for key in roles}
    if any(counts[key] != qc["accepted"][key] for key in roles):
        raise ValueError("Incomplete eligible split")
    train = role == "train_full"
    face, audio = descriptors(rows)
    report = {
        "splits": counts, "labels": list(LABELS), "manifest_sha256": MANIFEST_SHA,
        "code_sha256": digest(Path(__file__)), "sklearn": sklearn.__version__,
        "features": "Mean and standard deviation over 48 sampled voiced frames after frame 31",
        "scaling": "Training-set mean and standard deviation with a 0.005 lower bound",
        "models": {},
    }
    for name, values in (("face_centroid", face), ("face_linear", face),
                         ("audio_linear", audio), ("face_audio_linear", np.c_[face, audio])):
        standardized = (values - values[train].mean(0)) / values[train].std(0).clip(0.005)
        if not np.isfinite(standardized).all():
            raise ValueError("Non-finite descriptors")
        if name == "face_centroid":
            centers = np.stack([standardized[train & (truth == label)].mean(0) for label in LABELS])
            predicted = np.asarray(LABELS)[((standardized[:, None] - centers) ** 2).mean(2).argmin(1)]
            result = {"model": "nearest training class centroid"}
        else:
            classifier = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs",
                                            max_iter=500, tol=0.001, random_state=8173)
            classifier.fit(standardized[train], truth[train])
            predicted = classifier.predict(standardized)
            result = {"model": "class-balanced logistic regression", "C": 1.0,
                      "iterations": classifier.n_iter_.tolist(), "max_iter": classifier.max_iter}
        for partition in roles[1:]:
            part = role == partition
            subsets = {"all": part, "labels_agree": part & agree, "labels_differ": part & ~agree}
            subsets.update({f"speaker_{person}": part & (speaker == person) for person in sorted(set(speaker[part]))})
            result[partition] = {key: summarize(truth[mask], predicted[mask]) for key, mask in subsets.items()}
        report["models"][name] = result
    dest = output / "real-video-labels.json"
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(dest)
    print({k: v["test_primary"]["all"]["macro_recall"] for k, v in report["models"].items()}, flush=True)


if __name__ == "__main__":
    main()
