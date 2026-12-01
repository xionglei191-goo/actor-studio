"""Count real training-clip and adjacent-frame support for the registered supervised objectives."""

from collections import Counter
import csv
from pathlib import Path

import numpy as np

import bootstrap
import round3_supervised as experiment
import trainer as t


def main():
    output = bootstrap.RUN / "v10-round3-training-support.json"
    control = t.read_json(bootstrap.RUN / "round2-contrast/trained.json")
    quality = bootstrap.RUN / "prepared.json"
    if control["qc_sha256"] != bootstrap.digest(quality) or bootstrap.digest(bootstrap.LOCAL / "full.csv") != t.MANIFEST_SHA:
        raise IOError("The manifest or quality-control release differs from the trained reference")
    with (bootstrap.LOCAL / "full.csv").open(encoding="utf-8-sig", newline="") as stream:
        proposed = [row for row in csv.DictReader(stream) if row["role"] == "train_full"]
    training_qc = [row for row in t.read_json(quality)["records"] if row["role"] == "train_full"]
    eligible = {row["id"] for row in training_qc if not row.get("reason")}
    rows = [row for row in proposed if row["id"] in eligible]
    if len(proposed) != 15413 or len({r["id"] for r in proposed}) != len(proposed) or len(rows) != len(eligible) or len(rows) != 11640:
        raise ValueError("Training clip grain or cohort join failed")
    weights = experiment.reliability(rows)
    seed, count = experiment.SEEDS[0], t.CONFIG["windows_per_clip"]
    before = Counter(row["visual_label"] for row in proposed)
    clips = []
    for row in rows:
        _, _, valid = t.track(row["id"])
        adjacent = valid[1:][np.diff(valid) == 1]
        paired = 0
        for epoch in range(1, experiment.EPOCHS + 1):
            rng = np.random.default_rng(t.stable_key(f"{seed}/{epoch}/{row['id']}"))
            selected = rng.choice(valid, count, replace=len(valid) < count)
            paired += int(np.isin(selected, adjacent).sum())
        clips.append(dict(label=row["visual_label"], speaker=row["speaker"], agree=row["labels_agree"] == "1",
                          weight=weights[row["id"]], paired=paired, any_adjacent=bool(len(adjacent))))
    def summarize(records, proposed_count):
        mass = sum(r["weight"] for r in records)
        if abs(mass - len(records)) > 1e-6:
            raise ValueError("Reliability weighting changed the total mass of an emotion")
        return dict(proposed=proposed_count, eligible=len(records), speakers=len({r["speaker"] for r in records}),
                    agree=sum(r["agree"] for r in records), disputed=sum(not r["agree"] for r in records),
                    disputed_share_of_face_weight=sum(r["weight"] for r in records if not r["agree"]) / mass,
                    minimum_weight=min(r["weight"] for r in records), maximum_weight=max(r["weight"] for r in records),
                    windows=len(records) * count * experiment.EPOCHS, adjacent_windows=sum(r["paired"] for r in records),
                    clips_without_usable_neighbors=sum(not r["any_adjacent"] for r in records),
                    clips_without_sampled_neighbors=sum(r["paired"] == 0 for r in records))
    labels = {label: summarize([r for r in clips if r["label"] == label], before[label]) for label in sorted(before)}
    reasons = ("Less than one second", "Fewer than 12 usable", "Target face ambiguous", "Audio/video duration mismatch",
               "No audio stream", "Audio decode failed", "Video decode failed", "Incomplete video frame", "missing target video",
               "duplicate target video", "overlapping acoustic content")
    excluded = Counter()
    for row in training_qc:
        raw = row.get("reason")
        if raw:
            kind = next((prefix for prefix in reasons if raw.startswith(prefix)), None)
            if kind is None:
                raise ValueError("An unclassified exclusion needs inspection")
            excluded[row["label"], kind] += 1
    for label, stats in labels.items():
        stats["exclusions"] = {reason: excluded[label, reason] for reason in reasons if excluded[label, reason]}
        if sum(stats["exclusions"].values()) != stats["proposed"] - stats["eligible"]:
            raise ValueError("Exclusion reasons did not reconcile with the training cohort")
    total = summarize(clips, len(proposed))
    if total["windows"] != 698400 or total["adjacent_windows"] != sum(row["adjacent_windows"] for row in labels.values()):
        raise ValueError("Sampled-window counts did not reconcile")
    t.write_json(output, dict(all=total, by_visual_label=labels, seed=seed, epochs=experiment.EPOCHS, windows_per_clip=count,
        manifest_sha256=t.MANIFEST_SHA, qc_sha256=control["qc_sha256"], support_code_sha256=bootstrap.digest(Path(__file__)),
        training_code_sha256=bootstrap.digest(Path(experiment.__file__)),
        interpretation="Exact planned windows before gradient updates; accepted clips remain in training when there is no eligible adjacent frame. "
                       "The disputed share describes normalized reliability weights within each label, before across-class weighting."))


if __name__ == "__main__":
    main()
