"""Join the earlier locked real-video ratings to same-actor neutral training tracks on Colab."""

from collections import Counter, defaultdict
import csv
import io
import os

import numpy as np

import bootstrap as b
import trainer as t


RATINGS_SHA = "1fc9b15b39d26c48bba718b6e22f06133d85739e1f1f8463044fca9ae22bebe2"
QC_SHA = "5477eaafae94c40a9d41023133f8046eabd90413dd2f88bc0e6dae7ca9b5b55c"
TARGETS = {"anger": ("browDown", "eyeSquint"), "sadness": ("browInnerUp", "mouthFrown")}


def main():
    os.nice(8)
    label = {"anger": "愤怒", "sadness": "悲伤"}
    ratings = b.RUN / "真人训练标签-逐段AI复核.csv"
    if b.digest(ratings) != RATINGS_SHA:
        raise ValueError("Historical blind ratings changed")
    ballots = list(csv.DictReader(io.StringIO(ratings.read_text(encoding="utf-8-sig"))))
    if len(ballots) != len({r["源片段编号"] for r in ballots}) or len(ballots) != 140:
        raise ValueError("Incomplete real-video ratings")
    rows, qc = t.restore_tracks()
    train = {r["id"]: r for r in rows if r["role"] == "train_full"}
    if len(train) != 11640 or qc != QC_SHA:
        raise ValueError("Unregistered training set")
    groups = sum((list(g) for g in TARGETS.values()), [])
    cols = [[i for i,c in enumerate(t.CHANNELS) if t.FACE[c].startswith(g)] for g in groups]
    def levels(row):
        _, face, valid = t.track(row["id"])
        ix = valid[np.linspace(0, len(valid)-1, 48, dtype=int)]
        avg = face[ix].mean(0, dtype=np.float64)
        return np.array([avg[c].mean() for c in cols])
    neutral = defaultdict(list)
    for row in train.values():
        if row["visual_label"] == "neutral":
            values = levels(row)
            neutral[row["speaker"], None].append(values)
            neutral[row["speaker"], row["group"]].append(values)
    out, detail = {}, []
    for emotion, names in TARGETS.items():
        rated = [r for r in ballots if r["原视觉标注"] == label[emotion]]
        if len(rated) != 20:
            raise ValueError("Historical target group changed")
        for vote in rated:
            item = dict(anonymous=vote["匿名编号"], target=emotion, recognized=vote["AI判断"] == label[emotion])
            detail.append(item)
            row = train.get(vote["源片段编号"])
            if row is None:
                item["eligible"] = False
                continue
            if row["visual_label"] != emotion or row["speaker"] != vote["演员编号"]:
                raise ValueError("Source identity or labels changed")
            item.update(eligible=True, speaker=row["speaker"])
            values = levels(row)
            for group, name in ((None, "actor"), (row["group"], "dialogue")):
                controls = neutral[row["speaker"], group]
                if controls:
                    delta = values - np.mean(controls, axis=0)
                    item[name] = dict(neutral_clips=len(controls), delta={k:float(delta[groups.index(k)]) for k in names})
        by_scope = {}
        for scope in ("actor", "dialogue"):
            by_scope[scope] = {}
            for group, predicate in (("all", lambda r: True), ("recognized", lambda r:r["recognized"]),
                                     ("other", lambda r:not r["recognized"])):
                subset = [r for r in detail if r["target"] == emotion and predicate(r)]
                used = [r for r in subset if scope in r]
                scores = {}
                for name in names:
                    values = [r[scope]["delta"][name] for r in used]
                    if values:
                        scores[name] = dict(mean=float(np.mean(values)), median=float(np.median(values)),
                                            negative=int(np.sum(np.asarray(values)<0)), positive=int(np.sum(np.asarray(values)>0)))
                by_scope[scope][group] = dict(rated=len(subset), measured=len(used), speakers=len({r["speaker"] for r in used}), cues=scores)
        out[emotion] = by_scope
    if Counter(r["target"] for r in detail if r["recognized"]) != {"anger":3, "sadness":15}:
        raise ValueError("Historical recognition counts do not match")
    dest = b.RUN / "round5-camera/rated-real-cues.json"
    t.write_json(dest, dict(qc_sha256=qc, ballot_table_sha256=RATINGS_SHA, training_clips=len(train), frames_per_clip=48,
        scope="exploratory after blind lock; old training-side ratings; equal clips; neutral references use identical actor, optionally dialogue",
        summary=out, cases=detail))
    print("RATED_CUES_OK", b.digest(dest), flush=True)


if __name__ == "__main__":
    main()
