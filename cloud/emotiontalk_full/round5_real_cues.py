"""Summarize the signed real facial cues in the training cohort, with actors weighted equally."""

from collections import defaultdict
import os

import numpy as np

import bootstrap as b
import trainer as t


def main():
    os.nice(8)
    rows, qc = t.restore_tracks()
    train = [r for r in rows if r["role"] == "train_full"]
    if len(train) != 11640 or qc != "5477eaafae94c40a9d41023133f8046eabd90413dd2f88bc0e6dae7ca9b5b55c":
        raise ValueError("Wrong real training cohort")
    names = ["browDown", "eyeSquint", "browInnerUp", "mouthFrown"]
    columns = [[i for i, ch in enumerate(t.CHANNELS) if t.FACE[ch].startswith(g)] for g in names]
    groups = defaultdict(list)
    for row in train:
        label = row["visual_label"]
        if label not in ("neutral", "anger", "sadness"):
            continue
        _, face, valid = t.track(row["id"])
        ix = valid[np.linspace(0, len(valid)-1, t.CONFIG["eval_windows"], dtype=int)]
        avg = face[ix].mean(0)
        value = [float(avg[c].mean()) for c in columns]
        groups["all", row["speaker"], label].append(value)
        if row["labels_agree"] == "1":
            groups["agree", row["speaker"], label].append(value)
    actors = sorted({r["speaker"] for r in train})
    out = {}
    for cohort in ("all", "agree"):
        out[cohort] = {}
        for label, offsets in (("anger",(0,1)),("sadness",(2,3))):
            cases = []
            for actor in actors:
                focus = groups[cohort,actor,label]
                neutral = groups[cohort,actor,"neutral"]
                if focus and neutral:
                    cases.append(dict(actor=actor, focus_clips=len(focus), neutral_clips=len(neutral),
                                      delta=(np.mean(focus,axis=0)-np.mean(neutral,axis=0)).tolist()))
            if not cases:
                raise ValueError("Empty reference for " + label)
            diff = np.array([x["delta"] for x in cases])
            out[cohort][label] = dict(actors=len(cases), focus_clips=sum(x["focus_clips"] for x in cases),
                  neutral_clips=sum(x["neutral_clips"] for x in cases), cases=cases,
                  cues={names[i]:dict(mean=float(diff[:,i].mean()),median=float(np.median(diff[:,i])),
                      positive_actors=int((diff[:,i]>0).sum()),min=float(diff[:,i].min()),max=float(diff[:,i].max()))
                      for i in offsets})
    dest = b.RUN / "round5-camera/real-training-cues.json"
    t.write_json(dest, dict(qc=qc, train=len(train), source="train-only; 48 valid samples per clip; equal clips per actor and condition",
                 groups=names, summary=out))
    print("REAL_CUES_OK", b.digest(dest), flush=True)


if __name__ == "__main__":
    main()
