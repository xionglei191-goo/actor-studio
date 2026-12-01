"""Measure distinct real sadness time pairs exposed by the registered sampling schedule."""

from collections import Counter
from pathlib import Path

import numpy as np

import bootstrap as b
import round6_supervision as traj
import round6_train as training
import trainer as t


def main():
    rows,qc = t.restore_tracks()
    if qc!=training.QC:
        raise ValueError("Source release changed")
    examples = traj.SadExamples([r for r in rows if r["role"]=="train_full"])
    seeds = (8173,8174)
    per = {s:Counter() for s in seeds}
    used_both = 0
    for uid,(_,baseline,ends,_) in examples.examples.items():
        audio,face,_ = t.track(uid)
        union = set()
        for s in seeds:
            seen = set()
            for epoch in range(1,13):
                rng = np.random.default_rng(t.stable_key(f"r6-sad/{s}/{epoch}/{uid}"))
                end = int(rng.choice(ends,size=1)[0])
                seen.add(end)
                if epoch in (1,12):
                    raw,truth = examples.pairs(uid,"trace",s,epoch)
                    mean_audio,_ = examples.pairs(uid,"mean",s,epoch)
                    at = np.array([end-traj.LAG,end])
                    if (not np.array_equal(raw,mean_audio) or not np.array_equal(raw[0],audio[at[:,None]+np.arange(-32,1)])
                            or not np.array_equal(truth[0],traj.group_values(face[at])-baseline)):
                        raise ValueError("Reconstruction does not match the two training arms")
            per[s]["draws"] += 12
            per[s]["unique"] += len(seen)
            union.update(seen)
        used_both += len(union)
    total = sum(len(row[2]) for row in examples.examples.values())
    results = {str(s):dict(draws=counts["draws"],distinct=counts["unique"],repeated=counts["draws"]-counts["unique"],
                           share=counts["unique"]/total) for s,counts in per.items()}
    t.write_json(training.STAGE/"sadness-sampling.json",dict(clips=len(examples.examples),available=total,by_seed=results,
                 union=used_both,union_share=used_both/total,epochs=12,code_sha256=b.digest(Path(__file__)),
                 comparison="same audio in both arms of each seed; distinct end times inside each recording"))
    print("Sadness time-pair sampling checked",results,flush=True)


if __name__=="__main__":
    main()
