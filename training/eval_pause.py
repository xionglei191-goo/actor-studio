"""Choose the operating point on development dyads; then score a sealed, unseen cohort and rate controls."""
from collections import defaultdict
import hashlib
import json

import numpy as np

from runtime.reaction_pause import PATH, PauseModel, PausePolicy
from runtime.reaction_spec import STRIDE
from training.eval_listener_timing import match_onsets
from training.pause_data import EVIDENCE
from training.pause_features import CACHE, tracks
from training.train_listener_timing import intervals
from training.train_reactions import write_json


SEEDS=(23,47,89)
GAINS=(.3,.5,.8,1.,1.4,1.8,2.4)
STILL_POWERS=(0.,1.,2.)
NULL_REPEATS=24


def prepare(t):
    n=len(t.flags)
    hop=np.flatnonzero(t.eligible[::STRIDE])*STRIDE
    t.hop=hop[hop+1<n]
    # The next voiced frame is used exclusively to stop the motion when that frame arrives.
    voiced=np.r_[np.flatnonzero(t.flags.any(axis=1)),n]
    t.next_voice=voiced[np.searchsorted(voiced,np.arange(n))]
    t.scored=np.r_[False,t.eligible[:-1]]&t.valid
    raw=t.events[:,0].astype(int)
    t.refs=np.flatnonzero(t.scored[raw])
    t.stable=t.still&t.scored
    t.intervals=[(a,b) for a,b in intervals(t.stable) if b-a>=15]
    t.valid_slots=t.hop[t.scored[t.hop+1]]+1
    return t


def generate(model,t,seed,operating):
    policy=PausePolicy(model,seed,operating=operating)
    out=[]
    for h in t.hop:
        if policy.pending is not None:
            end,family,start=policy.pending
            release=min(end,t.next_voice[start])
            if h>=release:
                policy.advance(release,release<end)
        if h<policy.next_slot:
            continue
        variant=policy.decide(h,t.state[h//STRIDE],t.ages[h])
        if variant is not None:
            end,family,start=policy.pending
            end=min(end,int(t.next_voice[h])+3,len(t.flags)-1)
            out.append((h+1,end+1,family,variant))
    return np.asarray(out,dtype=int).reshape(-1,4)


def shifted(t,pred,seed):
    if not len(pred):
        return pred
    grid=t.valid_slots
    rng=np.random.default_rng(seed)
    at=np.searchsorted(grid,pred[:,0])
    ix=(at+rng.integers(1,max(2,len(grid))))%len(grid)
    result=pred.copy()
    result[:,0]=grid[ix]
    result[:,1]=np.minimum.reduce((result[:,0]+pred[:,1]-pred[:,0],
                                   t.next_voice[result[:,0]-1]+4,np.full(len(pred),len(t.flags))))
    return result


def score(t,pred,model):
    refs=t.events[t.refs,0].astype(int)
    pred=pred[t.scored[pred[:,0]]]
    a,b=match_onsets(refs,pred[:,0],tolerance=6)
    unmatched=np.ones(len(pred),bool)
    unmatched[b]=False
    actual=t.body[t.refs[a]]
    estimates=np.array([model.variants[i]["body_intensity"] for i in pred[b,3]]).reshape(-1,2)*[.1,.08]
    known=np.isfinite(actual).all(1)
    # Only mark metrics on detected matches with both tracking streams valid.
    angular=np.abs(actual[known].clip(0,[.1,.08])-estimates[known]).sum(0)
    motion=np.zeros(len(t.flags),bool)
    for start,end,_,_ in pred:
        motion[start:end]=True
    spared=sum(not motion[left:right].any() for left,right in t.intervals)
    own=np.r_[t.flags[:,1],np.zeros(15,bool)]
    future_own=np.array([own[r:r+15].any() for r in refs],bool)
    return np.array([len(refs),len(pred),len(a),t.stable[pred[unmatched,0]].sum(),t.stable.sum(),
                    len(t.intervals),spared,len(t.refs)-future_own.sum(),(~future_own[a]).sum(),
                    (t.family[t.refs[a]]==pred[b,2]).sum(),known.sum(),*angular,t.scored.sum()],float)


def describe(v):
    ref,pred,tp,fp,stable,spans,spared,late,late_hit,families,body,head,collar,all_frames=v
    ratio=lambda a,b: round(float(a/b),5) if b else None
    return dict(reference_events=round(ref,2),generated=round(pred,2),matched=round(tp,2),
                precision=ratio(tp,pred),recall=ratio(tp,ref),f1=ratio(2*tp,ref+pred),
                stable_false_starts_per_minute=ratio(1800*fp,stable),verified_still_minutes=ratio(stable,1800),
                still_intervals=int(round(spans)),still_intervals_untouched=ratio(spared,spans),
                reference_away_from_own_voice=int(round(late)),matched_away_from_own_voice=round(late_hit,2),
                family_agreement=ratio(families,tp),head_and_collar_valid_matches=round(body,2),
                head_mae_radians_capped=ratio(head,body),collar_mae_radians_capped=ratio(collar,body),
                observable_pause_role_minutes=ratio(all_frames,1800))


def assessed(t,model,operating,with_null):
    observed=[]
    rotations=[]
    for seed in SEEDS:
        pred=generate(model,t,seed,operating)
        observed.append(score(t,pred,model))
        if with_null:
            pred=pred[t.scored[pred[:,0]]]
            rotations.append(np.mean([score(t,shifted(t,pred,seed*123+k),model) for k in range(NULL_REPEATS)],0))
    return np.mean(observed,0),np.mean(rotations,0) if rotations else None


def summarize(rows,model):
    grouped=defaultdict(list)
    for t in rows:
        measured,null=assessed(t,model,model.operating,True)
        baseline=score(t,np.empty((0,4),int),model)
        grouped[t.name].append(np.stack((measured,null,baseline)))
    scenes=np.array([np.sum(v,0) for v in grouped.values()])
    sums=scenes.sum(0)
    boot=np.random.default_rng(107).integers(0,len(scenes),(2000,len(scenes)))
    pooled=scenes[boot].sum(axis=1)
    f1=2*pooled[:,:,2]/np.maximum(1,pooled[:,:,0]+pooled[:,:,1])
    dif=f1[:,0]-f1[:,1]
    return dict(dyads=len(scenes),seeds=list(SEEDS),pause=describe(sums[0]),same_count_rotation=describe(sums[1]),
                duplex_quiet_gate=describe(sums[2]),
                f1_difference_vs_rotation_ci95=np.quantile(dif,[.025,.975]).round(5).tolist())


def main():
    raw=json.loads((CACHE/"candidate.json").read_bytes())
    model=PauseModel(raw)
    dev=[prepare(t) for t in tracks("dev") if t.source=="natural"]
    results=[]
    for gain in GAINS:
        for stable in STILL_POWERS:
            op=dict(gain=gain,stable_power=stable)
            total=np.sum([assessed(t,model,op,False)[0] for t in dev],axis=0)
            metrics=describe(total)
            # Pick the best onset F1 within a stillness budget and a human-frequency ceiling.
            excess=max(0,metrics["stable_false_starts_per_minute"]-6)/6+max(0,total[1]/max(1,total[0])-1.10)
            results.append(dict(operating=op,metrics=metrics,excess=excess))
    best=min(results,key=lambda r:(round(r["excess"],8),-r["metrics"]["f1"],r["metrics"]["stable_false_starts_per_minute"]))
    raw["operating"]=best["operating"]
    write_json(CACHE/"selected.json",raw)
    selected=(CACHE/"selected.json").read_bytes()
    sha=hashlib.sha256(selected).hexdigest()
    write_json(CACHE/"dev-selection.json",dict(selected_sha256=sha,validation=results))
    print("Frozen on development",sha,best,flush=True)
    model=PauseModel(json.loads(selected))
    # First access to held-out motion labels for scoring happens after the hash above.
    tests=[prepare(t) for t in tracks("test")]
    groups={k:[t for t in tests if t.source=="natural" and t.cohort==k] for k in ("fresh","previous")}
    groups["interact"]=[t for t in tests if t.source=="interact"]
    groups["mandarin_example"]=[prepare(t) for t in tracks("external")]
    test={name:summarize(rows,model) for name,rows in groups.items()}
    report=dict(selected_sha256=sha,fit=raw["fit"],selection=best,retention_seconds=raw["retention_seconds"],
                supported_gap_frames=raw["supported_gap_frames"],trajectory_count=len(raw["variants"]),
                evaluation=dict(onset_tolerance_ms=200,seeds=SEEDS,null_shifts_per_seed=NULL_REPEATS,
                                still_interval_min_seconds=.5,split_unit="publisher participant and session IDs",
                                cohort="fresh dyads preselected by ID before fitting; missing public objects excluded",
                                scope="starts after prior voice, both quiet, partner silent >0.9s; valid visual tracking",
                                baseline="small-duplex cannot initiate after 0.5s of partner silence",
                                null="same number, duration and marks; circular shift on observable eligible slots in each role"),
                test=test)
    write_json(EVIDENCE/"listener-pause-evaluation.json",report)
    # Install the exact sealed bytes without interrupting a reader.
    tmp=PATH.with_suffix(".part")
    tmp.write_bytes(selected)
    tmp.replace(PATH)
    print("Fresh dyads",test["fresh"],flush=True)


if __name__=="__main__":
    main()
