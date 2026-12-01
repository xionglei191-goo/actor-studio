"""Choose the listener's rate on validation, then compare it on sealed actors and a Mandarin dialogue."""
import argparse
from collections import defaultdict
import hashlib
import json

import numpy as np
import torch

from runtime.reaction_control import load_decoder
from runtime.reaction_spec import STRIDE
from runtime.reaction_timing import ListeningClock, load_timing
from runtime.reaction_turns import Head, PATH, TurnModel, TurnSampler, acoustic_features, eligible
from training.eval_listener_timing import CachedDecoderControl, SEEDS, counts, match_onsets, metrics, original_voice, prefix_outputs
from training.prepare_reactions import paired_features
from training.train_listener_timing import WORK as ORIGINAL
from training.train_reactions import write_json
from training.train_turn_model import fit_voice_reference, floor_metrics
from training.turn_training_data import CACHE, DATA, EVIDENCE, face_tracks, speech_examples


def legacy_inputs(track):
    if track.source=="interact":
        part="val" if track.part=="dev" else "test"
        file=ORIGINAL/f"old-{part}.json"
        saved=json.loads(file.read_bytes())["events"]
        return (original_voice(track.name,track.role)[:len(track.flags)],
                {str(seed):saved[f"{track.name}/{track.role}/{seed}"] for seed in SEEDS})
    out=CACHE/f"anchors-{track.source}-{track.name}-{track.role}.json"
    if out.is_file():
        d=json.loads(out.read_bytes())
        return np.asarray(d["own"],bool),d["events"]
    with np.load(DATA/f"{track.source}-{track.name}.npz",allow_pickle=False) as z:
        a,b=z["audio_features"][[1-track.role,track.role]]
    # Same utterance-free acoustic driver for all fresh scenes in this comparison.
    # The historical InterAct comparison reproduces the original transcript-aware decisions above.
    p=paired_features(a,b)[::STRIDE]
    model=load_decoder("small")
    decoded=prefix_outputs(model,p)
    seeds={}
    for seed in SEEDS:
        ctrl=CachedDecoderControl(model,decoded,seed)
        starts=[]
        own=[]
        for i,(peer,self_audio) in enumerate(zip(a,b)):
            before=ctrl.micro_events
            ctrl.observe(peer,self_audio)
            ctrl.sample(2*i+2)
            ctrl.sample(2*i+3)
            own.append(ctrl.voices[1])
            if ctrl.micro_events>before and i+1<len(b):
                starts.append([i+1,min(len(b),i+1+int(ctrl.hold[2]))])
            if starts and ctrl.voices[1]:
                starts[-1][1]=min(starts[-1][1],i+1)
        seeds[str(seed)]=starts
    write_json(out,dict(own=list(map(int,own)),events=seeds))
    return np.asarray(own,bool),seeds


class Replay:
    def __init__(self,t,model):
        self.t=t
        self.base=load_timing()
        self.hops=np.arange(len(t.x))*STRIDE
        self.allowed=eligible(t.x)
        self.scored=model.scores(t.x)
        self.end_at=np.rint(t.x@np.asarray(self.base["length_weights"])+self.base["length_bias"]).clip(4,13).astype(int)
        self.voice,self.anchors=legacy_inputs(t)
        self.cancel_at=self.next_speech(t.flags[:,1])
        self.cancel_original=self.next_speech(self.voice)
        self.legacy_eligible=(t.x[:,1]<.5)&(t.x[:,-2]<=np.log1p(15)/4.8+1e-6)

    @staticmethod
    def next_speech(own):
        where=np.where(own,np.arange(len(own)),len(own))
        return np.minimum.accumulate(where[::-1])[::-1]

    def events(self,mode,seed,cfg=None):
        t=self.t
        if mode=="default":
            return [[a,min(a+self.end_at[(a-1)//STRIDE],self.cancel_original[a-1]+1,len(t.flags))]
                    for a,_ in self.anchors[str(seed)]]
        ev=[]
        if mode=="duplex":
            clock=ListeningClock(dict(self.base,policy="duplex"),seed)
            anchors={a-1 for a,_ in self.anchors[str(seed)]}
            for j,hop in enumerate(self.hops):
                if hop+1>=len(t.flags):
                    break
                if clock.propose(hop,t.x[j],self.legacy_eligible[j],hop in anchors):
                    clock.end=min(clock.end,self.cancel_at[hop])
                    ev.append([hop+1,min(len(t.flags),clock.end+1)])
        else:
            sampler=TurnSampler(cfg,seed)
            end=-1000
            for j,hop in enumerate(self.hops):
                if hop+1>=len(t.flags):
                    break
                if sampler.accept(hop,self.allowed[j],*self.scored[j],end):
                    end=min(hop+self.end_at[j],self.cancel_at[hop])
                    ev.append([hop+1,min(len(t.flags),end+1)])
        return ev

    def displaced(self,events,seed):
        # Preserve each listener's event count, role eligibility and spacing in eligible time.
        grid=self.hops[self.allowed]+1
        grid=grid[grid<len(self.t.flags)]
        grid=grid[self.t.valid[grid]]
        events=filtered(self.t,events)
        if not len(grid):
            return []
        shift=np.random.default_rng(seed+701).integers(max(1,len(grid)//5),max(2,4*len(grid)//5))
        return [[int(grid[(np.searchsorted(grid,a)+shift)%len(grid)]),
                 int(min(len(self.t.flags),grid[(np.searchsorted(grid,a)+shift)%len(grid)]+b-a))]
                for a,b in events]


def prepare(part,model):
    tracks=face_tracks(part)
    for t in tracks:
        t.part=part
    return [Replay(t,model) for t in tracks]


def filtered(t, events):
    return [v for v in events if t.valid[v[0]]]


PHASES = ("both_quiet", "peer_pause", "peer_speaking", "before_own_voice", "own_voice")


def dialogue_phases(flags):
    """Post-hoc annotations only. The next self-voice is never a runtime feature."""
    tick = np.arange(len(flags))
    peer, own = flags.T
    since_peer = tick - np.maximum.accumulate(np.where(peer, tick, -1000))
    phase = np.zeros(len(flags), int)
    phase[since_peer <= 27] = 1
    phase[peer] = 2
    next_own = np.minimum.accumulate(np.where(own, tick, len(flags)+30)[::-1])[::-1]
    phase[next_own-tick <= 15] = 3
    phase[own] = 4
    return phase


def phase_counts(t, phase, events):
    ref = t.events[:,0].astype(int)
    predicted = np.asarray([a for a,_ in events],int)
    a,b = match_onsets(ref,predicted)
    unmatched = np.setdiff1d(np.arange(len(predicted)),b)
    return np.stack([np.bincount(v,minlength=len(PHASES)) for v in
                     (phase[t.valid],phase[ref],phase[ref[a]],phase[predicted],phase[predicted[unmatched]])],axis=1)


def report(replays,mode,cfg=None,detail=False):
    grouped=defaultdict(list)
    phase_totals=defaultdict(lambda:np.zeros((len(PHASES),5)))
    for rec in replays:
        t=rec.t
        s=[]
        phase=dialogue_phases(t.flags) if detail else None
        for seed in SEEDS:
            events=rec.events(mode,seed,cfg)
            if mode=="same_count_shift":
                events=rec.displaced(events,seed)
            events=filtered(t,events)
            stats=counts(t,events)
            if detail:
                phase_totals[t.source]+=phase_counts(t,phase,events)/len(SEEDS)
            stats[5]=t.valid.sum()
            s.append(stats)
        grouped[t.source].append((t.actor,t.name,np.mean(s,axis=0)))
    results={}
    for source,rows in grouped.items():
        pool=metrics(np.sum([r[2] for r in rows],axis=0))
        by_actor={}
        for actor in sorted({r[0] for r in rows}):
            by_actor[actor]=metrics(np.sum([r[2] for r in rows if r[0]==actor],axis=0))
        pool["actor_macro_f1"]=float(np.mean([v["f1"] for v in by_actor.values()]))
        pool["actor_macro_recall"]=float(np.mean([v["recall"] for v in by_actor.values()]))
        if detail:
            pool["actors"]=by_actor
            pool["scenes"]={scene:metrics(np.sum([r[2] for r in rows if r[1]==scene],axis=0)) for scene in sorted({r[1] for r in rows})}
            pool["phases"]={key:dict(valid_seconds=n/30, reference_events=round(ref), matches=matched,
                                     recall=matched/ref if ref else None, predicted=predicted,
                                     unmatched_per_min=extra*1800/n if n else None)
                            for key,(n,ref,matched,predicted,extra) in zip(PHASES,phase_totals[source])}
        results[source]=pool
    return results


def select():
    torch.set_num_threads(2)
    data=json.loads((CACHE/"candidate.json").read_bytes())
    model=TurnModel(data)
    val=prepare("dev",model)
    original=report(val,"default")
    duplex=report(val,"duplex")
    points=[]
    for gain in (.45,.70,1.,1.35,1.8,2.4):
        for contrast in (0.,1.,2.):
            for still in (0.,1.5,3.):
                config=dict(model.config,gain=gain,contrast=contrast,still_power=still)
                score=report(val,"turns",config)
                # Enforce the current duplex quiet rate (one-event tolerance per validation source).
                # Also constrain the number of proposals so predicting constantly cannot win.
                violation=0.
                for source,v in score.items():
                    ref=duplex[source]
                    violation+=max(0.,v["quiet_false_starts_per_min"]-ref["quiet_false_starts_per_min"]-1/max(.1,ref["quiet_minutes"]))
                    budget=1.15*max(ref["predicted_events"],original[source]["predicted_events"])
                    violation+=max(0.,v["predicted_events"]/max(1,budget)-1)*10
                f1=float(np.mean([v["actor_macro_f1"] for v in score.values()]))
                points.append((violation,-f1,config,score))
    v,_,config,score=min(points,key=lambda p:(p[0],p[1]))
    data["operating_point"]=config
    write_json(CACHE/"selected-turns.json",data)
    write_json(CACHE/"turn-validation.json",dict(default=original,duplex=duplex,turns=score,
               selection="Lowest constraint violation then maximum mean of corpus actor-macro F1",violation=v,
               limit="duplex quiet rate plus one event per corpus; proposal count <=115% of larger comparator",
               points=len(points),config=config))
    print("selected on validation",config,"violations",v,flush=True)


def finish():
    torch.set_num_threads(2)
    data=json.loads((CACHE/"selected-turns.json").read_bytes())
    conf=data["operating_point"]
    model=TurnModel(data)
    val=json.loads((CACHE/"turn-validation.json").read_bytes())
    doc=dict(seeds=SEEDS,matching_tolerance_ms=200,scope="Scheduled listening actions, in valid face frames only",
             qualification="External Mandarin facial events are automatically estimated and are held out from all fitting and selection",
             selection_file_sha256=hashlib.sha256((CACHE/"selected-turns.json").read_bytes()).hexdigest(),validation=val)
    for part in ("test","external"):
        fixed=prepare(part,model)
        doc[part]={m:report(fixed,m,conf,detail=True) for m in ("default","duplex","turns","same_count_shift")}
        # Same programme and operating point, replacing the face head with one trained without floor forecasts.
        acoustic=Head(json.loads((CACHE/"face-acoustic-only.json").read_bytes()),84,2)
        for r in fixed:
            r.scored=acoustic(acoustic_features(r.t.x))
        doc[part]["acoustic_only"]=report(fixed,"turns",conf)
    floor=json.loads((CACHE/"floor-train.json").read_bytes())
    voice_reference=fit_voice_reference(*speech_examples("train"))
    prior=np.array(floor["training_prior"])
    floor.update(validation=floor_metrics(model.floor,prior,"dev",voice_reference),
                 test=floor_metrics(model.floor,prior,"test",voice_reference), labels=data["forecast_labels"])
    doc["mandarin_human_turns"]=floor
    doc["phase_definition"]="After scoring: voice detected in the actor's mic, next voice within 0.5s, peer voicing, peer quiet for <=0.9s, otherwise both quiet. One-to-one matches are made before assigning phases."
    write_json(EVIDENCE/"listener-turn-evaluation.json",doc)
    # The external Mandarin video is a single pair. Keep this version available for blinded comparison.
    write_json(PATH,data)
    for part in ("test","external"):
        for m,sources in doc[part].items():
            print(part,m,{k:[round(v["f1"],3),round(v["recall"],3),round(v["quiet_false_starts_per_min"],2)] for k,v in sources.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--select",action="store_true")
    p.add_argument("--evaluate",action="store_true")
    args=p.parse_args()
    if args.select: select()
    if args.evaluate: finish()
