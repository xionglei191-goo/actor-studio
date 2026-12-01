"""Run the installed BioFrame mixer on ordinary Mandarin and a synchronized Mandarin video."""
import json

import numpy as np
import soundfile as sf
import torch

from runtime.reaction_api import RECORDINGS, catalogue
from runtime.reaction_replay import make_take, render_take
from training.eval_listener_output import FLOORS, measure, summarize
from training.mandarin_listener_video import CACHE as VIDEO
from training.train_reactions import write_json
from training.turn_training_data import EVIDENCE, face_tracks


MODES=("small-timing","small-duplex","small-turns")


def playback(take,mode):
    packets,stats,trace=render_take(take,mode)
    micro=trace[:,8]
    return dict(frames=len(packets), events=stats["micro_events"], calls=stats["model_calls"],
                peak=float(micro.max()), own_speech_residual_max=float(micro[trace[:,2]>0].max(initial=0))),micro


def check():
    torch.set_num_threads(2)
    previous=json.loads((EVIDENCE/"listener-mandarin-playback.json").read_bytes())
    indexed={(r["recording"],r["mode"]):r for r in previous["recordings"]}
    rows=[]
    for i,(key,row) in enumerate(catalogue().items()):
        wav=[sf.read(RECORDINGS/t["file"],dtype="float32") for t in row["tracks"]]
        take=make_take(*wav)
        modes=MODES if i<2 else ("small-turns",)
        for mode in modes:
            stat,_=playback(take,mode)
            rows.append(dict(recording=key,mode=mode,**stat))
            if mode!="small-turns":
                old=indexed[key,mode]
                if not all(stat[k]==old[k] for k in ("frames","events","calls")) or abs(stat["peak"]-old["peak"])>1e-6:
                    raise ValueError(f"Comparator disagrees with archived playback: {key} / {mode}")
        print(key,flush=True)
    with np.load(VIDEO/"mandarin-face.npz",allow_pickle=False) as z:
        sound=z["audio"]
    by_mode={k:{m:np.zeros(8) for m in MODES} for k in FLOORS}
    observed=[]
    for t in face_tracks("external"):
        print("external",t.actor,flush=True)
        take=make_take((sound[1-t.role],16000),(sound[t.role],16000))
        for mode in MODES:
            stat,micro=playback(take,mode)
            observed.append(dict(role=t.actor,mode=mode,**stat))
            for floor in FLOORS:
                by_mode[floor][mode]+=measure(t,micro,floor)
    summary={}
    for mode in MODES:
        sub=([r for r in rows if r["mode"]==mode] if mode=="small-turns"
             else [r for r in previous["recordings"] if r["mode"]==mode])
        summary[mode]=dict(clips=len(sub),frames=sum(r["frames"] for r in sub),
                           events=sum(r["events"] for r in sub),peak=max(r["peak"] for r in sub),
                           own_speech_residual_max=max(r["own_speech_residual_max"] for r in sub))
    write_json(EVIDENCE/"listener-turn-playback.json",dict(seed=23,builtin=summary,recordings=rows,
               builtins_comparator_source="listener-mandarin-playback.json, first two paired recordings recomputed",
               external=dict(roles=observed,thresholds={str(k):{m:summarize(s) for m,s in grp.items()}
                                                        for k,grp in by_mode.items()}),
               scope="Normal ASR, model, speech and 60 Hz BioFrame mixer; residual after speaking mask and before facial mixing/clipping. Threshold is a fraction of actuator travel, not human visibility."))


if __name__=="__main__":
    check()
