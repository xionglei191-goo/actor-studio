"""Render the actual local microphone-free TTS take through the selected released network."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.action_director import ActionDirector
from runtime.features import AudioFrames
from runtime.articulation import JawRefiner
from runtime.rig import JOINTS,quaternions
from runtime.speaking_posture import SpeakingPosture
from runtime.serve import models,session,encode_array,_stream_breathing
from runtime.semantics import Semantics


def build(name):
    import torch
    torch.set_num_threads(2)
    folder=ROOT/".cache/prepared"
    records=json.loads((folder/"manifest.json").read_text(encoding="utf8"))["recordings"]
    neutral=[]
    for row in records:
        if row["source"]=="BEAT" and row["split"]=="train":
            with np.load(folder/row["file"]) as f:neutral.extend(f["y"][::120,51:].astype("f"))
    neutral=quaternions(np.median(neutral,axis=0).reshape(-1,6))
    (ROOT/"web/neutral.json").write_text(json.dumps(dict(zip(["Head"]+JOINTS,neutral.tolist()))))
    pcm,rate=sf.read(ROOT/"evidence/voice-stream.wav",dtype="float32")
    words="你回来了。我刚才还在想，你今天过得怎么样？"
    history="一直等着的人终于到家了。"
    sem=Semantics()
    vec=sem.encode(words,history)
    embedding=vec[None]
    plan=ActionDirector(sem).direct(words,history,embedding=vec)
    report=models()[name];runner=session(report)
    noise=np.random.default_rng(23).standard_normal((1,12)).astype("f");state=np.zeros((2,1,report["width"]),"f")
    extract=AudioFrames(rate);packets=[dict(type="plan",plan=plan.to_dict())];count=0;pause_ema=0.0
    posture=SpeakingPosture()
    all_audio=np.empty((0,67),"f")
    refiner=JawRefiner(text=words,valence=plan.valence,arousal=plan.arousal,restraint=plan.restraint)
    for i in range(0,len(pcm),rate//8):
        segment=pcm[i:i+rate//8]; x=extract.push(segment)
        if len(x):
            all_audio=np.concatenate([all_audio,x],axis=0)
            y,state=runner.run(None,dict(audio=x[None],state=state,embedding=embedding,style_noise=noise))
            y=y[0];q=quaternions(y[:,51:].reshape(len(y),-1,6)).reshape(len(y),-1)
            track=np.column_stack([y[:,:51],q])
        else:track=np.empty((0,219),"f")
        track,tongue4=refiner.push_with_tongue(x,track,final=i+len(segment)==len(pcm))
        if len(track):
            ready_audio=all_audio[count:count+len(track)]
            track=posture.apply_track(track,ready_audio,plan.restraint)
            track,pause_ema=_stream_breathing(track,ready_audio,count,plan,pause_ema)
        packets.append(dict(type="chunk",rate=rate,frame=count,sample=i,count=len(track),
                    pcm=encode_array(np.rint(segment.clip(-1,1)*32767),"<i2"),
                    motion=encode_array(track,"<f4"),
                    tongue=encode_array(tongue4,"<f4")))
        count+=len(track)
    packets.append(dict(type="end",samples=len(pcm),frames=count,plan=plan.to_dict()))
    (ROOT/"web/sample.json").write_text(json.dumps(dict(text=words,history=history,model=name,seed=23,plan=plan.to_dict(),packets=packets),
                separators=(",",":"),ensure_ascii=False),encoding="utf8")
    print(name,len(pcm)/rate,count,plan.objective)


if __name__=="__main__":
    sel=ROOT/"assets/models/selection.json"
    default_model=json.loads(sel.read_text(encoding="utf8"))["default"] if sel.is_file() else "H-w128-s23"
    p=argparse.ArgumentParser();p.add_argument("--model",default=default_model);build(p.parse_args().model)
