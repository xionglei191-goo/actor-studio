"""Compare actual post-mix head, shoulders and expressive face on all built-in Mandarin recordings."""
import numpy as np
import soundfile as sf
import torch
from scipy.spatial.transform import Rotation

from runtime.reaction_api import RECORDINGS,catalogue
from runtime.reaction_replay import make_take,render_take
from runtime.reaction_spec import FACE_IDS
from runtime.rig import ROOT
from training.train_listener_timing import intervals
from training.train_reactions import write_json


def output(packets):
    qs=np.array([[f.l1_body[j] for j in ("Head","LeftShoulder","RightShoulder")] for f in packets])
    faces=np.array([f.l2_face for f in packets])[:,FACE_IDS]
    return qs,faces


def summarize(values):
    return dict(frames=len(values),median=np.median(values,0).round(6).tolist(),
                p95=np.percentile(values,95,axis=0).round(6).tolist(),peak=values.max(0).round(6).tolist())


def main():
    torch.set_num_threads(2)
    rows=[]
    pooled=[]
    for key,row in catalogue().items():
        take=make_take(*(sf.read(RECORDINGS/t["file"],dtype="float32") for t in row["tracks"]))
        old,_,trace=render_take(take,"small-duplex")
        new,_,_=render_take(take,"small-hold")
        q,f=output(old)
        r,g=output(new)
        delta=(Rotation.from_quat(q.reshape(-1,4)).inv()*Rotation.from_quat(r.reshape(-1,4))).magnitude()
        angles=np.rad2deg(delta).reshape(-1,3)
        differences=np.c_[angles[:,0],angles[:,1:].max(1),abs(f-g).max(1)]
        quiet=np.zeros(len(trace),bool)
        for a,b in intervals(~np.asarray(trace)[:,1:3].astype(bool).any(1)):
            if a>0:
                quiet[a+29:b]=True
        sample=differences[quiet]
        rows.append(dict(recording=key,frames=len(old),eligible=summarize(sample) if len(sample) else None))
        if len(sample):
            pooled.append(sample)
        print(key,len(sample),flush=True)
    result=dict(recordings=len(rows),with_eligible_pauses=len(pooled),seed=23,
                conditions=["small-duplex","small-hold"],units=["head_degrees","larger_collar_degrees","largest_expressive_face_delta_0_to_1"],
                scope="Paired final BioFrame differences, at least 0.5s after both microphones became quiet. Complete normal offline path with recognized words, native speaking motion and physiology. A change in amplitude alone is not a measure of naturalness.",
                pooled_frames=summarize(np.concatenate(pooled)),rows=rows)
    write_json(ROOT/"evidence/reactions/listener-pause-playback.json",result)
    print(result["pooled_frames"])


if __name__=="__main__":
    main()
