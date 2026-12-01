"""Isolate the quiet-pose transition from speech recognition, event choice and avatar retargeting."""
import numpy as np
from scipy.spatial.transform import Rotation

from runtime.features import offline
from runtime.reaction_control import ReactionController
from runtime.reaction_pause import PauseMotion, load_pause_model
from training import natural_listener_data as natural
from training.pause_data import CACHE,EVIDENCE
from training.pause_features import tracks
from training.train_listener_timing import intervals
from training.train_reactions import write_json


LAGS=(15,30,60)


def transfer():
    # Drive the actual two integrators from an identical, steady, non-neutral pose.
    silence=offline(np.zeros(32000,"f"),16000)[5]
    base=ReactionController(None)
    base.pose[:]=1.
    base.target[:]=1.
    base.recruitment[:]=1.
    base.appraisal.other_speaking=True
    pause=PauseMotion(load_pause_model(),23)
    pause.context.engaged=True
    start_body,start_face,_=base.sample(1)
    pause.last_body[:]=start_body
    pause.last_face[:]=start_face
    weights=[]
    for i in range(max(LAGS)):
        base.observe(silence,silence,voice=(False,False))
        pause.context.age=i+1
        for k in (2*i+2,2*i+3):
            b,f,m=base.sample(k)
            held_b,held_f,_=pause.compose(i+(k%2)/2,b,f,m,np.zeros(2,bool))
        weights.append([[b[0]/start_body[0],f[0]/start_face[0]],
                        [held_b[0]/start_body[0],held_f[0]/start_face[0]]])
    return np.asarray(weights)[np.array(LAGS)-1]


def error_rows(t,weights):
    with np.load(natural.CACHE/(t.name+".npz")) as z:
        au=np.maximum(z["au"][t.role],0)
        face=au/(1+au)
        fv=z["valid"][t.role]&np.isfinite(face).all(1)
    with np.load(CACHE/(t.name+"-body.npz")) as z:
        pose=z["pose"][t.role][:,[0,1,3,4]]
        bv=z["valid"][t.role]&np.isfinite(pose).all((1,2))
    valid=fv&bv
    rows=[]
    # Local rotation vectors in SMPL-H are observed joint angles, never copied onto the avatar.
    for a,b in intervals(~t.flags.any(axis=1)):
        if a<30 or not valid[a-1]:
            continue
        history=np.arange(max(0,a-180),a)
        history=history[valid[history]]
        if len(history)<30:
            continue
        neutral_body=np.median(pose[history],axis=0)
        neutral_face=np.median(face[history],axis=0)
        origin=Rotation.from_rotvec(neutral_body)
        delta=(origin.inv()*Rotation.from_rotvec(pose[a-1])).as_rotvec()
        for j,lag in enumerate(LAGS):
            end=a+lag-1
            if end>=b or not valid[a-1:end+1].all():
                continue
            y=Rotation.from_rotvec(pose[end])
            error=[]
            for wb,wf in weights[j]:
                guess=origin*Rotation.from_rotvec(delta*wb)
                angular=np.rad2deg((guess.inv()*y).magnitude())
                expression=neutral_face+(face[a-1]-neutral_face)*wf
                error.append([angular[:2].mean(),angular[2:].mean(),np.mean(abs(expression-face[end]))])
            rows.append((lag,error))
    return rows


def main():
    weights=transfer()
    group={}
    for t in tracks("test"):
        if t.source=="natural" and t.cohort=="fresh":
            group.setdefault(t.name,[]).extend(error_rows(t,weights))
    result={}
    for lag in LAGS:
        groups=[[v for l,v in rows if l==lag] for rows in group.values()]
        scenes=np.array([np.mean(g,0) for g in groups if g])
        boot=np.random.default_rng(26).integers(0,len(scenes),(2000,len(scenes)))
        gain=(scenes[boot].mean(1)[:,0]-scenes[boot].mean(1)[:,1])
        old,new=scenes.mean(0)
        result[str(lag/30)]=dict(pauses=sum(map(len,groups)),dyads=len(scenes),duplex_error=old.tolist(),
                retained_error=new.tolist(),paired_improvement_ci95=np.quantile(gain,[.025,.975],axis=0).tolist())
    report=dict(source="Fresh Seamless Interaction cohort preselected before training",
                protocol="Share the measured onset pose; local neutral is the prior 6s median. All sampled tracking frames valid. Apply the actual quiet integrators extracted with stochastic gestures disabled, then score carry/decay only. Equal dyad weight.",
                columns=["head_and_neck_mean_absolute_degrees","collars_mean_absolute_degrees","facial_AU_MAE_0_to_1"],
                weights=weights.tolist(),by_seconds=result)
    write_json(EVIDENCE/"listener-pause-posture.json",report)
    print(result)


if __name__=="__main__":
    main()
