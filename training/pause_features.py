"""Prepare synchronized acoustic state, verified facial events and local angular excursion."""
from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.reaction_pause import AU_FAMILY, RIG_FAMILY, PauseContext
from runtime.reaction_spec import FACE_IDS, STRIDE
from runtime.reaction_turns import acoustic_features, load_turn_model
from training import natural_listener_data
from training.pause_data import CACHE
from training.prepare_reactions import body_rotations
from training.fetch_reactions import CACHE as CAPTURE
from training.turn_training_data import DATA, INTERACT, make_record


def contexts(x,flags):
    context=PauseContext()
    values=[]
    eligible=np.empty(len(flags),bool)
    ages=np.empty(len(flags),int)
    floor=load_turn_model().floor(acoustic_features(x))
    offgrid=np.zeros(68,"f")
    for hop,voice in enumerate(flags):
        j=hop//STRIDE
        if hop%STRIDE:
            offgrid[:2]=voice
            features=offgrid
        else:
            features=x[j]
        context.observe(hop,features)
        eligible[hop]=context.quiet
        ages[hop]=context.age
        if not hop%STRIDE:
            values.append(context.vector(hop,features,floor[j]))
    return np.asarray(values,"f"),eligible,ages


def event_body(pose,valid,events):
    """Max relative angular displacement, independently of local coordinate axes."""
    out=np.full((len(events),2),np.nan,"f")
    for i,event in enumerate(events):
        a=int(event[0])
        b=min(len(pose),a+16)
        if b-a<5 or not valid[a:b].all():
            continue
        joints=pose[a:b][:,[0,1,3,4],:]
        q=Rotation.from_rotvec(joints.reshape(-1,3)).as_quat().reshape(-1,4,4)
        angle=2*np.arccos(np.clip(abs((q*q[:1]).sum(-1)),0,1))
        out[i]=angle[:,:2].max(),angle[:,2:].max()
    return out


def sources():
    for r in json.loads((INTERACT/"manifest.json").read_bytes())["records"]:
        yield dict(**r,source="interact",name=r["id"],cohort="previous",part="dev" if r["split"]=="val" else r["split"])
    for r in json.loads((CACHE/"manifest.json").read_bytes())["records"]:
        yield dict(source="natural",name=r["scene"],actors=r["actors"],cohort=r["cohort"],part=r["split"])
    yield dict(source="external",name="mandarin",actors=["left","right"],cohort="external",part="external")


def prepare_row(row):
    name,kind=row["name"],row["source"]
    target=CACHE/f"track-{kind}-{name}.npz"
    if target.is_file():
        return target
    natural=kind=="natural"
    original=INTERACT/row["file"] if kind=="interact" else DATA/f"{kind}-{name}.npz"
    if natural and not original.exists():
        with np.load(natural_listener_data.CACHE/(name+".npz")) as raw:
            au=np.maximum(raw["au"],0)
            make_record(kind,name,row["part"],row["actors"],raw["audio"],au/(1+au),raw["valid"])
    if natural:
        with np.load(CACHE/(name+"-body.npz")) as raw:
            poses,body_ok=raw["pose"],raw["valid"]
    out={}
    with np.load(original,allow_pickle=False) as z:
        for role,actor in enumerate(row["actors"]):
            s=str(role)
            flags=z["flags"+s]
            if kind=="interact":
                x,events,still=(z[k+s] for k in ("features","events","quiet"))
                valid=np.ones(len(flags),bool)
                filename=f"{row['day']}_{actor}_{row['scenario']}"
                pose=body_rotations(CAPTURE/"bvhs"/(filename+".bvh")).reshape(-1,7,3)
                mask=np.isfinite(pose).all(axis=(1,2))
                family=RIG_FAMILY
                if row["part"]=="train":
                    out["pose"+s]=pose.astype("f")
                    out["face"+s]=np.load(CAPTURE/"face_arkit"/(filename+".npy"))[:,FACE_IDS].astype("f")
            else:
                x,events,still,valid=(z[k+s] for k in ("x","e","q","ok"))
                family=AU_FAMILY if natural else RIG_FAMILY
                if natural:
                    pose,mask=poses[role],body_ok[role]
            values,eligible,ages=contexts(x,flags)
            intensity=(np.full((len(events),2),np.nan,"f") if kind=="external" else event_body(pose,mask,events))
            for key,a in dict(state=values,eligible=eligible,ages=ages,flags=flags,events=events,
                              family=family[events[:,3].astype(int)],body=intensity,valid=valid,still=still).items():
                out[key+s]=a
    tmp=target.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,**out)
    tmp.replace(target)
    return target


def tracks(part):
    for row in sources():
        if row["part"]!=part:
            continue
        with np.load(prepare_row(row),allow_pickle=False) as z:
            for i,actor in enumerate(row["actors"]):
                keys=("state","eligible","ages","flags","events","family","body","valid","still")
                yield SimpleNamespace(**row,actor=actor,role=i,**{k:z[k+str(i)] for k in keys})


if __name__=="__main__":
    counts=Counter()
    for row in sources():
        prepare_row(row)
        counts[row["source"],row["part"]]+=1
        print(row["part"],row["name"],flush=True)
    print(counts)
