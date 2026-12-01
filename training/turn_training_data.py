"""Make causal acoustic inputs and separate future-turn, observed-response, and stable-face targets."""
from collections import Counter
from dataclasses import dataclass
import json

import numpy as np
from scipy.ndimage import minimum_filter1d

from runtime.features import offline
from runtime.reaction_spec import STRIDE
from runtime.reaction_timing import RATE, TimingFeatures, duplex_activity
from runtime.rig import ROOT
from training import mandarin_turn_data, natural_listener_data, mandarin_listener_video
from training.natural_listener_data import digest
from training.reaction_events import channel_events
from training.train_listener_timing import WORK as INTERACT, intervals
from training.train_reactions import write_json


CACHE = ROOT/".cache/listener-turn-model"
DATA = CACHE/"features"
EVIDENCE = ROOT/"evidence/reactions"


def activity_targets(active, back, ticks):
    result = []
    for start,stop in ((0,12),(12,36)):
        sums = np.vstack((np.zeros((1,2)), np.cumsum(active,axis=0)))
        a, b = np.minimum(len(active),ticks+start), np.minimum(len(active),ticks+stop)
        result.extend(((sums[b]-sums[a])/np.maximum(1,b-a)[:,None]).T)
    idx = np.searchsorted(back,ticks)
    present = np.r_[back,2**30][idx] < ticks+23
    return np.column_stack((*result, present)).astype("f")


def usable_motion(values, valid, flags):
    """Keep detector gaps unknown, including the 12 frames needed by local peak confirmation."""
    valid = valid & np.isfinite(values).all(axis=1)
    certain = minimum_filter1d(valid.astype("B"),25,mode="constant",cval=0).astype(bool)
    quiet, events = np.zeros(len(valid),bool), []
    for a,b in intervals(valid):
        if b-a < 25:
            continue
        motion, still = channel_events(values[a:b])
        quiet[a:b]=still
        for e in motion:
            s,p,end = a+e.onset,a+e.peak,a+e.offset
            if certain[s] and certain[end-1] and not flags[s,1] and not flags[p,1]:
                events.append([s,p,end,e.channel,e.displacement])
    return np.asarray(events,"f").reshape(-1,5), quiet & certain, certain


def make_record(source, name, split, ids, audio, motion=None, valid=None, spans=None):
    acoustic = [offline(a,RATE) for a in audio]
    flags = duplex_activity(*audio)
    n = min(len(flags), *map(len,acoustic))
    if motion is not None:
        n = min(n, motion.shape[1], valid.shape[1])
    flags, acoustic = flags[:n], [z[:n] for z in acoustic]
    ticks = np.arange(0,n,STRIDE)
    keep = ticks+37 < n
    manual = np.zeros((n,2),bool)
    backs = [[],[]]
    if spans is not None:
        # Expert segment times are annotated on the original audio clock and may contain within-turn pauses.
        for role,a,b,kind in spans:
            role=int(role)
            s, e = max(0,int(np.ceil(30*a))), min(n,int(np.ceil(30*b)))
            manual[s:e,role]=True
            if int(kind)==mandarin_turn_data.LABELS.index("backchannel"):
                backs[role].append(s)
    out={"audio_features":np.stack(acoustic),"keep_floor":keep}
    for role in (0,1):
        other=1-role
        pair = flags[:,[other,role]]
        state=TimingFeatures()
        x=[]
        for t in range(n):
            f=state.observe(acoustic[other][t],acoustic[role][t],pair[t])
            if t%STRIDE==0:
                x.append(f)
        out["x"+str(role)]=np.asarray(x)
        out["flags"+str(role)]=pair
        if spans is not None:
            out["floor"+str(role)] = activity_targets(manual[:,[other,role]],np.asarray(sorted(backs[role]),int),ticks+1)
        if motion is not None:
            events,quiet,certain=usable_motion(motion[role][:n],valid[role][:n],pair)
            for k,z in (("e",events),("q",quiet),("ok",certain)):
                out[k+str(role)]=z
    file=DATA/f"{source}-{name}.npz"
    with file.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f,**out)
    file.with_suffix(".part").replace(file)
    return dict(source=source,name=name,split=split,actors=ids,file=file.name,frames=n)


def prepare():
    DATA.mkdir(exist_ok=True,parents=True)
    records=[]
    for source,root_dir in (("smooth",mandarin_turn_data.CACHE),("natural",natural_listener_data.CACHE)):
        manifest=json.loads((root_dir/"manifest.json").read_bytes())
        for r in manifest["records"]:
            name=r.get("parent") or r["scene"]
            path=root_dir/(name+".npz")
            if r["sha256"]!=digest(path.read_bytes()):
                raise ValueError("Source excerpt has changed: "+name)
            with np.load(path,allow_pickle=False) as z:
                if source=="natural":
                    # Preserve FAU ordering and signs of excursions, compress the non-negative native scale.
                    au = np.maximum(z["au"],0.)
                    data=dict(motion=au/(1+au),valid=z["valid"])
                else:
                    data=dict(spans=z["spans"])
                record=make_record(source,name,r["part"],r.get("actors",[]),z["audio"],**data)
            records.append(record)
            print(source,name,record["frames"],flush=True)
    file=mandarin_listener_video.CACHE/"mandarin-face.npz"
    meta=json.loads(file.with_suffix(".json").read_bytes())
    if meta["output_sha256"]!=digest(file.read_bytes()):
        raise ValueError("Mandarin external face track changed")
    with np.load(file,allow_pickle=False) as z:
        records.append(make_record("external","mandarin","external",["left","right"],z["audio"],
                                   motion=z["face"],valid=z["valid"]))
    write_json(CACHE/"manifest.json",dict(records=records, observation_hz=30, stride=STRIDE,
               natural_source="Seamless Interaction naturalistic",turn_source=mandarin_turn_data.REPO,
               independent_video=meta["source"], independent_video_sha256=meta["source_sha256"]))
    record_sources()


def record_sources():
    smooth=json.loads((mandarin_turn_data.CACHE/"manifest.json").read_bytes())
    natural=json.loads((natural_listener_data.CACHE/"manifest.json").read_bytes())
    external=json.loads((mandarin_listener_video.CACHE/"mandarin-face.json").read_bytes())
    labels={}
    splits={}
    actors_seen=set()
    parents_seen=set()
    for part in ("train","dev","test"):
        rows=[r for r in smooth["records"] if r["part"]==part]
        parents={r["parent"] for r in rows}
        if len(parents)!=len(rows) or parents_seen.intersection(parents):
            raise ValueError("Parent speech recording overlaps across splits")
        parents_seen.update(parents)
        count=Counter()
        for r in rows:
            with np.load(mandarin_turn_data.CACHE/(r["parent"]+".npz"),allow_pickle=False) as z:
                count.update(smooth["labels"][int(i)] for i in z["spans"][:,-1])
        labels[part]=dict(recordings=len(rows),seconds=sum(r["seconds"] for r in rows),annotations=dict(count))
        pairs=[r for r in natural["records"] if r["part"]==part]
        ids={actor for r in pairs for actor in r["actors"]}
        if len(ids)!=2*len(pairs) or ids.intersection(actors_seen):
            raise ValueError("Visual identity overlaps between naturalistic pairs")
        actors_seen.update(ids)
        splits[part]=dict(recordings=len(pairs),actors=len(ids),seconds=sum(r["seconds"] for r in pairs))
    write_json(EVIDENCE/"listener-turn-sources.json",dict(
        mandarin_turns=dict(**smooth, splits=labels, authors="ASLP at Northwestern Polytechnical University and QualiaLabs",
                            license="CC BY-NC 4.0",url="https://huggingface.co/datasets/qualialabsAI/SmoothConv"),
        natural_motion=dict(**natural, splits=splits, authors="Vasu Agrawal et al., Meta",
                            license="CC BY-NC 4.0",url="https://huggingface.co/datasets/facebook/seamless-interaction",
                            identity_check="Disjoint publisher participant and session IDs. The publisher notes rare identity assignment errors."),
        external_mandarin=dict(**external,license_url="https://github.com/EmoDialogCN/EmoDialog/blob/"
                               +mandarin_listener_video.REV+"/LICENSE")))


@dataclass
class FaceTrack:
    name: str
    source: str
    actor: str
    role: int
    x: np.ndarray
    flags: np.ndarray
    events: np.ndarray
    quiet: np.ndarray
    valid: np.ndarray


def face_tracks(part):
    result=[]
    if part in ("train","dev","test"):
        ref=json.loads((INTERACT/"manifest.json").read_bytes())
        for r in ref["records"]:
            if r["split"]!=("val" if part=="dev" else part):
                continue
            with np.load(INTERACT/r["file"],allow_pickle=False) as z:
                for i,actor in enumerate(r["actors"]):
                    f=z["flags"+str(i)]
                    result.append(FaceTrack(r["id"],"interact",actor,i,z["features"+str(i)],f,
                                            z["events"+str(i)],z["quiet"+str(i)],np.ones(len(f),bool)))
    manifest=json.loads((CACHE/"manifest.json").read_bytes())
    for r in manifest["records"]:
        if r["source"]=="smooth" or part!=r["split"]:
            continue
        with np.load(DATA/r["file"],allow_pickle=False) as z:
            for i,actor in enumerate(r["actors"]):
                result.append(FaceTrack(r["name"],r["source"],actor,i,*(z[k+str(i)] for k in ("x","flags","e","q","ok"))))
    return result


def speech_examples(part):
    records=json.loads((CACHE/"manifest.json").read_bytes())["records"]
    blocks=[]
    for r in records:
        if r["split"]!=part or r["source"]!="smooth":
            continue
        with np.load(DATA/r["file"],allow_pickle=False) as z:
            for i in ("0","1"):
                keep=z["keep_floor"]
                blocks.append((z["x"+i][keep],z["floor"+i][keep]))
    return [np.concatenate(k) for k in zip(*blocks)]


if __name__=="__main__":
    prepare()
