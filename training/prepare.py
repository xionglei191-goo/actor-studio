"""Prepare timestamped capture tracks with an explicit mask for each observed control."""
import argparse
import hashlib
import io
import json
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.features import FPS,offline
from runtime.rig import BODY_IDS,FACE,OUTPUT_DIM,rotations6

CAVFA_NAMES="""jawForward jawRight jawLeft jawOpen mouthClose mouthFunnel mouthPucker mouthRight mouthLeft
mouthSmileLeft mouthSmileRight mouthFrownLeft mouthFrownRight mouthDimpleLeft mouthDimpleRight mouthStretchLeft
mouthStretchRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthPressLeft mouthPressRight
mouthLowerDownLeft mouthLowerDownRight mouthUpperUpLeft mouthUpperUpRight cheekPuff cheekSquintLeft cheekSquintRight
noseSneerLeft noseSneerRight""".split()
_local=threading.local()


def unit_split(key):
    v=int.from_bytes(hashlib.sha256(key.encode()).digest()[:3],"big")%100
    return "train" if v<76 else "val" if v<88 else "test"


def subset(source,speaker,script):
    if source=="CAVFA":
        n=int(speaker.removeprefix("id"))
        actor_split="test" if n in (2,16,20) else "val" if n in (4,13,17) else "train"
    else:
        n=int(speaker)
        actor_split="test" if n in (5,12,16,19,28) else "val" if n in (4,6,13,20,26) else "train"
    return actor_split if unit_split(source+":"+script)==actor_split else None


def features(audio):
    samples,rate=sf.read(audio,dtype="float32",always_2d=True)
    return offline(samples.mean(axis=1),rate)


def package(dest,name,audio,y,mask,info):
    path=dest/(name+".npz")
    scratch=path.with_suffix(".part.npz")
    np.savez_compressed(scratch,audio=audio.astype('float16'),y=y.astype('float16'),mask=mask)
    scratch.replace(path)
    return {**info,"file":path.name,"frames":len(y)}


def resample(rows,source_times,target_times):
    rows=np.asarray(rows); flat=rows.reshape(len(rows),-1)
    return np.column_stack([np.interp(target_times,source_times,col) for col in flat.T]).astype('f')


def prepare_capture(record,cache,dest):
    stem=record["id"];lang=record["language"];speaker=record["speaker"]
    parts=stem.split("_")
    script=lang+"-"+parts[2]+"-"+"-".join(parts[3:])
    split=subset("BEAT",speaker,script)
    if split is None:return
    aud=features(cache/record["wav"])
    with np.load(cache/record["pose"]) as data:
        poses=data["poses"].reshape(-1,55,3)
        hz=float(np.asarray(data["mocap_frame_rate"]).reshape(-1)[0])
    frames=min(len(aud),int(len(poses)*FPS/hz))
    if frames<FPS:return
    times=np.arange(frames)/FPS
    idx=np.minimum((times*hz).round().astype('i'),len(poses)-1)
    y=np.zeros((frames,OUTPUT_DIM),'f');mask=np.zeros(OUTPUT_DIM,bool)
    y[:,51:]=rotations6(poses[idx][:,[15,*BODY_IDS]]).reshape(frames,-1);mask[51:]=True
    if "face" in record:
        face=json.loads((cache/record["face"]).read_text(encoding="utf-8-sig"))
        tt=np.array([f["time"] for f in face["frames"]])
        values=np.array([f["weights"] for f in face["frames"]],dtype='f')
        frames=min(frames,int(tt[-1]*FPS)+1);y=y[:frames];times=times[:frames]
        for col,name in enumerate(face["names"]):
            if name not in FACE:continue
            out=FACE.index(name);y[:,out]=np.interp(times,tt,values[:,col]);mask[out]=True
    text=(cache/record["text"]).read_text(encoding="utf-8-sig",errors="replace").strip() if "text" in record else ""
    return package(dest,"beat_"+stem,aud[:frames],y,mask,dict(source="BEAT",speaker=speaker,script=script,
                   language=lang,split=split,text=text,history=""))


def prepare_cavfa(job,dest,archive):
    speaker,category,stem,wav,target=job
    script=category+"_"+stem.rsplit("_",1)[-1]
    split=subset("CAVFA",speaker,script)
    if split is None:return
    if not hasattr(_local,"archive"):_local.archive=zipfile.ZipFile(archive)
    a=features(io.BytesIO(_local.archive.read(wav)))
    face=np.load(io.BytesIO(_local.archive.read(target)),allow_pickle=False)
    frames=min(len(a),len(face)//2)
    if frames<FPS//2:return
    y=np.zeros((frames,OUTPUT_DIM),'f');mask=np.zeros(OUTPUT_DIM,bool)
    cols=[FACE.index(s) for s in CAVFA_NAMES]
    y[:,cols]=face[:frames*2:2];mask[cols]=True
    return package(dest,"cavfa_"+stem,a[:frames],y,mask,dict(source="CAVFA",speaker=speaker,script=script,
                   language="zh",split=split,text="",history=""))


def neutral_pose(rows, folder):
    """Use only real training speakers when rebuilding the shared relaxed pose."""
    from runtime.rig import JOINTS, quaternions
    poses = []
    for row in rows:
        if row["source"] == "BEAT" and row["split"] == "train":
            with np.load(folder / row["file"], allow_pickle=False) as recording:
                poses.extend(recording["y"][::120, 51:].astype("f"))
    if not poses:
        raise ValueError("No training poses for neutral orientation")
    neutral = quaternions(np.median(poses, axis=0).reshape(-1, 6))
    return dict(zip(["Head", *JOINTS], neutral.tolist(), strict=True))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,default=ROOT/".cache")
    p.add_argument("--out",type=Path,default=ROOT/".cache/prepared")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--neutral", type=Path, help="Also export the relaxed joint orientations to this file")
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    captures=a.cache/"captures"; metadata=json.loads((captures/"manifest.json").read_text(encoding="utf8"))
    rows=[]
    with ThreadPoolExecutor(a.workers) as ex:
        rows.extend(x for x in ex.map(lambda row:prepare_capture(row,captures,a.out),metadata["recordings"]) if x)
    archive=a.cache/"3D-CAVFA.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            entries=set(z.namelist())
        jobs=[]
        for wav in sorted(n for n in entries if n.endswith(".wav")):
            parts=wav.split("/");target=wav.replace("/audio_wav/","/bs_npy/").removesuffix(".wav")+".npy"
            if target in entries:jobs.append((parts[1],parts[2],Path(wav).stem,wav,target))
        with ThreadPoolExecutor(a.workers) as ex:
            for n,record in enumerate(ex.map(lambda j:prepare_cavfa(j,a.out,archive),jobs)):
                if record:rows.append(record)
                if n%600==0:print("CAVFA",n,"of",len(jobs),flush=True)
    from training.align_text import annotate
    annotate(rows,metadata["recordings"],captures)
    counts={}
    for r in rows:
        key="/".join([r["source"],r["language"],r["split"]])
        counts[key]=counts.get(key,0)+r["frames"]
    if not all(any(row["split"]==v for row in rows) for v in ("train","val","test")):
        raise ValueError("Missing speaker and script independent partitions")
    report={"recordings":rows,"seconds":{k:round(v/FPS,2) for k,v in counts.items()}}
    tmp=a.out/"manifest.part";tmp.write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
    tmp.replace(a.out/"manifest.json")
    if a.neutral:
        a.neutral.write_text(json.dumps(neutral_pose(rows, a.out)), encoding="utf8")
    (ROOT/"evidence/capture-coverage.json").write_text(json.dumps(report["seconds"],indent=2))
    print("Prepared",len(rows),report["seconds"],flush=True)


if __name__=="__main__":main()
