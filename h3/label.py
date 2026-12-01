"""Label the actual H3 soundtrack and visible performance, with per-frame coverage."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from scipy.spatial.transform import Rotation
from scipy.interpolate import interp1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.features import FPS, offline
from runtime.rig import FACE, OUTPUT_DIM, rotations6
from tools.landmarks import detector


def characters(sentence):
    return re.sub(r"[^\u3400-\u9fffA-Za-z0-9]", "", sentence).lower()


def distance(s, t):
    row = list(range(len(t)+1))
    for i,a in enumerate(s):
        nxt = [i+1]
        for j,b in enumerate(t):
            nxt.append(min(nxt[-1]+1,row[j+1]+1,row[j]+(a!=b)))
        row = nxt
    return row[-1]


def align(values, times, sample):
    return interp1d(times,values,axis=0,bounds_error=False,fill_value=(values[0],values[-1]))(sample)


def make_asr():
    sys.path.append(str(ROOT.parent/"speech-performance/.runtime"))
    import sherpa_onnx
    model = Path(os.getenv("ACTOR_ASR", ROOT.parent/"speech-performance/models/asr"))
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(model/"model.int8.onnx"),
              tokens=str(model/"tokens.txt"),num_threads=2,language="zh",use_itn=True)


def prepare(take, out, asr, ffmpeg, *, require_single_face=False):
    row=json.loads(take.read_text(encoding="utf8"))
    target=out/(row["id"]+".npz"); detail=target.with_suffix(".json")
    if target.is_file() and detail.is_file():
        saved=json.loads(detail.read_text(encoding="utf8"))
        if not require_single_face or saved.get("require_single_face"):
            return saved
    clip=take.parent/"performance.mp4"
    pcm=np.frombuffer(subprocess.check_output([ffmpeg,"-v","error","-i",str(clip),"-vn","-ac","1",
                      "-ar","16000","-f","f32le","pipe:1"]),dtype="<f4").copy()
    speech=asr.create_stream(); speech.accept_waveform(16000,pcm); asr.decode_stream(speech)
    words=speech.result.text.strip()
    cer=distance(characters(row["text"]),characters(words))/max(1,len(characters(row["text"])))
    aud=offline(pcm,16000)
    cap=cv2.VideoCapture(str(clip)); rate=cap.get(cv2.CAP_PROP_FPS)
    faces=[];poses=[];orientation=[];times=[]
    pose_cfg=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT/".cache/pose_landmarker.task")),
                                          running_mode=vision.RunningMode.VIDEO,num_poses=1)
    multiple_face_frames=0
    with detector(ROOT/".cache/face_landmarker.task",video=True,num_faces=2 if require_single_face else 1) as face, vision.PoseLandmarker.create_from_options(pose_cfg) as pose:
        while True:
            ok,frame=cap.read()
            if not ok: break
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if times and t<=times[-1]: t=times[-1]+1/rate
            img=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            facial=face.detect_for_video(img,round(t*1000)); body=pose.detect_for_video(img,round(t*1000))
            vector=np.full(51,np.nan,"f"); orient=np.full(3,np.nan,"f")
            multiple_face_frames+=int(len(facial.face_blendshapes)>1)
            if facial.face_blendshapes and (not require_single_face or len(facial.face_blendshapes)==1):
                index={p.category_name:p.score for p in facial.face_blendshapes[0]}
                vector=np.array([index.get(n,np.nan) for n in FACE],"f")
                mat=facial.facial_transformation_matrixes[0][:3,:3]
                u,_,v=np.linalg.svd(mat);rot=u@v
                if np.linalg.det(rot)>0:orient=Rotation.from_matrix(rot).as_rotvec()
            xy=np.full((6,3),np.nan,"f")
            if body.pose_landmarks:
                xy[:]=[[p.x,p.y,p.visibility] for p in [body.pose_landmarks[0][j] for j in (11,12,13,14,15,16)]]
            times.append(t);faces.append(vector);orientation.append(orient);poses.append(xy)
    cap.release()
    if len(times)<3: raise ValueError(str(clip)+" has too few frames")
    n=min(len(aud),int((times[-1]+1/rate)*FPS)); sample=np.arange(n)/FPS
    y=np.zeros((n,OUTPUT_DIM),"f"); mask=np.zeros_like(y,dtype=bool)
    source=np.column_stack([faces,orientation]); valid=np.isfinite(source)
    nearest=np.abs(np.asarray(times)[:,None]-sample).argmin(axis=0)
    for j in range(51):
        if valid[:,j].any():
            y[:,j]=np.interp(sample,np.asarray(times)[valid[:,j]],source[valid[:,j],j])
            mask[:,j]=valid[nearest,j]
    good=valid[:,51]
    if good.any():
        smooth=np.column_stack([np.interp(sample,np.asarray(times)[good],source[good,j]) for j in range(51,54)])
        y[:,51:57]=rotations6(smooth);mask[:,51:57]=good[nearest,None]
    probe=np.load(take.parent/"layer24_step02.npz")["features"].astype("f")
    latent_t=np.maximum(0,np.arange(len(probe))*4-1.5)/rate
    values=align(probe,latent_t,sample)
    values=(values-values.mean(axis=1,keepdims=True))/np.maximum(values.std(axis=1,keepdims=True),1e-5)
    tmp=target.with_suffix(".partial.npz")
    np.savez_compressed(tmp,audio=aud[:n].astype("f2"),y=y.astype("f2"),mask=mask,teacher=values.astype("f2"),
                        pose2d=np.asarray(poses,dtype="f2")[nearest],pts=sample,latent_t=latent_t)
    tmp.replace(target)
    split=("train" if row["actor"]==0 and row["line"] in (0,1) else
           "val" if row["actor"]==1 and row["line"]==2 else
           "test" if row["actor"]==1 and row["line"]==3 else "cross")
    # Condition labels only enter the learner when the actual soundtrack supports the requested words.
    info=dict(id=row["id"],file=target.name,source="H3",language="zh",speaker=str(row["actor"]),
              script=str(row["line"]),split=split,text=words,history=row["history"] if cer<=.25 else "",
              intended=row["text"],transcript=words,cer=round(cer,4),context_matched=cer<=.25,
              condition=row["condition"],seed=row["seed"],frames=n,video_frames=len(times),
              fps=rate,face_coverage=round(float(mask[:,:51].mean()),4),ablate_layer=row.get("ablate_layer"),
              require_single_face=require_single_face,multiple_face_frames=multiple_face_frames)
    detail.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    print(info["id"],"coverage",info["face_coverage"],"CER",info["cer"],flush=True)
    return info


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--ffmpeg",default=os.getenv("ACTOR_FFMPEG","F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe"))
    args=p.parse_args(); cv2.setNumThreads(1)
    out=ROOT/".cache/h3-prepared";out.mkdir(parents=True,exist_ok=True)
    asr=make_asr()
    while True:
        records=[prepare(f,out,asr,args.ffmpeg) for f in sorted((ROOT/".cache/teacher").glob("*/take.json"))]
        main_rows=[r for r in records if r["ablate_layer"] is None]
        temp=out/"manifest.part";temp.write_text(json.dumps({"recordings":main_rows},ensure_ascii=False),encoding="utf8")
        temp.replace(out/"manifest.json")
        if len(main_rows)>=args.until: break
        time.sleep(15)


if __name__=="__main__":main()
