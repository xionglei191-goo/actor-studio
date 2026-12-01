"""Replay measured teacher expression on the formal 85 mm character, keeping the rating keys private."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

import cv2
import imageio_ffmpeg
import numpy as np

from runtime.rig import FACE, ROOT
from tools.solo_performance_study import stage


WORK = ROOT/".cache/h3-affect-round8-20261130"
IMPORT = WORK/"input"
RIG = WORK/"ue/ActorStudioUE"
FF = imageio_ffmpeg.get_ffmpeg_exe()
CH = [i for i,n in enumerate(FACE) if n.startswith(("browDown","browInnerUp","browOuterUp","eyeSquint","eyeWide","mouthFrown","mouthSmile"))]


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp = p.with_name(p.name+".part")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf8")
    tmp.replace(p)


def ff(*args):
    subprocess.run([FF,"-nostdin","-v","error","-y",*map(str,args)],check=True)


def roster():
    key = IMPORT/"organizer/panel.json"
    reg = read(ROOT/"evidence/h3-affect-round8-20261130/registration.json")
    if hashlib.sha256(key.read_bytes()).hexdigest()!=reg["panel_sha256"]:
        raise ValueError("Unexpected pilot panel")
    return read(key)


def unpack(archive, digest):
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("Transferred review archive checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        if any(Path(k).is_absolute() or ".." in Path(k).parts for k in z.namelist()):
            raise ValueError("Unexpected review archive path")
        z.extractall(IMPORT)
    rows=roster()
    for row in rows:
        src=IMPORT/"records"/row["id"]
        ff("-i",src/"movie.mp4","-map","0:a:0","-ac","1","-ar","24000","-c:a","pcm_s16le",src/"audio.wav")
        blind=WORK/"blind/source"
        blind.mkdir(parents=True,exist_ok=True)
        ff("-i",src/"movie.mp4","-map","0:v:0","-an","-sn","-map_metadata","-1","-c:v","libx264","-crf","17",
           "-pix_fmt","yuv420p",blind/(row["source_code"]+".mp4"))
    print(len(rows),"anonymous source videos",flush=True)


def calibrated_centers(rows, import_root=IMPORT):
    centers={}
    for row in rows:
        if row["emotion"]!="neutral":
            continue
        with np.load(import_root/"records"/row["id"]/"track.npz",allow_pickle=False) as d:
            valid=d["mask"][:,CH].all(1)
            if valid.any():
                centers[row["actor"],row["line"]]=np.median(d["y"][valid][:,CH],axis=0)
    return centers


def prepare_packets(*, rows=None, reference_rows=None, work=WORK, import_root=IMPORT, calibration_dir=None):
    import torch
    from runtime.speaking_intent import primary_choices
    from tools.check_speech_transitions import performance, serve
    from training.v10_capture_affect.replay import PCM
    from tools.solo_performance_study.prepare import calibration
    torch.set_num_threads(2)
    serve.encoder=serve.Semantics()
    serve.director=serve.ActionDirector(serve.encoder)
    affect=primary_choices()["neutral"]["affect"]
    # Paired one-eye calibration from the same formal rig identifies left/right conventions.
    calibration_dir=calibration_dir or work/"calibration-frames"
    camera_receipt=read(calibration_dir/"result.json")
    if camera_receipt["error"] or camera_receipt["images"] != 13 or camera_receipt["camera"]["lens_mm"] != 85:
        raise ValueError("Current review camera did not complete its calibration")
    _, check=calibration(calibration_dir)
    check["camera"]=camera_receipt["camera"]
    check["virtual_shadow_maps"]=False
    source_cols=CH if check["left_right_normal"] else [
        FACE.index(FACE[i].replace("Left","Right") if "Left" in FACE[i] else FACE[i].replace("Right","Left")) for i in CH]
    column_order=[CH.index(i) for i in source_cols]
    rows=roster() if rows is None else rows
    centers=calibrated_centers(rows if reference_rows is None else reference_rows, import_root)
    stats=[]
    for r in rows:
        ident=r["ue_code"]
        src=import_root/"records"/r["id"]
        pcm=PCM(src/"audio.wav")
        serve.voice=pcm
        transcript=read(src/"track.json")["transcript"]
        tt,packets=performance(serve.V10_MODEL_NAME,transcript,affect,pcm,history="")
        with np.load(src/"track.npz",allow_pickle=False) as d:
            n=min(len(d["pts"]), int(len(pcm.pcm)*30//pcm.rate))
            ticks=d["pts"][:n].astype(float)
            if not np.allclose(ticks,np.arange(n)/30,atol=1e-6):
                raise ValueError("Teacher and playback clocks differ")
            values=d["y"][:n,source_cols]
            valid=d["mask"][:n,source_cols]
        ix=np.rint((ticks-tt[0])*60).astype(int)
        if not np.allclose(tt[ix],ticks,atol=1e-6):
            raise ValueError("V10 playback is not on the audio clock")
        others=[centers[(r["actor"],i)] for i in range(4) if i!=r["line"] and (r["actor"],i) in centers]
        residual=np.zeros_like(values) if len(others)!=3 else np.where(valid,values-np.median(others,axis=0)[column_order],0.)
        job=[]
        clipped=0
        unchanged=[i for i in range(len(FACE)) if i not in CH]
        for k,index in enumerate(ix):
            p=packets[index]
            ref=np.array(p["l2_face"],dtype=np.float64)
            face=ref.copy()
            raw=face[CH]+residual[k]
            clipped+=int(np.count_nonzero((raw<0)|(raw>1)))
            face[CH]=np.clip(raw,0,1)
            if not np.array_equal(ref[unchanged],face[unchanged]):
                raise ValueError("Protected facial motion changed")
            job.append(dict(tag=f"{ident}-{k:04}",p={**p,"l2_face":face.tolist()}))
        write(work/"jobs"/(ident+".json"),job)
        stats.append(dict(ue_code=ident,frames=n,valid_fraction=float(valid.mean()),neutral_references=len(others),
                          fraction_clipped=clipped/(13*n),protected_channels=len(unchanged)))
    write(work/"retarget-checks.json",dict(calibration=check,records=stats))
    print(len(stats),"UE jobs on the actual audio clock",flush=True)


def render(*, work=WORK, rig=RIG, jobs=None):
    target=work/"blind/ue"
    target.mkdir(parents=True,exist_ok=True)
    selection=(work/"jobs").glob("*.json") if jobs is None else jobs
    for job in sorted(selection):
        ident=job.stem
        dest=work/"renders"/ident
        report=dest/"result.json"
        if not report.exists():
            cmd=(f"import pathlib; ns={{'__name__':'r8_review'}}; src={str(Path(stage.__file__).resolve())!r}; "
                 f"exec(compile(pathlib.Path(src).read_bytes(),src,'exec'),ns); "
                 f"ns['capture']({str(job)!r},{str(dest)!r},{str(rig)!r})")
            stage.call(rig,cmd,multicast_port=27766,command_port=27776)
            deadline=time.monotonic()+max(180,len(read(job))*4)
            while not report.exists():
                if time.monotonic()>deadline:
                    raise TimeoutError("Dedicated UE camera stalled at " + ident)
                time.sleep(1)
        info=read(report)
        n=len(read(job))
        if info["error"] or info["images"]!=n:
            raise RuntimeError("Invalid native capture: "+str(info.get("error")))
        clip=target/(ident+".mp4")
        temp=target/(ident+".writing.mp4")
        ff("-framerate","30","-start_number","0","-i",dest/(ident+"-%04d.png"),"-frames:v",n,
           "-an","-map_metadata","-1","-c:v","libx264","-pix_fmt","yuv420p","-crf","17",temp)
        temp.replace(clip)
        print("Rendered",ident,n,flush=True)


def cards(phase):
    from PIL import Image, ImageDraw
    folder = {"anchor":WORK/"anchor/movies", "switch":WORK/"control-check/blind"}.get(phase,WORK/"blind"/phase)
    count = {"anchor":9, "switch":6}.get(phase,24)
    movies=sorted(folder.glob("*.mp4"))
    if len(movies)!=count:
        raise ValueError(f"Review requires the full set of {count} movies")
    out=WORK/"cards"/phase
    out.mkdir(exist_ok=True,parents=True)
    for group in range(0,len(movies),3):
        sheet=Image.new("RGB",(6*207,3*195),"#f2f2f2")
        draw=ImageDraw.Draw(sheet)
        for row,movie in enumerate(movies[group:group+3]):
            cap=cv2.VideoCapture(str(movie))
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n<12:
                raise ValueError("Review sample too short")
            for col,k in enumerate(np.linspace(0,n-1,8,dtype=int)[1:-1]):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(k))
                ok,im=cap.read()
                if not ok:
                    raise ValueError("Review movie decode failed")
                h,w=im.shape[:2]
                if phase == "anchor":
                    crop=im
                else:
                    crop=im[int(.02*h):int(.9*h),int(.17*w):int(.83*w)]
                img=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
                img.thumbnail((206,166))
                sheet.paste(img,(col*207+(207-img.width)//2,row*195))
                draw.text((col*207+5,row*195+168),f"{movie.stem}   {int(k)/cap.get(cv2.CAP_PROP_FPS):.2f} s",fill="#222")
            cap.release()
        sheet.save(out/f"{group//3+1:02}.jpg",quality=92)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["unpack","prepare","render","cards"])
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--phase",choices=["source","ue","anchor","switch"])
    opts=cli.parse_args()
    if opts.action=="unpack": unpack(opts.archive,opts.sha256)
    if opts.action=="prepare": prepare_packets()
    if opts.action=="render": render()
    if opts.action=="cards": cards(opts.phase)
