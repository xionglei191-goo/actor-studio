"""Describe the measured brow and mouth movements and package reproducible replay evidence."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont

import round7_results as r
from round5_geometry import NAMES,PROJECT,detector,measure

EVIDENCE=PROJECT/"evidence/emotiontalk-v10-20261129"


def geometry(phase):
    root,panel,data=r.decoded(phase)
    modes=("PP","PC","CP","CC","RR") if phase=="diagnosis" else ("PP",r.read(r.ROOT/"selection.json")["selected"])
    records=[]
    with detector(PROJECT/".cache/face_landmarker.task") as tracker:
        for v in panel:
            uid=v["source_id"]
            curves={}
            seen={}
            for m in modes:
                for e in ("neutral","anger","sadness"):
                    lookup=(m if e!="neutral" else {"PC":"PP","CC":"CP"}.get(m,m))
                    ident=data[uid,lookup,e]["id"]
                    if ident not in seen:
                        cap=cv2.VideoCapture(str(root/"blind-movies"/(ident+".mp4")))
                        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        values=[]
                        for at in np.rint(np.linspace(0,n-1,9)).astype(int):
                            cap.set(cv2.CAP_PROP_POS_FRAMES,int(at))
                            ok,frame=cap.read()
                            if not ok:
                                raise IOError("Cannot decode registered camera")
                            values.append(measure(frame,tracker))
                        cap.release()
                        seen[ident]=np.array(values)
                    curves[m,e]=seen[ident]
            valid=np.all(np.isfinite(np.stack(list(curves.values()))),axis=(0,2))
            assert valid.sum()>=7
            means={m:{e:curves[m,e][valid].mean(axis=0).tolist() for e in ("neutral","anger","sadness")} for m in modes}
            records.append(dict(voice=uid,valid_times=int(valid.sum()),unique_clips=len(seen),means=means))
    avg={}
    for m in modes:
        abs_mean={e:np.mean([x["means"][m][e] for x in records],axis=0) for e in ("neutral","anger","sadness")}
        avg[m]={e:dict(absolute=dict(zip(NAMES,a)),from_neutral=dict(zip(NAMES,a-abs_mean["neutral"]))) for e,a in abs_mean.items()}
    result=dict(units="fraction of interocular distance",geometry=NAMES,matched_unique_images=sum(x["valid_times"]*x["unique_clips"] for x in records),
                aggregate=avg,records=records)
    r.put(r.ROOT/phase/"geometry.json",result)
    print("Measured paired brow, eye, corner geometry",phase,result["matched_unique_images"],flush=True)


def archive(phase):
    root,panel,rows=r.decoded(phase)
    path=r.DROP/f"v10-round7-{phase}-movies.zip"
    motions={r0["anonymous"]:r0["sha256"] for f in (root/"organizer/captures").glob("*/movies.json") for r0 in r.read(f)}
    assert len(motions)==len(rows)
    if not path.exists():
        temp=path.with_suffix(".partial")
        with zipfile.ZipFile(temp,"w") as stream:
            for ident,digest in sorted(motions.items()):
                movie=(root/"blind-movies"/(ident+".mp4")).read_bytes()
                assert hashlib.sha256(movie).hexdigest()==digest
                stream.writestr(zipfile.ZipInfo(ident+".mp4"),movie)
            stream.writestr(zipfile.ZipInfo("SOURCES.txt"),"Speech from AISHELL-1, Beijing Shell Shell Technology Co., Ltd. "
                "https://www.openslr.org/33/ (Apache-2.0). Digital performances from the ActorStudio frozen private camera.")
        temp.replace(path)
    with zipfile.ZipFile(path) as stream:
        assert set(stream.namelist())=={x+".mp4" for x in motions}|{"SOURCES.txt"}
        assert all(hashlib.sha256(stream.read(i+".mp4")).hexdigest()==h for i,h in motions.items())
    print("Verified archived clips",phase,len(motions),flush=True)


def original_replays():
    root,panel,rows=r.decoded("diagnosis")
    prior=r.ROOT.parent/"round6/external"
    keys={(x["voice"],x["edition"],x["emotion"]):x["anonymous"] for x in r.read(prior/"organizer/key.json")}
    raw=[]
    for v in panel:
        uid=v["source_id"]
        for mode,edition in (("PP","published"),("RR","candidate")):
            for e in ("neutral","anger","sadness"):
                old=prior/"movies"/(keys[uid,edition,e]+".mp4")
                new=root/"blind-movies"/(rows[uid,mode,e]["id"]+".mp4")
                caps=[cv2.VideoCapture(str(p)) for p in (old,new)]
                counts=[int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps]
                assert counts[0]==counts[1] and counts[0]>9
                for frame in np.rint(np.linspace(0,counts[0]-1,9)).astype(int):
                    imgs=[]
                    for c in caps:
                        c.set(cv2.CAP_PROP_POS_FRAMES,int(frame))
                        ok,image=c.read()
                        assert ok and image.shape==(560,800,3)
                        imgs.append(image[61:451,207:597].astype(np.int16))
                    raw.append(float(np.abs(imgs[0]-imgs[1]).mean()))
                for c in caps:
                    c.release()
    r.put(root/"native-repeat.json",dict(native_pairs=len(raw)//9,measured_frames=len(raw),mean_pixel_error=float(np.mean(raw)),
        median_frame_error=float(np.median(raw)),worst_frame_error=float(max(raw)),scale="mean absolute BGR value in registered face crop, 0-255"))
    print("Verified reproduction of archived native cameras",len(raw)//9,"paired clips",flush=True)


def demo():
    root,panel,data=r.decoded("confirmation")
    decision=r.read(r.ROOT/"results.json")
    mode=decision["selected"]
    uid=min(v["source_id"] for v in panel)
    expected=[]
    total_frames=0
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",26)
    dest=EVIDENCE/"v10-round7-paired-expression-demo.mp4"
    with tempfile.TemporaryDirectory(dir=r.ROOT) as temp:
        temp=Path(temp)
        movie=temp/"video.mp4"
        args=[ff,"-v","error","-y","-f","rawvideo","-pixel_format","bgr24","-video_size","1280x500","-framerate","30",
              "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p",str(movie)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as video:
            for e in ("neutral","anger","sadness"):
                a=data[uid,"PP",e]["id"]
                b=a if e=="neutral" and mode=="PC" else data[uid,mode,e]["id"]
                paths=[root/"blind-movies"/(i+".mp4") for i in (a,b)]
                caps=[cv2.VideoCapture(str(p)) for p in paths]
                t=[int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps]
                assert t[0]==t[1] and t[0]>15
                title=Image.new("RGB",(1280,52),(21,33,33))
                draw=ImageDraw.Draw(title)
                draw.text((14,3),"发布版  ·  "+r.LABELS[e],font=font,fill="white")
                draw.text((654,3),"回放组合 "+mode+"  ·  "+r.LABELS[e],font=font,fill="white")
                header=cv2.cvtColor(np.asarray(title),cv2.COLOR_RGB2BGR)
                for j in range(t[0]):
                    frames=[c.read() for c in caps]
                    assert all(ok and im.shape==(560,800,3) for ok,im in frames)
                    side=np.hstack([cv2.resize(im,(640,448),interpolation=cv2.INTER_AREA) for _,im in frames])
                    video.stdin.write(np.vstack((header,side)).tobytes())
                for c in caps:
                    c.release()
                pcm=subprocess.check_output([ff,"-v","error","-i",str(paths[0]),"-vn","-map","0:a:0","-ar","16000","-ac","1","-f","s16le","-"])
                n=round((total_frames+t[0])*16000/30)-round(total_frames*16000/30)
                assert abs(len(pcm)/2-n)<=1024
                expected.append(pcm[:2*n].ljust(2*n,b"\0"))
                total_frames+=t[0]
            video.stdin.close()
            if video.wait()!=0:
                raise IOError("Unable to encode the paired camera demo")
        audio=b"".join(expected)
        partial=dest.with_suffix(".partial.mp4")
        subprocess.run([ff,"-v","error","-y","-i",str(movie),"-ar","16000","-ac","1","-f","s16le","-i","pipe:0",
            "-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","80k","-movflags","+faststart",str(partial)],input=audio,check=True)
        cap=cv2.VideoCapture(str(partial))
        got=0
        while True:
            ok,im=cap.read()
            if not ok:
                break
            assert im.shape==(500,1280,3)
            got+=1
        cap.release()
        assert got==total_frames
        pcm=subprocess.check_output([ff,"-v","error","-i",str(partial),"-vn","-map","0:a:0","-ar","16000","-ac","1","-f","s16le","-"])
        observed=np.frombuffer(pcm,dtype="<i2")
        assert abs(len(observed)-len(audio)//2)<=1024
        agreements=[]
        at=0
        for part in expected:
            original=np.frombuffer(part,dtype="<i2")
            compare=observed[at:at+len(original)]
            score=float(np.corrcoef(compare,original[:len(compare)])[0,1])
            assert score>=.98
            agreements.append(score)
            at+=len(original)
        partial.replace(dest)
    r.put(r.ROOT/"demo-verification.json",dict(voice=uid,selection_rule="alphabetically first holdout recording",frames=total_frames,
           duration_seconds=total_frames/30,speech_correlations=agreements,sha256=r.checksum(dest)))
    print("Verified paired demo",total_frames,"frames",flush=True)


def package():
    study=r.ROOT
    files={}
    for part in ("panel","replay","queue","progress","results","evidence","phone","report"):
        src=Path(__file__).with_name("round7_"+part+".py")
        files["methods/"+src.name]=src
    for name in ("registration.json","selection.json","results.json","diagnosis/geometry.json","diagnosis/native-repeat.json","confirmation/geometry.json",
                 "diagnosis/capture-receipt.json","confirmation/capture-receipt.json","diagnosis/ballots/lock.json",
                 "confirmation/ballots/lock.json","phonetics/replay.json","phonetics/visible.json","phonetics/gate.json","demo-verification.json"):
        files[name]=study/name
    for phase in ("diagnosis","confirmation"):
        for p in (study/phase/"organizer/captures").glob("*/*.json"):
            if p.name in ("movies.json","audio-check.json","audit.json"):
                files[f"{phase}/receipts/{p.parent.name}/{p.name}"]=p
    for p in study.glob("checks/*.json"):
        files["checks/"+p.name]=p
    hashes={k:r.checksum(p) for k,p in files.items()}
    target=r.DROP/"v10-round7-methods-and-evidence.zip"
    temp=target.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for k,p in sorted(files.items()):
            archive.writestr(zipfile.ZipInfo(k),p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo("sha256.json"),json.dumps(hashes,indent=2).encode())
    with zipfile.ZipFile(temp) as archive:
        assert all(hashlib.sha256(archive.read(k)).hexdigest()==d for k,d in hashes.items())
    temp.replace(target)
    print("Verified methods and evidence files",len(files),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="geometry":
        geometry(sys.argv[2])
    elif sys.argv[1]=="archive":
        archive(sys.argv[2])
    elif sys.argv[1]=="demo":
        demo()
    elif sys.argv[1]=="repeat":
        original_replays()
    elif sys.argv[1]=="package":
        package()
    else:
        raise ValueError("Unknown evidence action")

