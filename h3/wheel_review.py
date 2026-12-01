"""Review a locked 72-clip panel using independent source and native-character ballots."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from h3 import affect_replay as replay
from h3.affect_pilot import read, save, sha
from h3.wheel_teacher import CONDITIONS, PHASES


WORK = replay.ROOT / ".cache/h3-wheel72"
EVIDENCE = replay.ROOT / "evidence/h3-wheel72-20261130"
LABELS = tuple(value[0] for value in CONDITIONS.values()) + ("看不出",)
ISSUES = {"subtitles", "cut", "multiple", "occluded", "style", "identity"}


def visual_issues(value):
    return set(value.split("|")) if value else set()


def verify_native_setup():
    targets={
        "v10_onnx":replay.ROOT/"assets/v9/models/v10-dualpath-60hz.onnx",
        "map":replay.RIG/"Content/Maps/L_BioFrameStudio.umap",
        "face":replay.RIG/"Content/BioHuman/MetaHumans/MHC_EastAsian_Host/Face/SKM_MHC_EastAsian_Host_FaceMesh.uasset",
        "body":replay.RIG/"Content/Characters/StudioHost/SKM_StudioHost_BodyMesh.uasset",
        "engine_config":replay.RIG/"Config/DefaultEngine.ini",
        "camera_check":replay.WORK/"calibration-frames/result.json",
    }
    camera=read(targets["camera_check"])["camera"]
    if camera["lens_mm"]!=85:
        raise ValueError("Unexpected study camera")
    record=dict(camera=camera["name"],lens_mm=camera["lens_mm"],resolution=[960,540],channels=[replay.FACE[i] for i in replay.CH],
                files={k:dict(sha256=sha(p),bytes=p.stat().st_size,name=p.name) for k,p in targets.items()})
    save(EVIDENCE/"回放配置.json",record,immutable=True)


def panel():
    reg = read(WORK / "registration.json")
    if reg["panel_sha256"] != sha(WORK/"panel.json") or reg["takes"] != 72:
        raise ValueError("Panel differs from its pre-generation registration")
    return read(WORK/"panel.json")


def unpack():
    rows = panel()
    receipt = read(WORK/"teacher-ready.json")
    archive = WORK/"teacher-review.zip"
    if receipt["sha256"] != sha(archive) or receipt["panel_sha256"] != sha(WORK/"panel.json"):
        raise ValueError("Mismatch in persisted Colab teacher archive")
    expected = {f"records/{r['id']}/{name}" for r in rows for name in ("movie.mp4","track.json","track.npz")}
    inputs = WORK/"input"
    with zipfile.ZipFile(archive) as z:
        if set(z.namelist()) != expected or len(z.infolist()) != len(expected) or z.testzip() is not None:
            raise ValueError("Teacher review archive is incomplete")
        for member in z.namelist():
            local = inputs/member
            if local.is_file():
                with z.open(member) as stream:
                    if hashlib.file_digest(stream,"sha256").hexdigest() != sha(local):
                        raise ValueError("Mirrored input differs from the final archive")
            else:
                z.extract(member,inputs)
    out = WORK/"blind/source"
    out.mkdir(exist_ok=True, parents=True)
    for row in rows:
        folder = inputs/"records"/row["id"]
        if not (folder/"audio.wav").is_file():
            replay.ff("-i", folder/"movie.mp4", "-map","0:a:0","-ac","1","-ar","24000","-c:a","pcm_s16le",folder/"audio.wav")
        blind = out/(row["source_code"]+".mp4")
        if not blind.is_file():
            replay.ff("-i", folder/"movie.mp4", "-map","0:v:0","-an","-sn","-map_metadata","-1","-c:v","copy",blind)
        hashes = [subprocess.check_output([replay.FF,"-nostdin","-v","error","-i",str(path),"-map","0:v:0",
                                           "-c:v","copy","-f","streamhash","-hash","sha256","-"])
                  for path in (folder/"movie.mp4",blind)]
        if hashes[0] != hashes[1]:
            raise ValueError("Anonymous video stream differs from the registered recording")
    print("Verified and anonymized", len(rows), "teacher videos", flush=True)


def cards(phase, codes=None, detail=False, prefix=""):
    movies = sorted((WORK/"blind"/phase).glob("*.mp4"))
    if codes:
        movies = [p for p in movies if p.stem in codes]
        if len(movies) != len(set(codes)):
            raise ValueError("Missing requested blind clip")
    elif len(movies) != 72:
        raise ValueError(f"The {phase} panel has {len(movies)} of 72 videos")
    dest = WORK/"cards"/phase
    dest.mkdir(exist_ok=True, parents=True)
    fractions = [.02,.15,.29,.43,.57,.71,.85,.97] if not detail else [.09,.19,.34,.50,.64,.78,.91,.99]
    per_sheet, width, height = (1,265,222) if detail else (3,190,166)
    for k in range(0,len(movies),per_sheet):
        group = movies[k:k+per_sheet]
        sheet = Image.new("RGB",(len(fractions)*width,len(group)*height),"#f4f4f4")
        d = ImageDraw.Draw(sheet)
        for r, movie in enumerate(group):
            cap = cv2.VideoCapture(str(movie))
            n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
            if n<16 or fps<=0:
                raise ValueError("Invalid anonymous video")
            for c, fraction in enumerate(fractions):
                frame = round((n-1)*fraction)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, im = cap.read()
                if not ok:
                    raise ValueError("Cannot decode " + movie.stem)
                h,w = im.shape[:2]
                if phase=="ue" and (detail or c not in (0,len(fractions)-1)):
                    im = im[int(.015*h):int(.95*h),int(.22*w):int(.78*w)]
                if detail:
                    h,w=im.shape[:2]
                    im=im[int(.06*h):int(.84*h),int(.17*w):int(.83*w)]
                image=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
                image.thumbnail((width-2,height-20))
                sheet.paste(image,(c*width+(width-image.width)//2,r*height))
                d.text((c*width+4,(r+1)*height-16),f"{movie.stem}   {frame/fps:.2f}s",fill="#181818")
            cap.release()
        name=group[0].stem if detail else prefix+f"{k//per_sheet+1:02}"
        sheet.save(dest/(name+".jpg"),quality=94)


def inspect_edges(phase, codes):
    if not codes:
        raise ValueError("Select anonymous clips for the full-frame check")
    folder = WORK/"cards"/phase
    folder.mkdir(exist_ok=True,parents=True)
    for code in codes:
        cap = cv2.VideoCapture(str(WORK/"blind"/phase/(code+".mp4")))
        try:
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if frames < 16 or fps <= 0:
                raise ValueError("Invalid anonymous movie")
            sample = range(0,frames,max(1,round(fps/6)))
            width,height = 200,150
            sheet = Image.new("RGB",(width*6,height*((len(sample)+5)//6)), "white")
            for i,index in enumerate(sample):
                cap.set(cv2.CAP_PROP_POS_FRAMES,index)
                ok,frame = cap.read()
                if not ok:
                    raise ValueError("Cannot decode anonymous movie")
                pic = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                pic.thumbnail((width-1,height-1))
                sheet.paste(pic,((i%6)*width,(i//6)*height))
        finally:
            cap.release()
        sheet.save(folder/(code+"-full.jpg"),quality=93)


def open_batch(number):
    base=WORK/"batches"/f"batch-{number:02}"
    archive=base.with_suffix(".zip")
    receipt=read(base.with_suffix(".json"))
    if receipt["batch"]!=number or receipt["sha256"]!=sha(archive):
        raise ValueError("Unexpected blind-batch digest")
    movies=WORK/"blind/source"
    movies.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(archive) as z:
        names=sorted(z.namelist())
        if len(set(names))!=12 or len(names)!=12 or not all(re.fullmatch(r"H[0-9]{5}\.mp4",n) for n in names):
            raise ValueError("Invalid anonymous batch manifest")
        for name in names:
            original=base/name
            original.parent.mkdir(exist_ok=True)
            original.write_bytes(z.read(name))
            replay.ff("-i",original,"-map","0:v:0","-an","-sn","-map_metadata","-1","-c:v","copy",movies/name)
    cards("source",[Path(n).stem for n in names],prefix=f"batch{number:02}-")
    print("Prepared 12 anonymous source sequences",number)


def pending_cards(phase):
    ballot=WORK/(phase+"-votes.csv")
    voted=set()
    if ballot.is_file():
        with ballot.open(encoding="utf-8-sig",newline="") as f:
            voted={r["code"] for r in csv.DictReader(f)}
    movies=WORK/"blind"/phase
    movies.mkdir(parents=True,exist_ok=True)
    if phase=="source":
        for row in panel():
            source=WORK/"input/records"/row["id"]
            movie=movies/(row["source_code"]+".mp4")
            if (source/"verified.json").exists() and not movie.exists():
                replay.ff("-i",source/"movie.mp4","-map","0:v:0","-an","-sn","-map_metadata","-1","-c:v","copy",movie)
    pattern = r"H[0-9]{5}" if phase == "source" else r"R[0-9]{5}"
    unseen = sorted(p.stem for p in movies.glob("*.mp4")
                    if re.fullmatch(pattern,p.stem) and p.stem not in voted)
    if unseen:
        prefix="after"+str(len(voted)).zfill(2)+"-"
        cards(phase,unseen,prefix=prefix)
        print(f"{len(unseen)} anonymous clips on {int(np.ceil(len(unseen)/3))} sheets {prefix}")
    else:
        print("All available silent clips have a recorded vote.")


def seal(phase):
    source=WORK/(phase+"-votes.csv")
    raw=source.read_bytes()
    votes=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    codes={p.stem for p in (WORK/"blind"/phase).glob("*.mp4")}
    if len(codes)!=72 or len(votes)!=72 or {v["code"] for v in votes}!=codes:
        raise ValueError("All 72 unique blind clips must receive a vote")
    for vote in votes:
        if vote["label"] not in LABELS or not visual_issues(vote["issue"]) <= ISSUES or not vote["observation"].strip():
            raise ValueError("Incomplete visual vote for " + vote["code"])
    dest=WORK/"sealed"/source.name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        if dest.read_bytes()!=raw:
            raise ValueError("Ballot already sealed with different content")
    else:
        with dest.open("xb") as f:
            f.write(raw)
    print(phase,len(votes),sha(dest))


def score():
    rows = panel()
    ballots={}
    hashes={}
    for phase in PHASES:
        path=WORK/"sealed"/(phase+"-votes.csv")
        with path.open(encoding="utf-8-sig",newline="") as f:
            ballots[phase]={v["code"]:v for v in csv.DictReader(f)}
        if len(ballots[phase])!=72:
            raise ValueError("Incomplete sealed ballot")
        hashes[phase]=sha(path)
    replay_checks=read(WORK/"retarget-checks.json")
    if replay_checks["calibration"]["camera"]["lens_mm"]!=85:
        raise ValueError("Unexpected portrait camera")
    native={v["ue_code"]:v for v in replay_checks["records"]}
    if len(native)!=72:
        raise ValueError("Missing native transfer receipts")
    recs=[]
    for r in rows:
        track=read(WORK/"input/records"/r["id"]/"track.json")
        source=ballots["source"][r["source_code"]]
        for phase in PHASES:
            vote=ballots[phase][r[phase+"_code"]]
            qualified=(track["cer"]<=.25 and track["face_coverage"]>=.90 and track["multiple_face_frames"]==0
                       and not source["issue"] and not vote["issue"])
            transfer=native[r["ue_code"]]
            if phase=="ue":
                qualified=qualified and transfer["neutral_references"]==3 and transfer["valid_fraction"]>=.90
                if transfer["protected_channels"]!=38:
                    raise ValueError("The neutral speech packet was modified outside the 13 expression channels")
            truth=CONDITIONS[r["emotion"]][0]
            recs.append(dict(phase=phase,actor=r["actor"],line=r["line"],text=r["text"],truth=truth,
                             code=r[phase+"_code"],vote=vote["label"],qualified=bool(qualified),
                             hit=truth==vote["label"],observation=vote["observation"],
                             issue=vote["issue"],source_issue=source["issue"],source_cer=track["cer"],
                             face_coverage=track["face_coverage"],multiple_face_frames=track["multiple_face_frames"],
                             neutral_references=transfer["neutral_references"] if phase=="ue" else "",
                             clipped_fraction=round(transfer["fraction_clipped"],5) if phase=="ue" else ""))
    result={}
    for phase in PHASES:
        result[phase]={}
        for label in LABELS[:-1]:
            group=[r for r in recs if r["phase"]==phase and r["truth"]==label]
            assert len(group)==8
            accepted=[r for r in group if r["qualified"]]
            by_actor=[sum(r["hit"] for r in accepted if r["actor"]==n) for n in range(2)]
            result[phase][label]=dict(n=8,raw_hits=sum(r["hit"] for r in group),usable=len(accepted),
                                      qualified_hits=sum(by_actor),by_actor=by_actor,
                                      raw_by_actor=[sum(r["hit"] for r in group if r["actor"]==n) for n in range(2)],
                                      captioned_source=sum("subtitles" in visual_issues(r["source_issue"]) for r in group),
                                      passed=sum(by_actor)>=6 and min(by_actor)>=2,
                                      confusion=dict(Counter(r["vote"] for r in group)))
    EVIDENCE.mkdir(exist_ok=True,parents=True)
    source=[r for r in recs if r["phase"]=="source"]
    all_issues=Counter(issue for r in source for issue in visual_issues(r["issue"]))
    quality=dict(subtitles=all_issues["subtitles"],
                 source_visual_issues=dict(all_issues),
                 asr_within_limit=sum(r["source_cer"]<=.25 for r in source),
                 single_face_within_limit=sum(r["face_coverage"]>=.90 and r["multiple_face_frames"]==0 for r in source))
    transfer={}
    for label in LABELS[:-1]:
        paired=Counter()
        for r in rows:
            if CONDITIONS[r["emotion"]][0]!=label:
                continue
            h=ballots["source"][r["source_code"]]["label"]==label
            u=ballots["ue"][r["ue_code"]]["label"]==label
            paired[("source_hit" if h else "source_miss")+"_"+("ue_hit" if u else "ue_miss")]+=1
        transfer[label]=dict(paired)
    save(EVIDENCE/"验证结果.json",dict(rater="Codex",panel_sha256=sha(WORK/"panel.json"),ballots=hashes,
                                   source_archive=read(WORK/"teacher-ready.json"),quality=quality,paired_raw=transfer,
                                   phases=result),immutable=True)
    with (EVIDENCE/"逐段盲评.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(recs[0]))
        writer.writeheader()
        writer.writerows(recs)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=("verify-camera","unpack","batch","prepare-native","render","cards","full","pending","seal","score"))
    cli.add_argument("--phase",choices=PHASES,default="source")
    cli.add_argument("--detail",nargs="+")
    cli.add_argument("--number",type=int,choices=range(1,7))
    args=cli.parse_args()
    if args.operation in ("verify-camera","prepare-native","render","score"):
        verify_native_setup()
    if args.operation=="unpack":
        unpack()
    elif args.operation=="batch":
        open_batch(args.number)
    elif args.operation=="prepare-native":
        replay.prepare_packets(rows=panel(),work=WORK,import_root=WORK/"input",calibration_dir=replay.WORK/"calibration-frames")
    elif args.operation=="render":
        replay.render(work=WORK)
    elif args.operation=="cards":
        cards(args.phase,args.detail,bool(args.detail))
    elif args.operation=="full":
        inspect_edges(args.phase,args.detail)
    elif args.operation=="pending":
        pending_cards(args.phase)
    elif args.operation=="seal":
        seal(args.phase)
    elif args.operation=="score":
        score()
