"""Export the first registered matched block and the held-out first-frame block at normal speed."""

import argparse
import csv
from pathlib import Path
import subprocess

import cv2
from PIL import Image, ImageDraw, ImageFont

from h3.affect_replay import FF, IMPORT, ROOT, WORK, read, roster


EVIDENCE = ROOT/"evidence/h3-affect-round8-20261130"
TEXT = {"neutral":"中性","fear":"恐惧","sadness":"悲伤"}


def headings(path, first, second, *, right=None):
    pic = Image.new("RGB",(1024,82),(26,32,39))
    brush = ImageDraw.Draw(pic)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",24)
    sub = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",17)
    brush.text((18,6),first,font=font,fill="white")
    brush.text((18,47),second,font=sub,fill=(205,222,230))
    if right is not None:
        brush.text((530,47),right,font=sub,fill=(205,222,230))
    pic.save(path)


def encode(args):
    subprocess.run([FF,"-nostdin","-loglevel","error","-y",*map(str,args)],check=True)


def concat(parts, output):
    inputs=[]
    filters=[]
    pairs=[]
    for i,part in enumerate(parts):
        inputs.extend(["-i",part])
        cap=cv2.VideoCapture(str(part))
        n=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps=cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        samples=round(n/fps*48000)
        filters.extend([f"[{i}:v]setpts=PTS-STARTPTS[v{i}]",
                        f"[{i}:a]aresample=48000,apad,atrim=end_sample={samples},asetpts=N/SR/TB[a{i}]"])
        pairs.append(f"[v{i}][a{i}]")
    filters.append("".join(pairs)+f"concat=n={len(parts)}:v=1:a=1[v][a]")
    encode([*inputs,"-filter_complex",";".join(filters),"-map","[v]","-map","[a]",
            "-c:v","libx264","-preset","fast","-crf","18","-c:a","aac","-ar","48000","-movflags","+faststart",output])


def pair():
    if not (WORK/"teacher-gate.json").exists():
        raise RuntimeError("Both ballots must be closed before making labeled examples")
    votes={}
    for phase in ("source","ue"):
        with (WORK/"sealed"/(phase+".csv")).open(encoding="utf-8-sig",newline="") as f:
            votes[phase]={r["code"]:r["label"] for r in csv.DictReader(f)}
    outdir=WORK/"example-pair"
    outdir.mkdir(exist_ok=True)
    panel=roster()
    parts=[]
    for emotion, label in TEXT.items():
        r=next(v for v in panel if v["actor"]==0 and v["line"]==0 and v["emotion"]==emotion)
        source=IMPORT/"records"/r["id"]
        ue=WORK/"blind/ue"/(r["ue_code"]+".mp4")
        title=outdir/(emotion+".png")
        headings(title,"指令 "+label+"      "+r["text"],
                 "左  H3 原片   ·   盲评 "+votes["source"][r["source_code"]]+"                                    右  数字人回放   ·   盲评 "+votes["ue"][r["ue_code"]])
        duration=read(source/"track.json")["frames"]/30
        segment=outdir/(emotion+".mp4")
        graph=("[0:v]fps=24,scale=512:384,setsar=1[l];"
               "[1:v]fps=24,crop=ih*4/3:ih,scale=512:384,setsar=1[r];"
               "[l][r]hstack=shortest=1[p];[2:v][p]vstack=shortest=1,format=yuv420p[v]")
        encode(["-i",source/"movie.mp4","-i",ue,"-framerate","24","-loop","1","-i",title,
                "-filter_complex",graph,"-map","[v]","-map","0:a:0","-t",f"{duration:.6f}",
                "-c:v","libx264","-preset","fast","-crf","19","-c:a","aac","-ar","48000","-ac","1",segment])
        parts.append(segment)
    concat(parts,EVIDENCE/"H3原片与数字人同句回放.mp4")


def anchored():
    home=WORK/"anchor"
    rows=read(home/"design.json")["takes"]
    with (home/"sealed.csv").open(encoding="utf-8-sig",newline="") as stream:
        votes={r["code"]:r["label"] for r in csv.DictReader(stream)}
    outdir=WORK/"example-anchor"
    outdir.mkdir(exist_ok=True)
    parts=[]
    for emotion,label in TEXT.items():
        r=next(x for x in rows if x["script_index"]==2 and x["emotion"]==emotion)
        title=outdir/(emotion+".png")
        headings(title,"固定参考肖像   ·   H3 指令 "+label,
                 r["text"]+"     无声盲评 "+votes[r["blind_code"]]+"     留出台词")
        movie=home/"movies"/(r["blind_code"]+".mp4")
        part=outdir/(emotion+".mp4")
        graph=("[0:v]fps=24,scale=724:544,setsar=1,pad=1024:544:(ow-iw)/2:0:color=0x1a2027[p];"
               "[1:v][p]vstack=shortest=1,format=yuv420p[v]")
        encode(["-i",movie,"-framerate","24","-loop","1","-i",title,"-filter_complex",graph,
                "-map","[v]","-map","0:a:0","-shortest","-c:v","libx264","-preset","fast","-crf","20",
                "-c:a","aac","-ar","48000","-ac","1",part])
        parts.append(part)
    concat(parts,EVIDENCE/"固定首帧留出台词.mp4")


def switches():
    case=WORK/"control-check"
    with (case/"sealed.csv").open(encoding="utf-8-sig",newline="") as stream:
        votes={r["code"]:r["label"] for r in csv.DictReader(stream)}
    cases=read(case/"review-key.json")
    if len(votes)!=6 or set(votes)!={r["code"] for r in cases}:
        raise ValueError("The six switch votes must be sealed before making a labeled example")
    takes=read(case/"voices/voices.json")
    outdir=WORK/"switch-example"
    outdir.mkdir(exist_ok=True)
    parts=[]
    for i,take in enumerate(takes,1):
        header=Image.new("RGB",(1152,98),(25,32,39))
        brush=ImageDraw.Draw(header)
        font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",23)
        small=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",17)
        brush.text((15,5),f"同一段真人录音，三种表情指令     说话人 {i}  ·  {take['text']}",font=font,fill="white")
        inputs=[]
        for col,(label,zh) in enumerate(TEXT.items()):
            row=next(r for r in cases if r["id"]==take["id"] and r["label"]==label)
            brush.text((col*384+15,60),f"{zh}     静音盲评  {votes[row['code']]}",font=small,fill=(215,227,230))
            inputs.extend(["-i",case/"blind"/(row["code"]+".mp4")])
        title=outdir/(take["id"]+".png")
        header.save(title)
        graph=";".join(f"[{j}:v]fps=30,crop=ih*4/3:ih,scale=384:288,setsar=1[v{j}]" for j in range(3))
        graph+=";[v0][v1][v2]hstack=inputs=3:shortest=1[p];[4:v][p]vstack=shortest=1,format=yuv420p[v]"
        seg=outdir/f"{i}.mp4"
        encode([*inputs,"-i",case/"voices"/(take["id"]+".wav"),"-framerate","30","-loop","1","-i",title,
                "-filter_complex",graph,"-map","[v]","-map","3:a:0","-shortest","-c:v","libx264","-crf","17",
                "-c:a","aac","-ar","48000","-ac","1",seg])
        parts.append(seg)
    concat(parts,EVIDENCE/"小模型三种表情同声对照.mp4")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("which",choices=("pair","anchored","switch"))
    args=cli.parse_args()
    if args.which=="pair":
        pair()
    elif args.which=="anchored":
        anchored()
    else:
        switches()
