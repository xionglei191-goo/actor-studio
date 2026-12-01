"""Export both ballots, all 72 paired recordings and a reproducible example block."""

import csv
import subprocess
import zipfile

import cv2
import numpy as np

from h3.affect_examples import concat, encode, headings
from h3.affect_pilot import read, save, sha
from h3.affect_replay import FF
from h3.wheel_review import EVIDENCE, PHASES, WORK, panel
from h3.wheel_report import MATRIX_NAME, write_report
from h3.wheel_teacher import CONDITIONS


def decoded_media(movie, frames, fps, size):
    cap = cv2.VideoCapture(str(movie))
    count = 0
    try:
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            available, frame = cap.read()
            if not available:
                break
            if frame.shape[1::-1] != size:
                raise ValueError(f"Unexpected picture dimensions in {movie.name}")
            count += 1
    finally:
        cap.release()
    if count != frames or abs(actual_fps - fps) > .01:
        raise ValueError(f"Unexpected frame count or clock in {movie.name}")
    data = subprocess.run([FF, "-nostdin", "-v", "error", "-xerror", "-i", str(movie),
                           "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "24000",
                           "-f", "s16le", "pipe:1"], check=True, capture_output=True)
    pcm = np.frombuffer(data.stdout, dtype="<i2").astype(np.float64)
    if not pcm.size or abs(len(pcm)/24000 - count/fps) > .1:
        raise ValueError(f"Audio and video durations differ in {movie.name}")
    return pcm, dict(frames=count, fps=actual_fps, audio_samples_24khz=len(pcm), sha256=sha(movie))


def main():
    result = read(EVIDENCE / "验证结果.json")
    write_report()
    rows = panel()
    labels = {k:v[0] for k,v in CONDITIONS.items()}
    votes = {}
    for phase in PHASES:
        path = WORK/"sealed"/(phase+"-votes.csv")
        assert sha(path)==result["ballots"][phase]
        with path.open(encoding="utf-8-sig",newline="") as f:
            votes[phase] = {r["code"]:r["label"] for r in csv.DictReader(f)}
    export = WORK/"exports"
    export.mkdir(exist_ok=True)
    archive = EVIDENCE/"72组H3原片与数字人回放.zip"
    partial = archive.with_suffix(".writing")
    parts = []
    media = []
    replay_frames = {r["ue_code"]:r["frames"] for r in read(WORK/"retarget-checks.json")["records"]}
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for r in sorted(rows,key=lambda s:(s["actor"],s["line"],list(labels).index(s["emotion"]))):
            original = WORK/"input/records"/r["id"]/"movie.mp4"
            silent = WORK/"blind/ue"/(r["ue_code"]+".mp4")
            track = read(original.parent/"track.json")
            frames = replay_frames[r["ue_code"]]
            duration = frames/30
            if not silent.is_file():
                raise FileNotFoundError(silent)
            label = labels[r["emotion"]]
            path = f"人物{r['actor']+1}/{r['line']+1}-{r['text']}/{label}"
            native = export/(r["ue_code"]+".mp4")
            encode(["-i",silent,"-i",original,"-map","0:v:0","-map","1:a:0","-c","copy",
                    "-map_metadata","-1","-movflags","+faststart",native])
            first, original_media = decoded_media(original,track["video_frames"],track["fps"],(512,384))
            second, native_media = decoded_media(native,frames,30.,(960,540))
            if not np.array_equal(first,second):
                raise ValueError(f"Replay audio differs from its paired source in {native.name}")
            media.append(dict(pair=path,original=original_media,replay=native_media,
                              decoded_audio_identical=True))
            z.write(original,path+"-H3.mp4")
            z.write(native,path+"-数字人.mp4")
            if r["actor"]==0 and r["line"]==0:
                title=export/(r["source_code"]+".png")
                headings(title,"指令　"+label+"　　　"+r["text"],
                         "左　H3 原片 · 盲评 "+votes["source"][r["source_code"]],
                         right="右　数字人回放 · 盲评 "+votes["ue"][r["ue_code"]])
                part=export/("pair-"+r["source_code"]+".mp4")
                graph=("[0:v]fps=24,scale=512:384,setsar=1[l];"
                       "[1:v]fps=24,crop=ih*4/3:ih,scale=512:384,setsar=1[r];"
                       "[l][r]hstack=shortest=1[p];[2:v][p]vstack=shortest=1,format=yuv420p[v]")
                encode(["-i",original,"-i",native,"-framerate","24","-loop","1","-i",title,
                        "-filter_complex",graph,"-map","[v]","-map","0:a:0","-t",f"{duration:.6f}",
                        "-c:v","libx264","-preset","fast","-crf","19","-c:a","aac","-ar","48000","-ac","1",part])
                parts.append(part)
        for name in ("registration.json","panel.json","teacher-ready.json","retarget-checks.json"):
            z.write(WORK/name,"核验/"+name)
        for phase in PHASES:
            name=phase+"-votes.csv"
            z.write(WORK/"sealed"/name,"核验/"+name)
        save(EVIDENCE/"逐段影音核验.json",media)
        for name in ("教师验证方案.md","教师验证结果.md","回放配置.json","验证结果.json","逐段盲评.csv",MATRIX_NAME,"逐段影音核验.json"):
            z.write(EVIDENCE/name,"核验/"+name)
    with zipfile.ZipFile(partial) as z:
        assert sum(n.endswith(".mp4") for n in z.namelist())==144 and z.testzip() is None
    partial.replace(archive)
    assert len(parts)==9
    demo=EVIDENCE/"第一人物同句九种指令.mp4"
    concat(parts,demo)
    subprocess.run([FF,"-v","error","-i",str(demo),"-f","null","-"],check=True)
    artifacts = [archive,demo,*(EVIDENCE/name for name in (
        "验证结果.json","逐段盲评.csv","逐段影音核验.json","教师验证结果.md",MATRIX_NAME))]
    checks = {p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in artifacts}
    save(EVIDENCE/"交付核验.json",checks)
    print("Verified 72 source recordings, 72 native replays and nine example pairs",flush=True)


if __name__=="__main__":
    main()
