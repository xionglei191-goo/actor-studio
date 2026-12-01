"""Re-measure the 13 expression channels from the actual rendered pixels and compare paired takes."""

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from h3.affect_replay import CH, FACE, IMPORT, ROOT, WORK, read, roster, write
from tools.landmarks import detector


def extract(folder=None, target=None):
    target = target or WORK / "pixel-tracks"
    target.mkdir(exist_ok=True)
    movies = sorted((folder or WORK / "blind/ue").glob("*.mp4"))
    completed = 0
    for movie in movies:
        path = target / (movie.stem + ".npz")
        if path.exists():
            continue
        stream = cv2.VideoCapture(str(movie))
        n = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        if n < 2:
            stream.release()
            continue
        rows = []
        with detector(ROOT / ".cache/face_landmarker.task", video=True) as face:
            while True:
                ok, im = stream.read()
                if not ok:
                    break
                sample = mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
                found = face.detect_for_video(sample, round(len(rows)*1000/30))
                values = {v.category_name:v.score for v in found.face_blendshapes[0]} if found.face_blendshapes else {}
                rows.append([values.get(FACE[i],np.nan) for i in CH])
        stream.release()
        if len(rows) == n:
            temp = path.with_suffix(".writing.npz")
            np.savez_compressed(temp,motion=np.array(rows,dtype="f4"))
            temp.replace(path)
            completed += 1
    print("New native pixel tracks",completed,"of",len(movies),flush=True)


def paired():
    if not (WORK / "teacher-gate.json").exists():
        raise RuntimeError("Reveal the comparison only after both independent ballots are sealed")
    values = {}
    cover = []
    for take in roster():
        with np.load(IMPORT/"records"/take["id"]/"track.npz") as source:
            motion = source["y"][:,CH].astype("f4")
            motion[~source["mask"][:,CH]] = np.nan
        with np.load(WORK/"pixel-tracks"/(take["ue_code"]+".npz")) as replay:
            pixels = replay["motion"].copy()
        cover.append(float(np.isfinite(pixels).all(1).mean()))
        values[take["actor"],take["line"],take["emotion"]] = (np.nanmedian(motion,0), np.nanmedian(pixels,0))
    result = {}
    for label in ("fear","sadness"):
        differences = {"source":[],"ue":[]}
        for person in (0,1):
            for line in range(4):
                for i,stage in enumerate(("source","ue")):
                    current = values[person,line,label][i] - values[person,line,"neutral"][i]
                    differences[stage].append(current)
        stats = {}
        for stage, series in differences.items():
            series = np.stack(series)
            stats[stage]=dict(median_of_pair_mean_absolute_difference=float(np.median(np.abs(series).mean(1))),
                              median_absolute_difference_per_channel=dict(zip([FACE[i] for i in CH],
                                                                           np.median(abs(series),axis=0).tolist())))
        result[label]=stats
    write(WORK/"paired-pixels.json", dict(pairs_per_condition=8, pixel_single_face_coverage_min=min(cover),
          definition="Within the same actor, line and seed, compare clip medians with neutral across the 13 channels. Soundtracks may differ.",
          conditions=result))
    print({k:{s:v["median_of_pair_mean_absolute_difference"] for s,v in r.items()} for k,r in result.items()})


def switches():
    folder=WORK/"control-check"
    if not (folder/"result.json").exists():
        raise RuntimeError("Seal the new-speaker ratings first")
    extract(folder/"blind",folder/"pixels")
    key=read(folder/"review-key.json")
    result={}
    for label in ("fear","sadness"):
        driver_deltas=[]
        visible_deltas=[]
        for r in (p for p in key if p["label"]==label):
            ref=next(p for p in key if p["id"]==r["id"] and p["label"]=="neutral")
            def tracks(p):
                code=p["code"]
                inputs=np.asarray([f["p"]["l2_face"] for f in read(folder/"jobs"/(code+".json"))])[:,CH]
                with np.load(folder/"pixels"/(code+".npz")) as data:
                    return inputs, data["motion"].copy()
            a,b=tracks(r)
            na,nb=tracks(ref)
            if a.shape!=b.shape or na.shape!=a.shape or nb.shape!=a.shape:
                raise ValueError("Matched recordings must have identical frame grids")
            good=np.isfinite(b).all(1)&np.isfinite(nb).all(1)
            if good.mean()<.90:
                raise ValueError("Rendered face coverage is insufficient")
            driver_deltas.append(np.abs(a[good]-na[good]).mean(0))
            visible_deltas.append(np.abs(b[good]-nb[good]).mean(0))
        values={}
        for name,data in (("driver",driver_deltas),("native_pixels",visible_deltas)):
            means=np.mean(data,axis=0)
            values[name]=dict(mean_absolute_delta=float(means.mean()),channels=dict(zip([FACE[i] for i in CH],means.tolist())))
        result[label]=values
    write(folder/"matched-pixels.json",result)
    print({k:{s:r["mean_absolute_delta"] for s,r in v.items()} for k,v in result.items()},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action",choices=("extract","compare","switch"))
    args=cli.parse_args()
    cv2.setNumThreads(1)
    if args.action=="extract":
        extract()
    elif args.action=="compare":
        paired()
    else:
        switches()
