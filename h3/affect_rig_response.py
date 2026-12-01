"""Measure each permitted expression control at three amplitudes in the actual 85 mm portrait."""

import copy
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

from h3.affect_replay import CH, FACE, RIG, WORK, read, stage, write
from tools.landmarks import detector


def main():
    folder=WORK/"rig-response"
    folder.mkdir(exist_ok=True)
    neutral=next(r["p"] for r in read(WORK/"calibration.json") if r["tag"]=="cal-neutral")
    jobs=[dict(tag="cal-restA",p=neutral)]
    names=[FACE[i] for i in CH]
    for i,channel in enumerate(CH):
        for level in (30,60,90):
            packet=copy.deepcopy(neutral)
            packet["l2_face"][channel]=level/100
            jobs.append(dict(tag=f"cal-C{i:02}-{level}",p=packet))
    jobs.append(dict(tag="cal-restB",p=neutral))
    jobfile=folder/"jobs.json"
    write(jobfile,jobs)
    result=folder/"frames/result.json"
    if not result.exists():
        src=str(Path(stage.__file__).resolve())
        cmd=f"import pathlib; ns={{'__name__':'r8_response'}}; exec(compile(pathlib.Path({src!r}).read_bytes(),{src!r},'exec'),ns); ns['capture']({str(jobfile)!r},{str(result.parent)!r},{str(RIG)!r})"
        stage.call(RIG,cmd,multicast_port=27766,command_port=27776)
        end=time.monotonic()+200
        while not result.is_file():
            if time.monotonic()>end:
                raise TimeoutError("Native response calibration stalled")
            time.sleep(1)
    report=read(result)
    if report["error"] or report["images"]!=len(jobs) or report["camera"]["lens_mm"]!=85:
        raise RuntimeError("Invalid native calibration")
    vectors={}
    geometry={}
    with detector(WORK.parent/"face_landmarker.task") as face:
        for job in jobs:
            tag=job["tag"]
            im=cv2.imread(str(result.parent/(tag+".png")))
            found=face.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
            if len(found.face_blendshapes)!=1:
                raise ValueError("Face tracking lost")
            vals={v.category_name:v.score for v in found.face_blendshapes[0]}
            vectors[tag]=np.array([vals[name] for name in names])
            height,width=im.shape[:2]
            pts=np.array([(p.x*width,p.y*height) for p in found.face_landmarks[0]])
            nose_y=float(np.median(pts[[1,4,168],1]))
            geometry[tag]=np.array([np.linalg.norm(pts[386]-pts[374]),np.linalg.norm(pts[159]-pts[145]),
                                    pts[291,1]-nose_y,pts[61,1]-nose_y])
    base=(vectors["cal-restA"]+vectors["cal-restB"])*.5
    response={}
    for i,name in enumerate(names):
        tuned=[vectors[f"cal-C{i:02}-{level}"]-base for level in (30,60,90)]
        response[name]=dict(measured_same_channel=[float(v[i]) for v in tuned],
                            full_response_at_90=dict(zip(names,tuned[-1].tolist())))
    zero=(geometry["cal-restA"]+geometry["cal-restB"])*.5
    measurements={}
    for channel,component in (("eyeWideLeft",0),("eyeWideRight",1),("mouthFrownLeft",2),("mouthFrownRight",3),
                              ("mouthSmileLeft",2),("mouthSmileRight",3)):
        i=names.index(channel)
        measurements[channel]=[float((geometry[f"cal-C{i:02}-{level}"]-zero)[component]) for level in (30,60,90)]
    write(folder/"response.json",dict(camera_mm=85,jobs=len(jobs),levels=[.30,.60,.90],
          rest_repeat_max_absolute_difference=float(np.max(abs(vectors["cal-restA"]-vectors["cal-restB"]))),
          geometry_delta_pixels=measurements,
          geometry_rest_repeat_max_pixels=float(np.max(abs(geometry["cal-restA"]-geometry["cal-restB"]))),
          geometry_definition="960x540 camera. Eye aperture is the middle lid landmark distance. Corner height uses nose-referenced image y; positive means downward.",
          reference="MediaPipe re-measurement of a single isolated control with all other input channels fixed",channels=response))
    print({k:round(v["measured_same_channel"][-1],3) for k,v in response.items()},flush=True)


if __name__=="__main__":
    main()
