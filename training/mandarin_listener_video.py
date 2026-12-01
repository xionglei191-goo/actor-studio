"""Extract separately timed face tracks and microphones from an independent Mandarin dialogue."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from runtime.reaction_spec import FACE_NAMES
from runtime.rig import ROOT
from training.natural_listener_data import digest, remote
from training.train_reactions import write_json


REV = "884f4800f99636df94416314c4d378f9696d5aaa"
DEMO = f"https://raw.githubusercontent.com/EmoDialogCN/EmoDialog/{REV}/data/videos/test.mp4"
BLOB = "7b3b9f1ae8d2830c928990f82b66f7f078f24ef6"
CACHE = ROOT/".cache/listener-sources"
LANDMARKER = ROOT/".cache/face_landmarker.task"


def extract(video, dest, ffmpeg):
    import cv2
    import mediapipe as mp
    from tools.landmarks import detector

    ffprobe = Path(ffmpeg).with_name("ffprobe"+Path(ffmpeg).suffix)
    meta = json.loads(subprocess.check_output([str(ffprobe),"-v","error","-show_streams","-of","json",str(video)]))
    audio_info = next(v for v in meta["streams"] if v["codec_type"] == "audio")
    if audio_info.get("channels") != 2:
        raise ValueError("Two separately recorded left/right microphones are required")
    clocks = json.loads(subprocess.check_output([str(ffprobe),"-v","error","-select_streams","v:0",
                        "-show_frames","-show_entries","frame=best_effort_timestamp_time","-of","json",str(video)]))
    times = np.array([float(f["best_effort_timestamp_time"]) for f in clocks["frames"]])
    if len(times)<2 or (np.diff(times)<=0).any():
        raise ValueError("A strictly increasing video clock is required")
    raw = subprocess.check_output([str(ffmpeg),"-v","error","-nostdin","-i",str(video),"-map","0:a:0",
                                  "-ar","16000","-ac","2","-f","f32le","pipe:1"])
    audio = np.frombuffer(raw,"<f4").reshape(-1,2).T
    audio_origin = float(audio_info.get("start_time","0"))
    timeline = np.arange(audio.shape[1]*30//16000)/30 + audio_origin
    cap = cv2.VideoCapture(str(video))
    values = np.full((2,len(times),len(FACE_NAMES)+1),np.nan,"f")
    try:
        with ExitStack() as stack:
            models = [stack.enter_context(detector(LANDMARKER,video=True)) for _ in range(2)]
            for frame,time_s in enumerate(times):
                ok, img = cap.read()
                if not ok:
                    raise ValueError("Decoder ended before the reported timestamps")
                left,right = np.array_split(img,2,axis=1)
                for role,half in enumerate((left,right)):
                    small = cv2.resize(half,(480,round(half.shape[0]*480/half.shape[1])),interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
                    out = models[role].detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),
                                                         round((time_s-times[0])*1000))
                    if len(out.face_blendshapes)==1:
                        cats = {c.category_name:c.score for c in out.face_blendshapes[0]}
                        values[role,frame] = [cats[k] for k in (*FACE_NAMES,"jawOpen")]
    finally:
        cap.release()
    # Map the two presentation clocks to the same sample grid. Gaps and missing faces stay unknown.
    upper = np.searchsorted(times,timeline)
    hi = upper.clip(1,len(times)-1)
    lo = hi-1
    gap = times[hi]-times[lo]
    within = (timeline>=times[0]) & (timeline<=times[-1]) & (gap<=.085)
    w = ((timeline-times[lo])/gap).clip(0,1)
    aligned = (values[:,lo,:]*(1-w[None,:,None])+values[:,hi,:]*w[None,:,None]).astype("f")
    valid = np.isfinite(aligned).all(axis=2) & within
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f,audio=audio,face=aligned[:,:,:-1],jaw=aligned[:,:,-1],valid=valid)
    dest.with_suffix(".part").replace(dest)
    return dict(seconds=audio.shape[1]/16000, frames30=len(timeline), source_video_frames=len(times),
                audio_start_s=audio_origin,video_start_s=float(times[0]),valid_frames=valid.sum(axis=1).tolist(),
                source_sha256=digest(video.read_bytes()),landmarker_sha256=digest(LANDMARKER.read_bytes()),
                measurement="MediaPipe inferred facial coefficients from two continuous camera views",
                output_sha256=digest(dest.read_bytes()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,help="Split-screen video with synchronized left/right mono microphones")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--ffmpeg",default=os.environ.get("ACTOR_FFMPEG") or shutil.which("ffmpeg"))
    args=parser.parse_args()
    if not args.ffmpeg or args.video and not args.out:
        parser.error("Supply FFmpeg, plus an explicit output path for personal recordings")
    CACHE.mkdir(exist_ok=True,parents=True)
    video = args.video or CACHE/"example.mp4"
    dest = args.out or CACHE/"mandarin-face.npz"
    if args.video is None:
        if not video.is_file():
            video.write_bytes(remote(DEMO))
        data=video.read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=BLOB:
            raise ValueError("Official example checksum mismatch")
    summary=extract(video,dest,args.ffmpeg)
    if args.video is None:
        summary.update(source=DEMO, blob_sha1=BLOB, role="external evaluation only")
    write_json(dest.with_suffix(".json"),summary)
    print(summary,flush=True)


if __name__ == "__main__":
    main()
