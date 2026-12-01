"""Measure source speech video and rendered portraits in the same image-plane landmark coordinates."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np

from tools.landmarks import detector
from tools.measure_emotional_speech import REGIONS, face_geometry, speech_interval


def audio_bounds(path):
    rate=24000
    pcm=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(path),
                                 '-map','0:a:0','-ac','1','-ar',str(rate),'-f','f32le','pipe:1'])
    return speech_interval(np.frombuffer(pcm,dtype='<f4'),rate)


def sample_video(path,tracker,onset,offset):
    capture=cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot read {path}')
        fps=capture.get(cv2.CAP_PROP_FPS)
        count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 20<=fps<=100 or offset>count/fps+.07:
            raise ValueError(f'Audio and video clocks disagree for {path}')
        times={'preparing':onset-.18,'first_voice':onset+.20,'middle':onset+.45*(offset-onset),
               'late':onset+.78*(offset-onset),'releasing':offset+.20}
        windows={k:[] for k in times}
        selected={i for t in times.values() for i in range(max(0,int(np.ceil((t-.065)*fps))),
                                                           min(count,int(np.floor((t+.065)*fps))+1))}
        for i in range(max(selected)+1):
            if not capture.grab():
                break
            if i not in selected:
                continue
            ok,image=capture.retrieve()
            if not ok:
                continue
            h,w=image.shape[:2]
            rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            result=tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)).face_landmarks
            if len(result)!=1:
                continue
            points=np.array([[(p.x*w,p.y*h) for p in result[0]]])
            geom=face_geometry(points,mediapipe=True)[0]
            for name,t in times.items():
                if abs(i/fps-t)<=.065:
                    windows[name].append(geom)
        result={}
        for name,frames in windows.items():
            if len(frames)<2:
                continue
            values=np.array(frames)
            median=np.median(values,axis=0).tolist()
            lids=values[values[:,3]>=.10,3]
            median[3]=float(np.median(lids)) if len(lids)>=2 else None
            result[name]=dict(frames=len(values),geometry=median)
        return result
    finally:
        capture.release()


def measure(corpus,reference,model):
    files=json.loads((corpus/'manifest.json').read_text(encoding='utf8'))['files']
    records=json.loads(reference.read_text(encoding='utf8'))['recordings']
    lookup={(r['actor'],r['emotion'],r['intensity'],r['sentence'],r['repetition']):r for r in records}
    samples=[]
    with detector(model) as tracker:
        for row in files:
            ref=lookup.get((row['actor'],row['emotion'],1 if row['emotion']=='neutral' else 2,2,row['rep']))
            path=corpus/row['file']
            onset,offset=audio_bounds(path)
            windows=sample_video(path,tracker,onset,offset)
            samples.append(dict(actor=row['actor'],emotion=row['emotion'],rep=row['rep'],source=row['file'],
                                onset_s=float(onset),offset_s=float(offset),
                                onset_difference_from_separate_wav_s=float(onset-ref['start']) if ref else None,
                                windows=windows))
    return dict(features=REGIONS,source_clips=len(files),audio_clock='embedded original video track',rows=samples)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ('corpus','reference','model','output'):
        parser.add_argument('--'+option,required=True,type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    data=measure(args.corpus,args.reference,args.model)
    args.output.write_text(json.dumps(data,allow_nan=False,separators=(',',':')),encoding='utf8')

