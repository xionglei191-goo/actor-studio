"""Package the native images and one common encoded audio stream for anonymous review."""
import argparse
import hashlib
import random
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy.signal import correlate

from tools.solo_performance_study.tracking import WORK, REPORT, MEDIA, read, write


FF = imageio_ffmpeg.get_ffmpeg_exe()
POLLS = ('direct','generated','reduced','delayed')
MOUTH = ('range','timed')


def review_window(take):
    # This source starts midway through the preceding phrase. Begin in the measured
    # 0.33–0.93 s silence before the complete clause, on an integer output frame.
    first = 18 if take['id']=='147_19_F_TY_163' else 0
    return first, take['frames']-first


def run(args, **kwargs):
    return subprocess.run([FF,'-hide_banner','-loglevel','error','-y',*map(str,args)],check=True,**kwargs)


def assignment():
    path = WORK/'key.json'
    if not path.exists():
        one, two = list(POLLS[:2]), list(POLLS[2:])
        rng = random.SystemRandom()
        rng.shuffle(one)
        rng.shuffle(two)
        write(path,dict(zip(one+two,'ABCD')))
    key=read(path)
    if not all(k in key for k in MOUTH):
        letters=list('EF')
        random.SystemRandom().shuffle(letters)
        key.update(zip(MOUTH,letters))
        write(path,key)
    return key


def reference(take, dest):
    raw = MEDIA/take['id']/'face.mp4'
    times = np.load(WORK/(take['id']+'-full.npz'))['seconds']
    target = (take['first_audio_frame']+np.arange(take['frames']))/30-take['source_video_offset_s']
    nearest = np.abs(times[:,None]-target).argmin(axis=0)
    cap = cv2.VideoCapture(str(raw))
    cmd = [FF,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x540',
           '-framerate','30','-i','pipe:0','-i',str(WORK/'review.m4a'),'-map','0:v','-map','1:a','-c:a','copy',
           '-threads','2','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    proc = subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        last = -1
        for index in nearest:
            while last < index:
                ok, image = cap.read()
                if not ok:
                    raise ValueError('Original clip truncated')
                last+=1
            proc.stdin.write(cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA).tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        code = proc.wait()
    if code:
        raise RuntimeError('Reference encoding error')
    return float(np.max(abs(times[nearest]-target)))


def verify(path, n, expected_audio):
    cap = cv2.VideoCapture(str(path))
    previous = None
    diffs, pts = [], []
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape!=(540,960,3):
                raise ValueError(path)
            small = cv2.resize(frame,(160,90)).astype(float)
            if previous is not None:
                diffs.append(np.mean(abs(small-previous)))
            previous=small
            pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
    finally:
        cap.release()
    if len(pts)!=n or fps!=30 or max(abs(np.array(pts)-np.arange(n)/30))>1.e-5 or max(diffs)<.08:
        raise ValueError(f'Invalid or frozen video {path}: {len(pts)} frames at {fps}')
    audio = run(['-i',path,'-map','0:a:0','-f','s16le','-ar','24000','-ac','1','pipe:1'],stdout=subprocess.PIPE).stdout
    decoded=np.frombuffer(audio,dtype='<i2').astype(float)/32768
    if len(decoded)<len(expected_audio) or len(decoded)>len(expected_audio)+1024:
        raise ValueError('Unexpected audio duration')
    nref=len(expected_audio)
    decoded=decoded[:nref]
    corr=correlate(decoded,expected_audio,mode='full',method='fft')
    shift=int(np.argmax(corr)-(nref-1))
    rho=float(np.corrcoef(decoded,expected_audio)[0,1])
    if abs(shift)>1 or rho<.96:
        raise ValueError(('Audio fidelity mismatch',shift,rho))
    return dict(frames=n,fps=fps,decoded_audio_sha256=hashlib.sha256(audio).hexdigest(),
                decoded_audio_samples=len(audio)//2,relative_to_pcm_samples=shift,pcm_correlation=rho,
                mean_pixel_change=float(np.mean(diffs)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def pack(mode):
    REPORT.mkdir(parents=True,exist_ok=True)
    take=read(WORK/'take.json')
    start,n=review_window(take)
    take=dict(take,first_audio_frame=take['first_audio_frame']+start,frames=n)
    mapping=assignment()
    original,rate=sf.read(WORK/'common.wav',start=start*800,frames=n*800)
    assert rate==24000 and len(original)==n*800
    if not (WORK/'review.m4a').exists():
        sf.write(WORK/'review.wav',original,rate,subtype='PCM_16')
        run(['-i',WORK/'review.wav','-vn','-c:a','aac','-b:a','128k',WORK/'review.m4a'])
    if mode=='reference':
        target=REPORT/'真人原声.mp4'
        maxerr=reference(take,target)
        result=dict(max_reference_image_time_error_s=maxerr,**verify(target,n,original))
    else:
        folder=WORK/('frames-mouth-only' if mode in MOUTH else 'frames-performances')
        if mode in MOUTH:
            start=0
        if not all((folder/(mode+f'-{i:04d}.png')).is_file() for i in range(start,start+n)):
            raise ValueError('Incomplete native images for '+mode)
        target=REPORT/(mapping[mode]+'.mp4')
        run(['-framerate','30','-start_number',str(start),'-i',folder/(mode+'-%04d.png'),'-i',WORK/'review.m4a',
             '-map','0:v','-map','1:a','-c:a','copy','-threads','2','-c:v','libx264','-crf','17',
             '-pix_fmt','yuv420p','-movflags','+faststart',target])
        result=verify(target,n,original)
    write(WORK/(mode+'-film.json'),result)
    print(mode,n,'frames, audio checked', flush=True)


def preview():
    """A then B, with a short silent interval and equal-sized corner labels for chat playback."""
    samples,rate=sf.read(WORK/'review.wav')
    gap=18
    sound=np.r_[samples,np.zeros(gap*800),samples]
    sf.write(WORK/'pair-audio.wav',sound,rate,subtype='PCM_16')
    out=REPORT/'A-B连续盲看.mp4'
    cmd=[FF,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x540',
         '-framerate','30','-i','pipe:0','-i',str(WORK/'pair-audio.wav'),'-map','0:v','-map','1:a',
         '-threads','2','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k',
         '-movflags','+faststart',str(out)]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    blank=np.full((540,960,3),25,np.uint8)
    try:
        for label in ('A','B'):
            if label=='B':
                for _ in range(gap):
                    process.stdin.write(blank.tobytes())
            cap=cv2.VideoCapture(str(REPORT/(label+'.mp4')))
            try:
                while True:
                    ok,frame=cap.read()
                    if not ok:
                        break
                    cv2.rectangle(frame,(19,16),(61,54),(38,45,41),-1)
                    cv2.putText(frame,label,(30,45),cv2.FONT_HERSHEY_SIMPLEX,.82,(244,245,244),2,cv2.LINE_AA)
                    process.stdin.write(frame.tobytes())
            finally:
                cap.release()
    finally:
        process.stdin.close()
        code=process.wait()
    if code:
        raise RuntimeError('Paired preview failed')
    receipt=verify(out,len(sound)//800,sound)
    write(WORK/'pair-receipt.json',receipt)
    print('Checked paired preview',receipt['frames'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('reference',*POLLS,*MOUTH,'all','pair'))
    args=ap.parse_args()
    if args.mode=='pair':
        preview()
    else:
        for mode in (('reference',*POLLS,*MOUTH) if args.mode=='all' else (args.mode,)):
            pack(mode)
