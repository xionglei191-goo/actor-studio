"""Build matched monologue poses, with the original PCM passed into the normal H + V10 path."""
import argparse
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from scipy.spatial.transform import Rotation, Slerp

from runtime.rig import FACE, ROOT
from tools.landmarks import detector
from tools.solo_performance_study.tracking import MEDIA, REPORT, TASK, WORK, detect, read, track, write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transcript(ident):
    path=WORK/'meta_all.csv'
    if not path.exists():
        import requests
        url='https://huggingface.co/datasets/BAAI/Chinese-LiPS/resolve/db96948538811029011eee44602438a26710ecd9/meta_all.csv'
        response=requests.get(url,timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    with path.open(encoding='utf-8-sig',newline='') as f:
        return next(r['TEXT'] for r in csv.DictReader(f) if r['ID']==ident)


def clock_score(path, wav, clock_dir):
    import torch
    from tools.measure_audiovisual_offset import ClockExpert, offset_curve, read_audio, video_tiles
    sys.path.insert(0, str(clock_dir/'deps'))
    torch.set_num_threads(3)
    with detector(TASK) as tracker:
        tiles = video_tiles(path, tracker)
    expert = ClockExpert(clock_dir, 'cpu')
    return offset_curve(*expert.features(tiles, read_audio(wav)))


def calibration(folder=None):
    if folder is None:
        folder = WORK/'frames-calibrate'
    with detector(TASK) as tracker:
        def observation(tag):
            image = cv2.imread(str(folder/('cal-'+tag+'.png')))
            if image is None:
                raise FileNotFoundError(tag)
            return detect(image, tracker)
        cols = []
        for axis in 'xyz':
            pos, neg = [Rotation.from_matrix(observation(axis+s)[2]) for s in 'pm']
            cols.append((pos*neg.inv()).as_rotvec(degrees=True)/20)
        # Orientation only. Preserve the production retargeter's amplitude gain for measurement.
        jac = np.asarray(cols).T
        u, singular, vt = np.linalg.svd(jac)
        if singular.min()<.12 or singular.max()/singular.min()>3:
            raise ValueError(('Head axes not identifiable', jac, singular))
        left, right = [observation(k)[1] for k in ('bl','br')]
        eye_l, eye_r = FACE.index('eyeBlinkLeft'), FACE.index('eyeBlinkRight')
        diagonal = (left[eye_l]-left[eye_r]) + (right[eye_r]-right[eye_l])
        if abs(diagonal) < .35:
            raise ValueError('Left-right calibration ambiguous')
        return u@vt, dict(camera_rotation_per_input=jac.tolist(), singular_gains=singular.tolist(),
                          left_right_normal=bool(diagonal>0), blink_response_difference=float(diagonal))


def timed_outputs(take, filename):
    """Use the production speech planner; give it only the transcript and the speaker's original audio."""
    import torch
    from tools.check_speech_transitions import performance, serve
    from training.v10_capture_affect.replay import PCM
    torch.set_num_threads(2)
    pcm = PCM(filename)
    serve.voice = pcm
    times, frames = performance(serve.V10_MODEL_NAME, take['text'], None, pcm, history='')
    return times,frames,pcm


def roles(take):
    from tools.measure_audiovisual_offset import reference_delay
    sample = MEDIA/take['id']
    clock = read(WORK/(take['id']+'-clock.json'))
    delay = reference_delay(clock)
    if delay is None:
        raise ValueError('Ambiguous audio/video alignment; select a reliable original take')
    orient, cal = calibration()
    source = np.load(WORK/(take['id']+'-full.npz'))
    t, face = source['seconds'], source['face']
    poses = Rotation.from_matrix(source['rot'])
    rotation = (poses*poses.mean().inv()).as_rotvec()
    # Mirror labels only if a one-eye rig probe demonstrates a different side convention.
    if not cal['left_right_normal']:
        cols = [FACE.index(k.replace('Left','Right') if 'Left' in k else k.replace('Right','Left')) for k in FACE]
        face = face[:,cols]
    clock60, model, pcm = timed_outputs(take, sample/'audio.wav')
    # For a positive offset the matching sound comes later than the image.
    # The output uses sound time throughout. Every variant uses exactly this same grid.
    start = int(np.ceil(30*max(0., t[0]+delay)))
    stop = int(np.floor(30*min(len(pcm.pcm)/pcm.rate, t[-1]+1/source['fps']+delay)))
    audio_times = np.arange(start, stop)/30
    picture_times = np.clip(audio_times-delay, t[0], t[-1])
    curves = np.column_stack([np.interp(picture_times, t, v) for v in face.T])
    head = Slerp(t, Rotation.from_rotvec(rotation))(picture_times).as_rotvec() @ orient
    ix = np.rint((audio_times-clock60[0])*60).astype(int)
    if max(abs(clock60[ix]-audio_times)) > 1.e-6:
        raise ValueError('Model time not on common audio grid')
    generated = [model[k] for k in ix]
    if any(abs(p['clock']['audio_time_s']-s) > .04 for p,s in zip(generated,audio_times)):
        raise ValueError('Generated packet clocks did not track the real PCM')
    neutral = Rotation.from_quat(read(ROOT/'web/neutral.json')['Head'])
    brow = [i for i,k in enumerate(FACE) if k.startswith('brow')]
    neutral_brow = np.median(curves[:,brow],axis=0)
    direct = []
    for i,p in enumerate(generated):
        q = copy.deepcopy(p)
        values = curves[i].clip(0,1)
        q['l2_face'] = values.tolist()
        q['l1_body']['Head'] = (Rotation.from_rotvec(head[i])*neutral).as_quat().tolist()
        org = q['l3_organs']
        blinks = []
        for side,short in [('Left','l'),('Right','r')]:
            def v(prefix):
                return float(values[FACE.index(prefix+side)])
            blink = v('eyeBlink')
            blinks.append(blink)
            org['upper_lid_'+short] = blink
            org['lower_lid_'+short] = v('eyeSquint')
            yaw = np.deg2rad(34*(v('eyeLookOut')-v('eyeLookIn'))*(1 if side=='Left' else -1))
            pitch = np.deg2rad(28*(v('eyeLookUp')-v('eyeLookDown')))
            org[side.lower()+'_eye_dir'] = [np.sin(yaw)*np.cos(pitch),np.sin(pitch),np.cos(yaw)*np.cos(pitch)]
        org['blink_pulse'] = float(np.mean(blinks))
        # Actual lip contact is observed in the source image. Keep sub-visible tongue and
        # lip-depth channels at the shared audio-driven values (single frontal camera).
        pts = source['xy'][int(np.argmin(abs(t-picture_times[i])))]
        aperture = np.linalg.norm(pts[13]-pts[14]) / np.linalg.norm(pts[33]-pts[263])
        org['bilabial_seal'] = float(aperture < .008)
        direct.append(q)
    attenuated, delayed = [], []
    for i,p in enumerate(direct):
        a, b = copy.deepcopy(p), copy.deepcopy(p)
        arr = np.asarray(p['l2_face'])
        f = arr.copy()
        f[brow] = neutral_brow+.40*(arr[brow]-neutral_brow)
        a['l2_face'] = f.tolist()
        a['l1_body']['Head'] = (Rotation.from_rotvec(.40*head[i])*neutral).as_quat().tolist()
        # Smoothly return to identity time warp at both edges, avoiding jumps or repeated endpoints.
        elapsed = i/30
        length = (len(direct)-1)/30
        taper = min(1.,elapsed/.8,(length-elapsed)/.8)
        past = np.clip(i - 6*(.5-.5*np.cos(np.pi*taper)), 0, len(direct)-1)
        bface = arr.copy()
        for slot in brow:
            bface[slot] = np.interp(past,np.arange(len(direct)),curves[:,slot])
        b['l2_face'] = bface.tolist()
        headpast = np.array([np.interp(past,np.arange(len(direct)),v) for v in head.T])
        b['l1_body']['Head'] = (Rotation.from_rotvec(headpast)*neutral).as_quat().tolist()
        attenuated.append(a)
        delayed.append(b)
    tracks = dict(direct=direct, generated=generated, reduced=attenuated, delayed=delayed)
    packets = [dict(tag=f'{mode}-{i:04d}',p=p) for mode,frames in tracks.items() for i,p in enumerate(frames)]
    write(WORK/'performances.json', packets)
    write(WORK/'take.json', dict(take,frames=len(direct),fps=30,first_audio_frame=start,source_video_offset_s=delay,
          raw_source_fps=float(source['fps']),source_frames=len(t),source_sha256=digest(sample/'face.mp4'),
          wav_sha256=digest(sample/'audio.wav'), clock=clock, calibration=cal, media_source=str(sample),
          models={p.name:digest(p) for p in (ROOT/'assets/models/H-dialogue-w128-s23.onnx',
                      ROOT/'assets/v9/models/v10-dualpath-60hz.onnx') if p.is_file()}))
    sf.write(WORK/'common.wav',pcm.pcm[round(24000*start/30):round(24000*stop/30)],24000,subtype='PCM_16')
    print('Prepared',len(direct),'frames for each of',list(tracks),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['check','build'])
    ap.add_argument('id')
    ap.add_argument('--clock-dir',type=Path,default=Path('F:/colab/emotiontalk-full-20261129/round2/clock-reference'))
    opt=ap.parse_args()
    row = next(r for r in read(WORK/'screen.json')['rows'] if r['id']==opt.id)
    if opt.action=='check':
        p = MEDIA/opt.id
        track(p/'face.mp4',WORK/(opt.id+'-full.npz'))
        dst=WORK/(opt.id+'-clock.json')
        if not dst.exists():
            write(dst,clock_score(p/'face.mp4',p/'audio.wav',opt.clock_dir))
        print(read(dst),flush=True)
    else:
        row['text'] = transcript(opt.id)
        roles(row)
