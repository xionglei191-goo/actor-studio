"""Measure only original performances for selection; also decode the sealed review films."""
import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

from runtime.rig import FACE, ROOT
from tools.landmarks import detector


WORK = ROOT / '.cache/solo-performance-20261130'
REPORT = ROOT / 'evidence/solo-performance-20261130'
MEDIA = ROOT / '.cache/speech-clock-reference/new-data'
TASK = ROOT / '.cache/face_landmarker.task'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def detect(frame, tracker, stamp=None):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = tracker.detect(image) if stamp is None else tracker.detect_for_video(image, stamp)
    if not result.face_landmarks:
        return None
    points = np.array([(q.x * frame.shape[1], q.y * frame.shape[0]) for q in result.face_landmarks[0]])
    scores = {v.category_name: v.score for v in result.face_blendshapes[0]}
    return points, np.array([scores[name] for name in FACE]), result.facial_transformation_matrixes[0][:3, :3]


def track(video, path):
    if path.exists():
        return
    cap = cv2.VideoCapture(str(video))
    times, points, face, rotations = [], [], [], []
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        with detector(TASK, video=True) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if times and t <= times[-1]:
                    raise ValueError(f'Non-increasing video clock at frame {len(times)}')
                item = detect(frame, tracker, round(1000*t))
                if item is None:
                    raise ValueError(f'Missing face at {t:.3f} in {video}')
                xy, scores, rotation = item
                times.append(t)
                points.append(xy)
                face.append(scores)
                rotations.append(rotation)
    finally:
        cap.release()
    if not times:
        raise ValueError(f'Empty video: {video}')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, seconds=times, xy=points, face=face, rot=rotations, fps=fps)


def regional_ranges(scores, rotation):
    def excursion(channels):
        values = scores[:, [FACE.index(k) for k in channels]]
        return np.mean(np.diff(np.percentile(values, (10, 90), axis=0), axis=0))
    brows = excursion(['browInnerUp','browOuterUpLeft','browOuterUpRight','browDownLeft','browDownRight'])
    cheeks = excursion(['mouthSmileLeft','mouthSmileRight','cheekSquintLeft','cheekSquintRight'])
    eye = excursion(['eyeWideLeft','eyeWideRight','eyeSquintLeft','eyeSquintRight'])
    poses = Rotation.from_matrix(np.asarray(rotation))
    angles = (poses.mean().inv() * poses).as_rotvec(degrees=True)
    head = np.linalg.norm(np.diff(np.percentile(angles, (10, 90), axis=0), axis=0))
    return [float(v) for v in (brows, cheeks, eye, head)]


def screen():
    cv2.setNumThreads(1)
    files = sorted(MEDIA.glob('*/face.mp4'))
    candidates = []
    with detector(TASK) as tracker:
        for video in files:
            cap = cv2.VideoCapture(str(video))
            fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            try:
                if n < fps*3.0:
                    continue
                scores, rotations = [], []
                for i in np.linspace(round(.12*fps), n-1-round(.12*fps), 20).astype(int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                    ok, frame = cap.read()
                    item = detect(frame, tracker) if ok else None
                    if item is not None:
                        scores.append(item[1])
                        rotations.append(item[2])
                if len(scores) == 20:
                    candidates.append(dict(id=video.parent.name, seconds=n/fps, fps=fps,
                                           spans=regional_ranges(np.asarray(scores), rotations)))
            finally:
                cap.release()
    vals = np.array([s['spans'] for s in candidates])
    ranks = np.stack([rankdata(col)/len(candidates) for col in vals.T], axis=-1)
    for row, pct in zip(candidates, ranks):
        row['percentiles'] = pct.round(3).tolist()
        row['score'] = float(.40*pct[0]+.35*pct[1]+.15*pct[2]+.10*pct[3])
    candidates.sort(key=lambda r: -r['score'])
    write(WORK/'screen.json', dict(files=len(files), channels=['brows','smile_cheek','eye_wide_squint','head_deg'],
                                   valid=len(candidates), rows=candidates))
    print(json.dumps(candidates[:10], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['screen','track'])
    parser.add_argument('video', nargs='?', type=Path)
    parser.add_argument('output', nargs='?', type=Path)
    args = parser.parse_args()
    if args.mode == 'screen':
        screen()
    else:
        track(args.video, args.output)
