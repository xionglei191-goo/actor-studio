"""Measure visible lid and lip coordination on rendered frames and original video."""
import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from tools.landmarks import detector
from tools.measure_brow_camera import audio_bounds
from tools.measure_emotional_speech import REGIONS, face_geometry


FEATURES = (*REGIONS, 'upper_lid_height', 'lower_lid_height')
PHASES = ('before', 'early', 'middle', 'late', 'offset', 'tail')


def coordinates(tracker, image):
    height, width = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    faces = tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
    if len(faces) != 1:
        return None
    pts = np.array([(p.x * width, p.y * height) for p in faces[0]])
    base = face_geometry(pts[None], mediapipe=True)[0]
    lids = []
    for a, b, upper, lower in ((33, 133, [159, 158], [145, 153]),
                                (362, 263, [385, 386], [380, 374])):
        axis = pts[b] - pts[a]
        # Signed heights above the line through the two canthi, in eye-width units.
        up = np.array([axis[1], -axis[0]]) / max(axis @ axis, 1.e-6)
        lids.append([(pts[ids].mean(0) - pts[a]) @ up for ids in (upper, lower)])
    values = np.r_[base, np.mean(lids, axis=0)]
    if base[3] < .10:
        values[[3, 7, 8]] = np.nan
    return values


def pack(values):
    return [float(x) if np.isfinite(x) else None for x in values]


def render(folder, tracker):
    manifest = json.loads((folder/'result.json').read_text(encoding='utf8'))
    if manifest['error']:
        raise ValueError(manifest['error'])
    rows = {}
    for shot in manifest['rows']:
        key = shot['label']
        image = cv2.imdecode(np.fromfile(folder/(key+'.png'), np.uint8), cv2.IMREAD_COLOR)
        values = coordinates(tracker, image)
        if values is None:
            raise ValueError(f'Face unavailable in {key}')
        rows[key] = pack(values)
    return rows


def original(folder, tracker):
    rows = {}
    for source in json.loads((folder/'manifest.json').read_text(encoding='utf8'))['files']:
        path = folder/source['file']
        start, end = audio_bounds(path)
        marks = (start-.18, start+.20, start+.48*(end-start), start+.80*(end-start), end+.20, end+.40)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(path)
            fps = capture.get(cv2.CAP_PROP_FPS)
            windows = [[] for _ in marks]
            for frame in range(min(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), int((max(marks)+.065)*fps)+1)):
                if not capture.grab():
                    break
                active = [i for i, t in enumerate(marks) if abs(frame/fps-t) <= .065]
                if not active:
                    continue
                ok, shot = capture.retrieve()
                result = coordinates(tracker, shot) if ok else None
                if result is not None:
                    for i in active:
                        windows[i].append(result)
            for phase, samples in zip(PHASES, windows):
                if len(samples) < 2:
                    continue
                median = [np.median(col[np.isfinite(col)]) if np.isfinite(col).sum() >= 2 else np.nan
                          for col in np.array(samples).T]
                key = f"front-human-{source['actor']}_{source['rep']}-{source['emotion']}-{phase}"
                rows[key] = pack(median)
        finally:
            capture.release()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('original', 'render'))
    for key in ('folder', 'model', 'output'):
        parser.add_argument('--'+key, required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with detector(args.model) as tracker:
        rows = (original if args.kind == 'original' else render)(args.folder, tracker)
    args.output.write_text(json.dumps(dict(features=FEATURES, rows=rows), allow_nan=False,
                                      separators=(',', ':')), encoding='utf8')
    print(len(rows), 'measured phase samples')

