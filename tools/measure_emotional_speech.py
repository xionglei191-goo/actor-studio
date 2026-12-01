"""Measure facial motion in matched RAVDESS speech and compare it with a rendered face.

The original OpenFace tracks and WAV files stay in their publisher-provided ZIPs.
The geometry below is expressed relative to the eyes, in the image plane.
"""
import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

EMOTIONS = ('neutral', 'calm', 'joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise')
REGIONS = ('inner_brow', 'outer_brow', 'brow_distance', 'eye_opening',
           'lip_width', 'lip_opening', 'corner_lift')
ACTION_UNITS = ('01', '02', '04', '05', '06', '07', '09', '10', '12', '15', '20', '23', '25', '26')
PHASES = ('before', 'first_sixth', 'second_sixth', 'third_sixth',
          'fourth_sixth', 'fifth_sixth', 'last_sixth', 'after')


def face_geometry(points, *, mediapipe=False):
    """Compare corresponding visible features of OpenFace-68 and MediaPipe-478."""
    if mediapipe:
        outer_eyes, inner_eyes = (33, 263), (133, 362)
        upper = ((159, 158), (385, 386))
        lower = ((145, 153), (380, 374))
        brow_in, brow_out = ((55, 107), (285, 336)), ((46, 70), (276, 300))
        corners, lips = (61, 291), (13, 14)
    else:
        outer_eyes, inner_eyes = (36, 45), (39, 42)
        upper = ((37, 38), (43, 44))
        lower = ((41, 40), (47, 46))
        brow_in, brow_out = ((21,), (22,)), ((17,), (26,))
        corners, lips = (48, 54), (62, 66)

    eyes = (points[:, outer_eyes] + points[:, inner_eyes]) * .5
    across = eyes[:, 1] - eyes[:, 0]
    scale = np.maximum(np.linalg.norm(across, axis=1), 1.e-6)
    right = across / scale[:, None]
    down = np.column_stack((-right[:, 1], right[:, 0]))
    rel = points - eyes.mean(axis=1)[:, None, :]
    x = np.einsum('nki,ni->nk', rel, right) / scale[:, None]
    y = np.einsum('nki,ni->nk', rel, down) / scale[:, None]

    inner_height = np.mean([y[:, eye] - y[:, brow].mean(1) for eye, brow in zip(inner_eyes, brow_in)], 0)
    outer_height = np.mean([y[:, eye] - y[:, brow].mean(1) for eye, brow in zip(outer_eyes, brow_out)], 0)
    knit = x[:, brow_in[1]].mean(1) - x[:, brow_in[0]].mean(1)
    lids = []
    for side in range(2):
        width = np.maximum(abs(x[:, outer_eyes[side]] - x[:, inner_eyes[side]]), .05)
        lids.append((y[:, lower[side]].mean(1) - y[:, upper[side]].mean(1)) / width)
    lip_width = x[:, corners[1]] - x[:, corners[0]]
    lip_opening = y[:, lips[1]] - y[:, lips[0]]
    corner_lift = y[:, lips].mean(1) - y[:, corners].mean(1)
    return np.column_stack((inner_height, outer_height, knit, np.mean(lids, 0), lip_width, lip_opening, corner_lift))


def speech_interval(data, rate):
    """Find the first and last runs of audible speech in these isolated 3–5 second trials."""
    wave = np.asarray(data, dtype=np.float64)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    block = round(rate * .01)
    frames = wave[:len(wave) // block * block].reshape(-1, block)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    active = rms > .030 * np.percentile(rms, 98)
    runs = np.flatnonzero(np.convolve(active.astype(int), np.ones(3, int), 'valid') == 3)
    if not len(runs):
        raise ValueError('No speech interval found in the paired WAV')
    return runs[0] * block / rate, (runs[-1] + 3) * block / rate


def reference(landmarks, audio):
    import pandas as pd
    names = ['timestamp', 'confidence', 'pose_Rx', 'pose_Ry', 'AU45_r', 'gaze_angle_x', 'gaze_angle_y']
    features = ['AU' + au + '_r' for au in ACTION_UNITS]
    positions = [axis + '_' + str(i) for axis in ('x', 'y') for i in range(68)]
    result, excluded = [], []
    with ZipFile(landmarks) as faces, ZipFile(audio) as sounds:
        for path in sorted(faces.namelist()):
            code = Path(path).stem.split('-')
            if len(code) != 7 or code[:2] != ['01', '01']:
                continue
            _, _, emo, strength, sentence, repetition, actor = code
            wav = 'Actor_' + actor + '/03-' + '-'.join(code[1:]) + '.wav'
            wave, rate = sf.read(BytesIO(sounds.read(wav)), dtype='float32')
            onset, offset = speech_interval(wave, rate)
            table = pd.read_csv(faces.open(path), usecols=names + features + positions, skipinitialspace=True)
            times = table.timestamp.to_numpy()
            duration_error = times[-1] - len(wave) / rate
            if abs(duration_error) > .13:
                excluded.append(dict(recording=path, duration_error_s=float(duration_error)))
                continue
            xy = np.stack([table[[f'{axis}_{i}' for i in range(68)]].to_numpy() for axis in ('x', 'y')], axis=-1)
            regions = face_geometry(xy)
            values = np.column_stack((regions, table[features], table[['gaze_angle_x', 'gaze_angle_y']]))
            ok = ((table.confidence >= .85) & (abs(table.pose_Rx) < .45) & (abs(table.pose_Ry) < .45)).to_numpy()
            blinking = (table.AU45_r.to_numpy() > 1.7) | (regions[:, 3] < .10)
            values[blinking, REGIONS.index('eye_opening')] = np.nan
            edges = np.linspace(onset, offset, 7)
            windows = [(onset - .32, onset - .08), *zip(edges[:-1], edges[1:]), (offset + .08, offset + .32)]
            rows = []
            for lo, hi in windows:
                sample = values[ok & (times >= lo) & (times < hi)]
                row = [float(np.median(col[np.isfinite(col)])) if np.isfinite(col).sum() >= 2 else None
                       for col in sample.T]
                rows.append(row)
            result.append(dict(actor=int(actor), emotion=EMOTIONS[int(emo)-1], intensity=int(strength),
                               sentence=int(sentence), repetition=int(repetition), start=onset, end=offset,
                               frames=len(times), valid_frames=int(ok.sum()), phases=rows))
    return dict(regions=[*REGIONS, *features, 'gaze_angle_x', 'gaze_angle_y'], phases=PHASES,
                recordings=result, excluded_duration=excluded)


def actor_split(actor):
    # Even/odd recording IDs form sex-balanced pairs in this dataset.
    group = ((actor - 1) // 2) % 4
    return ('train', 'train', 'development', 'heldout')[group]


def paired_recordings(report):
    neutral = {(r['actor'], r['sentence'], r['repetition']): np.asarray(r['phases'], float)
               for r in report['recordings'] if r['emotion'] == 'neutral'}
    for r in report['recordings']:
        if r['emotion'] == 'neutral':
            continue
        control = neutral.get((r['actor'], r['sentence'], r['repetition']))
        if control is not None:
            yield r, np.asarray(r['phases'], float) - control


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--landmarks', required=True, type=Path)
    parser.add_argument('--audio', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = reference(args.landmarks, args.audio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')), encoding='utf8')
    print(len(result['recordings']), 'matched speech recordings')
