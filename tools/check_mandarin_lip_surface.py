"""Prepare recorded Mandarin lip poses for the studio camera, and measure the resulting head-local geometry."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from runtime.articulation import JawRefiner
from runtime.bioframe_stream import _NEUTRAL_FRAME_219, build_bioframes_for_chunk
from runtime.features import offline
from runtime.rig import FACE
from tools.check_speech_articulators import capture, choose_recordings
from tools.measure_lip_projection import measure_track


HIGH_VOWELS = {'i': 'yi1', 'u': 'wu1', 'ü': 'yu1'}
PHASES = (.25, .55, .82)
REVIEW_PLAN = {'arousal': .2, 'restraint': .1, 'valence': 0.}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False), encoding='utf-8')


def poses(path, start, end, text, *, affect=None):
    sr, pcm, _, _ = capture(path)
    sound = pcm[round(start * sr):round(end * sr)].astype('f') / 32768.
    features = offline(sound if sound.ndim == 1 else sound.mean(axis=1), sr)
    neutral = np.repeat(_NEUTRAL_FRAME_219[None], len(features), axis=0)
    driver = JawRefiner(text, affect=affect, prepared=affect is not None)
    rows, tongue = driver.push_with_tongue(features, neutral, final=True)
    depth = None
    if len(rows) and driver.lip_projection is not None:
        depth = driver.lip_projection.corrections(rows[:, :len(FACE)], driver.last_bilabial, driver.projection_targets)
    frames = build_bioframes_for_chunk(rows, tongue, driver.last_bilabial,
                 plan=REVIEW_PLAN, lip_forward=depth,
                 sample_start=0, pcm_samples=800*len(rows), sample_rate=24000,
                 frame_start=0, utterance_id='mandarin-lip-review')
    return frames, rows, driver.last_bilabial


def prepare(captures, job, manifest, full):
    _, _, cases = choose_recordings(captures)
    groups = defaultdict(list)
    for case, categories in cases.items():
        for group in categories:
            groups[group].append(case)
    samples, labels = [], {}

    def append(packet, **info):
        label = f'front-{len(samples):04d}'
        samples.append({'label': label, 'packet': packet})
        labels[label] = info

    rest = build_bioframes_for_chunk(_NEUTRAL_FRAME_219[None], np.zeros((1, 4)), [0.],
              plan=REVIEW_PLAN, sample_start=0, pcm_samples=800, sample_rate=24000, frame_start=0, utterance_id='rest')[0]
    append(rest, kind='rest')
    for form in HIGH_VOWELS:
        for path, start, end, char in sorted(groups['F/' + form]):
            speaker = path.name.split('_')[1]
            common = dict(speaker=speaker, source=path.name, start=start, end=end, recorded=char)
            frames, _, _ = poses(path, start, end, char)
            for phase in PHASES:
                at = round((len(frames)-1)*phase)
                append(frames[at], kind='recorded', form=form, text=char, phase=phase, **common)
            # The same sound drives all three targets. This isolates horizontal lip control
            # from consonants, loudness, timing and the speaker's voice.
            if form == 'i':
                for other, other_token in HIGH_VOWELS.items():
                    frames, _, _ = poses(path, start, end, other_token)
                    for phase in (.55, .82):
                        append(frames[round((len(frames)-1)*phase)], kind='controlled', form=other,
                               text=other_token, phase=phase, **common)
    if full:
        for group, candidates in sorted(groups.items()):
            path, start, end, char = min(candidates, key=lambda r: (round(abs(r[2]-r[1]-.30), 4), r[0].name))
            frames, rows, seals = poses(path, start, end, char)
            onset = max(1, (len(frames)+1)//2)
            if group in ('I/b', 'I/p', 'I/m'):
                indices = [int(np.argmax(seals[:onset]))]
            elif group == 'I/f':
                indices = [int(np.argmax(rows[:onset, FACE.index('mouthRollLower')]))]
            else:
                phases = PHASES if group.startswith('F/') else (.20,)
                indices = [round((len(frames)-1)*t) for t in phases]
            for i in indices:
                append(frames[i], kind='inventory', form=group, source=path.name, text=char,
                       start=start, end=end, frame=i, frames=len(frames))
    write(job, dict(name=job.stem.removesuffix('-job'), samples=samples, settings={'settle': 10}))
    write(manifest, labels)


def camera_geometry(path, tracker):
    import cv2
    import mediapipe as mp

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read {path}')
    h, w = image.shape[:2]
    landmarks = tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                        data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))).face_landmarks
    if len(landmarks) != 1:
        raise ValueError(f'Expected one face in {path}')
    xy = np.array([(p.x*w, p.y*h) for p in landmarks[0]])
    axis = xy[[362, 263]].mean(0) - xy[[33, 133]].mean(0)
    scale = np.linalg.norm(axis)
    x = axis / scale
    points = np.column_stack((xy @ x, xy @ [-x[1], x[0]])) / scale
    edge = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
    return [abs(points[78, 0]-points[308, 0]), abs(points[13, 1]-points[14, 1]),
            cv2.contourArea(points[edge].astype('f'))]


def measure(capture_path, manifest, out, landmarker=None):
    poses = read(capture_path)
    if poses['error']:
        raise RuntimeError(poses['error'])
    labels = read(manifest)
    rows = poses['rows']
    if set(labels) != {r['label'] for r in rows} or len(rows) != len(labels):
        raise ValueError('Every requested pose must have exactly one native capture')
    rest = next(i for i, r in enumerate(rows) if labels[r['label']]['kind'] == 'rest')
    values = measure_track(rows, rest)
    screen = {}
    if landmarker:
        from tools.landmarks import detector
        with detector(landmarker) as tracker:
            for label in labels:
                screen[label] = camera_geometry(capture_path.with_name(label+'.png'), tracker)
    measurements, by_condition = [], defaultdict(dict)
    for row, geometry in zip(rows, values):
        info = labels[row['label']]
        coords = screen.get(row['label'], [])
        measurements.append(dict(**info, label=row['label'], mm=geometry.round(4).tolist(),
                                 screen=np.round(coords, 7).tolist()))
        if info['kind'] in ('recorded', 'controlled') and info['phase'] >= .55:
            key = (info['kind'], info['speaker'], info['phase'], info.get('emotion'))
            by_condition[key][info['form']] = np.r_[geometry, coords]
    summaries = {}
    for kind in ('controlled', 'recorded'):
        matched = [v for k, v in by_condition.items() if k[0] == kind and set(v) == set(HIGH_VOWELS)]
        deltas = np.array([v['ü']-v['u'] for v in matched])
        spans = np.array([v['i'][2]-v['u'][2] for v in matched])
        summaries[kind] = dict(matched=len(matched),
            wider_front_rounded=int(sum(v['ü'][2] > v['u'][2] for v in matched)),
            ordered_all_three=int(sum(v['i'][2] > v['ü'][2] > v['u'][2] for v in matched)),
            median_y_minus_u_mm=np.median(deltas[:, :3], axis=0).round(4).tolist(),
            median_fraction_of_i_to_u_width=round(float(np.median(deltas[:, 2] / spans)), 4))
        if screen:
            h = summaries[kind]
            for form in HIGH_VOWELS:
                h[form + '_screen_median'] = np.median([v[form][3:] for v in matched], axis=0).round(5).tolist()
            h['inner_width_fraction_y_between_u_i'] = round(float(np.median([
                (v['ü'][3]-v['u'][3]) / (v['i'][3]-v['u'][3]) for v in matched])), 4)
            h['both_rounded_openings_smaller_than_i'] = sum(
                int(max(v['u'][5], v['ü'][5]) < v['i'][5]) for v in matched)
            h['central_opening_each_pose'] = sum(int(min(vowel[4] for vowel in v.values()) > .005) for v in matched)
    write(out, dict(channels=['upper_forward_mm', 'lower_forward_mm', 'outside_corner_distance_mm'],
                    screen_channels=['inner_width_over_eye_distance', 'central_height_over_eye_distance',
                                     'inner_area_over_eye_distance_squared'],
                    comparison=summaries, poses=measurements))
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='mode', required=True)
    prep = command.add_parser('prepare')
    prep.add_argument('captures', type=Path)
    prep.add_argument('job', type=Path)
    prep.add_argument('manifest', type=Path)
    prep.add_argument('--full', action='store_true')
    score = command.add_parser('measure')
    score.add_argument('capture', type=Path)
    score.add_argument('manifest', type=Path)
    score.add_argument('output', type=Path)
    score.add_argument('--landmarker', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.captures, args.job, args.manifest, args.full)
    else:
        measure(args.capture, args.manifest, args.output, args.landmarker)

