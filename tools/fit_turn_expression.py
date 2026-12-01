"""Estimate how facial action persists around speech boundaries in participant-disjoint conversations."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d
from scipy.optimize import isotonic_regression

from tools.measure_brow_timing import active_speaker_masks

FPS = 30
OFFSETS = (2, 5, 9, 15, 22)
PHASES = ('before', 'pause', 'after')


def windows(own, valid):
    # Bridge short unvoiced consonants. A speech run has at least 200 ms of activity.
    mask = binary_closing(own, structure=np.ones(4))
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    runs = [(a, b) for a, b in bounds if b-a >= 6]
    for i, (first, end) in enumerate(runs):
        left = runs[i-1][1] if i else 0
        right = runs[i+1][0] if i+1 < len(runs) else len(mask)
        for phase, boundary, gap, direction, ref in (
                ('before', first, first-left, -1, slice(first, first+5)),
                ('pause', end-1, right-end, 1, slice(end-5, end)),
                ('after', end-1, right-end, 1, slice(end-5, end))):
            if phase == 'pause':
                if i+1 == len(runs) or not 6 <= gap <= 27:
                    continue
            elif gap < 15:
                continue
            if not valid[ref].all() or not own[ref].any():
                continue
            for k, distance in enumerate(OFFSETS):
                center = boundary + direction*distance
                if gap >= distance+1 and valid[center-1:center+2].all():
                    yield phase, k, ref, slice(center-1, center+2)


def examples(folder, manifest):
    out = defaultdict(list)
    registered = {}
    for rec in manifest['records']:
        with np.load(folder/(rec['scene']+'.npz')) as data:
            au, valid = data['au'], data['valid']
            active = active_speaker_masks(data['audio'], au.shape[1])
            for who, actor in enumerate(rec['actors']):
                if registered.setdefault(actor, rec['part']) != rec['part']:
                    raise ValueError('A participant appears in different splits')
                ok = valid[who]
                if ok.sum() < 40:
                    continue
                face = gaussian_filter1d(au[who], .9, axis=0, mode='nearest')
                floor = np.percentile(face[ok], 25, axis=0)
                threshold = np.maximum(.20, .22*np.ptp(np.percentile(face[ok], [10,90], axis=0), axis=0))
                for phase, k, voice, quiet in windows(active[who], ok):
                    anchor = np.median(face[voice], axis=0) - floor
                    observed = np.median(face[quiet], axis=0) - floor
                    out[rec['part'], phase, k].append((actor, anchor, observed, np.abs(anchor) >= threshold))
    return out


def summarize(examples, n):
    trained = {}
    details = {}
    for phase in PHASES:
        rows, counts = [], []
        for k in range(len(OFFSETS)):
            data = examples['train', phase, k]
            gains = []
            per_channel = []
            for col in range(n):
                per_person = defaultdict(list)
                for person, x, y, keep in data:
                    if keep[col]:
                        per_person[person].append(y[col]/x[col])
                ratios = [np.median(v) for v in per_person.values()]
                gains.append(float(np.median(ratios)) if ratios else np.nan)
                per_channel.append(len(ratios))
            # Rare actions (especially lip corner depression) borrow the common
            # retention at this time. Keep each participant's influence bounded.
            pooled = np.nanmedian(gains)
            if not np.isfinite(pooled):
                raise ValueError(f'No observations at {phase} offset {k}')
            support = np.asarray(per_channel)
            pooled_gains = (support*np.nan_to_num(gains, nan=pooled) + 4*pooled) / (support+4)
            rows.append(np.clip(pooled_gains, 0., 1.))
            counts.append(per_channel)
        # With no new activation the residual should release continuously.
        # Pool adjacent noisy estimates, weighting the better-supported distances.
        rows, weights = np.asarray(rows), np.maximum(1, np.asarray(counts))
        trained[phase] = np.column_stack([isotonic_regression(rows[:, col], weights=weights[:, col],
                                                              increasing=False).x for col in range(n)])
        details[phase] = counts
    evaluations = {}
    for part in ('train', 'dev', 'test'):
        results = {}
        for phase in PHASES:
            people = defaultdict(list)
            for k in range(len(OFFSETS)):
                for person, x, y, keep in examples[part, phase, k]:
                    if keep.any():
                        predictions = (np.zeros(n), x, x*trained[phase][k])
                        people[person].append([float(np.mean(abs(v[keep]-y[keep]))) for v in predictions])
            avg = np.mean([np.mean(v, axis=0) for v in people.values()], axis=0)
            results[phase] = dict(contributors=len(people), windows=sum(map(len, people.values())),
                                  mae_to_quiet_still=float(avg[0]), mae_to_voice_still=float(avg[1]), mae_to_fit=float(avg[2]))
        evaluations[part] = results
    return {p:a.round(4).tolist() for p,a in trained.items()}, details, evaluations


def measure(source):
    manifest = json.loads((source/'manifest.json').read_text(encoding='utf8'))
    names = manifest['selected_action_units']
    gains, counts, evaluation = summarize(examples(source, manifest), len(names))
    return dict(source=manifest['source'], revision=manifest['repository_revision'], fps=FPS, channels=names,
                offset_frames=OFFSETS, retention=gains, train_contributors=counts, evaluation=evaluation)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--asset', type=Path)
    args = parser.parse_args()
    result = measure(args.source)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    if args.asset:
        asset = {k:result[k] for k in ('source', 'revision', 'fps', 'channels', 'offset_frames', 'retention')}
        args.asset.write_text(json.dumps(asset, indent=2, allow_nan=False) + '\n', encoding='utf8')
