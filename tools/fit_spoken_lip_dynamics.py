"""Fit acoustic mouth opening from head-relative measurements of original Mandarin video."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from runtime.phonetics import OFFSETS
from runtime.spoken_lip_dynamics import DECAY, TAPS, acoustic_shape
from tools.measure_emotional_speech import actor_split


def remove_baseline(signal):
    baseline, _ = lfilter([1.-DECAY], [1., -DECAY], signal, axis=0, zi=DECAY*signal[:1])
    return signal - baseline


def fit(rows):
    x = np.concatenate([a for a, _, _ in rows], axis=0)
    y = np.concatenate([b for _, b, _ in rows])
    w = np.concatenate([c for _, _, c in rows])
    w /= w.sum()
    xm, ym = np.average(x, axis=0, weights=w), np.average(y, weights=w)
    x = x - xm
    cov = (x * w[:, None]).T @ x
    coef = np.linalg.solve(cov + .075*np.diag(np.maximum(np.diag(cov), .0001)), (x * w[:, None]).T @ (y-ym))
    return coef, float(ym - xm@coef)


def aligned_take(audio, gap, advance, minimum_valid):
    valid = np.isfinite(gap)
    if valid.mean() < minimum_valid:
        return None
    times = np.arange(len(audio))
    source = np.interp(times, times[valid], gap[valid])
    ix = (times[:, None]+OFFSETS).clip(0, len(times)-1)
    x = acoustic_shape(audio[ix])
    idx = times[4:len(times)-4-advance]
    idx = idx[valid[idx+advance]]
    if len(idx) < 14:
        return None
    return x[idx], source[idx+advance], remove_baseline(x)[idx], remove_baseline(source)[idx+advance]


def train(folder, advance, acted_tracks=None):
    manifest = json.loads((folder/'selection.json').read_text(encoding='utf8'))
    training = [r for r in manifest['records'] if r['part'] == 'train']
    speakers = {r['speaker'] for r in training}
    if any(r['speaker'] in speakers for r in manifest['records'] if r['part'] != 'train'):
        raise ValueError('Same speaker appears in training and evaluation')
    takes = []
    for row in training:
        with np.load(folder/row['id']/'motion.npz') as data:
            audio = data['audio']
            gap = data['geometry'][:, 0]
        take = aligned_take(audio, gap, advance, .92)
        if take is not None:
            takes.append(('Chinese-LiPS', row['speaker'], *take))
    if acted_tracks is not None:
        for path in sorted(acted_tracks.glob('*.npz')):
            speaker = path.stem.split('-')[-1]
            if actor_split(int(speaker)) != 'train':
                continue
            with np.load(path) as sample:
                take = aligned_take(sample['a'], sample['g'][:, 5], advance, .90)
            if take is not None:
                takes.append(('RAVDESS', speaker, *take))
    counts = Counter((corpus, actor) for corpus, actor, *_ in takes)
    people = Counter(corpus for corpus, _ in counts)
    absolute, change = [], []
    for corpus, actor, x, y, xd, yd in takes:
        source_weight = (.20 if corpus == 'RAVDESS' else .80) if 'RAVDESS' in people else 1.
        w = np.full(len(x), source_weight / (len(x) * counts[corpus, actor] * people[corpus]))
        absolute.append((x, y, w))
        change.append((xd, yd, w))
    ac, bias = fit(absolute)
    dc, _ = fit(change)
    sources = {c: dict(clips=sum(n for (src, _), n in counts.items() if src == c),
                       speakers=sorted(s for src, s in counts if src == c),
                       frames=sum(len(x) for src, _, x, *_ in takes if src == c)) for c in people}
    return dict(sources=sources, mandarin_revision=manifest['revision'], license=manifest['license'],
                target='inner lip gap / interocular distance', target_lead_frames=advance, offsets=list(TAPS),
                coefficients=np.column_stack((ac, dc)).round(8).tolist(), intercept=round(bias, 8))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--target-lead-frames', type=int, choices=range(5), default=2)
    parser.add_argument('--acted-tracks', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(train(args.captures, args.target_lead_frames, args.acted_tracks), indent=2), encoding='utf8')
