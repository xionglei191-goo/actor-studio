"""Estimate coordinated speaking-smile trajectories from participant-disjoint naturalistic Seamless Interaction captures.

Run with python -m tools.fit_speaking_smile. Only aggregate motion curves are exported.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths

from runtime.rig import ROOT
from tools.measure_brow_timing import active_speaker_masks

FPS = 30
CHANNELS = ['LipCornerPuller', 'CheekRaiser', 'LidTightener']
KNOTS = 12  # Equal phase increments on either side of the shared corner apex.


def trace_events(face, own, valid):
    motion = gaussian_filter1d(face, 1.8, axis=0, mode='nearest')
    corner = motion[:, 0]
    peaks, props = find_peaks(corner, prominence=.14, distance=12, wlen=121)
    if not len(peaks):
        return
    prominence = tuple(props[k] for k in ('prominences', 'left_bases', 'right_bases'))
    _, _, left, right = peak_widths(corner, peaks, rel_height=.85, prominence_data=prominence)
    for peak, start, end in zip(peaks, left, right):
        up, down = peak-start, end-peak
        if min(up, down) < 3 or max(up, down) > 56:
            continue
        span = slice(int(start), int(end)+1)
        if not valid[span].all() or np.mean(own[span]) < .5:
            continue
        # Use one shared clock for every channel, retain inter-region delays.
        ticks = np.r_[np.linspace(start, peak, KNOTS+1), np.linspace(peak, end, KNOTS+1)[1:]]
        segment = np.stack([np.interp(ticks, np.arange(len(motion)), c) for c in motion.T], axis=1)
        baseline = segment[0] + (segment[-1]-segment[0]) * ((ticks-start)/(end-start))[:, None]
        delta = segment - baseline
        strength = delta[KNOTS, 0]
        if strength >= .12 and np.mean(delta[KNOTS-2:KNOTS+3, 1]) >= max(.06, .25*strength):
            yield strength, up/FPS, down/FPS, delta


def collect(meta, source):
    records = meta['records']
    slots = [meta['selected_action_units'].index(c) for c in CHANNELS]
    if meta['rate'] != FPS or meta['audio_rate'] != 16000:
        raise ValueError('Unexpected reference frame rate')
    events, stats, seen = {}, {}, set()
    for split in ('train', 'dev', 'test'):
        group = [r for r in records if r['part'] == split]
        people = {a for r in group for a in r['actors']}
        if people & seen:
            raise ValueError('Calibration and evaluation share speakers')
        seen |= people
        events[split] = []
        contributors = set()
        for r in group:
            with np.load(source/(r['scene']+'.npz')) as data:
                au, valid = data['au'], data['valid']
                masks = active_speaker_masks(data['audio'], au.shape[1])
                for role, person in enumerate(r['actors']):
                    gestures = list(trace_events(au[role][:, slots], masks[role], valid[role]))
                    if gestures:
                        contributors.add(person)
                        events[split].extend(gestures)
        stats[split] = dict(scenes=len(group), participants=len(people),
                            contributors=len(contributors), events=len(events[split]))
    return events, stats


def fit(events):
    # Quantiles are determined only from training. Each cue gives continuous access
    # to small or bigger excursions, without physiological or emotion class labels.
    amplitudes = np.array([e[0] for e in events])
    cuts = np.quantile(amplitudes, [1/3, 2/3])
    models = []
    for group in range(3):
        selected = [e for e in events if np.searchsorted(cuts, e[0]) == group]
        relative = np.stack([e[3]/e[0] for e in selected])
        shape = np.median(relative, axis=0)
        shape[[0,-1]] = 0.
        a, rise, release = np.median([e[:3] for e in selected], axis=0)
        models.append(dict(amplitude=round(a,5), rise_s=round(rise,5), release_s=round(release,5),
                           shape=shape.round(5).tolist()))
    return models


def evaluate(models, events):
    levels = np.array([m['amplitude'] for m in models])
    errors = []
    for amplitude, _, _, delta in events:
        hi = int(np.clip(np.searchsorted(levels, amplitude), 1, len(levels)-1))
        mix = np.clip((amplitude-levels[hi-1])/(levels[hi]-levels[hi-1]), 0, 1)
        shape = (1-mix)*np.array(models[hi-1]['shape']) + mix*np.array(models[hi]['shape'])
        errors.append(np.abs(amplitude*shape-delta).mean(axis=0))
    return np.mean(errors, axis=0).round(5).tolist()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, default=ROOT/'.cache/listener-natural')
    cli.add_argument('--output', type=Path, default=ROOT/'assets/speaking-smile.json')
    cli.add_argument('--report', type=Path, default=ROOT/'evidence/smile-coordination-20261128/human-motion.json')
    args = cli.parse_args()
    meta = json.loads((args.source/'manifest.json').read_text(encoding='utf8'))
    events, stats = collect(meta, args.source)
    models = fit(events['train'])
    for part in stats:
        stats[part]['phase_aligned_mae_corner_cheek_lid'] = evaluate(models, events[part])
    asset = dict(source=meta['source'], revision=meta['repository_revision'],
                 source_license='CC-BY-NC-4.0', fps=FPS,
                 channels=CHANNELS, knots_each_side=KNOTS, templates=models)
    args.output.write_text(json.dumps(asset, separators=(',', ':'))+'\n', encoding='utf8')
    report = dict(source=meta['source'], revision=meta['repository_revision'],
                  source_license='CC-BY-NC-4.0',
                  method='Speaking intervals with valid AU tracking. Corner prominence at least .14, width at 85% prominence, local linear baseline. Select visible co-activation (cheek increment at the corner apex at least .06 and 25% of the corner excursion). Fit AU12/6/7 on one clock in train only. Participant-disjoint splits. The bilateral AU estimates do not resolve left/right.',
                  evaluation='Only co-activated events. Given the observed corner amplitude, onset, apex and end. MAE is per captured coefficient and does not score smile timing selection or perceived naturalness.',
                  splits=stats)
    args.report.write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
