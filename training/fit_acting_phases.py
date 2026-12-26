"""Fit relative phase profiles from same-actor, same-line, same-repeat RAVDESS contrasts."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.measure_emotional_speech import actor_split, paired_recordings


# A coached English utterance only supplies relative activation within a held
# intention. Mandarin alignment and the director own event boundaries and gaze.
UNITS = {'joy': ('AU12_r', 'AU06_r'), 'fear': ('AU05_r', 'AU01_r'),
         'sadness': ('AU01_r', 'AU04_r'), 'calm': ('AU12_r',)}
STAGES = ('train', 'development', 'heldout')


def coordination(data, pairs, emotion, first, second):
    """Descriptive timing only. The speech bins cannot resolve frame-scale delays."""
    cols = [data['regions'].index(name) for name in (first, second)]
    result = {}
    for group in STAGES:
        # Retain signed contrasts. Count intervals of simultaneous recruitment
        # above 0.25 OpenFace intensity units, relative to the paired neutral.
        trials = []
        for r, v in pairs:
            if r['emotion'] != emotion or actor_split(r['actor']) != group:
                continue
            y = v[1:7, cols]
            if not np.isfinite(y).all():
                continue
            active = y > .25
            both = np.all(active, axis=1)
            lag = int(np.diff(np.argmax(active, axis=0))[0]) if active.any(0).all() else None
            longest = max(map(len, ''.join('1' if b else '0' for b in both).split('0')))
            trials.append((lag, longest))
        lags = [lag for lag, _ in trials if lag is not None]
        spans = [length for _, length in trials if length > 0]
        result[group] = dict(pairs=len(trials), coactive=len(spans),
            median_longest_run_bins=float(np.median(spans)) if spans else None,
            second_onset_relative_to_first=dict(earlier=sum(x < 0 for x in lags),
                same_bin=lags.count(0), later=sum(x > 0 for x in lags)))
    return result


def fit(data):
    pairs = list(paired_recordings(data))
    model = dict(version=1, phases=6, curves={})
    report = dict(recordings=len(data['recordings']), matched=len(pairs), groups={}, scores={})
    for group in STAGES:
        actors = sorted({r['actor'] for r, _ in pairs if actor_split(r['actor']) == group})
        report['groups'][group] = actors
    for emotion, units in UNITS.items():
        for unit in units:
            key = emotion + '_' + unit[:4]
            col = data['regions'].index(unit)
            groups = {}
            for group in STAGES:
                # Average repetitions within each actor before pooling actors.
                # Remove the subject's sustained pose to fit only temporal change.
                rows = []
                for actor in report['groups'][group]:
                    samples = [v[1:7, col] for r, v in pairs if r['emotion'] == emotion
                               and r['actor'] == actor and np.isfinite(v[1:7, col]).all()]
                    if samples:
                        rows.append(np.mean(samples, axis=0))
                groups[group] = np.asarray(rows)
            train = groups['train']
            center = np.median(train, axis=0)
            shape = center - center.mean()

            def error(split, weight):
                x = groups[split]
                return float(np.mean((x - x.mean(1, keepdims=True) - weight*shape)**2))

            # Choose shrinkage per signal on development actors only. Flat is
            # a candidate, so unstable channels cannot force a cadence.
            weight = min((0., .25, .5, .75, 1.), key=lambda w: error('development', w))
            delta = shape*weight
            scale = max(.25, float(center.mean()), float(np.max(np.abs(delta))) / .36)
            model['curves'][key] = (1.+delta/scale).round(6).tolist()
            report['scores'][key] = dict(weight=weight, counts={g:len(groups[g]) for g in STAGES},
                mean_activation=float(center.mean()), scale=scale,
                flat={g:error(g,0.) for g in STAGES}, fitted={g:error(g,weight) for g in STAGES})
    report['coordination'] = {
        emotion: coordination(data, pairs, emotion, *units)
        for emotion, units in UNITS.items() if len(units) == 2
    }
    return model, report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='JSON produced by tools.measure_emotional_speech')
    p.add_argument('asset', type=Path)
    p.add_argument('report', type=Path)
    args = p.parse_args()
    model, report = fit(json.loads(args.input.read_bytes()))
    for path, out in [(args.asset,model), (args.report,report)]:
        path.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n', encoding='utf8')
    for name, item in report['scores'].items():
        print(name, item['weight'], np.round(model['curves'][name],2),
              'heldout error ratio %.3f' % (item['fitted']['heldout']/item['flat']['heldout']))

