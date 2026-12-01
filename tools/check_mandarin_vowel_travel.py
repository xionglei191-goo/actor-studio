"""Compare predicted 100 ms lip travel to synchronized human probe motion for Mandarin finals."""

import argparse
from collections import defaultdict
from math import ceil, gcd
from pathlib import Path
import json
import re
import zipfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from runtime.features import offline
from runtime.mandarin_kinematics import MandarinLipKinematics
from runtime.phonetics import OFFSETS
from runtime.spoken_lip_dynamics import SurfaceMap, _weights, acoustic_shape
from tools.measure_mandarin_ema import phone_intervals, sensor_track


def lip_changes(row, recordings, grid, surface, kinematics):
    stem = recordings / row['speaker'] / row['id']
    rate, pcm = wavfile.read(stem.with_suffix('.wav'))
    hz, probes = sensor_track(stem.with_suffix('.pos'), row['speaker'])
    phones = phone_intervals(grid)
    vowels = [(lo, hi) for lo, hi, symbol in phones if re.search('[˥˦˧˨˩]', symbol)]
    if 'target_pinyin' in row:
        words = grid.split('item [2]', 1)[0]
        pattern = r'intervals\s*\[\d+\]\s*:\s*xmin\s*=\s*([\d.e+-]+)\s*xmax\s*=\s*([\d.e+-]+)\s*text\s*=\s*"([^"]+)"'
        matching = [(float(a), float(b)) for a, b, label in re.findall(pattern, words)
                    if label == row['target_pinyin']]
        if len(matching) != 1:
            return None
        start_word, end_word = matching[0]
        vowels = [(a, b) for a, b in vowels if start_word <= (a + b) / 2 < end_word]
    if not vowels or abs(len(pcm) / rate - len(probes) / hz) > .05:
        return None
    start = max(0, int(rate * (phones[0][0] - .18)))
    end = min(len(pcm), ceil(rate * (phones[-1][1] + .18)))
    pcm = pcm[start:end].astype('f') / 32768.
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    div = gcd(24000, rate)
    audio = offline(resample_poly(pcm, 24000 // div, rate // div).astype('f'), 24000)
    t = np.arange(len(audio))
    w = audio[(t[:, None] + OFFSETS).clip(0, len(t) - 1)]
    base, _ = surface.predict(acoustic_shape(w), None)
    new = kinematics.opening(w, base)
    times = t / 30 + start / rate
    distance = np.interp(times, np.arange(len(probes)) / hz, probes[:, 2])
    indices = np.flatnonzero((times >= vowels[0][0] - .08) & (times < vowels[-1][1] + .09) & (t >= 3))
    change = distance[indices] - distance[indices - 3]
    valid = np.isfinite(change)
    ix = indices[valid]
    return change[valid], base[ix] - base[ix - 3], new[ix] - new[ix - 3]


def moving_directions(row, changes):
    observed, old_move, new_move = changes
    moving = abs(observed) >= 1.
    if not moving.any():
        return None
    observed, old_move, new_move = (a[moving] for a in changes)
    return dict(**row, frames=len(observed), before_correct=int(np.sum(old_move * observed > 0)),
                candidate_correct=int(np.sum(new_move * observed > 0)), delta_mm=observed.round(4).tolist(),
                before_delta=old_move.round(5).tolist(), after_delta=new_move.round(5).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('selection', 'recordings', 'textgrids', 'model', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--stationary', action='store_true', help='Also measure predicted travel while the probes hold still')
    args = parser.parse_args()
    rows = json.loads(args.selection.read_text(encoding='utf-8-sig'))
    surface, kinematics = _weights(), MandarinLipKinematics(args.model)
    if not isinstance(surface, SurfaceMap):
        raise ValueError('The studio reference must use the clock-aligned aperture model')
    measurements = []
    stable = defaultdict(list)
    with zipfile.ZipFile(args.textgrids) as grids:
        for row in rows:
            key = f"TextGrids/{row['speaker']}/{row['id']}.TextGrid"
            grid = grids.read(key).decode('utf-8-sig')
            changes = lip_changes(row, args.recordings, grid, surface, kinematics)
            if changes is None:
                continue
            if args.stationary:
                observed, before, after = changes
                for threshold in (.25, .35, .5):
                    mask = abs(observed) <= threshold
                    if mask.any():
                        stable[threshold].append(dict(speaker=row['speaker'], id=row['id'], final=row['final'],
                                                      frames=int(mask.sum()), before=float(np.mean(abs(before[mask]))),
                                                      after=float(np.mean(abs(after[mask])))))
            item = moving_directions(row, changes)
            if item is not None:
                measurements.append(item)
    grouped = defaultdict(list)
    for item in measurements:
        grouped[item['final']].append(item)
    summary = {}
    for name in sorted({r['final'] for r in rows}):
        group = grouped[name]
        summary[name] = dict(speakers=len({r['speaker'] for r in group}), recordings=len(group),
                             frames=sum(r['frames'] for r in group), before=sum(r['before_correct'] for r in group),
                             candidate=sum(r['candidate_correct'] for r in group))
    result = dict(reserved=len(rows), qualifying=len(measurements), by_final=summary, recordings=measurements,
                  criteria='Same direction as a >=1 mm change in upper-to-lower probe distance across 100 ms. '
                           'The measurement window extends from 80 ms before to 90 ms after the aligned vowel.')
    if args.stationary:
        result['stationary'] = {}
        for threshold, takes in stable.items():
            people = sorted({r['speaker'] for r in takes})
            by_person = {s: {version: float(np.mean([r[version] for r in takes if r['speaker'] == s]))
                             for version in ('before', 'after')} for s in people}
            result['stationary'][str(threshold)] = dict(
                frames=sum(r['frames'] for r in takes), by_person=by_person, recordings=takes,
                speaker_mean={v: float(np.mean([r[v] for r in by_person.values()])) for v in ('before', 'after')},
                units='absolute change in predicted lip gap per 100 ms, as a fraction of interocular distance')
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
