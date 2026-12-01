"""Measure within-speaker emotion differences around acoustic peaks in matched RAVDESS speech."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, resample_poly
from scipy.spatial.distance import cdist
import soundfile as sf

from runtime.features import offline
from tools.measure_emotional_speech import EMOTIONS, REGIONS, actor_split, face_geometry, speech_interval


def match_speech(a, b):
    """Monotonic path on speech spectra. Both sequences begin and end at their own voiced bounds."""
    # Cepstral mean subtraction reduces the effect of a change in vocal effort.
    def spectral_shape(x):
        cep = dct(x[:, :64], axis=1, norm='ortho')[:, 1:13]
        return (cep - cep.mean(axis=0)) / np.maximum(cep.std(axis=0), .45)

    distances = cdist(spectral_shape(a), spectral_shape(b), metric='euclidean') / np.sqrt(12)
    n, m = distances.shape
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.
    back = np.zeros((n, m), np.uint8)
    for i in range(n):
        position = i * (m-1) / max(1, n-1)
        band = max(6, round(.27*m))
        for j in range(max(0, int(position)-band), min(m, int(position)+band+1)):
            choices = (cost[i, j], cost[i, j+1] + .35, cost[i+1, j] + .35)
            move = int(np.argmin(choices))
            cost[i+1, j+1] = distances[i, j] + choices[move]
            back[i, j] = move
    if not np.isfinite(cost[-1, -1]):
        raise ValueError('Unreachable alignment end')
    path = defaultdict(list)
    i, j = n-1, m-1
    while i >= 0 and j >= 0:
        path[i].append(j)
        move = back[i, j]
        i -= int(move != 2)
        j -= int(move != 1)
    return np.array([int(np.median(path[i])) for i in range(n)])


AUS = ('AU05_r', 'AU06_r', 'AU07_r', 'AU20_r')


def recording(faces, sounds, filename, code):
    wav = 'Actor_' + code[-1] + '/03-' + '-'.join(code[1:]) + '.wav'
    pcm, rate = sf.read(BytesIO(sounds.read(wav)), dtype='float32')
    start, end = speech_interval(pcm, rate)
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    divisor = np.gcd(rate, 16000)
    acoustic = offline(resample_poly(pcm, 16000//divisor, rate//divisor), 16000)
    axes = [[f'{axis}_{i}' for i in range(68)] for axis in 'xy']
    fields = ['timestamp', 'confidence', 'pose_Rx', 'pose_Ry', 'AU45_r', *AUS, *axes[0], *axes[1]]
    frame = pd.read_csv(faces.open(filename), skipinitialspace=True, usecols=fields)
    times = frame.timestamp.to_numpy()
    if abs(times[-1]-len(pcm)/rate) > .13:
        return None
    points = np.stack([frame[labels].to_numpy() for labels in axes], axis=-1)
    geometry = face_geometry(points)
    valid = ((frame.confidence >= .85) & (abs(frame.pose_Rx)<.45) & (abs(frame.pose_Ry)<.45)).to_numpy()
    blink = (frame.AU45_r.to_numpy() > 1.7) | (geometry[:, 3] < .10)
    values = np.column_stack((geometry, frame[list(AUS)]))
    values[~valid] = np.nan
    values[blink, 3] = np.nan
    at = np.arange(max(0, round(start*30)), min(round(end*30)+1, len(acoustic)))
    if len(at) < 12:
        return None
    # Read the nearest original frame. A bad track never acquires a value by interpolation.
    idx = np.searchsorted(times, at / 30.)
    idx = idx.clip(1, len(times)-1)
    idx -= (abs(times[idx-1]-at/30.) < abs(times[idx]-at/30.)).astype(int)
    return acoustic[at], values[idx]


def summarize(trials):
    neutral = {key[:3]: data for key, data in trials.items() if key[3] == 'neutral'}
    observations = defaultdict(list)
    for (actor, sentence, rep, emotion, strength), (audio, geom) in trials.items():
        if emotion == 'neutral' or (actor, sentence, rep) not in neutral:
            continue
        base_audio, base_geom = neutral[actor, sentence, rep]
        aligned = match_speech(audio, base_audio)
        energy = gaussian_filter1d(audio[:, 64], .8)
        peaks, _ = find_peaks(energy, distance=4, prominence=.13)
        peaks = peaks[(peaks >= 3) & (peaks < len(energy)-3) & (audio[peaks, 66]>.18)]
        if not len(peaks):
            continue
        diffs = geom - base_geom[aligned]
        for phase, offset in (('approach', -2), ('nucleus', 0), ('release', 2)):
            # Actor medians below give equal weight to the people even if a recording has more peaks.
            rows = diffs[peaks+offset]
            observations[actor, emotion, phase].extend(rows)
    summary = {}
    for part in ('train', 'development', 'heldout'):
        result = {}
        for emotion in sorted({k[1] for k in observations}):
            result[emotion] = {}
            for phase in ('approach', 'nucleus', 'release'):
                groups = [np.array(v) for (actor, e, p), v in observations.items()
                          if actor_split(actor) == part and (e,p) == (emotion,phase)]
                if not groups:
                    continue
                medians = np.array([np.nanmedian(g, axis=0) for g in groups])
                values = np.nanmedian(medians, axis=0)
                result[emotion][phase] = dict(actors=len(groups), events=sum(len(g) for g in groups),
                    values=[round(float(v), 5) if np.isfinite(v) else None for v in values])
        summary[part] = result
    return summary


def measure(folder, export=None):
    trials = {}
    if export is not None:
        export.mkdir(parents=True, exist_ok=True)
    with ZipFile(folder/'FacialTracking_Actors_01-24.zip') as faces, ZipFile(folder/'Audio_Speech_Actors_01-24.zip') as sounds:
        for path in sorted(faces.namelist()):
            code = Path(path).stem.split('-')
            if len(code) != 7 or code[:2] != ['01','01']:
                continue
            _, _, e, strength, sentence, rep, actor = code
            data = recording(faces, sounds, path, code)
            if data is not None:
                trials[int(actor), int(sentence), int(rep), EMOTIONS[int(e)-1], int(strength)] = data
                if export is not None:
                    np.savez_compressed(export/(Path(path).stem+'.npz'), a=data[0].astype('f'), g=data[1].astype('f'))
    return dict(source='RAVDESS', recordings=len(trials), features=[*REGIONS, *AUS], by_split=summarize(trials))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--export-tracks', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.source, args.export_tracks), allow_nan=False, indent=2), encoding='utf8')
