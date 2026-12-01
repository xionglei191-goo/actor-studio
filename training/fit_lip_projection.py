"""Fit two lip-depth trajectories to SAIT-EMA and calibrate them on a captured studio rig."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import zipfile
import zlib

import numpy as np
from scipy.io import wavfile
from scipy.linalg import solve
from scipy.signal import resample_poly
import torch
from torch.nn import functional as F

from runtime.features import AudioFrames
from runtime.lip_projection import gesture_inputs, rig_inputs, speech_inputs
from runtime.phonetics import OFFSETS, ORAL_INDEX, PhoneticCoarticulator, parse_syllable
from runtime.speech_alignment import SpeechAlignment, aligner_recognizer
from tools.measure_mandarin_ema import phone_intervals, sensor_track


def extract(row, folder, grid, recognizer):
    speaker, ident = row['speaker'], row['id']
    stem = folder/speaker/ident
    rate, pcm = wavfile.read(stem.with_suffix('.wav'))
    pcm = pcm.astype('f')/32768.
    if pcm.ndim == 2:
        pcm = pcm.mean(1)
    divisor = math.gcd(rate, 24000)
    pcm = resample_poly(pcm, 24000//divisor, rate//divisor).astype('f')
    hz, sensors = sensor_track(stem.with_suffix('.pos'), speaker)
    if abs(len(pcm)/24000-len(sensors)/hz) > .05:
        raise ValueError(f'Audio and EMA durations differ in {stem}')
    phones = phone_intervals(grid)
    start = max(0, round((phones[0][0]-.18)*24000))
    pcm = pcm[start:round((phones[-1][1]+.20)*24000)]
    co = PhoneticCoarticulator(row['text'])
    if len(co.syllables) >= 2:
        co.timing = SpeechAlignment(co.syllables, recognizer)
    frontend = AudioFrames(24000)
    signal = np.empty((0, 67), dtype='f')
    features = []
    done = 0
    for offset in range(0, len(pcm), 7680):
        block = pcm[offset:offset+7680]
        final = offset+len(block) == len(pcm)
        if co.timing is not None:
            co.timing.push(block, 24000, co.syl_idx, final=final and len(block)<7680)
        signal = np.concatenate((signal, frontend.push(block)))
        ready = len(signal) if final else max(0, len(signal)-int(OFFSETS.max()))
        if ready <= done:
            continue
        ids = (np.arange(done, ready)[:, None]+OFFSETS).clip(0, len(signal)-1)
        win = signal[ids]
        gesture = gesture_inputs(co.step_windows(win), ORAL_INDEX)
        features.append(speech_inputs(win, gesture))
        done = ready
    times = np.arange(len(signal))/30 + start/24000
    sensor_times = np.arange(len(sensors))/hz
    lips = np.column_stack([np.interp(times, sensor_times, sensors[:, i]) for i in (0, 1)]).astype('f')
    words = phone_intervals(grid.split('name = "phones"')[0].replace('"words"', '"phones"'))
    rounded_word = np.zeros(len(times), dtype=bool)
    for lo, hi, word in words:
        syllable = parse_syllable(word)
        if any(syllable.get(k) in ('u','ü','o','u_back') for k in ('medial','nucleus','coda')):
            rounded_word |= (times >= lo) & (times < hi)
    rounded_phone = np.zeros(len(times), dtype=bool)
    speech = np.zeros(len(times), dtype=bool)
    middle = np.zeros(len(times), dtype=bool)
    for lo, hi, phone in phones:
        mask = (times >= lo) & (times < hi)
        speech |= mask
        if re.match('^[uwoyɥʊ]', phone):
            rounded_phone |= mask
        middle |= mask & (times >= lo+.28*(hi-lo)) & (times <= lo+.72*(hi-lo))
    return dict(x=np.concatenate(features), lips=lips, speech=speech, middle=middle,
                rounded=(rounded_word & rounded_phone).astype('f'))


def prepare(rows, folder, grids, cache):
    cache.mkdir(exist_ok=True, parents=True)
    recognizer = aligner_recognizer()
    if recognizer is None:
        raise FileNotFoundError('The studio Mandarin recognizer is required for aligned speech')
    takes = []
    with zipfile.ZipFile(grids) as archive:
        for row in rows:
            if row['split'] not in ('train', 'dev'):
                continue
            speaker, ident = row['speaker'], row['id']
            for suffix, member in row['members'].items():
                path = (folder/speaker/ident).with_suffix('.'+suffix)
                crc = 0
                with path.open('rb') as source:
                    for chunk in iter(lambda: source.read(1 << 20), b''):
                        crc = zlib.crc32(chunk, crc)
                if path.stat().st_size != member['size'] or crc != int(member['crc32'], 16):
                    raise ValueError(f'SAIT-EMA archive checksum mismatch for {path}')
            grid = archive.read(f'TextGrids/{speaker}/{ident}.TextGrid').decode('utf-8-sig')
            source_key = json.dumps([row['text'], row['members'], grid], ensure_ascii=False, sort_keys=True)
            revision = hashlib.sha256(source_key.encode()).hexdigest()[:16]
            fn = cache/f'projection-v1-{speaker}-{ident}-{revision}.npz'
            if not fn.is_file():
                features = extract(row, folder, grid, recognizer)
                with tempfile.NamedTemporaryFile(dir=cache, suffix='.npz', delete=False) as handle:
                    partial = Path(handle.name)
                try:
                    np.savez_compressed(partial, **features)
                    partial.replace(fn)
                finally:
                    partial.unlink(missing_ok=True)
            with np.load(fn, allow_pickle=False) as record:
                takes.append((row, dict(record)))
    return takes


def training_table(takes, group):
    origins = {}
    for row, take in takes:
        if row['id'] == '0939' and row['split'] == group:
            reference = take['lips'][take['middle']]
            clean = reference[np.isfinite(reference).all(1)]
            if len(clean) >= 3:
                origins[row['speaker']] = np.median(clean, axis=0)
    blocks = []
    for row, take in takes:
        if row['split'] != group or row['speaker'] not in origins:
            continue
        if group == 'dev' and row['length'] not in ('word','phrase'):
            continue
        x = take['x']
        target = take['lips']-origins[row['speaker']]
        active = take['speech'] & np.isfinite(target).all(1) & (np.max(abs(target), axis=1) < 25.)
        if active.sum() < 3:
            continue
        idx = np.arange(len(x))
        visible = (idx+1).clip(max=len(x)-1)
        later = (idx+4).clip(max=len(x)-1)
        valid = active[visible]
        paired = valid & active[later] & (later-visible == 3)
        delta = np.nan_to_num(target[later[valid]]-target[visible[valid]])
        blocks.append((x[valid], np.nan_to_num(target[visible[valid]]),
                       x[(idx+3).clip(max=len(x)-1)][valid], np.column_stack((delta, paired[valid])),
                       np.full(valid.sum(), 1/math.sqrt(max(5, valid.sum()))), take['rounded'][visible[valid]]))
    if not blocks:
        raise ValueError(f'No valid data in {group}')
    return [np.concatenate(col).astype('f') for col in zip(*blocks)]


def fit_speech(train, development):
    torch.set_num_threads(2)
    torch.manual_seed(91)
    rng = np.random.default_rng(9127)
    x, y, future, delta, weight, rounded = train
    mean, scale, centre = x.mean(0), x.std(0).clip(.055), np.median(y, 0)
    def normalize(v):
        return torch.tensor(np.clip((v-mean)/scale, -6., 6.))
    inputs, following = normalize(x), normalize(future)
    target = torch.tensor((y-centre)/3.)
    delta, weight, rounded = map(torch.tensor, (delta, weight/weight.mean(), rounded))
    dev_x = normalize(development[0])
    dev_weight = development[4]/development[4].sum()
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 48), torch.nn.Tanh(), torch.nn.Linear(48, 3))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0017, weight_decay=.018)
    best = float('inf')
    saved = {}
    for _ in range(75):
        for ids in np.array_split(rng.permutation(len(x)), max(1, len(x)//256)):
            pred, ahead = net(inputs[ids]), net(following[ids])
            absolute = F.smooth_l1_loss(pred[:, :2], target[ids], reduction='none', beta=.6).mean(1)
            motion = F.smooth_l1_loss(ahead[:, :2]-pred[:, :2], delta[ids, :2]/3.,
                                      reduction='none', beta=.23).mean(1)*delta[ids, 2]
            phone = F.binary_cross_entropy_with_logits(pred[:, 2], rounded[ids], reduction='none')
            loss = ((absolute + .85*motion + .15*phone)*weight[ids]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            position = net(dev_x)[:, :2].numpy()*3. + centre
            error = (np.abs(position-development[1]).mean(1)*dev_weight).sum()
        if error < best:
            best = error
            saved = dict(mean=mean, scale=scale, center=centre, w1=net[0].weight.detach().numpy().T.copy(),
                         b1=net[0].bias.detach().numpy().copy(), w2=net[2].weight.detach().numpy().T.copy(),
                         b2=net[2].bias.detach().numpy().copy())
    return saved


def fit_rig(capture):
    with np.load(capture, allow_pickle=False) as data:
        features = rig_inputs(data['face'], data['seal'], data['offsets'])
        target = data['forward_mm'] - np.median(data['forward_mm'][data['reference']], 0)
    x = np.column_stack((features, np.ones(len(features))))
    penalty = .05*np.eye(x.shape[1])
    penalty[-1,-1] = .0001
    coeff = solve(x.T@x + penalty, x.T@target, assume_a='pos')
    return dict(rig_weight=coeff[:-1].astype('f'), rig_bias=coeff[-1].astype('f'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('selection', 'media', 'textgrids', 'rig_capture', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--cache', type=Path, required=True)
    args = cli.parse_args()
    rows = json.loads(args.selection.read_text(encoding='utf8'))
    takes = prepare(rows, args.media, args.textgrids, args.cache)
    model = fit_speech(training_table(takes, 'train'), training_table(takes,'dev'))
    model.update(fit_rig(args.rig_capture), limit_mm=3.5, damping=1.3, max_control=.41, gain=.85, response=.57)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as out:
        np.savez_compressed(out, **model)


if __name__ == '__main__':
    main()
