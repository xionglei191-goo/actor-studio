"""Fit streamed Mandarin b/p/m contact to independently tracked, clock-aligned video."""
import argparse
from collections import Counter
import hashlib
import json
from math import gcd
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.optimize import minimize
from scipy.signal import resample_poly
from scipy.special import expit

from runtime.features import FPS
from runtime.labial_timing import ContactContext
from runtime.phonetics import PhoneticCoarticulator
from runtime.speech_alignment import aligner_recognizer
from tools.check_mandarin_connected_contacts import contact_track
from tools.landmarks import detector
from tools.measure_spoken_lips import geometry_on_audio_clock, image_geometry


class ContactObservations(ContactContext):
    """Record the uncalibrated driver and its available inputs on the live PCM clock."""

    def __init__(self, controller):
        super().__init__(controller.syllables, controller._clause_by_syllable)
        self.blocks = []

    def refine(self, windows, first_frame, original, labiodental, rounding):
        x, eligible = self.features(windows, first_frame, original, labiodental, rounding)
        energy = windows[:, [4, 6, 8], 64].max(axis=1)
        self.blocks.append((x, eligible, energy))
        return original


def training_frames(x, eligible, energy, gap, delay):
    t = np.arange(len(x))
    # The filmed rig took one output frame to establish contact. A positive
    # source delay means the original picture led the sound.
    at = t + 1 - FPS * delay
    future_gap = np.interp(at, np.arange(len(gap)), gap, left=np.nan, right=np.nan)
    use = ((t >= 4) & (t < len(t)-4) & (energy > -.76) &
           (eligible > .08) & np.isfinite(future_gap))
    y = np.clip((.074 - future_gap[use]) / (.074 - .022), 0., 1.)
    return x[use], y


def read_pcm(folder):
    rate, raw = wavfile.read(folder / 'audio.wav')
    if raw.dtype != np.int16:
        raise ValueError('The Chinese-LiPS reference requires signed 16-bit PCM')
    pcm = raw.astype('f') / 32768.
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    d = gcd(rate, 24000)
    return resample_poly(pcm, 24000//d, rate//d).astype('f')


def read_gap(folder, tracker, frames):
    reader = cv2.VideoCapture(str(folder / 'face.mp4'))
    times, gap = [], []
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or not np.isfinite(fps):
            raise ValueError(f'No usable picture clock for {folder.name}')
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            time = reader.get(cv2.CAP_PROP_POS_MSEC) / 1000.
            if not np.isfinite(time) or (times and time <= times[-1]):
                time = times[-1] + 1./fps if times else 0.
            geometry = image_geometry(tracker, frame)
            times.append(time)
            gap.append([np.nan if geometry is None else geometry[0]])
    finally:
        reader.release()
    return geometry_on_audio_clock(times, gap, frames, fps)[:, 0]


def extract(folder, row, tracker, recognizer):
    pcm = read_pcm(folder)
    driver = PhoneticCoarticulator(row['text'])
    if not any(s['initial'] in ('b', 'p', 'm') for s in driver.syllables):
        return np.empty((0, 129)), np.empty(0)
    obs = ContactObservations(driver)
    driver.labial_timing = obs
    contact_track(pcm, row['text'], recognizer, controller=driver)
    x, eligible, energy = map(np.concatenate, zip(*obs.blocks))
    gap = read_gap(folder, tracker, len(pcm)*FPS//24000)
    return training_frames(x, eligible, energy, gap, row['accepted_delay_seconds'])


def cache_name(row, revision):
    face_crc = row['face_crc'] if 'face_crc' in row else row['face']['crc']
    # Some official archives contain the waveform inside the hashed video.
    audio = row['wav_crc'] if 'wav_crc' in row else row['audio']
    fields = ['bilabial-frame-v2', revision, row['text'], face_crc, audio,
              row['accepted_delay_seconds']]
    digest = hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode('utf8')).hexdigest()
    return row['id'] + '-' + digest[:16] + '.npz'


def load_takes(selection, cache, tracker, recognizer, media_root, root):
    cache.mkdir(parents=True, exist_ok=True)
    parts, seen, takes = {}, set(), []
    for r in selection['records']:
        if r['id'] in seen or parts.setdefault(r['speaker'], r['part']) != r['part']:
            raise ValueError('Duplicate recording or speaker shared across splits')
        seen.add(r['id'])
        if r['part'] != 'train' or r['accepted_delay_seconds'] is None:
            continue
        path = cache/cache_name(r, selection['revision'])
        if not path.is_file():
            folder = media_root/r['id'] if media_root is not None else (root/r['geometry_file']).parent
            x, y = extract(folder, r, tracker, recognizer)
            with NamedTemporaryFile(suffix='.npz', dir=cache, delete=False) as temp:
                np.savez_compressed(temp, x=x, y=y)
            Path(temp.name).replace(path)
        with np.load(path, allow_pickle=False) as data:
            if len(data['y']) >= 4:
                takes.append((r['speaker'], data['x'], data['y']))
    return takes


def fit(takes):
    counts = Counter(speaker for speaker, _, _ in takes)
    x, y = np.vstack([x for _, x, _ in takes]), np.concatenate([y for _, _, y in takes]).astype('f')
    weights = np.concatenate([np.full(len(x), 1./(len(x)*counts[s]*len(counts))) for s,x,_ in takes])
    weights /= weights.sum()
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x-mean)**2, axis=0, weights=weights)).clip(.06, None)
    z = ((x-mean)/scale).clip(-4., 4.).astype('f')
    weights = weights.astype('f').astype(float)

    def loss(beta):
        score = z @ beta[:-1] + beta[-1]
        error = (expit(score)-y)*weights
        reg = .035
        value = weights @ (np.logaddexp(0., score)-y*score) + .5*reg*(beta[:-1] @ beta[:-1])
        gradient = np.r_[z.T @ error + reg*beta[:-1], error.sum()]
        return value, gradient

    result = minimize(loss, np.r_[np.zeros(z.shape[1]), -1.4], jac=True, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    beta = result.x.astype('f')
    return dict(mean=mean, scale=scale, vector=beta[:-1], bias=beta[-1])


def write_model(output, params, metadata):
    model = dict(format='mandarin-bilabial-v1', onset=.59, release=.47,
                 target_lead_frames=1, **metadata, coefficients={k:v.tolist() for k,v in params.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, mode='w', encoding='utf8', delete=False) as temp:
        json.dump(model, temp, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        temp.write('\n')
    Path(temp.name).replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('selection', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--landmarker', type=Path, required=True)
    parser.add_argument('--media-root', type=Path, help='Optional directory containing each recording ID')
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding='utf8'))
    recognizer = aligner_recognizer()
    if recognizer is None:
        raise ValueError('The studio Mandarin recognizer is required')
    with detector(args.landmarker) as tracker:
        takes = load_takes(selection, args.cache, tracker, recognizer, args.media_root, args.root)
    if not takes:
        raise ValueError('No clock-verified training recordings provided eligible bilabial frames')
    counts = dict(speakers=len({r[0] for r in takes}), recordings=len(takes), frames=sum(len(r[2]) for r in takes))
    write_model(args.output, fit(takes), dict(source='Chinese-LiPS', revision=selection['revision'],
                license=selection['license'], training=counts))
    print(counts)

