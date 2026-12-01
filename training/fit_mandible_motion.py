"""Fit the lower-incisor readout from paired SAIT-EMA speech, keeping the existing lip encoder.

python -m training.fit_mandible_motion MEDIA_ROOT TextGrids.zip LIP_KINEMATICS.npz OUTPUT.npz
MEDIA_ROOT contains the speaker- and prompt-disjoint media partitions used by fit_tongue_dynamics.
"""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from scipy.linalg import solve
from scipy.signal import resample_poly

from runtime.features import FPS, offline
from runtime.mandarin_kinematics import MandarinLipKinematics, jaw_evidence
from runtime.phonetics import OFFSETS
from tools.measure_mandarin_ema import phone_intervals, read_position_file
from training.fit_tongue_dynamics import selections
from training.train_mandarin_tongue import CHANNELS


def vertical_motion(file, speaker):
    """Upper lip up, lower lip down and incisor down in a head-fixed frame, in mm."""
    rate, data = read_position_file(file)
    channels = (*CHANNELS.get(speaker, (1, 2, 3))[:3], 9, 8, 7)
    points = data[:, np.asarray(channels)-1, :3].astype(np.float64)
    nose, left, right, upper, lower, incisor = points.transpose(1, 0, 2)
    side = left - right
    span = np.linalg.norm(side, axis=1)
    side /= np.maximum(span, 1.e-6)[:, None]
    forward = nose - .5*(left + right)
    forward -= side * np.sum(forward * side, axis=1, keepdims=True)
    length = np.linalg.norm(forward, axis=1)
    forward /= np.maximum(length, 1.e-6)[:, None]
    up = np.cross(forward, side)
    up *= np.sign(up[:, 2:3])
    def height(sensor):
        return np.sum((sensor - nose) * up, axis=1)

    xyz = np.column_stack((height(upper), -height(lower), -height(incisor)))
    valid = (np.isfinite(points).all(axis=(1, 2)) & (np.linalg.norm(points, axis=2) > 1.).all(axis=1)
             & (span > 70.) & (span < 220.) & (length > 40.) & (length < 200.)
             & (np.abs(xyz).max(axis=1) < 160.))
    spike = np.abs(np.diff(xyz, axis=0)).max(axis=1)*rate > 1250.
    valid[:-1] &= ~spike
    valid[1:] &= ~spike
    return rate, xyz, valid


def recording(file, speaker, phones, encoder):
    if not phones:
        return None
    hz, xyz, valid = vertical_motion(file, speaker)
    rate, pcm = wavfile.read(file.with_suffix('.wav'))
    if pcm.ndim != 1 or pcm.dtype != np.int16 or abs(len(pcm)/rate - len(xyz)/hz) > .05:
        return None
    start, end = phones[0][0], phones[-1][1]
    times = np.arange(len(xyz)) / hz
    rest = valid & (times > start - .45) & (times < start - .12)
    if rest.sum() < .10*hz:
        return None
    xyz -= np.median(xyz[rest], axis=0)
    valid &= np.abs(xyz).max(axis=1) < 27.
    divisor = int(np.gcd(rate, 24000))
    audio = offline(resample_poly(pcm.astype('f')/32768., 24000//divisor, rate//divisor), 24000)
    frames = np.arange(len(audio))
    bins = np.minimum(np.arange(len(xyz))*FPS//hz, len(audio))[valid]
    count = np.bincount(bins, minlength=len(audio)+1)[:-1]
    positions = np.column_stack([np.bincount(bins, weights=c[valid], minlength=len(audio)+1)[:-1]
                                 for c in xyz.T]) / np.maximum(1, count[:, None])
    use = ((frames+.5)/FPS >= start-.08) & ((frames+.5)/FPS < end+.09) & (count >= .7*hz/FPS)
    if use.sum() < 5:
        return None
    windows = audio[(frames[:, None]+OFFSETS).clip(0, len(audio)-1)]
    x = jaw_evidence(windows, encoder.observe(windows))[use]
    y = positions[use].astype('f').astype('d')
    y[:, 1] -= y[:, 2]  # Lower lip relative to the incisor.
    return x, y, frames[use]


def fit(rows):
    x = np.concatenate([r[0] for r in rows]).astype('d')
    y = np.concatenate([r[1] for r in rows])
    ix = np.concatenate([r[2] for r in rows])
    take = np.repeat(np.arange(len(rows)), [len(r[2]) for r in rows])
    counts = np.bincount(take)
    mean, scale = x.mean(0), x.std(0).clip(.035)
    x = ((x-mean)/scale).clip(-5., 5.)
    features, target, weight = [x], [y], [np.ones(len(x))]
    for lag, emphasis in ((2, 1.), (4, 1.25)):
        paired = (take[lag:] == take[:-lag]) & (ix[lag:]-ix[:-lag] == lag)
        features.append(x[lag:][paired]-x[:-lag][paired])
        target.append(y[lag:][paired]-y[:-lag][paired])
        weight.append(np.full(paired.sum(), emphasis))

    def centered(values):
        centers = np.column_stack([np.bincount(take, weights=col)/counts for col in values.T])
        return values-centers[take]

    features.append(centered(x))
    target.append(centered(y))
    weight.append(np.ones(len(x)))
    design = np.concatenate(features)
    intercept = np.zeros(len(design))
    intercept[:len(x)] = 1.
    design = np.column_stack((design, intercept))
    target, weight = np.concatenate(target), np.concatenate(weight)
    penalty = .015 * len(x) * np.eye(design.shape[1])
    penalty[-1, -1] = .00001
    robust = weight
    for _ in range(3):
        beta = solve(design.T@(design*robust[:, None])+penalty,
                     design.T@(target*robust[:, None]), assume_a='pos')
        # Large residuals in any tracked point reduce the influence of that observation.
        worst = np.abs(target-design@beta).max(axis=1)
        robust = weight * np.minimum(1., 4./np.maximum(worst, 1.e-7))
    return dict(jaw_weights=beta[:-1, 2].astype('f'), jaw_bias=np.float32(beta[-1, 2]),
                jaw_mean=mean.astype('f'), jaw_scale=scale.astype('f'))


def main(args):
    encoder = MandarinLipKinematics(args.model)
    rows = []
    with ZipFile(args.grids) as grids:
        for speaker, file in selections(args.media, 'train'):
            grid = grids.read(f'TextGrids/{speaker}/{file.stem}.TextGrid').decode('utf-8-sig')
            row = recording(file, speaker, phone_intervals(grid), encoder)
            if row is not None:
                rows.append(row)
    if not rows:
        raise ValueError('No usable paired Mandarin recordings')
    with np.load(args.model, allow_pickle=False) as old:
        arrays = dict(old)
    arrays.update(version=np.int32(2), **fit(rows))
    with NamedTemporaryFile(dir=args.output.parent, suffix='.npz', delete=False) as out:
        temp = Path(out.name)
    try:
        np.savez_compressed(temp, **arrays)
        MandarinLipKinematics(temp)
        os.replace(temp, args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f'{len(rows)} recordings, {sum(len(r[2]) for r in rows)} synchronized frames')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('media', 'grids', 'model', 'output'):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
