"""Refit the Mandarin lip-kinematics calibration from the published synchronized feature archive.

Run from the studio root with python -m training.fit_mandarin_kinematics INPUT.npz OUTPUT.npz.
Recording boundaries matter. Neither the acoustic context nor motion differences cross takes.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import expit, softmax
import torch
from torch import nn
from torch.nn import functional as F

from runtime.mandarin_kinematics import acoustic_evidence, opening_evidence
from runtime.phonetics import OFFSETS


def windows(audio):
    indices = np.arange(len(audio))[:, None] + OFFSETS
    return audio[indices.clip(0, len(audio) - 1)]


def takes(ends):
    return [slice(int(start), int(end)) for start, end in zip(np.r_[0, ends[:-1]], ends)]


def train_encoder(data):
    features, labels, targets, weights = [], [], [], []
    for take in takes(data['s_ends']):
        audio, gap, phone, near = [data[k][take] for k in ('s_a', 's_g', 's_phone', 's_near')]
        times = np.arange(len(gap))
        at = (times[:, None] + [0, 1, 2]).clip(0, len(gap) - 1)
        travel = gap[(at + 1).clip(0, len(gap) - 1)] - gap[(at - 1).clip(0, len(gap) - 1)]
        # Exterior probe distance relative to each donor's measured bilabial reference in millimeters.
        y = np.column_stack((expit((1.7 - gap[at]) / .78), expit((gap[at] - 4.6) / 1.4),
                             expit((travel - 1.25) / .9), expit((-travel - 1.25) / .9)))
        features.append(acoustic_evidence(windows(audio)))
        labels.append(phone)
        targets.append(y)
        weights.append((np.where(near > 0, 2.4, 1.) * np.where(phone == 0, .25, 1.)
                        * np.isfinite(y).all(axis=1)).astype('f'))

    x, p = np.concatenate(features), np.concatenate(labels)
    mean, scale = x.mean(0), x.std(0).clip(.08)
    inputs = torch.from_numpy(((x - mean) / scale).clip(-5., 5.))
    labels = torch.from_numpy(p.astype('int64'))
    target = torch.from_numpy(np.concatenate(targets).astype('f'))
    sampling = torch.from_numpy(np.concatenate(weights))
    counts = np.bincount(p, minlength=16).clip(12)
    balance = torch.from_numpy(np.minimum(3.3, (len(p) / 16 / counts) ** .45).astype('f'))

    torch.manual_seed(20261129)
    generator = torch.Generator().manual_seed(20261308)
    first, second, readout = nn.Linear(209, 96), nn.Linear(96, 64), nn.Linear(64, 28)
    net = nn.Sequential(first, nn.ReLU(), nn.Dropout(.12), second, nn.ReLU(), nn.Dropout(.10), readout)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0016, weight_decay=.035)
    # Epoch 22 was selected on speakers F004 and M004 before opening the evaluation split.
    for _ in range(22):
        draws = torch.multinomial(sampling, min(len(p), 50000), replacement=True, generator=generator)
        for indices in draws.split(384):
            noise = torch.randn((len(indices), inputs.shape[1]), generator=generator)
            out = net(inputs[indices] + .09 * noise)
            loss = F.cross_entropy(out[:, :16], labels[indices], weight=balance)
            loss += 1.35 * F.binary_cross_entropy_with_logits(out[:, 16:], target[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    result = dict(audio_mean=mean, audio_scale=scale)
    for layer, weight, bias in ((first, 'layer1', 'bias1'), (second, 'layer2', 'bias2'),
                                (readout, 'readout', 'readout_bias')):
        result[weight] = layer.weight.detach().numpy().T.copy()
        result[bias] = layer.bias.detach().numpy().copy()
    return result


def observations(audio, net):
    z = ((acoustic_evidence(windows(audio)) - net['audio_mean']) / net['audio_scale']).clip(-5., 5.)
    for weight, bias in (('layer1', 'bias1'), ('layer2', 'bias2')):
        z = np.maximum(0., z @ net[weight] + net[bias])
    logits = z @ net['readout'] + net['readout_bias']
    return np.column_stack((softmax(logits[:, :16], axis=1), expit(logits[:, 16:])))


def fit_visible_surface(data, net):
    records = []
    speaker_frames = {}
    for take, speaker in zip(takes(data['v_ends']), data['v_speakers']):
        audio, gap, base = [data[k][take] for k in ('v_a', 'v_gap', 'v_base')]
        x = opening_evidence(base, observations(audio, net))
        good = data['v_ok'][take] & (data['v_activity'][take] > .2) & np.isfinite(gap) & np.isfinite(x).all(1)
        ix = np.flatnonzero(good)
        past = ix[(ix >= 3) & good[(ix - 3).clip(0)]]
        # Reward the correct opening at each point as well as its 100 ms change.
        inputs = np.vstack((x[ix], 1.8 * (x[past] - x[past - 3])))
        residual = np.r_[gap[ix] - base[ix], 1.8 * (gap[past] - gap[past - 3] - base[past] + base[past - 3])]
        intercept = np.r_[np.ones(len(ix)), np.zeros(len(past))]
        records.append((inputs, residual, intercept, speaker))
        speaker_frames[speaker] = speaker_frames.get(speaker, 0) + len(ix)
    x = np.vstack([r[0] for r in records])
    y = np.concatenate([r[1] for r in records])
    constant = np.concatenate([r[2] for r in records])
    w = np.concatenate([np.full(len(r[1]), 1. / speaker_frames[r[3]]) for r in records])
    w /= w.sum()
    level = constant > 0
    mean = np.average(x[level], axis=0, weights=w[level])
    scale = np.sqrt(np.average((x[level] - mean) ** 2, axis=0, weights=w[level])).clip(.05)
    z = np.column_stack((((x - mean * constant[:, None]) / scale).clip(-5., 5.), constant))
    ridge = .012 * np.eye(z.shape[1])
    ridge[-1, -1] = 1.e-7
    fitted = solve(z.T @ (w[:, None] * z) + ridge, z.T @ (w * y), assume_a='pos')
    return dict(surface_mean=mean.astype('f'), surface_scale=scale.astype('f'),
                surface_weights=fitted[:-1].astype('f'), surface_bias=np.float32(fitted[-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with np.load(args.input, allow_pickle=False) as file:
        data = {k: file[k] for k in file}
    encoder = train_encoder(data)
    surface = fit_visible_surface(data, encoder)
    np.savez_compressed(args.output, version=np.array(1), **encoder, **surface)


if __name__ == '__main__':
    main()
