"""Distill time-aligned Mandarin mouth opening to a small streaming acoustic regressor."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

from runtime.features import FPS
from runtime.phonetics import OFFSETS
from runtime.spoken_lip_dynamics import TAPS, acoustic_shape
from tools.fit_spoken_lip_dynamics import remove_baseline
from tools.measure_audiovisual_offset import reference_delay
from tools.measure_emotional_speech import actor_split


@dataclass
class Take:
    corpus: str
    speaker: str
    x: np.ndarray
    y: np.ndarray


def aligned_features(audio, surface, delay, rig_lead):
    n = min(len(audio), len(surface))
    if n < 20:
        return None
    audio, surface = audio[:n], surface[:n]
    valid = np.isfinite(surface).all(axis=1)
    if valid.mean() < .90:
        return None
    frames = np.arange(n)
    coordinates = np.column_stack([np.interp(frames, frames[valid], col[valid]) for col in surface.T])
    # A positive reference delay means the original picture led its sound.
    at = frames + rig_lead - delay*FPS
    a, b = np.floor(at).astype(int).clip(0, n-1), np.ceil(at).astype(int).clip(0, n-1)
    use = (frames >= 4) & (frames < n-4) & (at > 1) & (at < n-2) & valid[a] & valid[b]
    if use.sum() < 15:
        return None
    x = acoustic_shape(audio[(frames[:,None]+OFFSETS).clip(0,n-1)])
    features = np.column_stack((x, remove_baseline(x)))[use]
    # The auxiliary width target helps distinguish widening from opening vertically.
    targets = np.column_stack((coordinates[:,0], remove_baseline(coordinates)))
    return features, np.column_stack([np.interp(at[use], frames, col) for col in targets.T])


def training_takes(records, root, acted_tracks, rig_lead):
    partitions = {}
    seen = set()
    for row in records:
        if row['id'] in seen:
            raise ValueError(f"Duplicate take {row['id']}")
        seen.add(row['id'])
        sp, part = row['speaker'], row['part']
        if partitions.setdefault(sp, part) != part:
            raise ValueError(f'Speaker {sp} appears in more than one partition')
    takes = []
    for row in records:
        if row['part'] != 'train' or not row.get('clock'):
            continue
        delay = reference_delay(row['clock'])
        if delay is None:
            continue
        with np.load(root/row['geometry_file']) as data:
            aligned = aligned_features(data['audio'], data['geometry'][:,[0,3]], delay, rig_lead)
        if aligned is not None:
            takes.append(Take('Chinese-LiPS', row['speaker'], *aligned))
    if not takes:
        raise ValueError('No Mandarin training takes passed the reference-clock checks')
    if acted_tracks:
        for file in sorted(acted_tracks.glob('*.npz')):
            speaker = file.stem.split('-')[-1]
            if actor_split(int(speaker)) != 'train':
                continue
            with np.load(file) as data:
                aligned = aligned_features(data['a'], data['g'][:,[5,4]], 0., rig_lead)
            if aligned is not None:
                takes.append(Take('RAVDESS', speaker, *aligned))
    return takes


def normalize(takes):
    counts = Counter((r.corpus, r.speaker) for r in takes)
    people = Counter(corpus for corpus, _ in counts)
    weights = []
    for r in takes:
        share = .20 if r.corpus == 'RAVDESS' else .80
        weights.append(np.full(len(r.x), share/(len(r.x)*counts[r.corpus,r.speaker]*people[r.corpus]), dtype='f'))
    w = np.concatenate(weights)
    w /= w.sum()
    x = np.vstack([r.x for r in takes])
    y = np.vstack([r.y for r in takes]).astype('f')
    mx, my = np.average(x, axis=0, weights=w), np.average(y, axis=0, weights=w)
    sx = np.sqrt(np.average((x-mx)**2, axis=0, weights=w)).clip(.12, None)
    sy = np.sqrt(np.average((y-my)**2, axis=0, weights=w)).clip(.02, None)
    return ((x-mx)/sx).clip(-4,4).astype('f'), ((y-my)/sy).astype('f'), w, (mx,sx,my,sy)


def fit(takes, hidden_units, epochs, fast_gain):
    x, y, w, (mx,sx,my,sy) = normalize(takes)
    weighted = (x*w[:,None]).T
    direct = np.linalg.solve(weighted@x + .055*np.eye(x.shape[1]), weighted@y).astype('f')
    output_mix = np.array([1., fast_gain, 0.], dtype='f')
    gain = output_mix * sy
    arrays = dict(mean=mx, scale=sx, direct=direct@gain, bias=np.asarray(my@output_mix),
                  hidden=np.empty((x.shape[1],0),'f'), hidden_bias=np.empty(0,'f'), output=np.empty(0,'f'))
    if hidden_units == 0:
        return arrays
    torch.manual_seed(73)
    generator = torch.Generator().manual_seed(73)
    layers = nn.Module()
    layers.skip = nn.Linear(x.shape[1], 3)
    layers.hidden = nn.Linear(x.shape[1], hidden_units)
    layers.out = nn.Linear(hidden_units, 3)
    with torch.no_grad():
        layers.skip.weight.copy_(torch.from_numpy(direct.T))
        layers.skip.bias.zero_()
        layers.out.weight.mul_(.08)
        layers.out.bias.zero_()
    optimizer = torch.optim.AdamW(layers.parameters(), lr=.0009, weight_decay=.012)
    loss_fn = nn.SmoothL1Loss(beta=.75)
    features, targets, weights = map(torch.from_numpy, (x,y,w))
    for _ in range(epochs):
        draws = torch.multinomial(weights, 8192, True, generator=generator)
        for idx in draws.split(384):
            batch = features[idx]
            prediction = layers.skip(batch) + layers.out(nn.functional.silu(layers.hidden(batch)))
            optimizer.zero_grad()
            loss_fn(prediction, targets[idx]).backward()
            optimizer.step()
    # Fold all three training targets into a single output for playback.
    arrays.update(direct=layers.skip.weight.detach().numpy().T@gain,
                  hidden=layers.hidden.weight.detach().numpy().T.copy(),
                  hidden_bias=layers.hidden.bias.detach().numpy().copy(),
                  output=layers.out.weight.detach().numpy().T@gain,
                  bias=np.asarray(my@output_mix + (layers.skip.bias+layers.out.bias).detach().numpy()@gain))
    return arrays


def publish(output, arrays, metadata):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as temp:
        weights = Path(temp.name)
        np.savez_compressed(temp, **arrays)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    path = output.with_name('spoken-lip-clock-' + digest[:16] + '.npz')
    weights.replace(path)
    manifest = dict(metadata, format='clock-aligned-v2', tensor_file=path.name, sha256=digest, offsets=list(TAPS))
    with tempfile.NamedTemporaryFile(dir=output.parent, mode='w', encoding='utf8', delete=False) as temp:
        json.dump(manifest, temp, ensure_ascii=False, indent=2)
        temp.write('\n')
    Path(temp.name).replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('selection', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path.cwd())
    parser.add_argument('--acted-tracks', type=Path)
    parser.add_argument('--width', type=int, choices=(0,48), required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--fast-gain', type=float, required=True)
    parser.add_argument('--rig-lead', type=int, choices=range(5), default=2)
    args = parser.parse_args()
    torch.set_num_threads(2)
    selection = json.loads(args.selection.read_text(encoding='utf8'))
    takes = training_takes(selection['records'], args.data_root, args.acted_tracks, args.rig_lead)
    arrays = fit(takes, args.width, args.epochs, args.fast_gain)
    sources = {c: dict(clips=sum(r.corpus==c for r in takes),
                       speakers=sorted({r.speaker for r in takes if r.corpus==c}),
                       frames=sum(len(r.x) for r in takes if r.corpus==c)) for c in {r.corpus for r in takes}}
    publish(args.output, arrays, dict(sources=sources, mandarin_revision=selection['revision'], license=selection['license'],
            target='inner lip gap / interocular distance', target_lead_frames=args.rig_lead,
            hidden_units=args.width, epochs=args.epochs, fast_gain=args.fast_gain))

