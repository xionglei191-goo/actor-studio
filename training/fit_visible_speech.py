"""Learn small, speaker-independent changes of visible lip landmarks in eye-distance units."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F

from runtime.features import FPS, offline
from runtime.mandarin_kinematics import acoustic_evidence
from runtime.phonetics import OFFSETS
from runtime.rig import ROOT
from tools.measure_audiovisual_offset import reference_delay
from training.train_expression_dynamics import DEV, TEST

CHANNELS = ('upper', 'lower', 'corner', 'width', 'upper_outer')
STUDY = ROOT / '.cache/phrase-timing-study'


def visible_landmarks(points):
    """Positive is upper lip rising, lower lip descending, corners rising, mouth widening."""
    mid = .5 * (points[:, [33, 263]] + points[:, [133, 362]])
    across = mid[:, 1] - mid[:, 0]
    d = np.maximum(np.linalg.norm(across, axis=1), 1.e-6)
    down = np.column_stack((-across[:, 1], across[:, 0])) / d[:, None]
    y = np.einsum('nki,ni->nk', points - points[:, 2:3], down) / d[:, None]
    width = np.linalg.norm(points[:, 61] - points[:, 291], axis=1) / d
    return np.column_stack((-y[:, 13], y[:, 14], -y[:, [61, 291]].mean(1), width, -y[:, 0]))


def records(study, lead, landmarks=visible_landmarks):
    for path in sorted((study/'clocks_cropped').glob('*.json')):
        delay = reference_delay(json.loads(path.read_bytes()))
        if delay is None:
            continue
        uid = path.stem
        speaker = uid.split('_')[0]
        split = 'test' if speaker in TEST else 'dev' if speaker in DEV else 'train'
        pcm, rate = sf.read(ROOT/'.cache/speech-clock-reference/new-data'/uid/'audio.wav',
                            always_2d=True, dtype='float32')
        g = math.gcd(24000, rate)
        audio = offline(resample_poly(pcm.mean(1), 24000//g, rate//g), 24000)
        with np.load(study/'raw_video'/(uid+'.npz'), allow_pickle=False) as src:
            time = src['seconds'] + delay
            coords = landmarks(src['xy'])
        if len(time) < 3 or np.any(np.diff(time) <= 0) or not np.isfinite(coords).all():
            continue
        # Positive source delay means the picture led the soundtrack. Look up
        # aligned targets with a fixed lead for the character's response time.
        centers = np.arange(len(audio))
        target = (centers + lead) / FPS
        use = (target >= time[0]) & (target <= time[-1])
        if use.sum() < 60:
            continue
        visible = np.stack([np.interp(target[use], time, v) for v in coords.T], axis=1)
        # Remove each actor's resting anatomy and slow changes of head angle.
        y = gaussian_filter1d(visible, .78, axis=0) - gaussian_filter1d(visible, 14., axis=0)
        ids = (centers[use, None] + OFFSETS).clip(0, len(audio)-1)
        yield split, uid, acoustic_evidence(audio[ids]), y.astype('f')


def evaluate(pred, expected, lengths):
    a = np.split(pred, np.cumsum(lengths)[:-1])
    b = np.split(expected, np.cumsum(lengths)[:-1])
    def corr(x, y):
        x = x - x.mean(0)
        y = y - y.mean(0)
        return (x*y).sum(0) / np.maximum(1.e-8, np.linalg.norm(x, axis=0)*np.linalg.norm(y, axis=0))
    rs = np.array([corr(x, y) for x, y in zip(a, b)])
    return dict(corr=rs.mean(0).tolist(), per_clip=rs.tolist(),
                rmse=np.mean((pred-expected)**2, axis=0)**.5,
                zero_rmse=np.mean(expected**2, axis=0)**.5)


def fit(rows, device, epochs, channels=CHANNELS):
    data, groups = {}, {}
    for role in ('train', 'dev', 'test'):
        ids, features, coords = zip(*[(i, x, y) for s, i, x, y in rows if role == s])
        groups[role] = dict(ids=ids, speakers=len({i.split('_')[0] for i in ids}),
                            frames=sum(map(len, features)))
        data[role] = np.vstack(features), np.vstack(coords), list(map(len, features))
    x, y, _ = data['train']
    mean, std, scale = x.mean(0), x.std(0).clip(.035), y.std(0).clip(.004)
    def normalized(role):
        return torch.as_tensor(np.clip((data[role][0]-mean)/std, -4., 4.), device=device)
    tx, dx = normalized('train'), normalized('dev')
    ty = torch.as_tensor(np.clip(y/scale, -3., 3.), device=device)
    dy = torch.as_tensor(data['dev'][1]/scale, device=device)
    trials = []
    best = None
    for width in (32, 96):
        torch.manual_seed(23)
        model = nn.Sequential(nn.Linear(x.shape[1], width), nn.Tanh(), nn.Dropout(.14),
                              nn.Linear(width, len(channels))).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.04)
        best_dev = float('inf')
        for epoch in range(epochs):
            model.train()
            for ix in torch.randperm(len(tx), device=device).split(512):
                opt.zero_grad(set_to_none=True)
                loss = F.smooth_l1_loss(model(tx[ix]), ty[ix], beta=.7)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val = float(F.mse_loss(model(dx), dy))
            if val < best_dev:
                best_dev, chosen = val, epoch+1
                if best is None or val < best[0]:
                    best = val, width, chosen, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        trials.append(dict(width=width, dev_scaled_mse=best_dev, epoch=chosen))
    _, width, epoch, state = best
    # Fuse both normalizations into the output representation where possible.
    weights = dict(version=1, channels=channels, mean=mean, std=std, hidden=state['0.weight'].numpy().T,
                   bias=state['0.bias'].numpy(), output=state['3.weight'].numpy().T*scale,
                   offset=state['3.bias'].numpy()*scale)
    from runtime.visible_speech import LandmarkReadout
    readout = LandmarkReadout(weights, names=channels)
    report = dict(seed=23, channels=channels, trials=trials, width=width, epoch=epoch,
                  parameters=sum(t.numel() for t in state.values()), groups=groups)
    for role in ('dev', 'test'):
        x, y, lengths = data[role]
        report[role] = evaluate(readout.predict(x), y, lengths)
    return weights, report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=36)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(exist_ok=True, parents=True)
    rows = list(records(args.study, lead=1))
    print('Accepted', len(rows), 'utterances', flush=True)
    weights, report = fit(rows, 'cuda' if torch.cuda.is_available() else 'cpu', args.epochs)
    report['lead_frames'] = 1
    np.savez_compressed(args.output/'visible-speech.npz', **weights)
    (args.output/'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False,
        default=lambda value: value.tolist()), encoding='utf8')
    print(report['trials'], report['test']['corr'])
