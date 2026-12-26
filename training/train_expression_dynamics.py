"""Train a causal facial dynamics GRU. Splits are by speaker, never by window."""
import argparse
from pathlib import Path
import json

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from runtime.features import offline
from runtime.rig import ROOT
from tools.measure_audiovisual_offset import reference_delay

TEST = {'147', '187', '081', '034', '019', '129', '165'}
DEV = {'153', '005', '010', '043', '075'}
NAMES = ['smile', 'cheek', 'brow', 'upper_lip']
SCALES = np.array([.10, .075, .06, .085], dtype='f')


def sequences(study):
    for file in sorted((study/'clocks_cropped').glob('*.json')):
        delay = reference_delay(json.loads(file.read_bytes()))
        if delay is None:
            continue
        uid = file.stem
        speaker = uid.split('_')[0]
        split = 'test' if speaker in TEST else 'dev' if speaker in DEV else 'train'
        wave = ROOT/'.cache/speech-clock-reference/new-data'/uid/'audio.wav'
        pcm, sr = sf.read(wave, dtype='float32', always_2d=True)
        pcm = pcm.mean(1)
        if sr != 24000:
            k = np.gcd(sr, 24000)
            pcm = resample_poly(pcm, 24000//k, sr//k)
        x = offline(pcm, 24000)
        with np.load(study/'raw_video'/(uid+'.npz')) as rec:
            t = rec['seconds'] + delay
            face = rec['face']
        # A target is the change relative to a local resting level, not identity or static mood.
        y = np.column_stack([face[:, ids].mean(1) for ids in ((43,44), (6,7,18,19), (2,3,4), (47,48))])
        if len(t) < 3 or np.any(np.diff(t) <= 0) or not np.isfinite(y).all():
            continue
        valid = np.flatnonzero((np.arange(len(x))/30 >= t[0]) & (np.arange(len(x))/30 <= t[-1]))
        if len(valid) < 60:
            continue
        y = np.stack([np.interp(valid/30, t, col) for col in y.T], axis=1)
        y = (gaussian_filter1d(y, 1.35, axis=0) - gaussian_filter1d(y, 22., axis=0))/SCALES
        yield split, uid, x[valid], np.clip(y, -2.5, 2.5).astype('f')


class Dynamics(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gru = nn.GRU(67, width, batch_first=True)
        self.output = nn.Linear(width, len(NAMES))

    def forward(self, x):
        return self.output(self.gru(x)[0])


def temporal_loss(pred, target, mask, temporal=True):
    """Mask padding for position, velocity, acceleration and relative muscle recruitment."""
    def error(a, b, valid):
        return (F.smooth_l1_loss(a, b, reduction='none', beta=.35).mean(-1)*valid).sum()/valid.sum().clamp_min(1)
    loss = error(pred, target, mask)
    if not temporal:
        return loss
    def diff(a, k):
        return a[:, k:] - a[:, :-k]
    for k, weight in ((3, .55), (9, .35)):
        dp, dy = diff(pred, k), diff(target, k)
        first = mask[:, k:]*mask[:, :-k]
        loss = loss + weight*error(dp, dy, first)
        if k == 3:
            loss = loss + .18*error(diff(dp, k), diff(dy, k), first[:, k:]*first[:, :-k])
            loss = loss + .12*error(dp[:, :, :1]-dp[:, :, 1:2], dy[:, :, :1]-dy[:, :, 1:2], first)
    return loss


def fit(records, device, epochs):
    torch.set_num_threads(2)
    training = np.concatenate([x for s, _, x, _ in records if s == 'train'])
    mu, sd = training.mean(0), training.std(0).clip(.03)
    def batch(split):
        rows = [(x, y) for s, _, x, y in records if s == split]
        if not rows:
            raise ValueError(f'Missing {split} speakers')
        pad = nn.utils.rnn.pad_sequence
        lenses = torch.as_tensor([len(x) for x, _ in rows], device=device)
        audio = pad([torch.as_tensor((x-mu)/sd) for x, _ in rows], batch_first=True).to(device)
        targets = pad([torch.as_tensor(y) for _, y in rows], batch_first=True).to(device)
        return audio, targets, (torch.arange(audio.shape[1], device=device)[None] < lenses[:, None]).float()
    groups = {s:batch(s) for s in ('train','dev','test')}

    @torch.no_grad()
    def scores(batch, model):
        x, y, mask = batch
        pred = model(x) if model is not None else torch.zeros_like(y)
        a = pred[mask.bool()].cpu().numpy()
        b = y[mask.bool()].cpu().numpy()
        r = [float(np.corrcoef(u,v)[0,1]) if np.std(u)>1e-7 else 0. for u,v in zip(a.T,b.T)]
        return {'loss':float(temporal_loss(pred,y,mask)), 'corr':r, 'mean_corr':float(np.mean(r)),
                'rmse':float(np.mean((a-b)**2)**.5)}
    experiments = []
    candidates = []
    for width, temporal in [(32,False), (32,True), (96,True)]:
        torch.manual_seed(23)
        model = Dynamics(width).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.02)
        best = None
        x, y, m = groups['train']
        for epoch in range(epochs):
            model.train()
            for idx in torch.randperm(len(x),device=device).split(12):
                opt.zero_grad(set_to_none=True)
                pred = model(x[idx] + torch.randn_like(x[idx])*.025)
                loss = temporal_loss(pred, y[idx], m[idx], temporal)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            model.eval()
            dev = scores(groups['dev'], model)
            if best is None or dev['loss'] < best[0]['loss']:
                best = dev, epoch+1, {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        dev, epoch, weights = best
        experiments.append(dict(width=width, temporal=temporal, parameters=sum(v.numel() for v in weights.values()),
                                epoch=epoch,dev=dev))
        candidates.append(weights)
    # The point-only fit is an ablation. Choose width using validation data before evaluating test.
    idx = min((1,2), key=lambda i:experiments[i]['dev']['loss'])
    for exp, weights in zip(experiments, candidates):
        net = Dynamics(exp['width']).to(device)
        net.load_state_dict(weights)
        exp['test'] = scores(groups['test'], net.eval())
    out = dict(version=1, channels=NAMES, mean=mu, std=sd,
               **{k.replace('.', '_'):v.numpy() for k,v in candidates[idx].items()})
    report = dict(seed=23, selected=idx, channels=NAMES, experiments=experiments,
                  baseline=scores(groups['test'], None), splits={})
    for role in groups:
        ids = [uid for s,uid,_,_ in records if s==role]
        report['splits'][role] = dict(people=len({uid[:3] for uid in ids}), clips=len(ids),
                                      frames=int(groups[role][2].sum()), ids=ids)
    return out, report


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study', type=Path, default=ROOT/'.cache/phrase-timing-study')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=42)
    args=p.parse_args()
    data, report = fit(list(sequences(args.study)), 'cuda' if torch.cuda.is_available() else 'cpu', args.epochs)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/'expression-dynamics.npz', **data)
    (args.output/'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False),encoding='utf8')
    print(report['selected'], report['experiments'], report['baseline'])
    print([(k,d['clips'],d['frames']) for k,d in report['splits'].items()])
