"""Fit a small text readout on the project's split of EmotionTalk transcript labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from runtime.rig import ROOT
from runtime.semantics import Semantics


LABELS = ('neutral','happy','fearful','surprised','sad','disgusted','angry')
NAMES = ('neutral','joy','fear','surprise','sadness','disgust','anger')
ROLES = ('train_full','dev_select','test_primary')
MANIFEST = ROOT/'tests/fixtures/annotations/emotiontalk-full-manifest.csv'
TRANSCRIPTS = ROOT/'.cache/emotiontalk-colab/labels/transcription.csv'


def corpus():
    with MANIFEST.open(encoding='utf-8-sig') as source:
        meta = {r['id']:r for r in csv.DictReader(source)}
    groups = {role:[] for role in ROLES}
    with TRANSCRIPTS.open(encoding='utf-8-sig') as source:
        for row in csv.DictReader(source):
            item = meta[Path(row['name']).name]
            if item['role'] not in groups:
                continue
            text = re.sub(r'\[[^\]]*\]', '', row['chinese']).strip()
            key = ''.join(ch for ch in text if ch.isalnum())
            if key:
                groups[item['role']].append((key,text,LABELS.index(row['emotion']),item))
    for field in ('speaker','group','script_sha256'):
        sets = [{item[field] for *_,item in g if item[field]} for g in groups.values()]
        if sum(map(len,sets)) != len(set.union(*sets)):
            raise RuntimeError('Split overlap in '+field)
    # Never score punctuation variants of a sentence seen in a previous partition.
    seen = set()
    for role,group in groups.items():
        for key,text,label,item in group:
            if key not in seen:
                yield role,text,label
        seen.update(key for key,*_ in group)


def encode(lines, device):
    model = Semantics()
    model.encoder.to(device)
    x = np.empty((len(lines),512),np.float32)
    order = np.argsort([len(s) for s in lines])
    with torch.inference_mode():
        for start in range(0,len(lines),96):
            ids = order[start:start+96]
            tokens = model.tokenizer(['']*len(ids),[lines[i][:220] for i in ids],padding=True,
                                     truncation='longest_first',max_length=256,return_tensors='pt')
            z = model.encoder(**tokens.to(device)).last_hidden_state[:,0]
            x[ids] = F.normalize(z,dim=-1).cpu().numpy()
            if start%3840 == 0:
                print('encoded',start+len(ids),flush=True)
    return x


def scores(y, guess):
    cols = len(NAMES)
    matrix = np.bincount(y*cols+guess,minlength=cols*cols).reshape(cols,cols)
    f1 = 2*matrix.diagonal()/np.maximum(matrix.sum(0)+matrix.sum(1),1)
    return dict(n=len(y),accuracy=float(np.mean(y==guess)),macro_f1=float(f1.mean()),confusion=matrix.tolist())


def calibrate(logits, labels):
    """Small, regularized class offsets selected exclusively on dev speakers."""
    def objective(offset):
        metrics = scores(labels, (logits + offset).argmax(1))
        return .5 * (metrics['accuracy'] + metrics['macro_f1']) - .012 * (offset @ offset)

    bias = np.zeros(len(NAMES), dtype=np.float32)
    for _ in range(2):
        for column in range(len(bias)):
            candidates = np.tile(bias, (9, 1))
            candidates[:, column] = [0., .2, -.2, .4, -.4, .6, -.6, .8, -.8]
            bias = max(candidates, key=objective).copy()
    return bias


def train(features, y, splits, device):
    fit,dev,test = splits
    mean = features[fit].mean(axis=0)
    std = np.maximum(features[fit].std(axis=0),.005)
    x = torch.tensor((features-mean)/std,device=device)
    target = torch.tensor(y,dtype=torch.long,device=device)
    best = None
    for balance in (0.,.35,.65):
        torch.manual_seed(23)
        model = nn.Linear(x.shape[1],len(NAMES)).to(device)
        loss_weights = torch.bincount(target[fit]).float().pow(-balance)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.12)
        for epoch in range(24):
            order = torch.tensor(fit,device=device)[torch.randperm(len(fit),device=device)]
            for idx in order.split(512):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(F.dropout(x[idx],.15)),target[idx],weight=loss_weights)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                guess = model(x[dev]).argmax(-1).cpu().numpy()
                metrics = scores(y[dev],guess)
                if best is None or metrics['macro_f1'] > best[0]['macro_f1']:
                    best = (metrics,balance,epoch+1,model.weight.detach().cpu().numpy().copy(),
                            model.bias.detach().cpu().numpy().copy())
    dev_result,balance,epoch,weight,bias = best
    # Fold standardization into the readout. Runtime has only a matrix product and a bias.
    weight = weight/std
    bias = bias-weight@mean
    offset = calibrate(features[dev] @ weight.T + bias, y[dev])
    bias += offset
    logits = features[test]@weight.T+bias
    info = dict(classes=NAMES,seed=23,balance=balance,epoch=epoch,counts=list(map(len,splits)),
                dev_uncalibrated=dev_result, offsets=offset.tolist(),
                dev=scores(y[dev], (features[dev] @ weight.T + bias).argmax(1)),
                test=scores(y[test],logits.argmax(1)),
                transcripts_sha256=hashlib.sha256(TRANSCRIPTS.read_bytes()).hexdigest())
    return dict(version=1,weight=weight,bias=bias,names=NAMES),info


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cache-features',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    roles,texts,labels = zip(*corpus())
    splits = [np.flatnonzero(np.asarray(roles)==role) for role in ROLES]
    print('splits',list(map(len,splits)),device,flush=True)
    features = encode(texts,device)
    if args.cache_features:
        np.save(args.cache_features,features)
    params,report = train(features,np.asarray(labels),splits,device)
    args.output.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.output/'mandarin-intent.npz',**params)
    (args.output/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)
