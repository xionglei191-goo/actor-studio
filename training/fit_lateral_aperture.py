"""Fit the timing and vowel context of measured Mandarin tongue-side aperture.

capture ROOT GRIDS MATERIALS MODEL WORK SPLIT...
fit WORK FIGURE8 BASE_MODEL OUTPUT
score WORK MODEL SPLIT...
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from runtime.features import FPS
from runtime.lingual_lateral import lateral_features, lateral_prediction, relative_curves
from runtime.lingual_onsets import APICAL_CONTEXTS, apical_class
from runtime.mandarin_tongue import MandarinTongueMotion
from runtime.speech_alignment import aligner_recognizer
from tools.measure_mandarin_ema import phone_intervals
from training.fit_lingual_clock import recordings, replay_windows

FIGURE_HASH = "471edcc75241252f0a5c07f54a293aa3fc3af4d6071b1c90202a75a55307e53e"


def reference_curves(path):
    """Digitize model estimates in Figure 8 of Shibata et al., not the limits of the confidence bands."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != FIGURE_HASH:
        raise ValueError("Use the original high-resolution Figure 8, doi:10.1016/j.wocn.2026.101492")
    rgb = np.asarray(Image.open(path).convert("RGB"),dtype=float)
    out = np.empty((2,4,11),dtype="f")
    # Pixel coordinates of the printed 0 and 1 ticks for /a/, /i/, /u/, from left to right.
    for vowel,(x0,x1) in enumerate(((216,969),(1380,2132),(2542,3294))):
        for initial,channel in enumerate((2,1)):  # /n/ blue, /l/ green.
            for j,phase in enumerate(np.linspace(0.,1.,11)):
                x = int(np.clip(round(x0+phase*(x1-x0)),x0+4,x1-2))
                column = rgb[:630,x-2:x+3].mean(axis=1)
                color = column[:,channel]-np.delete(column,channel,axis=1).max(axis=1)
                y = int(np.argmax(color))
                if color[y]<55.:
                    raise ValueError("Could not distinguish the estimate from its confidence band")
                out[initial,vowel,j] = (412.5-y)/153.3
    # Additional vowel contexts retain the shared pattern. Their own profiles were not measured in this paper.
    out[:,3] = out[:,:3].mean(axis=1)
    return out.reshape(APICAL_CONTEXTS,11)


def events(grid):
    words = {round(a,3):w for a,_,w in phone_intervals(grid,"words")}
    result = []
    for a,b,phone in phone_intervals(grid):
        word = words.get(round(a,3))
        if word and b>a and phone in ("n","l") and word[0]==phone:
            final = word[1:].lower().replace("u:","ü").replace("v","ü")
            result.append((a,b,apical_class(phone,final)))
    return result


def labels(intervals, count):
    time = (np.arange(count)+.5)/FPS
    classes = np.full(count,-1,dtype=np.int8)
    phases = np.zeros(count,dtype="f")
    distances = np.full(count,np.inf)
    for a,b,cls in intervals:
        distance = np.maximum(np.maximum(a-time,time-b),0.)
        take = (distance <= .050) & (distance < distances)
        classes[take] = cls
        phases[take] = ((time[take]-a)/(b-a)).clip(0.,1.)
        distances[take] = distance[take]
    return classes,phases,distances==0.


def capture(args):
    root,work = args.root,args.work
    work.mkdir(parents=True,exist_ok=True)
    model = MandarinTongueMotion(args.model)
    texts = dict(re.findall(r"^(\d+)\s+(\S+)",args.materials.read_text("utf-8-sig"),re.M))
    aligner = aligner_recognizer()
    if aligner is None:
        raise RuntimeError("Streaming Mandarin recognizer required")
    with ZipFile(args.grids) as grids:
        for split in args.splits:
            items = {k:[] for k in ("x","apical","phone","phase","inside","mode","take","speaker","prompt")}
            taken = 0
            for speaker,pos in recordings(root,split):
                grid = grids.read(f"TextGrids/{speaker}/{pos.stem}.TextGrid").decode("utf-8-sig")
                true_events = events(grid)
                if split=="train" and not true_events:
                    continue
                for causal in (False,True):
                    features,apical = [],[]
                    def observe(windows,phon):
                        features.append(lateral_features(windows,phon))
                        apical.append(model.estimate(windows,phon)[1])
                    replay_windows(pos.with_suffix(".wav"),"" if causal else texts[pos.stem],aligner,observe,causal=causal)
                    x = np.concatenate(features)
                    strength = np.concatenate(apical)
                    cls,phase,inside = labels(true_events,len(x))
                    keep = cls>=0 if split=="train" else np.ones(len(x),dtype=bool)
                    values = (x,strength,cls,phase,inside,np.full(len(x),causal),np.full(len(x),taken),
                              np.full(len(x),speaker),np.full(len(x),int(pos.stem)))
                    for key,values_at_frame in zip(items,values):
                        items[key].append(values_at_frame[keep])
                taken += 1
                if taken%40==0:
                    print(split,taken,flush=True)
            np.savez_compressed(work/(split+"-lateral.npz"),**{k:np.concatenate(v) for k,v in items.items()})
            print(split,"recordings",taken,flush=True)


def true_aperture(rows, curves):
    cls = rows["phone"].clip(0)
    position = rows["phase"]*(curves.shape[1]-1)
    i = np.minimum(position.astype(int),curves.shape[1]-2)
    val = curves[cls,i]+(position-i)*(curves[cls,i+1]-curves[cls,i])
    return np.where(rows["phone"]>=0,val,0.).astype("f")


def read(work, split):
    with np.load(work/(split+"-lateral.npz"),allow_pickle=False) as data:
        return dict(data)


def fit(args):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(3)
    torch.manual_seed(4461)
    train = read(args.work,"train")
    dev = read(args.work,"development")
    reference = reference_curves(args.figure)
    curves = relative_curves(reference)
    expected = true_aperture(dev,curves)
    x = torch.from_numpy(train["x"])
    mean,scale = x.mean(0),x.std(0).clamp(min=.07)
    x = ((x-mean)/scale).clamp(-6.,6.)
    y = torch.from_numpy(train["phone"].astype("int64"))
    phase = torch.from_numpy(train["phase"])
    context_weight = torch.bincount(y,minlength=8).clamp(min=1).float().pow(-.3)
    context_weight /= context_weight.mean()
    target_curve = torch.from_numpy(true_aperture(train,curves))
    table = torch.from_numpy(curves)
    inside = .45+.55*torch.from_numpy(train["inside"].astype("f"))
    net = nn.Sequential(nn.Linear(x.shape[1],32),nn.Tanh(),nn.Linear(32,9))
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025)
    best, best_epoch = np.inf,0
    for epoch in range(1,121):
        for ids in torch.randperm(len(x)).split(256):
            scores = net(x[ids])
            prob = scores[:,:8].softmax(1)
            progress = scores[:,8].sigmoid()
            position = progress*10
            index = position.long().clamp(max=9)
            value = table[:,index] + (table[:,index+1]-table[:,index])*(position-index)
            estimate = (prob*value.T).sum(1)
            error = (.6*F.cross_entropy(scores[:,:8],y[ids],weight=context_weight,reduction="none")
                     + 1.4*(estimate-target_curve[ids]).square() + .8*(progress-phase[ids]).square())
            loss = (error*inside[ids]).mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            weights = dict(lateral_mean=mean.numpy(),lateral_scale=scale.numpy(),
                           lateral_w1=net[0].weight.detach().numpy().T.copy(),lateral_b1=net[0].bias.detach().numpy().copy(),
                           lateral_w2=net[2].weight.detach().numpy().T.copy(),lateral_b2=net[2].bias.detach().numpy().copy(),
                           lateral_curves_z=reference)
        d = dev["inside"]
        inferred,_,pred_phase = lateral_prediction(dev["x"][d],weights)
        mask = dev["mode"][d]
        error = (inferred-expected[d])**2 + .3*(pred_phase-dev["phase"][d])**2
        score = .7*error[~mask].mean()+.3*error[mask].mean()
        if score < best:
            best,best_epoch,selected = score,epoch,weights
        if epoch-best_epoch>=14:
            break
    with np.load(args.base,allow_pickle=False) as data:
        if data["version"].item() not in (3,4):
            raise ValueError("A fitted phrase-timed tongue model is required")
        checkpoint = {k:data[k] for k in data.files if not k.startswith("lateral_")}
    np.savez_compressed(args.output, **{**checkpoint,**selected,"version":4})
    print("selected epoch",best_epoch,"development error",float(best),flush=True)


def score(args):
    model = MandarinTongueMotion(args.model)
    for split in args.splits:
        rows = read(args.work,split)
        z,prob,phase = lateral_prediction(rows["x"],model.weights)
        expected = true_aperture(rows,relative_curves(model.weights["lateral_curves_z"]))
        out = {}
        for causal,name in ((False,"script"),(True,"audio_only")):
            mask = rows["inside"] & (rows["mode"]==causal)
            other = (rows["phone"]<0) & (rows["mode"]==causal)
            true_cls = rows["phone"][mask]
            if not len(true_cls):
                continue
            released = rows["apical"]*z.clip(-1.,1.)
            out[name] = dict(frames=int(mask.sum()),takes=int(len(np.unique(rows["take"][mask]))),
                class_accuracy=float((prob[mask].argmax(1)==true_cls).mean()),
                initial_accuracy=float(((prob[mask,4:].sum(1)>.5)==(true_cls>=4)).mean()),
                relative_reference_mae_baseline=float(np.abs(expected[mask]).mean()),
                relative_reference_mae=float(np.abs(z[mask]-expected[mask]).mean()),
                delivered_reference_mae=float(np.abs(released[mask]-expected[mask]).mean()),
                phase_mae=float(np.abs(phase[mask]-rows["phase"][mask]).mean()),
                far_count=int(other.sum()), far_above_point_two=int((np.abs(released[other])>.2).sum()))
        (args.work/(split+"-lateral-report.json")).write_text(json.dumps(out,indent=2),encoding="utf8")
        print(split,json.dumps(out),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="action",required=True)
    for action,paths in (("capture",("root","grids","materials","model","work")),
                         ("fit",("work","figure","base","output")),("score",("work","model"))):
        cmd=subs.add_parser(action)
        for name in paths:
            cmd.add_argument(name,type=Path)
        if action!="fit":
            cmd.add_argument("splits",nargs="+",choices=("train","development","test","outside","vowels","novel"))
    args=parser.parse_args()
    if args.action=="capture":
        capture(args)
    elif args.action=="fit":
        fit(args)
    else:
        score(args)


if __name__=="__main__":
    main()
