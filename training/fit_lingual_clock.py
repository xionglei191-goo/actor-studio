"""Fit the tongue gesture timing against streaming recognition of time-labelled real speech."""
import argparse
import copy
import json
import re
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from runtime.features import AudioFrames, FPS
from runtime.lingual_onsets import clock_evidence, clock_trajectory, onset_posterior
from runtime.mandarin_tongue import MandarinTongueMotion, motion_evidence
from runtime.phonetics import OFFSETS, PhoneticCoarticulator
from runtime.speech_alignment import SpeechAlignment, aligner_recognizer, analysis_packets
from tools.sample_tongue_speech import RecordedVoice, previous_tongue_clock
from tools.measure_mandarin_ema import phone_intervals
from training.fit_tongue_dynamics import selections
from training.train_lingual_onsets import labels
from training.train_mandarin_tongue import PARTITIONS, sensor_coordinates


def recordings(root, split):
    if split not in ("outside","vowels"):
        return selections(root, split)
    used = {p.stem for s in ("train","development","test","novel") for _, p in selections(root,s)}
    folder = "heldout-sentences" if split == "outside" else "heldout-vowels"
    if split == "vowels":
        used.update(f.stem for f in (root/"heldout-sentences"/"media").glob("*/*.pos"))
    sources = [(speaker, f) for speaker in PARTITIONS["test"]
               for f in sorted((root/folder/"media"/speaker).glob("*.pos"))]
    if not sources or any(f.stem in used for _, f in sources):
        raise ValueError("Independent prompts must be available and absent from preceding splits")
    return sources


def replay_windows(wav, text, recognizer, observe, *, causal=False):
    controller = PhoneticCoarticulator(text)
    # Lip-contact calibration alters only the bilabial output. The tongue clock uses the same syllable cursor.
    controller.labial_timing = None
    use_asr = len(controller.syllables) >= 2 and recognizer is not None
    timeline = SpeechAlignment(controller.syllables, recognizer) if use_asr else None
    controller.timing = timeline
    source = RecordedVoice(wav).stream()
    packets = analysis_packets(source, Event()) if use_asr else ((pcm, rate, False) for pcm,rate in source)
    extractor = AudioFrames(24000)
    features = np.empty((0,67), dtype="f")
    offsets = np.minimum(OFFSETS,0) if causal else OFFSETS
    cursor = 0

    def sample(end):
        nonlocal cursor
        if end <= cursor:
            return
        ix = (np.arange(cursor,end)[:,None]+offsets).clip(0,len(features)-1)
        windows = features[ix]
        phon = controller.step_windows(windows)
        observe(windows,phon)
        cursor = end

    for pcm,rate,tail in packets:
        if timeline is not None:
            timeline.push(pcm,rate,controller.syl_idx,final=tail)
        features = np.concatenate((features,extractor.push(pcm)))
        sample(len(features)-int(offsets[-1]))
    if timeline is not None:
        timeline.finish(24000,controller.syl_idx)
    sample(len(features))
    return len(controller.syllables)


def replay(wav, text, model, onset_weights, recognizer):
    evidence, original, supports = [], [], []
    def observe(windows,phon):
        acoustic, support = motion_evidence(windows, phon["tongue4"], phon["speech_gate"])
        prob = model.contact_probability(acoustic, model.hidden(acoustic))
        posterior = onset_posterior(windows, onset_weights)
        evidence.append(clock_evidence(windows, phon, prob, posterior))
        original.append(model.estimate(windows, phon)[1])
        supports.append(support)
    count = replay_windows(wav,text,recognizer,observe)
    return np.concatenate(evidence),np.concatenate(original),np.concatenate(supports),count


def collect(args):
    texts = dict(re.findall(r"^(\d+)\s+(\S+)",args.materials.read_text("utf-8-sig"),re.M))
    with np.load(args.model) as data:
        weights = {k: data[k] for k in data.files if k.startswith("onset_")}
    if "onset_frame_w" not in weights:
        raise ValueError("Fit the acoustic landmarks with training.train_lingual_onsets before capturing the clock")
    model = previous_tongue_clock(args.model)
    recognizer = aligner_recognizer()
    if recognizer is None:
        raise RuntimeError("Use the workbench Mandarin recognizer when capturing the training clock")
    with ZipFile(args.grids) as grids:
        for split in args.splits:
            result = {k: [] for k in ("x","old","support","y","speaker","prompt","syllables")}
            for i, (speaker, pos) in enumerate(recordings(args.root,split)):
                prompt = int(pos.stem)
                if split=="train" and (prompt+i)%3:
                    continue
                text = texts[pos.stem]
                x, old, support, count = replay(pos.with_suffix(".wav"),text,model,weights,recognizer)
                grid = grids.read(f"TextGrids/{speaker}/{pos.stem}.TextGrid").decode("utf-8-sig")
                for k,v in (("x",x),("old",old),("support",support),("y",labels(grid,len(x))),
                            ("speaker",np.full(len(x),speaker)),("prompt",np.full(len(x),prompt)),
                            ("syllables",np.full(len(x),count))):
                    result[k].append(v)
                if len(result["x"])%20==0:
                    print(split,len(result["x"]),speaker,pos.stem,flush=True)
            np.savez(args.work/("clock-"+split+".npz"),**{k:np.concatenate(v) for k,v in result.items()})
            print(split,"finished",len(result["x"]),flush=True)


def knots(a, b):
    return np.r_[a+np.arange(-3,1)/FPS, (a+b)*.5, b+np.arange(4)/FPS]


def initial_intervals(grid):
    starts = {round(a,3) for a,_,_ in phone_intervals(grid,"words")}
    return [(a,b,p) for a,b,p in phone_intervals(grid) if round(a,3) in starts]


def human_profiles(args, texts, grids):
    traces = {"n": {}, "l": {}}
    for speaker, pos in selections(args.root, "train"):
        if len(re.findall("[一-龥]", texts[pos.stem])) < 6:
            continue
        grid = grids.read(f"TextGrids/{speaker}/{pos.stem}.TextGrid").decode("utf-8-sig")
        events = [(a,b,p) for a,b,p in initial_intervals(grid) if p in traces and b-a >= .025]
        if not events:
            continue
        rate, xyz = sensor_coordinates(pos,speaker,include_jaw=True)
        for a,b,p in events:
            ids = np.rint(knots(a,b)*rate).astype(int).clip(0,len(xyz)-1)
            tip, jaw = xyz[ids,0], xyz[ids,4]
            if not np.isfinite(tip+jaw).all() or np.ptp(jaw)>45:
                continue
            relative = np.stack((tip-tip[0], jaw-jaw[0], tip+jaw-tip[0]-jaw[0]))
            traces[p].setdefault(speaker, []).append(relative)
    profiles = {}
    for phone, by_speaker in traces.items():
        curve = np.mean([np.median(rows,axis=0) for rows in by_speaker.values()],axis=0)
        profiles[phone] = dict(tip_mm=curve[0].tolist(), jaw_mm=curve[1].tolist(),
                              surface_proxy_mm=curve[2].tolist(), speakers=len(by_speaker),
                              events=sum(map(len,by_speaker.values())))
    return profiles


def aligned_targets(rows, grids, profiles, events=None):
    frames = len(rows["old"])
    target = np.zeros(frames, dtype="f")
    mids = np.zeros(frames, dtype="i")
    starts = np.r_[0, np.flatnonzero((rows["speaker"][1:]!=rows["speaker"][:-1])
                                    | (rows["prompt"][1:]!=rows["prompt"][:-1]))+1, frames]
    pulses = {}
    for phone, profile in profiles.items():
        values = np.array(profile["surface_proxy_mm"])
        pulses[phone] = (values/values[3:6].max()).clip(0.,1.)
    for start, stop in zip(starts[:-1], starts[1:]):
        speaker, prompt = rows["speaker"][start], rows["prompt"][start]
        grid = grids.read(f"TextGrids/{speaker}/{prompt:04d}.TextGrid").decode("utf-8-sig")
        time = (np.arange(stop-start)+.5)/FPS
        for a,b,phone in initial_intervals(grid):
            mid = start + int((a+b)*.5*FPS)
            if start <= mid < stop:
                mids[mid] = 1 if phone=="n" else 2 if phone=="l" else 3 if phone in ("s","ʂ","ɕ","ts","tsʰ","ʈʂ","ʈʂʰ","tɕ","tɕʰ") else 0
            if phone in pulses:
                pulse = np.interp(time, knots(a,b), pulses[phone], left=0., right=0.)
                np.maximum(target[start:stop], pulse, out=target[start:stop])
                if events is not None and start <= mid < stop:
                    local = np.flatnonzero((time >= a-.10) & (time < b+.10))
                    events.append((mid,start+local,(time[local]>=a) & (time[local]<=b)))
    return target, mids


def read(work, split):
    with np.load(work/("clock-"+split+".npz"), allow_pickle=False) as data:
        return dict(data)


def metrics(rows, pred, target, mids, mask, events=()):
    apical = mask & np.isin(mids, (1,2))
    fricative = mask & (mids == 3)
    far = mask & (target < .05) & (rows["y"][:,0] < .5)
    same = ((rows["speaker"][1:]==rows["speaker"][:-1]) & (rows["prompt"][1:]==rows["prompt"][:-1]))
    moving = same & mask[1:] & (np.maximum(target[1:],target[:-1])>.1)
    def quant(sample):
        return float(np.median(sample)) if len(sample) else None
    peaks_inside = 0
    for midpoint, frames, in_interval in events:
        if mask[midpoint]:
            i = np.argmax(pred[frames])
            peaks_inside += int(in_interval[i] and pred[frames[i]] > .1)
    return dict(events=int(apical.sum()), strong=int((apical & (pred>.5)).sum()),
                weak=int((apical & (pred<.1)).sum()), midpoint=quant(pred[apical]),
                peaks_inside=peaks_inside,
                fricatives=int(fricative.sum()), fricative_strong=int((fricative & (pred>.5)).sum()),
                far_frames=int(far.sum()), far_strong=int((far & (pred>.5)).sum()),
                support_mae=float(np.abs(pred[mask]-target[mask]).mean()) if mask.any() else None,
                change_mae=float(np.abs(np.diff(pred)[moving]-np.diff(target)[moving]).mean()) if moving.any() else None)


def calibrate_strength(rows, target, mids, weights):
    """Fit a smooth response on development speakers while bounding false closures for each speaker."""
    raw = clock_trajectory(rows["x"], np.ones_like(rows["support"]), weights).clip(1.e-6,1.-1.e-6)
    logit = np.log(raw/(1.-raw))
    connected = rows["syllables"] > 1
    outside = connected & (target < .05) & (rows["y"][:,0] < .5)
    fricative = connected & (mids == 3)
    checks = [mask & (rows["speaker"] == speaker) for speaker in np.unique(rows["speaker"])
              for mask in (outside, fricative)]
    allowed = [np.count_nonzero(rows["old"][mask] > .5) for mask in checks]
    in_gesture = connected & (target > .15)
    adjacent = ((rows["speaker"][1:] == rows["speaker"][:-1]) & (rows["prompt"][1:] == rows["prompt"][:-1])
                & connected[1:] & (np.maximum(target[1:],target[:-1]) > .1))
    best = None
    for pivot in np.linspace(.50,.94,89):
        offset = np.log(pivot/(1.-pivot))
        for slope in (1., 1.25, 1.5, 1.75, 2., 2.5, 3.):
            pred = rows["support"]/(1.+np.exp(-((logit-offset)*slope).clip(-35.,35.)))
            if any(np.count_nonzero(pred[mask]>.5)>limit for mask,limit in zip(checks,allowed)):
                continue
            loss = (np.mean((pred[in_gesture]-target[in_gesture])**2)
                    + np.mean((np.diff(pred)[adjacent]-np.diff(target)[adjacent])**2)
                    + np.mean(pred[outside]**2))
            if best is None or loss < best[0]:
                best = loss, offset, slope
    if best is None:
        raise ValueError("No smooth timing response met the false-closure limits on development speakers")
    return np.array(best[1:], dtype="f")


def fit(args):
    torch.manual_seed(81217)
    torch.set_num_threads(3)
    texts = dict(re.findall(r"^(\d+)\s+(\S+)",args.materials.read_text("utf-8-sig"),re.M))
    train, dev = read(args.work,"train"), read(args.work,"development")
    with ZipFile(args.grids) as grids:
        profiles = human_profiles(args,texts,grids)
        tr, _ = aligned_targets(train,grids,profiles)
        dt, mids = aligned_targets(dev,grids,profiles)
    print("human profiles",json.dumps(profiles),flush=True)
    selected = None
    for acoustic in (False, True):
        # Compare the prior acoustic score alone to the extra phone-class posterior on development people.
        ids = np.r_[0:19, 40:46] if not acoustic else np.arange(train["x"].shape[1])
        x = torch.from_numpy(train["x"][:,ids].copy())
        xd = torch.from_numpy(dev["x"][:,ids].copy())
        mean, scale = x.mean(axis=0), x.std(axis=0).clamp(min=.07)
        x = ((x-mean)/scale).clamp(-6.,6.)
        xd = ((xd-mean)/scale).clamp(-6.,6.)
        y = torch.from_numpy(tr)
        use = torch.from_numpy(train["x"][:,:15].max(axis=1)>.01)
        available = torch.nonzero(use).flatten()
        weight = 1. + 7.*y + torch.from_numpy(train["y"][:,7:10].sum(axis=1))
        net = nn.Sequential(nn.Linear(len(ids),32),nn.Tanh(),nn.Linear(32,1))
        opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025)
        best, best_epoch = np.inf, 0
        for epoch in range(1,101):
            for ix in available[torch.randperm(len(available))].split(256):
                prob = net(x[ix]).flatten().sigmoid()
                loss = ((prob-y[ix]).square()*weight[ix]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                pred = net(xd).flatten().sigmoid().numpy()
            pred *= dev["support"] * (dev["x"][:,:15].max(axis=1)>.01)
            pos = dt > .35
            other = (dt < .05) & (dev["y"][:,0] < .5)
            close = np.isin(mids,(1,2)) & (dev["syllables"]>=5)
            fric = mids==3
            # Missed constrictions and exaggerated closures away from them are separate errors.
            score = (.28*np.mean((pred[pos]-dt[pos])**2) + .30*np.mean((pred[close]-dt[close])**2)
                     + .30*np.mean(pred[other]**2) + .12*np.mean(pred[fric]**2))
            if score < best:
                best, best_epoch, state = score, epoch, copy.deepcopy(net.state_dict())
            if epoch-best_epoch>=12:
                break
        print("clock fit",acoustic,best_epoch,float(best),flush=True)
        if selected is None or best<selected[0]:
            selected = best, ids, mean, scale, state, acoustic
    _,ids,mean,scale,state,acoustic = selected
    with np.load(args.model) as data:
        weights = {k:data[k] for k in data.files if not k.startswith(("clock_","lateral_")) and (acoustic or not k.startswith("onset_"))}
    weights.update(version=3,clock_indices=ids, clock_mean=mean.numpy(),clock_scale=scale.numpy(),
                   clock_w1=state["0.weight"].numpy().T,clock_b1=state["0.bias"].numpy(),
                   clock_w2=state["2.weight"].numpy().ravel(),clock_b2=state["2.bias"].numpy()[0],
                   clock_profiles=np.stack([np.array(profiles[p]["surface_proxy_mm"]) for p in ("n","l")]).astype("f"))
    weights["clock_calibration"] = calibrate_strength(dev,dt,mids,weights)
    print("timing logit offset and slope",weights["clock_calibration"].tolist(),flush=True)
    np.savez_compressed(args.output,**weights)
    (args.work/"speaker-profiles.json").write_text(json.dumps(profiles,indent=2),encoding="utf8")


def score(args):
    model = MandarinTongueMotion(args.model)
    profiles = json.loads((args.work/"speaker-profiles.json").read_text("utf8"))
    report = {}
    with ZipFile(args.grids) as grids:
        for split in args.splits:
            rows = read(args.work,split)
            events = []
            target, mids = aligned_targets(rows,grids,profiles,events)
            fitted = clock_trajectory(rows["x"],rows["support"],model.weights)
            pred = np.where(rows["syllables"]>1,fitted,rows["old"])
            result = {}
            for group, mask in (("all",np.ones(len(mids),bool)),("sentences",rows["syllables"]>=5)):
                result[group] = {key:metrics(rows,v,target,mids,mask,events) for key,v in (("before",rows["old"]),("after",pred))}
            report[split] = result
            print(split,json.dumps(result),flush=True)
    args.output.write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action",required=True)
    for action in ("capture","fit","score"):
        p = cmds.add_parser(action)
        paths = ("root","grids","materials","model","work") if action!="score" else ("grids","model","work","output")
        for key in paths:
            p.add_argument(key,type=Path)
        if action in ("capture","score"):
            p.add_argument("splits",nargs="+",choices=("train","development","test","novel","outside"))
        else:
            p.add_argument("output",type=Path)
    args = parser.parse_args()
    {"capture":collect,"fit":fit,"score":score}[args.action](args)
