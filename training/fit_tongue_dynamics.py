"""Fit Mandarin tongue trajectories with within-take velocity targets and auxiliary consonant labels.

Run from the studio root. BASELINE is the v1 fit produced by training.train_mandarin_tongue:
  python -m training.fit_tongue_dynamics prepare MEDIA_ROOT GRIDS MATERIALS WORK train development
  python -m training.fit_tongue_dynamics fit WORK BASELINE OUTPUT
  python -m training.fit_tongue_dynamics prepare MEDIA_ROOT GRIDS MATERIALS WORK test novel
  python -m training.fit_tongue_dynamics score WORK BASELINE OUTPUT development test novel
MEDIA_ROOT contains media, isolated/media and challenge/media. Labels and boundaries are used offline only.
"""
import argparse
import copy
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from runtime.features import FPS
from runtime.mandarin_tongue import MandarinTongueMotion, contact_evidence, motion_evidence
from runtime.phonetics import OFFSETS, PhoneticCoarticulator, TONGUE_NAMES, _hydrostat_constrain
from tools.measure_mandarin_ema import phone_intervals
from training.train_mandarin_tongue import PARTITIONS, aligned_recording

FAMILIES = ("other", "l", "n_initial", "d_t", "z_c_s", "zh_ch_sh", "j_q_x")
PHONE_GROUP = {p: i for i, phones in enumerate(((), ("l",), ("n",), ("t","tʰ"),
              ("ts","tsʰ","s"), ("ʈʂ","ʈʂʰ","ʂ","tʂ","tʂʰ"), ("tɕ","tɕʰ","ɕ"))) for p in phones}


def phase_labels(grid, frames):
    times = (frames + .5) / FPS
    syllables = {round(a, 3) for a, _, _ in phone_intervals(grid, "words")}
    family = np.zeros(len(frames), dtype=np.int32)
    for a,b,p in phone_intervals(grid):
        group = PHONE_GROUP.get(p, 0)
        if p == "n" and round(a, 3) not in syllables:
            group = 0
        family[(times >= a) & (times < b)] = group
    return family


def selections(root, split):
    regular = root / "media"
    sets = {s: {f.stem for sp in names for f in (regular/sp).glob("*.pos")}
            for s,names in PARTITIONS.items()}
    if any(sets[a] & sets[b] for a,b in (("train","development"),("train","test"),("development","test"))):
        raise ValueError("Prompt leakage between splits")
    if split != "novel":
        return [(s,f) for s in PARTITIONS[split] for f in sorted((regular/s).glob("*.pos"))]
    seen = set.union(*sets.values())
    out = {}
    for folder in ("isolated","challenge","rare"):
        for s in PARTITIONS["test"]:
            for f in sorted((root/folder/"media"/s).glob("*.pos")):
                if f.stem not in seen:
                    out.setdefault((s,f.stem),f)
    return [(s,f) for (s,_),f in out.items()]


def prepare(args):
    texts = dict(re.findall(r"^(\d+)\s+([^\s]+)", args.materials.read_text("utf-8-sig"), re.M))
    keys = ("features", "support", "target", "family", "time", "clip", "speaker", "observed")
    args.work.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.grids) as grids:
        for split in args.splits:
            rows = {k: [] for k in keys}
            count = 0
            for speaker, file in selections(args.root, split):
                grid = grids.read(f"TextGrids/{speaker}/{file.stem}.TextGrid").decode("utf-8-sig")
                aligned = aligned_recording(file, speaker, grid)
                if aligned is None:
                    continue
                audio, frames, mm = aligned
                families = phase_labels(grid, frames)
                for observed in (False, True):
                    offsets = np.minimum(OFFSETS, 0) if observed else OFFSETS
                    windows = audio[(np.arange(len(audio))[:,None] + offsets).clip(0,len(audio)-1)]
                    phon = PhoneticCoarticulator("" if observed else texts[file.stem]).step_windows(windows)
                    feats, support = motion_evidence(windows, phon["tongue4"], phon["speech_gate"])
                    cols = (feats[frames], support[frames], mm, families, frames, np.full(len(mm), count),
                            np.full(len(mm), speaker), np.full(len(mm), observed))
                    for k,col in zip(keys, cols):
                        rows[k].append(col)
                count += 1
            if not count:
                raise ValueError(f"No valid paired recordings for {split}")
            np.savez(args.work/(split+".npz"), **{k:np.concatenate(v) for k,v in rows.items()})
            print(split, count, "recordings", flush=True)


def read(work, split):
    with np.load(work/(split+".npz"),allow_pickle=False) as archive:
        return dict(archive)


def target(rows, units):
    return _hydrostat_constrain((rows["target"]/units).clip(0.,1.)).astype("f")


def robust(error, beta):
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=beta, reduction="none").mean(dim=1)


def observed_contact_range(probability, family):
    """Place the midpoint above common non-apical and sibilant responses on development speakers."""
    negative = probability[~np.isin(family, (1,2))]
    sibilant = probability[np.isin(family, (4,5,6))]
    # A half-strength correction should be unusual away from n/l in unlabeled audio.
    midpoint = max(np.quantile(negative, .995), np.quantile(sibilant, .995))
    lower = max(.016, min(midpoint-.01, np.quantile(negative, .99)))
    upper = min(1., max(lower+.02, 2.*midpoint-lower))
    return lower, upper


def previous(rows, lag):
    i = np.arange(len(rows["time"]))
    j = (i-lag).clip(min=0)
    valid = ((rows["time"][i]-rows["time"][j] == lag) & (rows["clip"][i]==rows["clip"][j]) &
             (rows["observed"][i] == rows["observed"][j]))
    return np.where(valid, j, i)


def metrics(row, y, pred, observed=False):
    j = previous(row, 3)
    speakers = np.unique(row["speaker"])
    def measure(mask):
        absolute_errors, correlations = [], []
        for who in speakers:
            take = (row["speaker"]==who) & (row["observed"]==observed) & mask
            if not take.any():
                continue
            absolute_errors.append(abs(y[take]-pred[take]).mean(axis=0))
            ids = np.flatnonzero(take & (j != np.arange(len(j))))
            if len(ids) > 3:
                measured = y[ids] - y[j[ids]]
                predicted = pred[ids] - pred[j[ids]]
                measured -= measured.mean(axis=0)
                predicted -= predicted.mean(axis=0)
                norm = np.sqrt((measured**2).sum(axis=0) * (predicted**2).sum(axis=0))
                correlations.append((measured*predicted).sum(axis=0) / np.maximum(norm, 1.e-8))
        if not absolute_errors:
            return None
        return dict(mae=np.mean(absolute_errors, axis=0).round(5).tolist(),
                    r100=np.mean(correlations, axis=0).round(5).tolist() if correlations else [],
                    frames=int(((row["observed"]==observed)&mask).sum()))
    return {label:measure(mask) for label,mask in [("all",np.ones(len(y),bool)),("coronals",row["family"]>0),
            *[(v,row["family"]==i) for i,v in enumerate(FAMILIES) if i]]}


def train(args):
    torch.manual_seed(52913)
    torch.set_num_threads(3)
    rows, dev = read(args.work,"train"), read(args.work,"development")
    units = np.maximum(1.,np.percentile(rows["target"][~rows["observed"]],95,axis=0)).astype("f")
    def tensors(row):
        return tuple(torch.as_tensor(x) for x in (row["features"], row["support"][:,None], target(row,units),
                                                  row["family"].astype("int64"), previous(row,1), previous(row,3)))
    x, support, y, family, j1, j3 = tensors(rows)
    xd, sd, yd, fd, _, jd = tensors(dev)
    mean, scale = x.mean(axis=0), x.std(axis=0).clamp(min=.08)
    prior, pd = x[:,-5:-1], xd[:,-5:-1]
    x, xd = ((x-mean)/scale).clamp(-5.,5.), ((xd-mean)/scale).clamp(-5.,5.)
    widths = (64, 40)
    net = nn.Sequential(nn.Linear(x.shape[1],widths[0]), nn.ReLU(), nn.Linear(*widths), nn.ReLU(),
                        nn.Linear(widths[1],4+len(FAMILIES)))
    baseline=MandarinTongueMotion(args.baseline)
    if baseline.version!=1:
        raise ValueError("Initialize from the preceding four-channel EMA fit")
    w=baseline.weights
    # Transfer the preceding acoustic representation. The added spectral and scheduling inputs
    # can specialize during fitting. No baseline model is required at inference.
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].weight[:,:209].copy_(torch.from_numpy(w["w1"].T))
        net[0].bias.copy_(torch.from_numpy(w["b1"]))
        net[2].weight[:32].copy_(torch.from_numpy(w["w2"].T))
        net[2].bias[:32].copy_(torch.from_numpy(w["b2"]))
        net[4].weight[:4].zero_()
        net[4].weight[:4,:32].copy_(torch.from_numpy(w["w3"].T))
        net[4].bias[:4].copy_(torch.from_numpy(w["b3"]))
    teacher=torch.from_numpy(baseline.from_evidence(rows["features"][:,:209], prior.numpy(),
                                                   rows["features"][:,-1])[:,1])
    opt = torch.optim.AdamW(net.parameters(), lr=.00062, weight_decay=.015)
    freq=torch.bincount(family,minlength=len(FAMILIES)).clamp(min=1)
    balance=(len(family)/(len(freq)*freq)).pow(.38).clamp(.35,3.)
    best, best_loss, best_epoch = None, np.inf, 0
    def pose(raw, gate, scheduled):
        return .90*raw[:,:4].clamp(0.,1.)*gate+.10*scheduled
    for epoch in range(1,41):
        for ids in torch.randperm(len(x)).split(512):
            select=torch.cat((ids, j1[ids], j3[ids]))
            raw=net(x[select])
            p=pose(raw,support[select],prior[select])
            a, b, c = p.chunk(3)
            m = len(ids)
            importance=1.+.45*(family[ids]!=0).float()
            pos_loss=robust(a-y[ids],.20)
            speed_loss=robust((a-b)-(y[ids]-y[j1[ids]]),.08)
            travel_loss=robust((a-c)-(y[ids]-y[j3[ids]]),.16)
            loss=((pos_loss+.38*speed_loss+.78*travel_loss)*importance).mean()
            loss+=.22*F.smooth_l1_loss(a[:,1],teacher[ids],beta=.14)
            loss+=.52*F.smooth_l1_loss(a[:,1]-c[:,1],teacher[ids]-teacher[j3[ids]],beta=.09)
            loss+=.032*F.cross_entropy(raw[:m,4:],family[ids],weight=balance)
            # An unclipped target keeps inactive channels trainable at initialization.
            loss+=.17*F.smooth_l1_loss(raw[:m,:4],y[ids],beta=.22)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            p=pose(net(xd),sd,pd)
            err=(p-yd).abs().mean(dim=1)
            travel=((p-p[jd])-(yd-yd[jd])).abs().mean()
            score=(.55*err.mean()+.45*err[fd!=0].mean()+.50*travel).item()
        if score<best_loss:
            best_loss,best_epoch,best=score,epoch,copy.deepcopy(net.state_dict())
        if epoch-best_epoch>=8:
            break
    net.load_state_dict(best)
    weights=dict(version=2,channels=np.asarray(TONGUE_NAMES),mean=mean.numpy(),scale=scale.numpy(),units_mm=units)
    for i,layer in enumerate((net[0],net[2],net[4]),1):
        w,b=layer.weight.detach().numpy(),layer.bias.detach().numpy()
        if i == 3:
            w, b = w[:4], b[:4]
        weights["w"+str(i)] = w.T.copy()
        weights["b"+str(i)] = b.copy()
    from sklearn.linear_model import LogisticRegression
    with torch.no_grad():
        loc = contact_evidence(rows["features"], net[:4](x).numpy())
        valid = contact_evidence(dev["features"], net[:4](xd).numpy())
    contact = LogisticRegression(C=.6, max_iter=350, solver="lbfgs")
    contact.fit(loc, np.isin(rows["family"],(1,2)))
    p = contact.predict_proba(valid)[:,1]
    pos = np.isin(dev["family"],(1,2))
    full = np.clip(np.quantile(p[pos & ~dev["observed"]], .65), .12, .45)
    observed = dev["observed"]
    floor, audio_full = observed_contact_range(p[observed], dev["family"][observed])
    weights.update(contact_w=contact.coef_[0].astype("f"), contact_b=np.float32(contact.intercept_[0]),
                   contact_limits=np.array([full,floor], dtype="f"), contact_audio_full=np.float32(audio_full))
    np.savez_compressed(args.output,**weights)
    print("selected epoch",best_epoch,"score",best_loss,flush=True)


def score(args):
    first = MandarinTongueMotion(args.baseline)
    last = MandarinTongueMotion(args.output)
    with np.load(args.output) as saved:
        units = saved["units_mm"]
    result = {}
    for split in args.splits:
        r = read(args.work, split)
        x = r["features"]
        prior, gate = x[:,-5:-1], x[:,-1]
        y = target(r, units)
        old=first.from_evidence(x[:,:209],prior,gate)
        new=last.from_evidence(x,prior,r["support"])
        result[split]=dict(takes=int(len(np.unique(r["clip"]))),
             **{k:{"before":metrics(r,y,old,c),"after":metrics(r,y,new,c)}
                for k,c in (("speech",False),("observed",True))})
        observed = r["observed"]
        audible = x[observed]
        probability = last.contact_probability(audible, last.hidden(audible))
        strong = last.observed_contact(probability, r["support"][observed]) > .5
        family = r["family"][observed]
        apical = np.isin(family, (1,2))
        result[split]["audio_contact"] = {
            label: {"frames": int(mask.sum()), "above_half": int((strong & mask).sum())}
            for label, mask in (("n_l", apical), ("other", ~apical), ("sibilants", np.isin(family, (4,5,6))))
        }
    (args.work/"tongue-evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    for s,entry in result.items():
        for k in ("speech","observed"):
            print(s,k,[(v,entry[k][v]["all"],entry[k][v]["coronals"]) for v in ("before","after")],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmds=parser.add_subparsers(dest="command",required=True)
    for name,files,splits in (("prepare",("root","grids","materials","work"),True),
                              ("fit",("work","baseline","output"),False),("score",("work","baseline","output"),True)):
        sub=cmds.add_parser(name)
        for name in files:
            sub.add_argument(name, type=Path)
        if splits:
            sub.add_argument("splits", nargs="+", choices=("train","development","test","novel"))
    args=parser.parse_args()
    {"prepare":prepare,"fit":train,"score":score}[args.command](args)
