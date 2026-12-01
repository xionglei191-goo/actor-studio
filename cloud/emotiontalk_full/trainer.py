"""Train and select the full-corpus V10 models. A committed epoch covers every eligible training ID."""

from collections import Counter, defaultdict
import copy
import csv
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bootstrap import LOCAL, MANIFEST_SHA, ROOT, RUN, digest, stage_file

sys.path.insert(0, str(ROOT))
from runtime.rig import FACE
from runtime.v9_performance import V10PerformanceEngine
from training.v10_capture_affect import fit
from training.v10_capture_affect.data import LABELS, REGIONS

CONFIG = {"batch_clips":32, "windows_per_clip":5, "eval_windows":48, "min_epochs":4, "max_epochs":12,
          "patience":3, "gain":0.002, "head_lr":0.00035, "other_lr":0.00001, "drift":0.22, "protected":1.0,
          "precision":"fp32"}
CHANNELS = [i for i,n in enumerate(FACE) if n.startswith(REGIONS)]
ARMS = ("head", "last_block", "full")
SEEDS = (8173,8174,8175)
TRACKS = LOCAL / "tracks"
OUTPUT = RUN / "training"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def save_weights(value, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    local = LOCAL / "inflight-checkpoint.pt"
    torch.save(value, local)
    expected = digest(local)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    shutil.copyfile(local, tmp)
    if digest(tmp) != expected:
        raise IOError("Checkpoint checksum mismatch: " + dest.name)
    tmp.replace(dest)
    return expected


def restore_tracks():
    stage_file(RUN / "emotiontalk-full-manifest.csv", LOCAL / "full.csv", MANIFEST_SHA)
    with (LOCAL / "full.csv").open(encoding="utf-8-sig",newline="") as src:
        manifest = {r["id"]:r for r in csv.DictReader(src)}
    prepared = read_json(RUN / "prepared.json")
    if prepared["manifest_sha256"] != MANIFEST_SHA or prepared["total"]["train_full"] != 15413:
        raise ValueError("Full training manifest mismatch")
    ids = [r["id"] for r in prepared["records"]]
    if len(ids) != 19250 or set(ids) != set(manifest):
        raise ValueError("Incomplete full-corpus QC")
    accepted = {r["id"] for r in prepared["records"] if not r.get("reason")}
    TRACKS.mkdir(parents=True, exist_ok=True)
    for receipt in prepared["shards"]:
        local = LOCAL / "shards" / receipt["name"]
        members = [uid for uid in receipt["ids"] if uid in accepted]
        marker = local.with_suffix(".unpacked")
        if marker.exists() and marker.read_text() == receipt["sha256"] and all((TRACKS/(i+".npz")).is_file() for i in members):
            continue
        stage_file(RUN / "shards" / receipt["name"], local, receipt["sha256"])
        with zipfile.ZipFile(local) as z:
            for uid in members:
                path = TRACKS/(uid + ".npz")
                temp = path.with_suffix(".partial")
                with z.open(uid+".npz") as src, temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                temp.replace(path)
        marker.write_text(receipt["sha256"])
    return [manifest[i] for i in sorted(accepted)], digest(RUN/"prepared.json")


class MuscleHead(nn.Module):
    """Independently optimise the selected muscle rows and their complement."""
    def __init__(self, original):
        super().__init__()
        fast = list(fit.MUSCLES)
        slow = [i for i in range(original.out_features) if i not in fast]
        self.register_buffer("order", torch.tensor(fast+slow).argsort(), persistent=False)
        self.fast_w = nn.Parameter(original.weight.detach()[fast].clone())
        self.fast_b = nn.Parameter(original.bias.detach()[fast].clone())
        self.slow_w = nn.Parameter(original.weight.detach()[slow].clone())
        self.slow_b = nn.Parameter(original.bias.detach()[slow].clone())

    def merged(self):
        return (torch.cat([self.fast_w,self.slow_w])[self.order], torch.cat([self.fast_b,self.slow_b])[self.order])

    def forward(self, x):
        return F.linear(x, *self.merged())


def make_arm(checkpoint, arm, device):
    net = fit.load_model(checkpoint)
    net.requires_grad_(arm=="full")
    if arm=="last_block":
        net.blocks[-1].requires_grad_(True)
    head = MuscleHead(net.head_vol_muscles)
    head.slow_w.requires_grad_(arm=="full")
    head.slow_b.requires_grad_(arm=="full")
    net.head_vol_muscles = head
    net.to(device).eval()  # All arms use the same deterministic inference pathway with gradients.
    if arm != "head":
        # cuDNN saves recurrent activations for backward only in training mode. This
        # checkpoint's GRU has no dropout, including between its two layers.
        assert net.gru.dropout == 0
        net.gru.train()
    fast = [head.fast_w, head.fast_b]
    other = [p for p in net.parameters() if p.requires_grad and all(p is not f for f in fast)]
    groups = [{"params":fast,"lr":CONFIG["head_lr"]}]
    if other:
        groups.append({"params":other,"lr":CONFIG["other_lr"]})
    return net, torch.optim.Adam(groups)


def canonical(net, original_config):
    weights = {k:v.detach().cpu().clone() for k,v in net.state_dict().items() if not k.startswith("head_vol_muscles.")}
    weight,bias = net.head_vol_muscles.merged()
    weights.update({"head_vol_muscles.weight":weight.detach().cpu(), "head_vol_muscles.bias":bias.detach().cpu()})
    return {"state_dict":weights, "config":original_config}


def stable_key(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


@lru_cache(maxsize=384)
def track(uid):
    with np.load(TRACKS/(uid+".npz"),allow_pickle=False) as data:
        audio,face,speech = data["audio"],data["face"][:,CHANNELS],data["speech"]
    positions = np.flatnonzero(speech & (np.arange(len(speech))>=32))
    if len(positions)<12:
        raise ValueError("Invalid training track: " + uid)
    return audio,face,positions


VECTORS = fit.vectors()


def windows(records, count, device, seed=None, epoch=0):
    sounds, truths, affects = [],[],[]
    for row in records:
        au,fc,valid = track(row["id"])
        if seed is None:
            chosen = valid[np.linspace(0,len(valid)-1,count,dtype=int)]
        else:
            rng = np.random.default_rng(stable_key(f"{seed}/{epoch}/{row['id']}"))
            chosen = rng.choice(valid,count,replace=len(valid)<count)
        sounds.append(au[chosen[:,None]+np.arange(-32,1)])
        truths.append(fc[chosen])
        affects.append(np.broadcast_to(VECTORS[row["visual_label"]],(count,14)))
    return tuple(torch.from_numpy(np.concatenate(x)).to(device) for x in (sounds,truths,affects))


def decompose(net, audio, affect, mixed):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        out = net.forward_decomposed(audio, affect)
    return {k:out[k][:,-3:].float() for k in ("m_total","m_vol","tmj","tongue","head6","autonomic")}


def protected(out):
    keep = [i for i in range(out["m_vol"].shape[-1]) if i not in fit.MUSCLES]
    return torch.cat([out["m_total"][...,keep],out["tmj"],out["tongue"],out["head6"],out["autonomic"]], dim=-1)


def clip_means(train):
    by_class = defaultdict(list)
    for row in train:
        _,face,valid = track(row["id"])
        ids = valid[np.linspace(0,len(valid)-1,CONFIG["eval_windows"],dtype=int)]
        by_class[row["visual_label"]].append(face[ids].mean(0))
    concatenated = np.concatenate([np.stack(x) for x in by_class.values()])
    return concatenated.mean(0), {k:np.mean(v,axis=0) for k,v in by_class.items()}


@torch.no_grad()
def protection_scale(teacher, rows, device, mixed):
    example = sorted(rows, key=lambda r:stable_key("protect/"+r["id"]))[:256]
    all_values=[]
    for i in range(0,len(example),8):
        audio,_,affect=windows(example[i:i+8],3,device)
        all_values.append(protected(decompose(teacher,audio,affect,mixed)).reshape(len(audio)*3,-1).cpu())
    return torch.cat(all_values).std(0,unbiased=False).clamp_min(.05).to(device)


def update(net, teacher, projector, opt, records, weights, scales, seed, epoch, device, mixed):
    count = CONFIG["windows_per_clip"]
    audio,truth,affect = windows(records,count,device,seed,epoch)
    sample_weights = torch.tensor([weights[r["visual_label"]] for r in records],device=device).repeat_interleave(count)
    denom = sample_weights.sum()
    opt.zero_grad(set_to_none=True)
    total_loss=0.0
    for first in range(0,len(audio),32):
        s = slice(first,first+32)
        with torch.no_grad():
            base=decompose(teacher,audio[s],affect[s],mixed)
        out=decompose(net,audio[s],affect[s],mixed)
        pred=projector(out["m_total"],out["tmj"])
        face=F.smooth_l1_loss(pred,truth[s],beta=.06,reduction="none").mean(1)
        drift=(out["m_vol"][...,fit.MUSCLES]-base["m_vol"][...,fit.MUSCLES]).square().mean((1,2))
        protected_error=((protected(out)-protected(base))/scales).square().mean((1,2))
        loss=((face + CONFIG["drift"]*drift + CONFIG["protected"]*protected_error)*sample_weights[s]).sum()/denom
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        total_loss+=loss.item()
    missing=[name for name,p in net.named_parameters() if p.requires_grad and p.grad is None]
    if missing:
        raise RuntimeError("Disconnected trainable parameters: "+", ".join(missing))
    grad=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], .6,error_if_nonfinite=True)
    opt.step()
    return total_loss,float(grad)


def aggregate(summaries):
    by_key=defaultdict(list)
    for r,truth,estimate,error in summaries:
        by_key[r["speaker"],r["visual_label"]].append((truth,estimate,error))
    grouped={k:(np.mean([s[0] for s in v],0),np.mean([s[1] for s in v],0),float(np.mean([s[2] for s in v])))
             for k,v in by_key.items()}
    per={}
    for label in LABELS:
        keys=[k for k in grouped if k[1]==label and (k[0],"neutral") in grouped]
        if not keys:
            continue
        target=np.stack([grouped[k][0]-grouped[k[0],"neutral"][0] for k in keys])
        pred=np.stack([grouped[k][1]-grouped[k[0],"neutral"][1] for k in keys])
        per[label]={"actors":len(keys),"clips":sum(len(by_key[k]) for k in keys),
                    "mae":float(np.mean([grouped[k][2] for k in keys])),
                    "contrast":float(np.abs(target-pred).mean()),"reference_amplitude":float(np.abs(target).mean()),
                    "predicted_amplitude":float(np.abs(pred).mean())}
    non_neutral=[v for k,v in per.items() if k!="neutral"]
    contrast=float(np.mean([v["contrast"] for v in non_neutral]))
    denom=float(np.mean([v["reference_amplitude"] for v in non_neutral]))
    if not denom>0:
        raise ValueError("No measured emotion contrast on the selected speakers")
    directions={}
    for speaker,label in grouped:
        if label=="fear" and (speaker,"surprise") in grouped:
            a,b=[grouped[speaker,"fear"][i]-grouped[speaker,"surprise"][i] for i in (0,1)]
            norm=float(np.linalg.norm(a)*np.linalg.norm(b))
            directions[speaker]={"cosine":float(a@b/norm) if norm>1e-8 else None,"real_l1":float(np.abs(a).mean()),"model_l1":float(np.abs(b).mean())}
    return {"clips":len(summaries),"contrast_skill":1-contrast/denom,"contrast_mae":contrast,
            "macro_mae":float(np.mean([v["mae"] for v in per.values()])),"labels":per,"fear_surprise":directions}


@torch.no_grad()
def evaluate(net, projector, rows, device, mixed, averages=None):
    n=CONFIG["eval_windows"]
    groups=defaultdict(list)
    for first in range(0,len(rows),4):
        rs=rows[first:first+4]
        audio,truth,affect=windows(rs,n,device)
        predictions=[]
        for i in range(0,len(audio),64):
            out=decompose(net,audio[i:i+64],affect[i:i+64],mixed)
            predictions.append(projector(out["m_total"],out["tmj"]).cpu())
        predicted=torch.cat(predictions).numpy().reshape(len(rs),n,-1)
        true=truth.cpu().numpy().reshape(len(rs),n,-1)
        for r,t,p in zip(rs,true,predicted):
            choices={"model":p}
            if averages is not None:
                choices.update(fixed=averages[0][None], class_mean=averages[1][r["visual_label"]][None])
            for key,values in choices.items():
                groups[key].append((r,t.mean(0),values.mean(0),float(np.abs(t-values).mean())))
    return {k:aggregate(v) for k,v in groups.items()}


def export_checked(net, ck, folder, arm):
    result=canonical(net,ck["config"]) if isinstance(net.head_vol_muscles,MuscleHead) else {"config":ck["config"],"state_dict":net.cpu().state_dict()}
    model=fit.load_model(result)
    folder.mkdir(parents=True,exist_ok=True)
    native_sha=save_weights(result, folder/"v10-dualpath-60hz.pt")
    table=LOCAL/"v10-export.onnx"
    fit.export(model,table)
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    sess=ort.InferenceSession(str(table),sess_options=options,providers=["CPUExecutionProvider"])
    rng=np.random.default_rng(8173)
    error=0.0
    with torch.no_grad():
        for length,label in ((1,"neutral"),(8,"fear"),(31,"surprise")):
            au=torch.from_numpy(rng.standard_normal((1,length,67)).astype("f4"))
            af=torch.from_numpy(VECTORS[label][None])
            state=torch.zeros(2,1,model.d_model)
            native=model(au,af,state)
            other=sess.run(None,{"audio":au.numpy(),"affect":af.numpy(),"state":state.numpy()})
            error=max(error,max(float(np.abs(x.numpy()-y).max()) for x,y in zip(native,other)))
    if error>1e-4:
        raise ValueError(f"ONNX parity regression: {error}")
    dst=folder/"v10-dualpath-60hz.onnx"
    tmp=dst.with_suffix(".partial")
    shutil.copyfile(table,tmp)
    sha=digest(table)
    assert digest(tmp)==sha
    tmp.replace(dst)
    return {"pt_sha256":native_sha,"onnx_sha256":sha,"onnx_max_delta":error,"arm":arm}


def subset(train, kind):
    if kind=="full":
        return train
    if kind=="strict":
        return [r for r in train if r["strict_candidate"]=="1"]
    strata=defaultdict(list)
    for r in train:
        strata[r["speaker"],r["visual_label"],r["labels_agree"]].append(r)
    return sorted((r for g in strata.values() for r in sorted(g,key=lambda r:stable_key("quarter/"+r["id"]))[:max(1,round(.25*len(g)))]),
                  key=lambda r:r["id"])


def training_trial(arm, seed, cohort, train, dev, full_steps, qc_digest, ck, teacher, projector, scales, device, mixed):
    name=f"{cohort}-{arm}-{seed}"
    folder=OUTPUT/name
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/"complete.json"
    signature=hashlib.sha256(json.dumps([CONFIG,arm,seed,cohort,qc_digest,fit.digest(fit.BASE),digest(Path(__file__))],sort_keys=True).encode()).hexdigest()
    if done.is_file():
        result=read_json(done)
        if result["signature"]!=signature:
            raise ValueError("Completed trial signature differs: "+name)
        return result
    records=subset(train,cohort)
    counts=Counter(r["visual_label"] for r in records)
    weights={k:v**-.5 for k,v in counts.items()}
    torch.manual_seed(seed)
    net,opt=make_arm(ck,arm,device)
    trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)
    write_json(folder/"config.json",dict(arm=arm,seed=seed,cohort=cohort,config=CONFIG,records=len(records),classes=dict(counts),
               trainable=trainable,total=sum(p.numel() for p in net.parameters()),precision="bf16 backbone / fp32 loss" if mixed else "fp32",
               dataset=qc_digest,manifest=MANIFEST_SHA,signature=signature))
    state={"epoch":0,"cursor":0,"step":0,"history":[],"best":None,"anchor":None,"stale":0,"loss_sum":0.0}
    checkpoint=folder/"resume.pt"
    if checkpoint.is_file():
        saved=torch.load(checkpoint,map_location=device,weights_only=True)
        if saved["signature"]!=signature:
            raise ValueError("Checkpoint belongs to a different data/trainer release")
        net.load_state_dict(saved["network"])
        opt.load_state_dict(saved["optimizer"])
        state=saved["progress"]
        del saved
    def persist():
        save_weights({"signature":signature,"network":net.state_dict(),"optimizer":opt.state_dict(),"progress":state},checkpoint)
    per_epoch=math.ceil(len(records)/CONFIG["batch_clips"])
    max_epochs=CONFIG["max_epochs"] if cohort=="full" else math.ceil(4*full_steps/per_epoch)
    while state["epoch"]<max_epochs:
        if cohort=="full" and state["epoch"]>=CONFIG["min_epochs"] and state["stale"]>=CONFIG["patience"]:
            break
        epoch=state["epoch"]+1
        perm=np.random.default_rng(stable_key(f"order/{seed}/{epoch}")).permutation(len(records))
        if len(set(perm.tolist()))!=len(records):
            raise ValueError("Incomplete epoch permutation")
        for i in range(state["cursor"],len(records),CONFIG["batch_clips"]):
            batch=[records[n] for n in perm[i:i+CONFIG["batch_clips"]]]
            loss,grad=update(net,teacher,projector,opt,batch,weights,scales,seed,epoch,device,mixed)
            state["cursor"]=i+len(batch)
            state["step"]+=1
            state["loss_sum"]+=loss*len(batch)
            step=state["step"]
            if step==1 or step%20==0:
                write_json(RUN/"train-progress.json",dict(state="optimizing",trial=name,epoch=epoch,step=step,
                           covered=state["cursor"],training_clips=len(records),loss=loss,grad_norm=grad,updated=time.time()))
            if cohort!="full" and step in (full_steps,4*full_steps):
                write_json(folder/f"matched-{step}.json",evaluate(net,projector,dev,device,mixed)["model"])
            if step%128==0 and state["cursor"]<len(records):
                persist()
        coverage=[records[n]["id"] for n in perm]
        assert len(set(coverage))==len(records)==state["cursor"]
        write_json(folder/f"epoch-{epoch:02d}-ids.json",coverage)
        write_json(RUN/"train-progress.json",dict(state="validating",trial=name,epoch=epoch,step=state["step"],covered=len(records),updated=time.time()))
        metric=evaluate(net,projector,dev,device,mixed)["model"]
        score=metric["contrast_skill"]
        entry={"epoch":epoch,"step":state["step"],"mean_loss":state["loss_sum"]/len(records),"coverage":1.0,"dev":metric}
        state["history"].append(entry)
        if state["best"] is None or score>state["best"]["score"]:
            bestfile=f"best-epoch-{epoch:02d}.pt"
            sha=save_weights(canonical(net,ck["config"]), folder/bestfile)
            state["best"]={"epoch":epoch,"score":score,"file":bestfile,"sha256":sha}
        if state["anchor"] is None or score>=state["anchor"]+CONFIG["gain"]:
            state["anchor"],state["stale"]=score,0
        else:
            state["stale"]+=1
        state.update(epoch=epoch,cursor=0,loss_sum=0.0)
        persist()
        write_json(folder/"history.json",state["history"])
    result={"signature":signature,"arm":arm,"seed":seed,"cohort":cohort,"best":state["best"],"steps":state["step"],
            "epochs":state["epoch"],"unique_per_epoch":len(records),"trainable":trainable,"folder":name}
    write_json(done,result)
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Full training requires a Colab GPU")
    if (RUN/"training-complete.json").exists():
        return
    OUTPUT.mkdir(parents=True,exist_ok=True)
    write_json(RUN/"train-progress.json",{"state":"restoring_verified_shards","updated":time.time()})
    rows,qc_sha=restore_tracks()
    train=[r for r in rows if r["role"]=="train_full"]
    dev=[r for r in rows if r["role"]=="dev_select"]
    test=[r for r in rows if r["role"]=="test_primary"]
    for field in ("speaker","group","script_sha256"):
        s=[{r[field] for r in split if r[field]} for split in (train,dev,test)]
        assert all(not a&b for i,a in enumerate(s) for b in s[i+1:])
    device=torch.device("cuda")
    # Session replacement may change the accelerator. Keep the experimental
    # arms and restored checkpoints on the same arithmetic across device types.
    mixed=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    ck=torch.load(fit.BASE,map_location="cpu",weights_only=True)
    teacher=fit.load_model(ck).to(device).requires_grad_(False).eval()
    projector=fit.FaceProjector(V10PerformanceEngine(),CHANNELS).to(device).requires_grad_(False).eval()
    scales=protection_scale(teacher,train,device,mixed)
    averages=clip_means(train)
    full_steps=math.ceil(len(train)/CONFIG["batch_clips"])
    write_json(OUTPUT/"dev-baselines.json",evaluate(teacher,projector,dev,device,mixed,averages))
    outcomes=[]
    for seed in SEEDS:
        for arm in ARMS:
            outcomes.append(training_trial(arm,seed,"full",train,dev,full_steps,qc_sha,ck,teacher,projector,scales,device,mixed))
    scores={arm:float(np.mean([x["best"]["score"] for x in outcomes if x["arm"]==arm])) for arm in ARMS}
    arm=max(ARMS,key=scores.get)
    winner=next(x for x in outcomes if x["arm"]==arm and x["seed"]==SEEDS[0])
    best=OUTPUT/winner["folder"]/winner["best"]["file"]
    assert digest(best)==winner["best"]["sha256"]
    picked=fit.load_model(torch.load(best,map_location="cpu",weights_only=True)).to(device).eval()
    locked={"selected":winner,"architecture_dev_means":scores,"qc_sha256":qc_sha,"checkpoint_sha256":digest(best)}
    write_json(OUTPUT/"locked-selection.json",locked)
    test_scores={"candidate":evaluate(picked,projector,test,device,mixed)["model"],
                 "baselines":evaluate(teacher,projector,test,device,mixed,averages)}
    write_json(OUTPUT/"test.json",test_scores)
    outputs=export_checked(picked.cpu(),ck,OUTPUT/"candidate",arm)
    controls=[training_trial("head",8173,kind,train,dev,full_steps,qc_sha,ck,teacher,projector,scales,device,mixed)
              for kind in ("quarter","strict")]
    write_json(RUN/"training-complete.json",dict(full_trials=outcomes,controls=controls,selection=locked,export=outputs,
               test=test_scores,gpu=torch.cuda.get_device_name(0),finished=time.time()))
    write_json(RUN/"train-progress.json",{"state":"complete","full_trials":len(outcomes),"updated":time.time()})


if __name__=="__main__":
    main()
