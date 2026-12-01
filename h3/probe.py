"""Leave one actor and one line out together. Compare H3 activations, shuffled time, and frozen raw weights."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.linalg import solve
from safetensors import safe_open

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from h3.pilot import render,takes
from training.train import vectors


def raw_weights(path,layer):
    prefix=f"blocks.{layer}.mlp.fc1."
    with safe_open(path,framework="np") as f:
        fmt=json.loads(f.get_tensor(prefix+"comfy_quant").tobytes())
        if fmt.get("convrot_groupsize")!=256 or not fmt.get("convrot"):raise ValueError(fmt)
        weights=f.get_slice(prefix+"weight")[:128,:256].astype("f")
        scales=f.get_slice(prefix+"weight_scale")[:128,:1]
    h4=np.ones((4,4));h4[0,3]=h4[1,2]=h4[2,1]=h4[3,0]=-1
    rotation=h4
    for _ in range(3):rotation=np.kron(rotation,h4)
    return ((weights*scales)@(rotation/16)).astype("f")


def standard(a,mean,std):
    return (a-mean)/np.maximum(std,.01)


def fit(x,y,weight):
    # Different body visibility masks require independent fits for the 2-D photo targets.
    models=[]
    for begin,end in ((0,22),(22,28),(28,32)):
        mask=weight[:,begin:end].all(axis=1)
        if not mask.any():models.append(None);continue
        a=x[mask];b=y[mask,begin:end]
        center=a.mean(axis=0);b0=b.mean(axis=0);aa=a-center
        beta=solve(aa.T@aa+np.eye(x.shape[1])*len(aa)*.18,aa.T@(b-b0),assume_a="pos")
        models.append((center,b0,beta))
    return models


def score(records,feature):
    losses=[];base=[]
    for actor in ("0","1"):
        for line in map(str,range(4)):
            train=[r for r in records if r["speaker"]!=actor and r["script"]!=line]
            test=[r for r in records if r["speaker"]==actor and r["script"]==line]
            x=np.concatenate([r[feature] for r in train]);y=np.concatenate([r["target"] for r in train])
            w=np.concatenate([r["weight"] for r in train]);mean=x.mean(axis=0);std=x.std(axis=0)
            fitted=fit(standard(x,mean,std),y,w)
            for row in test:
                errors=[];flat=[]
                for (a,b),model in zip(((0,22),(22,28),(28,32)),fitted):
                    if model is None:errors.append(np.nan);flat.append(np.nan);continue
                    center,b0,beta=model
                    value=row["target"][:,a:b];valid=row["weight"][:,a:b]
                    pred=(standard(row[feature],mean,std)-center)@beta+b0
                    errors.append(np.abs(pred-value)[valid].mean() if valid.any() else np.nan)
                    flat.append(np.abs(value-b0)[valid].mean() if valid.any() else np.nan)
                losses.append(errors);base.append(flat)
    mse=np.nanmean(losses,axis=0);baseline=np.nanmean(base,axis=0)
    return dict(nonlip=float(mse[0]),head6d=float(mse[1]),arm2d=float(mse[2]),
                relative=float(np.nanmean(mse/np.maximum(baseline,1e-7))))


def dataset():
    folder=ROOT/".cache/h3-prepared"
    rows=json.loads((folder/"manifest.json").read_text(encoding="utf8"))["recordings"]
    if len(rows)!=32:raise ValueError(f"Expected all 32 base performances, found {len(rows)}")
    table=vectors(rows,ROOT/".cache/text-vectors"); rng=np.random.default_rng(933)
    h_proj=rng.standard_normal((256,24)).astype("f")/16
    raw_proj=rng.standard_normal((67+512,256)).astype("f")/np.sqrt(67+512)
    for row in rows:
        with np.load(folder/row["file"]) as f:
            time=f["pts"][::3];aud=f["audio"][::3].astype("f");y=f["y"][::3].astype("f")
            mask=f["mask"][::3];xy=f["pose2d"][::3].astype("f");latent=f["latent_t"]
        text=table[row["semantic"]]
        row["audio"]=aud
        row["rawinput"]=np.column_stack([aud,np.broadcast_to(text*7,(len(aud),len(text)))])@raw_proj
        vecs=xy[:,2:4,:2]-xy[:,:2,:2]
        visible=(xy[:,2:4,2]>.5)&(xy[:,:2,2]>.5)
        row["target"]=np.column_stack([y[:,:22],y[:,51:57],np.nan_to_num(vecs.reshape(-1,4))])
        row["weight"]=np.column_stack([mask[:,:22],mask[:,51:57],np.repeat(visible,2,axis=1)])
        for f in sorted((ROOT/".cache/teacher"/row["id"]).glob("layer*_step*.npz")):
            v=np.load(f)["features"].astype("f")
            compressed=v@h_proj
            internal=interp1d(latent,compressed,axis=0,bounds_error=False,
                              fill_value=(compressed[0],compressed[-1]))(time)
            row[f.stem]=np.column_stack([aud,internal])
            row[f.stem+"_shuffled"]=np.column_stack([aud,internal[rng.permutation(len(internal))]])
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",default=os.getenv("ACTOR_H3_CHECKPOINT","F:/ComfyUI/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"))
    p.add_argument("--ablations",type=int,default=0)
    args=p.parse_args()
    rows=dataset();keys=[key for key in rows[0] if key.startswith("layer") and not key.endswith("shuffled")]
    scores={key:score(rows,key) for key in ["audio",*keys,*[k+"_shuffled" for k in keys]]}
    # Both deployment distillation and the ablation use the layer fixed before measuring test folds.
    fixed="layer24_step02";weights=raw_weights(args.checkpoint,24)
    rng=np.random.default_rng(933)
    permuted=rng.permutation(weights.flatten()).reshape(weights.shape)
    for r in rows:
        for key,matrix in [("raw_h3",weights),("same_weights_permuted",permuted)]:
            r[key]=np.tanh(r["rawinput"]@matrix.T/max(1e-6,float(np.linalg.norm(weights,axis=1).mean())))
    for k in ["raw_h3","same_weights_permuted"]:scores[k]=score(rows,k)
    report=dict(takes=len(rows),usable_context=sum(r["context_matched"] for r in rows),
                face_coverage=float(np.mean([r["face_coverage"] for r in rows])),
                validation="eight folds holding out actor and script together; MAE averaged by take",
                metrics=scores,fixed_layer=fixed,raw_tensor="blocks.24.mlp.fc1.weight",raw_shape=list(weights.shape),
                raw_basis="Per-row INT8 scaling, inverse ConvRot in an intact 256-channel group",
                best_exploratory=min(keys,key=lambda k:scores[k]["relative"]))
    (ROOT/"evidence/h3-probes.json").write_text(json.dumps(report,indent=2))
    print(fixed,scores[fixed],"shuffled",scores[fixed+"_shuffled"],"audio",scores["audio"],flush=True)
    print("standalone",scores["raw_h3"],scores["same_weights_permuted"],flush=True)
    if args.ablations:
        graph=json.loads((ROOT/"h3/workflow.json").read_text(encoding="utf-8-sig"))
        chosen=[r for r in takes() if r["seed"]==1931 and r["line"]==0]
        for r in chosen[:args.ablations]:
            record=dict(r,id=r["id"]+"_bypass24",ablate_layer=24)
            render(record,graph,"http://127.0.0.1:8216",ROOT/".cache/teacher",1200)


if __name__=="__main__":main()
