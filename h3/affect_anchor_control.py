"""Train an experimental, switchable expression head only on blind-confirmed first-frame fit clips."""

import csv
import json
from pathlib import Path
import zipfile

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from h3.affect_student import CHANNELS, STORE, Student, write
from runtime.rig import FACE
if __package__:
    from .affect_anchor_student import PROBE, SEED, STEPS, digest, encoded
else:
    from round8_anchor_student import PROBE, SEED, STEPS, digest, encoded


LABELS = ("neutral", "fear", "sadness")
ZH = ("中性", "恐惧", "悲伤")


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(64,16)
        self.condition = nn.Embedding(3,16)
        self.motion = nn.Linear(16,13,bias=False)
        self.latent = nn.Linear(16,256,bias=False)

    def forward(self, descriptor, condition):
        context = self.input(descriptor)
        delta = torch.tanh(context+self.condition(condition)) - torch.tanh(context+self.condition.weight[0])
        return self.motion(delta), self.latent(delta)


class ControlledMotion(nn.Module):
    def __init__(self,encoder,head,scale):
        super().__init__()
        self.encoder=encoder
        self.head=head
        self.register_buffer("scale",scale)

    def forward(self,audio,emotion):
        descriptor=self.encoder(audio,torch.zeros_like(emotion))[2][:,-1]
        return self.head(descriptor,emotion)[0]*self.scale


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device=torch.device("cuda")
    rows=json.loads((PROBE/"design.json").read_bytes())["takes"]
    by_code={r["blind_code"]:r for r in rows}
    with (PROBE/"anchor-votes.csv").open(encoding="utf-8-sig",newline="") as f:
        votes={r["code"]:r for r in csv.DictReader(f)}
    policy=json.loads((PROBE/"blind-qc.json").read_bytes())
    if digest(PROBE/"anchor-votes.csv") != policy["ratings_sha256"]:
        raise ValueError("Visual ratings changed")
    excluded=set(policy["technical_exclusions"])
    confirmed=[r for r in rows if r["script_index"] in (0,1)
               and votes[r["blind_code"]]["label"]==ZH[LABELS.index(r["emotion"])]]
    encoder=Student().to(device).eval()
    checkpoint=STORE/"student/real-8173/best.pt"
    encoder.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)["model"])
    encoder.requires_grad_(False)
    train, _=encoded(confirmed,encoder,excluded,device)
    groups=[by_code[c["code"]]["emotion"] for c in train]
    if set(groups)!=set(LABELS):
        raise RuntimeError("Visual, speech and face quality need to admit all three conditions")
    # Use equal clip weights to estimate the fixed portrait's speaking-neutral reference.
    neutral=[c for c,k in zip(train,groups) if k=="neutral"]
    face0=torch.stack([c["y"].median(0).values for c in neutral]).mean(0)
    hidden0=torch.stack([c["t"].median(0).values for c in neutral]).mean(0)
    x=torch.cat([c["x"] for c in train])
    f=torch.cat([c["y"]-face0 for c in train])
    t=torch.cat([c["t"]-hidden0 for c in train])
    label=torch.cat([torch.full((len(c["x"]),),LABELS.index(k),dtype=torch.long,device=device) for c,k in zip(train,groups)])
    scale=f.std(0).clamp_min(.03)
    spread=t.std(0).clamp_min(.05)
    n=torch.bincount(label,minlength=3).cpu().numpy()
    probabilities=1/(3*n[label.cpu().numpy()])
    out=PROBE/"control"
    out.mkdir(exist_ok=True)
    trained={}
    for kind in ("visible","aligned"):
        torch.manual_seed(SEED)
        rng=np.random.default_rng(SEED)
        head=Controller().to(device)
        opt=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01)
        for _ in range(STEPS):
            idx=torch.tensor(rng.choice(len(x),48,p=probabilities),device=device)
            face,hidden=head(x[idx],label[idx])
            loss=F.smooth_l1_loss(face,f[idx]/scale)
            if kind=="aligned":
                loss=loss+.05*F.smooth_l1_loss(hidden,t[idx]/spread)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.save(dict(head=head.state_dict(),scale=scale,face_rest=face0,teacher_rest=hidden0,
                        teacher_scale=spread),out/(kind+".pt"))
        trained[kind]=head.eval()
    held, rejected=encoded([r for r in rows if r["script_index"]==2],encoder,excluded,device)
    metrics={}
    with torch.no_grad():
        for name in ("zero","real","visible","aligned"):
            scores=[]
            for c in held:
                k=by_code[c["code"]]["emotion"]
                y=c["y"]-face0
                labels=torch.full((len(y),),LABELS.index(k),device=device,dtype=torch.long)
                if name=="zero":
                    pred=torch.zeros_like(y)
                elif name=="real":
                    # Recreate the published real-only emotional residual on exactly the same audio windows.
                    with np.load(PROBE/"tracks"/(by_code[c["code"]]["id"]+".npz")) as d:
                        ends=np.flatnonzero(d["mask"][:,CHANNELS].all(1) & (np.arange(len(d["audio"]))>=32))
                        arr=d["audio"].astype("f4")[ends[:,None]+np.arange(-32,1)]
                    real_labels=torch.full_like(labels,{"neutral":0,"fear":5,"sadness":3}[k])
                    pred=encoder(torch.as_tensor(arr,device=device),real_labels)[1][:,-1]
                else:
                    pred=trained[name](c["x"],labels)[0]*scale
                scores.append(dict(code=c["code"],requested=k,mae=float((pred-y).abs().mean()),frames=len(y)))
            metrics[name]={"clips":scores,"macro_mae":float(np.mean([s["mae"] for s in scores]))}
    model=ControlledMotion(encoder,trained["aligned"],scale).cpu().eval()
    sample=torch.cat([c["sample"].cpu()[:1] for c in held])
    test=sample[:1].repeat(3,1,1)
    opts=torch.arange(3,dtype=torch.long)
    path=out/"h3-expression-control.onnx"
    torch.onnx.export(model,(test,opts),str(path),input_names=["audio","emotion"],output_names=["residual"],
                      dynamic_axes={"audio":{0:"batch"},"emotion":{0:"batch"},"residual":{0:"batch"}},opset_version=17,dynamo=False)
    cpu=ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
    values=cpu.run(None,{"audio":test.numpy(),"emotion":opts.numpy()})[0]
    with torch.no_grad():
        error=float(np.max(abs(values-model(test,opts).numpy())))
    if error>1e-5 or np.abs(values[0]).max()>1e-7:
        raise RuntimeError("The controlled export violates neutral or PyTorch equivalence")
    report=dict(exploratory=True,fit_codes=[c["code"] for c in train],
                fit_by_class={k:groups.count(k) for k in LABELS},one_fictional_actor=True,
                fit_frames=len(x),heldout_codes=[c["code"] for c in held],excluded_test=rejected,steps_per_arm=STEPS,
                trainable_parameters=sum(p.numel() for p in trained["aligned"].parameters()),
                metrics=metrics,onnx_bytes=path.stat().st_size,onnx_sha256=digest(path),
                onnx_max_absolute_error=error,neutral_maximum=float(np.abs(values[0]).max()),
                matched_audio_fear_sadness_mae=float(np.abs(values[1]-values[2]).mean()),
                input="float32 [batch,33,67] at 30 Hz, int64 [batch] condition",emotion=list(LABELS),
                channels=[FACE[i] for i in CHANNELS],real_checkpoint_sha256=digest(checkpoint),
                code_sha256=digest(Path(__file__)),ratings_sha256=policy["ratings_sha256"])
    write(out/"result.json",report)
    archive=PROBE/"anchor-control.zip"
    temp=archive.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            z.write(p,p.name)
    temp.replace(archive)
    print("CONTROL_TRAINED",report["fit_by_class"],report["matched_audio_fear_sadness_mae"],flush=True)


if __name__=="__main__":
    main()
