"""Compare the magnitude and direction of predicted 133 ms changes against real held-out changes."""

import json
from pathlib import Path

import numpy as np
import torch

import bootstrap as b
import round6_supervision as traj
import round6_train as training
import trainer as t


@torch.inference_mode()
def summarize(net, projector, examples, scale, device):
    by_actor = {}
    for uid,(actor,_,_,_) in examples.examples.items():
        x, target = examples.pairs(uid,"trace")
        pred = traj.predicted_delta(net,projector,x,device).cpu().numpy()
        real, estimate = (np.diff(a,axis=1)[:,0,:] for a in (target,pred))
        row = np.stack((target.mean((0,1)),pred.mean((0,1)),np.abs(real).mean(0),np.abs(estimate).mean(0),
                        np.abs((pred-target)/scale).mean((0,1)),np.abs((estimate-real)/scale).mean(0)))
        by_actor.setdefault(actor,[]).append(row)
    macro = np.stack([np.mean(rows,axis=0) for rows in by_actor.values()]).mean(0)
    if not np.isfinite(macro).all() or np.any(macro[2] <= 0):
        raise ValueError("Insufficient held-out movement")
    return {name:dict(real_level=float(v[0]),predicted_level=float(v[1]),real_abs_motion=float(v[2]),
                      predicted_abs_motion=float(v[3]),motion_amplitude_ratio=float(v[3]/v[2]),
                      scaled_level_mae=float(v[4]),scaled_motion_mae=float(v[5]))
            for name,v in zip(traj.GROUPS,macro.T)}


def main():
    stage = training.STAGE
    trained = t.read_json(stage/"trained.json")
    support = t.read_json(stage/"target-support.json")
    scales = np.asarray(support["train"]["scales"],dtype=np.float32)
    rows,qc = t.restore_tracks()
    if qc != training.QC:
        raise ValueError("Development release changed")
    sad = traj.SadExamples([r for r in rows if r["role"]=="dev_select"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device = torch.device("cuda")
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(),t.CHANNELS).to(device).eval()
    files = {"published":(t.fit.BASE,trained["signature"]["base"])}
    for key,export in trained["exports"].items():
        files[key] = (stage/key/"export/v10-dualpath-60hz.pt",export["export"]["pt_sha256"])
    output = {}
    for key,(file,sha) in files.items():
        local = b.stage_file(file,training.LOCAL/(key+"-dynamics.pt"),sha)
        net = t.fit.load_model(torch.load(local,map_location="cpu",weights_only=True)).to(device).eval()
        scores = summarize(net,projector,sad,scales,device)
        level,motion = (float(np.mean([r[k] for r in scores.values()])) for k in ("scaled_level_mae","scaled_motion_mae"))
        if key!="published":
            original = t.read_json(stage/key/"sadness-dev.json")
            if not np.allclose([level,motion],[original["level_mae"],original["motion_mae"]],rtol=2e-5):
                raise ValueError("Cue breakdown does not recover the registered errors")
        output[key]=dict(pt_sha256=sha,by_cue=scores,level_mae=level,motion_mae=motion)
        del net
    t.write_json(stage/"sadness-dynamics.json",dict(cohort="registered two development actors",clips=len(sad.examples),
                 support=sad.support,models=output,code_sha256=b.digest(Path(__file__)),interval_ms=4*1000/30))
    print("Verified cue breakdown and published-model baseline for five models",flush=True)


if __name__=="__main__":
    main()
