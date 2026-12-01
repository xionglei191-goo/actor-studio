"""Explore the real sadness error after one and twelve epochs and at the registered selection."""

from pathlib import Path
import time

import numpy as np
import torch

import bootstrap as b
import round6_supervision as loss
import round6_train as training
import trainer as t


def main():
    torch.set_num_threads(2)
    root,local = training.STAGE,training.LOCAL
    rows,qc = t.restore_tracks()
    if qc!=training.QC:
        raise ValueError("Wrong data release")
    dev = loss.SadExamples([r for r in rows if r["role"]=="dev_select"])
    scales = np.asarray(t.read_json(root/"target-support.json")["train"]["scales"],dtype=np.float32)
    cpu = torch.device("cpu")
    base = torch.load(t.fit.BASE,map_location=cpu,weights_only=True)
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(),t.CHANNELS).eval()
    study = {}
    for arm,seed in training.TRIALS:
        key = f"{arm}-{seed}"
        work = root/key
        receipt = work/"export.json"
        while not receipt.is_file():
            time.sleep(8)
        result = t.read_json(work/"coverage.json")["result"]
        folder = work/"trials"/result["folder"]
        out = {}
        for tag,file in (("first","best-epoch-01.pt"),("selected",result["best"]["file"]),("last","resume.pt")):
            path = folder/file
            sha = b.digest(path)
            weights = b.stage_file(path,local/(key+"-duration-"+tag+".pt"),sha)
            ck = torch.load(weights,map_location=cpu,weights_only=True)
            if tag=="last":
                state = ck["progress"]
                if (state["epoch"],state["step"],ck["signature"])!=(12,4368,result["signature"]):
                    raise ValueError("Wrong final optimizer state")
                net,opt = t.make_arm(base,"full",cpu)
                net.load_state_dict(ck["network"])
                del opt
            else:
                net = t.fit.load_model(ck)
            net.requires_grad_(False).eval()
            measure = loss.evaluate_sadness(net,projector,dev,scales,cpu)
            out[tag] = dict(epoch=1 if tag=="first" else 12 if tag=="last" else result["best"]["epoch"],
                            sha256=sha,level_mae=measure["level_mae"],motion_mae=measure["motion_mae"])
            del net,ck
        observed = t.read_json(work/"sadness-dev.json")
        for metric in ("level_mae","motion_mae"):
            if not np.isclose(out["selected"][metric],observed[metric],rtol=3e-4,atol=2e-6):
                raise ValueError("CPU repeat of selected checkpoint differs from the registered evaluation")
        t.write_json(work/"sadness-duration.json",out)
        study[key]=out
        print("Verified three registered-model training durations",key,flush=True)
    t.write_json(root/"sadness-duration.json",dict(trials=study,code_sha256=b.digest(Path(__file__)),clips=len(dev.examples),
                 note="Exploratory first and last comparison; model selection remains frozen on the generic development contrast."))


if __name__=="__main__":
    main()
