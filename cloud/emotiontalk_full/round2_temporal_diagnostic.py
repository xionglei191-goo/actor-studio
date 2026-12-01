"""After checkpoint selection, compare the timing of predicted and measured facial velocities."""

from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

import bootstrap
import round2_evaluate as review
import trainer as t


def values(observed, predicted):
    y = observed.astype("float64")
    p = predicted.astype("float64")
    cy, cp = y-y.mean(0), p-p.mean(0)
    denom = np.linalg.norm(cy) * np.linalg.norm(cp)
    correlation = float(np.sum(cy*cp)/denom) if denom > 1e-10 else None
    return dict(mse=float(np.mean((y-p)**2)), zero_mse=float(np.mean(y**2)), correlation=correlation)


def aggregate(rows):
    fields = ("mse", "zero_mse", "correlation")
    out = {}
    for k in fields:
        cells = defaultdict(list)
        for label, speaker, item in rows:
            if item[k] is not None:
                cells[label,speaker].append(item[k])
        labels = defaultdict(list)
        for (label,_), x in cells.items():
            labels[label].append(float(np.mean(x)))
        out[k] = float(np.mean([np.mean(x) for x in labels.values()])) if labels else None
    out["skill_over_zero_velocity"] = 1.0 - out["mse"]/out["zero_mse"]
    out["clips"] = len(rows)
    out["correlation_defined"] = sum(item["correlation"] is not None for _,_,item in rows)
    return out


@torch.inference_mode()
def main():
    stage = review.STAGE
    selected = t.read_json(stage / "evaluation.json")
    assert selected["advance_to_blind_review"]
    if (stage/"postselection-temporal.json").exists():
        return
    prepared = t.read_json(bootstrap.RUN / "prepared.json")
    ids = {r["id"] for r in prepared["records"] if r["role"] == "dev_select" and not r.get("reason")}
    with (bootstrap.LOCAL/"full.csv").open(encoding="utf-8-sig", newline="") as handle:
        dev = sorted((r for r in csv.DictReader(handle) if r["id"] in ids),key=lambda r:r["id"])
    if len(dev) != 598:
        raise ValueError("Development cohort changed")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev_gpu = torch.device("cuda")
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(dev_gpu).eval()
    models = {}
    for name, selected_ck in selected["checkpoint"].items():
        candidate = review.LOCAL / (name+"-8173-locked.pt")
        if bootstrap.digest(candidate) != selected_ck["sha256"]:
            raise IOError("Selected reference weights changed")
        models[name] = t.fit.load_model(torch.load(candidate,map_location="cpu",weights_only=True)).to(dev_gpu).eval()
    regions = {k:[i for i,ch in enumerate(t.CHANNELS) if t.FACE[ch].startswith(prefix)] for k,prefix in review.REGIONS.items()}
    rows = defaultdict(list)
    chosen_sha = hashlib.sha256()
    total_pairs = clips = 0
    for row in dev:
        audio, face, valid = t.track(row["id"])
        adjacent = valid[1:][np.diff(valid)==1]
        if len(adjacent) < 6:
            continue
        ix = adjacent[np.linspace(0,len(adjacent)-1,min(24,len(adjacent)),dtype=int)]
        chosen_sha.update(row["id"].encode()+b"\0"+ix.astype("<i4").tobytes())
        y = 30*(face[ix] - face[ix-1])
        both = np.stack((ix-1,ix),axis=1).reshape(-1)
        speech = torch.from_numpy(audio[both[:,None]+np.arange(-32,1)]).to(dev_gpu)
        affect = torch.from_numpy(t.VECTORS[row["visual_label"]]).to(dev_gpu).expand(len(speech),-1)
        for name, net in models.items():
            p = review.predict(net,projector,speech,affect)
            velocity = 30*(p[1::2]-p[::2])
            shifted = np.roll(velocity,len(ix)//2,axis=0)
            for region, channels in regions.items():
                for timing, estimate in (("aligned",velocity),("rotated",shifted)):
                    rows[name,region,timing].append((row["visual_label"],row["speaker"],values(y[:,channels], estimate[:,channels])))
        clips += 1
        total_pairs += len(ix)
    metrics = {}
    for name in models:
        metrics[name] = {}
        for timing in ("aligned","rotated"):
            parts = {k:aggregate(rows[name,k,timing]) for k in regions}
            metrics[name][timing] = dict(regions=parts,
                mean_correlation=float(np.mean([r["correlation"] for r in parts.values()])),
                mean_skill_over_zero=float(np.mean([r["skill_over_zero_velocity"] for r in parts.values()])))
    t.write_json(stage/"postselection-temporal.json", dict(clips=clips, pairs=total_pairs, speakers=len({r["speaker"] for r in dev}),
                 fps=30, pairs_sha256=chosen_sha.hexdigest(), scores=metrics, evaluation_sha256=bootstrap.digest(stage/"evaluation.json"),
                 code_sha256=bootstrap.digest(Path(__file__)), finished=time.time(),
                 scope="Post-selection descriptive development diagnostic; no role in model selection.",
                 timing_control="Circularly rotate the predictions by half the sorted sampled pairs inside the same utterance.",
                 correlation="Subtract each channel's within-clip temporal mean; pool channel-time residuals in one normalized dot product.",
                 aggregation="Average clips within actor and label, then actors within label, then labels and three regions."))


if __name__ == "__main__":
    main()
