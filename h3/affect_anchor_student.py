"""Fit two matched motion readouts and a shuffled-feature control on separate, first-frame-anchored performances."""

import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from h3.affect_student import CHANNELS, CONFIG, STORE, Student, write
from runtime.rig import FACE


PROBE = STORE / "anchor-probe"
SEED = 3917
STEPS = 400
ARMS = ("visible", "aligned", "shuffled")


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(64, 16)
        self.face = nn.Linear(16, 13)
        self.teacher = nn.Linear(16, 256)

    def forward(self, descriptor):
        key = torch.tanh(self.shared(descriptor))
        return self.face(key), self.teacher(key)


class Motion(nn.Module):
    def __init__(self, encoder, heads, location, scale):
        super().__init__()
        self.encoder = encoder
        self.heads = heads
        self.register_buffer("location", location)
        self.register_buffer("scale", scale)

    def forward(self, audio):
        fixed = torch.zeros_like(audio[:, 0, 0], dtype=torch.long)
        descriptor = self.encoder(audio, fixed)[2][:, -1]
        return self.heads(descriptor)[0] * self.scale + self.location


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(records, net, excluded, device):
    clips = []
    rejected = []
    for row in records:
        code = row["blind_code"]
        path = PROBE / "tracks" / (row["id"] + ".npz")
        info = json.loads(path.with_suffix(".json").read_bytes())
        if code in excluded or info["cer"] > .25 or info["face_coverage"] < .90 or info["multiple_face_frames"]:
            rejected.append(code)
            continue
        with np.load(path, allow_pickle=False) as data:
            audio = torch.from_numpy(data["audio"].astype("f4")).to(device)
            actual = data["y"][:, CHANNELS].astype("f4")
            valid = data["mask"][:, CHANNELS].all(1)
            hidden = data["teacher"].astype("f4")
        if len(actual) < 35 or not valid[:3].all():
            rejected.append(code)
            continue
        ends = np.flatnonzero(valid & (np.arange(len(valid)) >= 32))
        if not len(ends):
            rejected.append(code)
            continue
        windows = audio[torch.as_tensor(ends[:, None] + np.arange(-32, 1), device=device)]
        with torch.no_grad():
            fixed = torch.zeros(len(ends), dtype=torch.long, device=device)
            x = net(windows, fixed)[2][:, -1]
        # The matched first frame defines rest. Its fit-set estimate is also used for the held-out line.
        clips.append(dict(code=code, x=x, y=torch.tensor(actual[ends],device=device),
                          t=torch.tensor(hidden[ends],device=device), rest=np.median(actual[:3],axis=0),
                          sample=windows[:3], script=row["script_index"]))
    return clips, rejected


def join(items, key):
    return torch.cat([c[key] for c in items])


def fit(arm, clips, rest, device):
    torch.manual_seed(SEED)
    heads = Heads().to(device)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=.002, weight_decay=.01)
    faces = join(clips, "y") - rest
    hidden = join(clips, "t")
    position, scale = faces.mean(0), faces.std(0).clamp_min(.03)
    mean, spread = hidden.mean(0), hidden.std(0).clamp_min(.05)
    y = (faces - position) / scale
    t = (hidden - mean) / spread
    x = join(clips, "x")
    # All arms see exactly the same clip-balanced minibatches. This permutation changes only the auxiliary supervision.
    rng = np.random.default_rng(SEED)
    if arm == "shuffled":
        permutation = np.random.default_rng(SEED + 1).permutation(len(t))
        t = t[torch.tensor(permutation, device=device)]
    weights = np.concatenate([np.full(len(c["x"]), 1 / (len(clips) * len(c["x"]))) for c in clips])
    for step in range(STEPS):
        indices = torch.tensor(rng.choice(len(x), size=48, p=weights), device=device)
        face, teacher = heads(x[indices])
        loss = F.smooth_l1_loss(face, y[indices])
        if arm != "visible":
            loss = loss + .05 * F.smooth_l1_loss(teacher, t[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return heads.eval(), position, scale, mean, spread


def main():
    torch.set_num_threads(2)
    device = torch.device("cuda")
    design = json.loads((PROBE/"design.json").read_bytes())
    policy = json.loads((PROBE/"blind-qc.json").read_bytes())
    excluded = set(policy["technical_exclusions"])
    rows = design["takes"]
    if set(policy["reviewed"]) != {r["blind_code"] for r in rows} or len(rows) != 9:
        raise ValueError("The independent visual quality review is incomplete")
    reference = STORE/"student/real-8173/best.pt"
    encoder = Student().to(device).eval()
    encoder.load_state_dict(torch.load(reference, map_location=device, weights_only=True)["model"])
    encoder.requires_grad_(False)
    fit_set, rejected_train = encoded([r for r in rows if r["script_index"] in design["fit_scripts"]],encoder,excluded,device)
    if len({r["script"] for r in fit_set}) != 2:
        raise RuntimeError("Two distinct fit scripts are required")
    rest = torch.tensor(np.median([c["rest"] for c in fit_set],axis=0),device=device)
    arms = {}
    dest = PROBE/"student"
    dest.mkdir(exist_ok=True)
    for arm in ARMS:
        model, position, scale, mean, spread = fit(arm,fit_set,rest,device)
        torch.save(dict(weights=model.state_dict(),rest=rest,location=position,scale=scale,
                        teacher_mean=mean,teacher_scale=spread),dest/(arm+".pt"))
        arms[arm] = (model, position, scale, mean, spread)
    # Test clips are opened only after all three readouts and their preprocessing are fixed.
    held, rejected_test = encoded([r for r in rows if r["script_index"] == design["held_out_script"]],encoder,excluded,device)
    if not held:
        raise RuntimeError("No usable independent test audio")
    metrics = {}
    mean_face = (join(fit_set,"y")-rest).mean(0)
    for arm in (*ARMS, "training_mean"):
        scores = []
        for clip in held:
            target = clip["y"] - rest
            if arm == "training_mean":
                pred = mean_face.expand_as(target)
                tpred = join(fit_set,"t").mean(0).expand_as(clip["t"])
            else:
                model, position, scale, mean, spread = arms[arm]
                with torch.no_grad():
                    face, latent = model(clip["x"])
                    pred = face * scale + position
                    tpred = latent * spread + mean
            scores.append(dict(code=clip["code"],frames=len(target),mae=float((pred-target).abs().mean()),
                               centered_mae=float(((pred-pred.mean(0))-(target-target.mean(0))).abs().mean()),
                               hidden_mae=float((tpred-clip["t"]).abs().mean()) if arm!="visible" else None))
        metrics[arm]=dict(by_clip=scores, macro_mae=float(np.mean([s["mae"] for s in scores])),
                          centered_mae=float(np.mean([s["centered_mae"] for s in scores])))
    model, position, scale, _, _ = arms["aligned"]
    inference = Motion(encoder,model,position,scale).cpu().eval()
    sample = torch.cat([c["sample"].cpu() for c in held])
    onnx = dest/"h3-motion-probe.onnx"
    torch.onnx.export(inference,(sample[:1],), str(onnx), input_names=["audio"], output_names=["motion"],
                      dynamic_axes={"audio":{0:"batch"},"motion":{0:"batch"}},opset_version=17,dynamo=False)
    session = ort.InferenceSession(str(onnx),providers=["CPUExecutionProvider"])
    with torch.no_grad():
        err = float(np.max(np.abs(session.run(None,{"audio":sample.numpy()})[0] - inference(sample).numpy())))
    if err > 1e-5:
        raise RuntimeError("Export disagrees with trained readout")
    report = dict(fit_clips=len(fit_set),heldout_clips=len(held),fit_frames=sum(len(c["x"]) for c in fit_set),
                  fit_codes=[c["code"] for c in fit_set],heldout_codes=[c["code"] for c in held],
                  excluded_fit=rejected_train,excluded_heldout=rejected_test,
                  fit_scripts=design["fit_scripts"],test_script=design["held_out_script"],uses_condition_labels=False,
                  gpu=torch.cuda.get_device_name(0),steps_per_arm=STEPS,arms=metrics,
                  trainable_parameters=sum(p.numel() for p in model.parameters()),
                  onnx_bytes=onnx.stat().st_size,onnx_sha256=digest(onnx),onnx_max_absolute_error=err,
                  real_checkpoint_sha256=digest(reference),protocol_sha256=digest(PROBE/"design.json"),
                  qc_sha256=digest(PROBE/"blind-qc.json"),code_sha256=digest(Path(__file__)),
                  input="float32 [batch,33,67] at 30Hz",
                  output="signed 13-channel motion relative to the fixed portrait rest; no emotion-label input",
                  channels=[FACE[i] for i in CHANNELS])
    write(dest/"result.json",report)
    archive = PROBE/"anchor-student.zip"
    temp = archive.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.iterdir()):
            if p.suffix in (".pt",".onnx",".json"):
                z.write(p,p.name)
    temp.replace(archive)
    print("ANCHOR_TRAINED", [(k,round(v["macro_mae"],5)) for k,v in metrics.items()], flush=True)


if __name__ == "__main__":
    main()
