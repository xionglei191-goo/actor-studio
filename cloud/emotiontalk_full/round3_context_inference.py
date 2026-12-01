"""Evaluate the fixed second-round checkpoint with shorter real input sequences on the same development frames."""

from collections import defaultdict
import csv
import fcntl
import hashlib
from pathlib import Path

import numpy as np
import torch

import bootstrap
import round2_evaluate as review
import round3_supervised as trial
import trainer as t


HISTORY = (32, 24, 16, 8)


def predict(model, projector, audio, affect):
    faces, jaws, tongues = [], [], []
    for start in range(0, len(audio), 64):
        rows = slice(start, start + 64)
        motion = t.decompose(model, audio[rows], affect[rows], False)
        faces.append(projector(motion["m_total"], motion["tmj"]).cpu().numpy())
        jaws.append(motion["tmj"][:, -1, 0].cpu().numpy())
        tongues.append(motion["tongue"][:, -1].cpu().numpy())
    return [np.concatenate(parts) for parts in (faces, jaws, tongues)]


@torch.inference_mode()
def main():
    lock = (trial.LOCAL / "context-inference.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = trial.STAGE / "short-window-audit/context-lengths/result.json"
    final = trial.STAGE / "context-inference.json"
    checkpoint = t.read_json(review.STAGE / "evaluation.json")["checkpoint"]["contrast"]
    signature = dict(program_sha256=bootstrap.digest(Path(__file__)), availability_sha256=bootstrap.digest(source),
                     model_sha256=checkpoint["sha256"], qc_sha256=bootstrap.digest(bootstrap.RUN / "prepared.json"))
    if final.exists():
        if t.read_json(final)["signature"] != signature:
            raise ValueError("Existing inference diagnostic refers to different inputs")
        return
    qc = t.read_json(bootstrap.RUN / "prepared.json")
    keep = {r["id"] for r in qc["records"] if r["role"] == "dev_select" and not r.get("reason")}
    with (bootstrap.LOCAL / "full.csv").open(encoding="utf-8-sig", newline="") as stream:
        dev = sorted((r for r in csv.DictReader(stream) if r["id"] in keep), key=lambda r: r["id"])
    if len(dev) != len(keep) or len(dev) != 598:
        raise ValueError("Unexpected held-out development cohort")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    model, best = trial.best_net(trial.baseline_dir(True, 8173), "context-second-round", device)
    if best != checkpoint:
        raise ValueError("The model differs from the fixed external-review checkpoint")
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).eval()
    n = t.CONFIG["eval_windows"]
    scores, differences = defaultdict(list), defaultdict(list)
    identity = hashlib.sha256()
    for start in range(0, len(dev), 4):
        batch = dev[start:start + 4]
        audio, truth, affect = t.windows(batch, n, device)
        observed = truth.cpu().numpy().reshape(len(batch), n, -1)
        for row in batch:
            valid = t.track(row["id"])[2]
            indices = valid[np.linspace(0, len(valid) - 1, n, dtype=int)]
            identity.update(row["id"].encode() + b"\0" + indices.astype("<i4").tobytes())
        for k in HISTORY:
            face, jaw, tongue = predict(model, projector, audio[:, -(k + 1):], affect)
            if k == HISTORY[0]:
                full = (face, jaw, tongue)
            pred = face.reshape(len(batch), n, -1)
            for row, target, output in zip(batch, observed, pred):
                scores[k].append((row, target.mean(0), output.mean(0), float(np.abs(target - output).mean())))
            delta = [np.abs(value - ref).reshape(len(batch), -1).mean(1) for value, ref in zip((face, jaw, tongue), full)]
            differences[k].extend(np.stack(delta, axis=1))
    results = {}
    for k in HISTORY:
        outcome = t.aggregate(scores[k])
        face, jaw, tongue = np.mean(differences[k], axis=0, dtype=np.float64)
        results[str(k)] = dict(contrast_skill=outcome["contrast_skill"], macro_face_mae=outcome["macro_mae"],
                               face_change_from_full=float(face), jaw_open_change_radians=float(jaw),
                               tongue_control_change=float(tongue), labels=outcome["labels"])
    if abs(results["32"]["contrast_skill"] - best["score"]) > 5e-5 or results["32"]["face_change_from_full"] != 0:
        raise ValueError("Full-length inputs failed to reproduce the locked result")
    t.write_json(final, dict(signature=signature, clips=len(dev), per_clip=n, evaluated_windows=n * len(dev),
        target_indices_sha256=identity.hexdigest(), previous_frames=list(HISTORY), results=results,
        scope="Descriptive inference experiment using real causal features and the same target instants, with an initially zero GRU state. "
              "Only input length varies. No padding, weight updates, new training clips or perceptual judgments."))


if __name__ == "__main__":
    main()
