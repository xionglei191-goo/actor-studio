"""Replay real validation audio with correct, neutral and shuffled affect on the user's L4."""

import csv
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

import bootstrap


def prepare_dev(t, run, dev, prepared, smoke):
    track_dir = t.TRACKS
    track_dir.mkdir(parents=True, exist_ok=True)
    written = set()
    for receipt in prepared["shards"]:
        members = [uid for uid in receipt["ids"] if uid in dev]
        if not members:
            continue
        cache = bootstrap.LOCAL / "validation-shards" / receipt["name"]
        bootstrap.stage_file(bootstrap.RUN / "shards" / receipt["name"], cache, receipt["sha256"])
        with zipfile.ZipFile(cache) as archive:
            for uid in members:
                path = track_dir / (uid + ".npz")
                tmp = path.with_suffix(".partial")
                with archive.open(uid + ".npz") as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                tmp.replace(path)
                written.add(uid)
                if len(written) == 1:
                    smoke(dev[uid])
        if len(written) % 30 < len(members):
            t.write_json(run / "progress.json", {"state": "loading", "clips": len(written), "total": len(dev),
                                                 "updated": time.time()})
    if written != set(dev):
        raise ValueError("Missing held-out validation tracks")


def run():
    import numpy as np
    import torch
    import trainer as t

    root = bootstrap.RUN
    output = root / "validation-l4"
    if (output / "conditions.json").is_file():
        return
    release = t.read_json(root / "training-complete.json")
    prepared_path = root / "prepared.json"
    if bootstrap.digest(prepared_path) != release["selection"]["qc_sha256"]:
        raise ValueError("Validation splits differ from the frozen selection")
    prepared = t.read_json(prepared_path)
    ids = {r["id"] for r in prepared["records"] if r["role"] == "dev_select" and not r.get("reason")}
    manifest = bootstrap.stage_file(root / "emotiontalk-full-manifest.csv", bootstrap.LOCAL / "full.csv",
                                    bootstrap.MANIFEST_SHA)
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        dev = {r["id"]: r for r in csv.DictReader(source) if r["id"] in ids}
    if set(dev) != ids or len(dev) != prepared["accepted"]["dev_select"]:
        raise ValueError("Validation manifest is incomplete")
    sha = release["export"]["pt_sha256"]
    path = bootstrap.stage_file(root / "training/candidate/v10-dualpath-60hz.pt",
                                bootstrap.LOCAL / "candidate-l4.pt", sha)
    device = torch.device("cuda")
    hardware = torch.cuda.get_device_name(0)
    if "L4" not in hardware:
        raise ValueError("This follow-up targets the user-assigned L4")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = t.fit.load_model(torch.load(path, map_location="cpu", weights_only=True)).to(device).eval()
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).eval()

    @torch.inference_mode()
    def predict(audio, affect):
        pred = []
        for i in range(0, len(audio), 64):
            motion = t.decompose(net, audio[i:i + 64], affect[i:i + 64], False)
            pred.append(projector(motion["m_total"], motion["tmj"]).cpu())
        return torch.cat(pred).numpy()

    def smoke(row):
        audio, _, _ = t.windows([row], 8, device)
        means = {}
        for label in t.LABELS:
            code = torch.from_numpy(t.VECTORS[label]).to(device).expand(len(audio), -1)
            prediction = predict(audio, code)
            if not np.isfinite(prediction).all():
                raise ValueError("Invalid output for " + label)
            means[label] = prediction.mean(0).tolist()
        t.write_json(output / "smoke.json", {"gpu": hardware, "checkpoint_sha256": sha,
                     "validation_clip": row["id"], "same_audio_windows": len(audio),
                     "observed_channels": len(t.CHANNELS), "means_by_instruction": means, "time": time.time()})

    prepare_dev(t, output, dev, prepared, smoke)
    rows = [dev[i] for i in sorted(dev)]
    labels = np.array([r["visual_label"] for r in rows])
    shuffled = np.random.default_rng(8173).permutation(labels)
    n = t.CONFIG["eval_windows"]
    groups = {mode: [] for mode in ("correct", "neutral", "shuffled")}
    start = time.monotonic()
    for first in range(0, len(rows), 4):
        batch = rows[first:first + 4]
        audio, truth, correct = t.windows(batch, n, device)
        true = truth.cpu().numpy().reshape(len(batch), n, -1)
        neutral = torch.from_numpy(t.VECTORS["neutral"]).to(device).expand(len(audio), -1)
        shuffled_vecs = np.stack([t.VECTORS[label] for label in shuffled[first:first + len(batch)]])
        swapped = torch.from_numpy(shuffled_vecs).to(device).repeat_interleave(n, dim=0)
        for mode, affect in (("correct", correct), ("neutral", neutral), ("shuffled", swapped)):
            prediction = predict(audio, affect).reshape(len(batch), n, -1)
            for row, observed, estimated in zip(batch, true, prediction):
                groups[mode].append((row, observed.mean(0), estimated.mean(0), float(np.abs(observed-estimated).mean())))
        if first % 80 == 0:
            t.write_json(output / "progress.json", {"state": "evaluating", "clips": first + len(batch),
                                                    "total": len(rows), "updated": time.time()})
    metrics = {mode: t.aggregate(items) for mode, items in groups.items()}
    reference = release["selection"]["selected"]["best"]["score"]
    report = {"gpu": hardware, "pt_sha256": sha, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "clips": len(rows), "eval_windows_per_clip": n, "shuffled_seed": 8173,
              "shuffled_labels_matching_original": int((shuffled == labels).sum()),
              "reference_correct_validation_score": reference,
              "difference_from_reference": metrics["correct"]["contrast_skill"] - reference,
              "evaluation_seconds": time.monotonic() - start, "results": metrics, "finished": time.time()}
    t.write_json(output / "conditions.json", report)
    t.write_json(output / "progress.json", {"state": "complete", "clips": len(rows), "updated": time.time()})
    print({k: v["contrast_skill"] for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    if "--env-ready" not in sys.argv:
        bootstrap.setup()
        os.execv(str(bootstrap.PYTHON), [str(bootstrap.PYTHON), "-u", __file__, "--env-ready"])
    run()
