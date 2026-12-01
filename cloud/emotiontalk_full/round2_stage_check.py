"""Replay published packets on the frozen private stage and compare the same camera frames."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from round2_animated import digest, save, wait_capture
from round2_replay_queue import prepare_stage


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    private = ap.parse_args().root.resolve() / "organizer"
    project = Path(__file__).resolve().parents[2]
    frozen = prepare_stage(private)
    os.environ["V10_PRIVATE_REVIEW_STAGE"] = str(frozen)
    scratch = private / "stage-check"
    scratch.mkdir(exist_ok=True)
    scripted = next(path for path in sorted((private / "published").glob("*/camera-job.json"))
                    if (path.parent / "movies.json").is_file())
    full = json.loads(scripted.read_bytes())
    reference = scripted.parent / ("frames-" + digest(scripted)[:16])
    requested = full["settings"]["images"][:27]
    stop = next(i for i, sample in enumerate(full["samples"]) if sample["label"] == requested[-1])
    samples = full["samples"][:stop+1]
    job = scratch / "job.json"
    save(job, dict(samples=samples, settings=dict(full["settings"], images=requested)))
    new = scratch / ("frames-" + digest(job)[:16])
    subprocess.run(["powershell", "-NoProfile", "-File", str(project / "training/v10_capture_affect/start_stage.ps1"),
                    "-PreparedStage", str(frozen), "-LowMemoryReview"], check=True, cwd=project)
    try:
        camera = wait_capture(job, new, len(requested))
        prior = json.loads((reference / "result.json").read_bytes())
        if camera != prior["camera"]:
            raise ValueError("Camera geometry or render preset changed")
        def bone_rows(path):
            return {r["label"]: np.array([r["upper"], r["lower"]]) for r in json.loads((path / "result.json").read_bytes())["rows"]}
        a, b = bone_rows(reference), bone_rows(new)
        bone_delta = max(float(np.linalg.norm((a[k]-b[k])*10, axis=1).max()) for k in requested)
        errors = []
        for k in requested:
            xs = [cv2.imread(str(directory / (k + ".png"))) for directory in (reference, new)]
            if any(x is None or x.shape != (560, 800, 3) for x in xs):
                raise IOError("Camera frame missing")
            x, y = [p[61:451,207:597].astype("f") for p in xs]
            errors.append(float(np.abs(x-y).mean()/255))
        ok = bone_delta <= .2 and max(errors) <= .02
        save(scratch / "comparison.json", dict(frames=len(requested), camera=camera, reference_job=digest(scripted),
                  packets_sha256=hashlib.sha256(job.read_bytes()).hexdigest(), max_lip_bone_delta_mm=bone_delta,
                  mean_face_pixel_mae=float(np.mean(errors)), max_face_pixel_mae=max(errors),
                  limit_mm=.2, limit_pixel_mae=.02, passed=ok))
        if not ok:
            raise ValueError("Frozen-stage playback requires inspection")
    finally:
        subprocess.run([sys.executable, "-m", "training.v10_capture_affect.native", "quit"], check=True, cwd=project)


if __name__ == "__main__":
    main()
