"""Measure lip opening and bright inner-mouth area in matched private Unreal camera renders."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from tools.check_mandarin_visible_contacts import face_measurements
from tools.landmarks import detector
from training.v10_capture_affect import native


def render(job, target):
    private = native.private_project()
    sys.path.insert(0, "F:/Epic Games/UE_5.8/Engine/Plugins/Experimental/PythonScriptPlugin/Content/Python")
    file = str(Path(native.__file__).resolve())
    code = (f"import pathlib; scope={{'__name__':'private_review'}}; "
            f"exec(compile(pathlib.Path({file!r}).read_bytes(),{file!r},'exec'),scope); "
            f"scope['record']({str(job)!r},{str(target)!r},{str(private)!r})")
    native.command(private, code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    job = args.job.resolve()
    spec = json.loads(job.read_bytes())
    job_hash = hashlib.sha256(job.read_bytes()).hexdigest()
    target = job.with_name("frames-" + job_hash[:12])
    complete = target / "result.json"
    if not complete.is_file():
        render(job, target)
        deadline = time.monotonic() + 900
        while not complete.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("Private camera has not completed " + str(target))
            time.sleep(3)
    result = json.loads(complete.read_bytes())
    if result["error"] or result["images"] != len(spec["settings"]["images"]):
        raise RuntimeError(str(result["error"] or "Missing captured frames"))
    bones = {r["label"]: np.linalg.norm(np.array(r["upper"]) - r["lower"]) * 10 for r in result["rows"]}
    out = []
    with detector(PROJECT / ".cache/face_landmarker.task") as tracker:
        for clip in spec["clips"]:
            curves = np.array([face_measurements(cv2.imread(str(target / (frame + ".png"))), tracker)
                               for frame in clip["frames"]])
            if not np.isfinite(curves).all():
                raise ValueError("Missing on-screen landmarks for " + clip["frames"][0])
            t = np.array(clip["times"])
            a, b = clip["window"]
            keep = (t >= a) & (t < b)
            after = np.flatnonzero((t >= b) & (curves[:, 0] > .065))
            out.append({k: clip[k] for k in ("case", "emotion", "edition", "phone")} | {
                       "window_frames": int(keep.sum()), "bright_inner_mean": float(np.mean(curves[keep, 1])),
                       "bright_inner_max": float(np.max(curves[keep, 1])), "visible_gap_mean": float(np.mean(curves[keep, 0])),
                       "first_open_after_end_ms": float((t[after[0]] - b)*1000) if len(after) else None,
                       "lip_bone_distance_mm_in_window": [float(bones[f]) for f,k in zip(clip["frames"], keep) if k]})
    payload = {"job_sha256": job_hash, "driver_sha256": spec["driver_sha256"], "candidate_sha256": spec["candidate_sha256"],
               "camera": result["camera"], "images": result["images"], "clips": out,
               "units": "visible gap / interocular distance; bright mouth area / squared interocular distance",
               "image_dir": str(target)}
    temp = args.output.with_suffix(".partial")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(args.output)
    print(result["images"], "verified camera frames", flush=True)


if __name__ == "__main__":
    main()
