"""Compare exported V10 weights on the same annotated Mandarin recordings and local driver."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from training.v10_capture_affect import replay as rp


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def eye_angles(reference, candidate):
    angles = []
    for side in ("left_eye_dir", "right_eye_dir"):
        a = np.array([v["l3_organs"][side] for v in reference], dtype=np.float64)
        b = np.array([v["l3_organs"][side] for v in candidate], dtype=np.float64)
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        if not (norm > 0).all():
            raise ValueError("Invalid eye direction")
        angles.extend(np.degrees(np.arccos(np.clip((a*b).sum(axis=1) / norm, -1, 1))))
    return {"mean_degrees": float(np.mean(angles)), "max_degrees": float(np.max(angles))}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("model", type=Path)
    args.add_argument("expected_sha")
    args.add_argument("report", type=Path)
    args.add_argument("--render-job", type=Path)
    opts = args.parse_args()
    if checksum(opts.model) != opts.expected_sha:
        raise ValueError("Comparison weight checksum mismatch")
    torch.set_num_threads(2)
    before = rp.driver_files()
    engines = {"published": rp.V10PerformanceEngine(perf_onnx=rp.V10_PERF_ONNX),
               "candidate": rp.V10PerformanceEngine(perf_onnx=opts.model)}
    rp.serve.encoder = rp.serve.Semantics()
    rp.serve.director = rp.serve.ActionDirector(rp.serve.encoder)
    choices = rp.primary_choices()
    records = []
    samples, images, clips = [], [], []
    for row in rp.phone_cases():
        wav = rp.PCM(PROJECT / row["file"], row["bounds"])
        for label in ("neutral", "fear", "surprise"):
            clocks, frames, measured = {}, {}, {}
            for name, engine in engines.items():
                rp.serve.get_v10_engine = lambda engine=engine: engine
                rp.serve.voice = wav
                clocks[name], frames[name] = rp.performance(rp.serve.V10_MODEL_NAME, row["text"], choices[label]["affect"], wav)
                measured[name] = rp.measure_phone(frames[name], clocks[name], row)
                if opts.render_job:
                    a, b = row["window"]
                    clock = clocks[name]
                    first = max(0, int(np.ceil((a - .20) * 30)))
                    last = min(int(np.floor(clock[-1] * 30)), int(np.ceil((b + .26) * 30)))
                    timeline = np.arange(first, last + 1) / 30
                    ix = np.rint((timeline - clock[0]) * 60).astype(int)
                    if not np.allclose(clock[ix], timeline, atol=1e-5):
                        raise ValueError("Render clock lost sync")
                    key = f"{row['id']}-{label}-{name}"
                    for warm in range(12):
                        samples.append({"label": f"{key}-warm-{warm}", "packet": frames[name][ix[0]]})
                    labels = []
                    for frame, at in enumerate(ix):
                        tag = f"{key}-{frame:03d}"
                        samples.append({"label": tag, "packet": frames[name][at]})
                        labels.append(tag)
                    images.extend(labels)
                    clips.append({"case": row["id"], "emotion": label, "edition": name, "phone": row["phone"],
                                  "window": [a, b], "times": timeline.tolist(), "frames": labels})
            if not np.array_equal(clocks["published"], clocks["candidate"]):
                raise ValueError("Different replay clocks")
            times = clocks["published"]
            voiced = np.flatnonzero((times >= 0) & (times < len(wav.pcm)/wav.rate))
            gaze = eye_angles(*[[frames[name][i] for i in voiced] for name in ("published", "candidate")])
            changes = {"pucker": measured["candidate"]["pucker"] - measured["published"]["pucker"]}
            if row["phone"] == "p":
                starts, ends = [], []
                for name in ("published", "candidate"):
                    contact = measured[name]["contact_ms_relative_to_b"]
                    if not contact:
                        starts.append(None)
                        ends.append(None)
                    else:
                        starts.append(contact[0] * .06)
                        ends.append(contact[-1] * .06)
                changes["seal_start_delta_frames"] = None if None in starts else round(starts[1] - starts[0])
                changes["seal_end_delta_frames"] = None if None in ends else round(ends[1] - ends[0])
            records.append({"recording": row["id"], "recording_sha256": row["sha256"], "annotation_sha256": row["grid_sha256"],
                            "phone": row["phone"], "emotion": label, "window_seconds": row["window"],
                            "gaze_direction_difference": gaze, "difference": changes, "models": measured})
        print(row["id"], "completed", flush=True)
    if rp.driver_files() != before:
        raise RuntimeError("Driver changed between paired replays")
    output = {"candidate_sha256": opts.expected_sha, "published_sha256": checksum(rp.V10_PERF_ONNX),
              "driver_sha256": hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(),
              "conditions": records, "replay_fps": 60,
              "scope": "model/driver output; visual tooth exposure requires rendered image review"}
    opts.report.parent.mkdir(parents=True, exist_ok=True)
    temp = opts.report.with_suffix(".partial")
    temp.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(opts.report)
    if opts.render_job:
        opts.render_job.parent.mkdir(parents=True, exist_ok=True)
        temp = opts.render_job.with_suffix(".partial")
        temp.write_text(json.dumps({"samples": samples, "settings": {"images": images}, "clips": clips,
                        "candidate_sha256": opts.expected_sha, "driver_sha256": output["driver_sha256"]},
                        ensure_ascii=False, allow_nan=False), encoding="utf8")
        temp.replace(opts.render_job)


if __name__ == "__main__":
    main()
