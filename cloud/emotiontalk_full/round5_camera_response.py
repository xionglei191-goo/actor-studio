"""Measure how final rig controls change visible facial geometry on the four fitting voices."""

import json
import os
from pathlib import Path
import random
import sys

import cv2
import numpy as np

from round5_calibration import DRIVER, GROUPS, MANIFEST, PUBLISHED, Driver, save, sha


TARGETS = {"anger": ("browDown", "eyeSquint"), "sadness": ("browInnerUp", "mouthFrown")}
CONDITIONS = ("baseline", "repeat", "first", "second", "both")


def prepare(root, job):
    voices = root / "driver-calibration/voices"
    if sha(voices / "voices.json") != MANIFEST:
        raise ValueError("Calibration voice manifest changed")
    fit = [v for v in json.loads((voices / "voices.json").read_bytes())["voices"] if v["role"] == "fit"]
    if len({v["speaker"] for v in fit}) != len(fit) or len(fit) != 4:
        raise ValueError("Invalid fitting cohort")
    runner = Driver(root, None)
    if sha(runner.model) != PUBLISHED:
        raise ValueError("Published model changed")
    rp = runner.rp
    rng = random.Random(8175)
    samples, images, design = [], [], []
    for voice in fit:
        path = voices / voice["file"]
        if sha(path) != voice["sha256"]:
            raise ValueError("Calibration voice changed")
        wav = rp.PCM(path)
        width = wav.rate // 30
        chunks = wav.pcm[:len(wav.pcm) // width * width].reshape(-1, width)
        voiced = np.flatnonzero(np.sqrt(np.mean(chunks ** 2, axis=1)) > .01)
        times = voiced[np.rint(np.quantile(np.arange(len(voiced)), [.1, .3, .5, .7, .9])).astype(int)] / 30
        if len(set(times)) != 5:
            raise ValueError("Too few different voiced times")
        for emotion, groups in TARGETS.items():
            rp.serve.voice = wav
            clock, poses = rp.performance(rp.serve.V10_MODEL_NAME, voice["text"], runner.choices[emotion]["affect"], wav)
            indices = np.rint((times - clock[0]) * 60).astype(int)
            if not np.allclose(clock[indices], times, atol=1e-6):
                raise ValueError("Voiced samples and pose clocks differ")
            for step, (at, pose_index) in enumerate(zip(times, indices)):
                original = poses[pose_index]
                base = np.asarray(original["l2_face"], dtype=float)
                order = list(CONDITIONS)
                rng.shuffle(order)
                for condition in order:
                    changed = base.copy()
                    delta = {}
                    for group, flag in zip(groups, ("first", "second")):
                        cols = runner.columns[GROUPS.index(group)]
                        if condition in (flag, "both"):
                            changed[cols] = np.minimum(1.0, base[cols] + .10)
                        delta[group] = float((changed[cols] - base[cols]).mean())
                    packet = dict(original, l2_face=changed.tolist())
                    name = f"{voice['source_id']}-{emotion}-{step}-{condition}"
                    # Settle the same static pose for twelve game ticks before each exposure.
                    for i in range(12):
                        samples.append(dict(label=f"{name}-warm-{i}", packet=packet))
                    samples.append(dict(label=name, packet=packet))
                    images.append(name)
                    design.append(dict(image=name, speaker=voice["speaker"], emotion=emotion, step=step,
                                       seconds=float(at), condition=condition, applied=delta))
    if len(images) != len(set(images)) or len(images) != 200:
        raise ValueError("Incomplete camera probe")
    from round2_animated import save as compact
    compact(job, dict(samples=samples, settings=dict(images=images, wait_for_active_capture=True,
                 preset="portrait-800x560-noraytracing"), design=design, model=PUBLISHED, driver=DRIVER,
                 voices=MANIFEST, protocol=sha(Path(__file__))))


def main(root):
    folder = root / "camera-response"
    folder.mkdir(exist_ok=True)
    job = folder / "capture.json"
    if not job.exists():
        prepare(root, job)
    spec = json.loads(job.read_bytes())
    if (spec["model"], spec["driver"], spec["voices"], spec["protocol"]) != (PUBLISHED, DRIVER, MANIFEST, sha(Path(__file__))):
        raise ValueError("Cached camera job belongs to another configuration")
    from round2_animated import wait_capture
    from round2_replay_queue import PROJECT, prepare_stage, run
    from round2_visible import detector
    from round5_geometry import NAMES, measure
    frames = folder / ("frames-" + sha(job)[:16])
    stage = prepare_stage(root.parent / "round2/animated/organizer")
    if not (frames / "result.json").exists():
        os.environ["V10_PRIVATE_REVIEW_STAGE"] = str(stage)
        run("powershell", "-NoProfile", "-File", PROJECT / "training/v10_capture_affect/start_stage.ps1",
            "-PreparedStage", stage, "-LowMemoryReview")
        try:
            wait_capture(job, frames, len(spec["design"]))
        finally:
            run(sys.executable, "-m", "training.v10_capture_affect.native", "quit")
    receipt = json.loads((frames / "result.json").read_bytes())
    if receipt["error"] or {r["label"] for r in receipt["rows"]} != set(spec["settings"]["images"]):
        raise ValueError("Camera returned incomplete records")
    values = {}
    with detector(PROJECT / ".cache/face_landmarker.task") as tracker:
        for row in spec["design"]:
            pixels = cv2.imread(str(frames / (row["image"] + ".png")))
            if pixels is None or pixels.shape != (560, 800, 3):
                raise ValueError("Missing 800x560 native frame")
            geo = measure(pixels, tracker)
            if not np.isfinite(geo).all():
                raise ValueError("Missing visible landmarks")
            row["geometry"] = geo.tolist()
            key = (row["speaker"], row["emotion"], row["step"])
            values.setdefault(key, {})[row["condition"]] = geo
    if len(values) != 40 or any(set(v) != set(CONDITIONS) for v in values.values()):
        raise ValueError("Missing matched poses")
    summary = {}
    for emotion in TARGETS:
        summary[emotion] = {}
        for condition in CONDITIONS[1:]:
            signed = {k: v[condition] - v["baseline"] for k, v in values.items() if k[1] == emotion}
            summary[emotion][condition] = dict(mean=np.mean(list(signed.values()), axis=0).tolist(),
                mean_absolute=np.mean(np.abs(list(signed.values())), axis=0).tolist(),
                by_speaker={s: np.mean([d for k, d in signed.items() if k[0] == s], axis=0).tolist()
                            for s in sorted({k[0] for k in signed})})
    save(root / "camera-response.json", dict(scope="exploratory; four calibration-fitting voices; static held poses",
        model=PUBLISHED, driver=DRIVER, voices=MANIFEST, job_sha256=sha(job), protocol_sha256=sha(Path(__file__)),
        camera=receipt["camera"], images=receipt["images"], targets=TARGETS, cues=NAMES,
        dose=.10, units="fraction of interocular distance", results=summary, observations=spec["design"]))
    print("Measured matched camera response on", receipt["images"], "native images", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
