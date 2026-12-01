"""Render and verify anonymous paired speech animations on the isolated Unreal stage."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from round2_visible import render

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from training.v10_capture_affect import replay as rp


LABELS = ("neutral", "joy", "anger", "sadness", "surprise", "fear", "disgust")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def organizer(root, voices):
    path = root / "organizer/key.json"
    if not path.is_file():
        rows = [dict(voice=v["source_id"], edition=e, emotion=label) for v in voices
                for e in ("published", "candidate") for label in LABELS]
        secrets.SystemRandom().shuffle(rows)
        for idx, row in enumerate(rows, 1):
            row["anonymous"] = f"A{idx:03d}"
        save(path, rows)
    rows = load(path)
    expected = {(v["source_id"], model, label) for v in voices for model in ("published", "candidate") for label in LABELS}
    actual = {(r["voice"], r["edition"], r["emotion"]) for r in rows}
    if expected != actual or len({r["anonymous"] for r in rows}) != len(expected):
        raise ValueError("Organizing key differs from the matched design")
    return rows


def validate_movie(path, frames):
    cap = cv2.VideoCapture(str(path))
    previous, changes = None, []
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape != (560, 800, 3):
            raise ValueError("Unexpected camera resolution")
        thumb = cv2.resize(frame, (160, 112)).astype("f")
        if previous is not None:
            changes.append(float(np.abs(thumb - previous).mean()))
        previous = thumb
        count += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if count != frames or abs(fps - 30) > .01 or max(changes, default=0.) < .02:
        raise ValueError(f"Animation decoded {count}/{frames} frames, fps={fps}, max change={max(changes, default=0.)}")
    return float(np.mean(changes))


def make_job(items, text, wav, choices):
    level = np.flatnonzero(np.abs(wav.pcm) > .015)
    if len(level) == 0:
        raise ValueError("Silent external recording")
    first = max(0, int(np.floor((level[0] / wav.rate - .12) * 30)))
    end = min(int(np.floor(len(wav.pcm) * 30 / wav.rate)), int(np.ceil((level[-1] / wav.rate + .15) * 30)))
    timeline = np.arange(first, end) / 30
    samples, images = [], []
    for item in items:
        ident = item["anonymous"]
        rp.serve.voice = wav
        times, poses = rp.performance(rp.serve.V10_MODEL_NAME, text, choices[item["emotion"]]["affect"], wav)
        indices = np.rint((timeline - times[0]) * 60).astype(int)
        if not np.allclose(times[indices], timeline, atol=1e-5):
            raise ValueError("Replay clock drift")
        for i in range(12):
            samples.append(dict(label=f"{ident}-warm-{i}", packet=poses[indices[0]]))
        for i, ix in enumerate(indices):
            name = f"{ident}-{i:04d}"
            images.append(name)
            samples.append(dict(label=name, packet=poses[ix]))
    return dict(samples=samples, settings=dict(images=images, wait_for_active_capture=True,
                                               preset="portrait-800x560-noraytracing")), first / 30, len(timeline)


def match_recording_clock(root, voice, items, key, spec):
    baseline = load(root / "organizer/published" / voice / "camera-job.json")
    originals = {r["emotion"]: r["anonymous"] for r in key if r["edition"] == "published" and r["voice"] == voice}
    partner = {r["anonymous"]: originals[r["emotion"]] for r in items}
    reference = {r["label"]: r["packet"] for r in baseline["samples"]}
    if len(reference) != len(spec["samples"]):
        raise ValueError("A paired recording differs in duration")
    for row in spec["samples"]:
        ident, suffix = row["label"].split("-", 1)
        source = reference[partner[ident] + "-" + suffix]
        packet = row["packet"]
        if packet["seq"] != source["seq"] or packet["clock"]["sample_index"] != source["clock"]["sample_index"]:
            raise ValueError("Paired speech sample clocks differ")
        # Both private camera runs receive the very same clock origin and utterance ID.
        packet["timestamp_ms"] = source["timestamp_ms"]
        packet["clock"]["utterance_id"] = source["clock"]["utterance_id"]


def wait_capture(job, dest, expected):
    record = dest / "result.json"
    if not record.is_file():
        startup_deadline = time.monotonic() + 300
        while True:
            try:
                render(job, dest)
                break
            except RuntimeError as exc:
                if str(exc) != "Private Unreal instance unavailable" or time.monotonic() >= startup_deadline:
                    raise
                time.sleep(4)
        last_frame = time.monotonic()
        count = -1
        while not record.is_file():
            marker = dest / "count.txt"
            frame = marker.stat().st_mtime_ns if marker.is_file() else 0
            if frame != count:
                last_frame, count = time.monotonic(), frame
            if time.monotonic() - last_frame > 600:
                raise TimeoutError("Private camera stalled")
            time.sleep(2)
    for _ in range(4):
        try:
            result = load(record)
            break
        except json.JSONDecodeError:
            time.sleep(.3)
    else:
        raise ValueError("Incomplete camera receipt")
    if result["error"] or result["images"] != expected:
        raise RuntimeError(result["error"] or f"Camera returned {result['images']}/{expected} frames")
    return result["camera"]


def encode(root, folder, items, wavpath, start, n, camera, identity):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    summaries = []
    for item in items:
        ident = item["anonymous"]
        target = root / "movies" / (ident + ".mp4")
        temp = target.with_suffix(".partial.mp4")
        subprocess.run([ff, "-v", "error", "-y", "-framerate", "30", "-i", str(folder / (ident + "-%04d.png")),
                        "-ss", f"{start:.9f}", "-i", str(wavpath), "-map", "0:v:0", "-map", "1:a:0",
                        "-t", f"{n / 30:.9f}", "-c:v", "libx264", "-crf", "18", "-threads", "2",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "80k", "-movflags", "+faststart",
                        str(temp)], check=True)
        motion = validate_movie(temp, n)
        decoded = subprocess.check_output([ff, "-v", "error", "-i", str(temp), "-map", "0:a:0", "-f", "s16le",
                                           "-ac", "1", "-ar", "16000", "-"])
        pcm = np.frombuffer(decoded, dtype="<i2")
        if abs(len(pcm) / 16000 - n / 30) > .09 or np.max(np.abs(pcm.astype(float))) < 250:
            raise ValueError("Encoded speech duration or amplitude failed")
        temp.replace(target)
        summaries.append(dict(anonymous=ident, sha256=digest(target), frames=n, fps=30, camera=camera,
                              mean_pixel_motion=motion, decoded_audio_s=len(pcm) / 16000, **identity))
    return summaries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("edition", choices=("published", "candidate"))
    ap.add_argument("--model", type=Path)
    ap.add_argument("--sha256")
    args = ap.parse_args()
    root = args.root.resolve()
    (root / "movies").mkdir(parents=True, exist_ok=True)
    voices = load(root / "voices/voices.json")["voices"]
    if len(voices) != 12 or set(Counter(v["speaker"] for v in voices).values()) != {2}:
        raise ValueError("Expected two recordings each from six speakers")
    key = organizer(root, voices)
    model = (args.model or rp.V10_PERF_ONNX).resolve()
    model_sha = digest(model)
    if args.edition == "candidate" and not args.sha256 or args.sha256 and model_sha != args.sha256:
        raise ValueError("Candidate requires its verified digest")
    driver_sha = hashlib.sha256(json.dumps(rp.driver_files(), sort_keys=True).encode()).hexdigest()
    stamp = root / "organizer/driver.json"
    if stamp.exists() and load(stamp)["sha256"] != driver_sha:
        raise ValueError("The shared driver changed between review editions")
    save(stamp, {"sha256": driver_sha})
    torch.set_num_threads(2)
    engine = rp.V10PerformanceEngine(perf_onnx=model)
    rp.serve.get_v10_engine = lambda: engine
    rp.serve.encoder = rp.serve.Semantics()
    rp.serve.director = rp.serve.ActionDirector(rp.serve.encoder)
    choices = rp.primary_choices()
    for idx, voice in enumerate(voices, 1):
        work = root / "organizer" / args.edition / voice["source_id"]
        batch = work / "movies.json"
        identity = dict(model_sha256=model_sha, driver_sha256=driver_sha, recording_sha256=voice["sha256"])
        items = [r for r in key if r["edition"] == args.edition and r["voice"] == voice["source_id"]]
        if batch.exists():
            records = load(batch)
            if len(records) != 7 or any(any(r[k] != v for k, v in identity.items()) or
                                       digest(root / "movies" / (r["anonymous"] + ".mp4")) != r["sha256"] for r in records):
                raise ValueError("Existing review movies failed identity checks")
            continue
        wavpath = root / "voices" / voice["file"]
        if digest(wavpath) != voice["sha256"]:
            raise ValueError("External evaluation audio changed")
        spec, start, n = make_job(items, voice["text"], rp.PCM(wavpath), choices)
        if args.edition == "candidate":
            match_recording_clock(root, voice["source_id"], items, key, spec)
        job = work / "camera-job.json"
        save(job, spec)
        folder = work / ("frames-" + digest(job)[:16])
        camera = wait_capture(job, folder, len(spec["settings"]["images"]))
        save(batch, encode(root, folder, items, wavpath, start, n, camera, identity))
        print(args.edition, idx * 7, "/84 clips encoded and decoded", flush=True)
    if hashlib.sha256(json.dumps(rp.driver_files(), sort_keys=True).encode()).hexdigest() != driver_sha:
        raise ValueError("The shared driver changed during capture")
    print(args.edition, "complete", flush=True)


if __name__ == "__main__":
    main()
