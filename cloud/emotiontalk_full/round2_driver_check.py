"""Build a standalone inference directory and reproduce the published camera packets in it."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(private):
    frozen = private / "frozen-inputs"
    root = private / "replay-runtime"
    if (root / "verified.json").is_file():
        return
    hashes = json.loads((frozen / "hashes.json").read_bytes())
    for key, expected in hashes.items():
        if not key.startswith("driver/"):
            continue
        src, dest = frozen / key, root / key.removeprefix("driver/")
        if digest(src) != expected:
            raise IOError("Frozen driver source changed")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    stamp = (private / "driver.json").stat().st_mtime + 1
    manifests = {}
    inputs = ("assets", "reference", "web", ".cache/bge-small-zh", ".cache/v10-capture-affect/phonetics",
              ".cache/face_landmarker.task")
    for name in inputs:
        base = PROJECT / name
        for src in (base.rglob("*") if base.is_dir() else (base,)):
            if not src.is_file() or "__pycache__" in src.parts:
                continue
            rel = src.relative_to(PROJECT)
            if "driver/" + rel.as_posix() in hashes:
                continue
            if src.stat().st_mtime > stamp:
                raise IOError("A supplemental input changed after baseline capture: " + str(rel))
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            manifests[rel.as_posix()] = digest(dest)
    speech = PROJECT.parent / "speech-performance"
    for rel in (".runtime/sherpa_onnx", ".runtime/pypinyin", "models/asr"):
        for src in (speech / rel).rglob("*"):
            if not src.is_file() or "__pycache__" in src.parts:
                continue
            if src.stat().st_mtime > stamp:
                raise IOError("A speech alignment input changed after baseline capture")
            sub = src.relative_to(speech)
            dest = private / "speech-performance" / sub
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            manifests["../speech-performance/" + sub.as_posix()] = digest(dest)
    # These scripts operate the camera and evaluation. The frozen inference sources are untouched.
    copy = {PROJECT / "training/v10_capture_affect/native.py": root / "training/v10_capture_affect/native.py"}
    scripts = root / "cloud/emotiontalk_full"
    scripts.mkdir(parents=True, exist_ok=True)
    for name in ("round2_animated.py","round2_phonetics.py","round2_visible.py","round2_driver_check.py"):
        copy[HERE / name] = scripts / name
    for src, dest in copy.items():
        shutil.copyfile(src, dest)
    (root / "supplemental-sha256.json").write_text(json.dumps(manifests, sort_keys=True, indent=2), encoding="utf8")
    subprocess.run([sys.executable, str(scripts / "round2_driver_check.py"), str(private.parent), "--check"], cwd=root, check=True)


def check(animations):
    import torch
    import round2_animated as movies

    private = animations / "organizer"
    if movies.rp.ROOT.resolve() != PROJECT or PROJECT != private / "replay-runtime":
        raise ValueError("The comparison has not imported the standalone driver")
    torch.set_num_threads(2)
    rp = movies.rp
    fingerprint = hashlib.sha256(json.dumps(rp.driver_files(), sort_keys=True).encode()).hexdigest()
    if fingerprint != movies.load(private / "driver.json")["sha256"]:
        raise IOError("Isolated driver differs from the published release")
    voices = movies.load(animations / "voices/voices.json")["voices"]
    voice = voices[0]
    key = movies.organizer(animations, voices)
    group = [r for r in key if r["edition"] == "published" and r["voice"] == voice["source_id"]]
    engine = rp.V10PerformanceEngine(perf_onnx=rp.V10_PERF_ONNX)
    rp.serve.get_v10_engine = lambda: engine
    rp.serve.encoder = rp.serve.Semantics()
    rp.serve.director = rp.serve.ActionDirector(rp.serve.encoder)
    generated, _, _ = movies.make_job(group, voice["text"], rp.PCM(animations/"voices"/voice["file"]), rp.primary_choices())
    previous = movies.load(private / "published" / voice["source_id"] / "camera-job.json")
    if generated["settings"] != previous["settings"] or len(generated["samples"]) != len(previous["samples"]):
        raise IOError("The private driver did not reproduce the camera timeline")
    starts = {}
    max_delta = {}
    def differences(x, y):
        if isinstance(x, dict):
            if set(x) != set(y):
                raise ValueError("Enclosing packet keys differ")
            return max((differences(x[k],y[k]) for k in x), default=0.)
        if isinstance(x, list):
            if len(x) != len(y):
                raise ValueError("Enclosing packet shapes differ")
            return max((differences(m,n) for m,n in zip(x,y)), default=0.)
        if isinstance(x, (int,float)):
            return abs(x-y)
        return 0. if x == y else float("inf")
    for a, b in zip(generated["samples"], previous["samples"]):
        if a["label"] != b["label"]:
            raise ValueError("Published frame labels diverged")
        # IDs are replaced by the native recorder. The stream clock origin is the process's monotonic start.
        for packet in (a["packet"], b["packet"]):
            packet["clock"].pop("utterance_id", None)
        ident = a["label"].split("-")[0]
        origin = starts.setdefault(ident, (a["packet"]["timestamp_ms"], b["packet"]["timestamp_ms"]))
        for k in a["packet"]:
            if k == "timestamp_ms":
                delta = abs((a["packet"][k]-origin[0]) - (b["packet"][k]-origin[1]))
            else:
                delta = differences(a["packet"][k], b["packet"][k])
            max_delta[k] = max(max_delta.get(k, 0.), delta)
    movies.save(PROJECT/"replay-differences.json", max_delta)
    if any(x != 0. for k,x in max_delta.items() if k != "timestamp_ms") or max_delta["timestamp_ms"] > 1e-5:
        raise IOError("Published motion differed; inspect replay-differences.json")
    movies.save(PROJECT/"verified.json", dict(driver_sha256=fingerprint, samples=len(generated["samples"]),
                camera_frames=len(generated["settings"]["images"]), expressions=len(group), identical_pose_and_speech_clock=True,
                max_relative_stream_clock_difference_ms=max_delta["timestamp_ms"],
                supplemental_sha256=digest(PROJECT/"supplemental-sha256.json")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("animations", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    dest = args.animations.resolve()
    check(dest) if args.check else prepare(dest/"organizer")
