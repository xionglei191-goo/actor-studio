"""Make the preregistered cue-versus-published camera comparison on the reserved six voices."""

import argparse
import msvcrt
import os
from pathlib import Path
import shutil
import sys
import time

from round2_animated import save
from round2_replay_queue import PROJECT, checksum, prepare_stage, read, run, verified_records
from round3_replay import VOICES_SHA


PUBLISHED = "b0f26bd16e462aaf1e18fe8cb3d4656bc67aaafef138152aac50cca184112a4c"


def prepare_voices(exp):
    root = exp / "external"
    dest = root / "voices"
    dest.mkdir(parents=True, exist_ok=True)
    source = exp.parent / "round3/external/voices"
    if checksum(source / "voices.json") != VOICES_SHA:
        raise IOError("The reserved source manifest changed")
    voices = read(source / "voices.json")["voices"]
    for name, expected in [("voices.json", VOICES_SHA)] + [(r["file"], r["sha256"]) for r in voices]:
        if checksum(source / name) != expected:
            raise IOError("Reserved speech differs from its source")
        path = dest / name
        if not path.exists():
            tmp = path.with_suffix(".partial")
            shutil.copyfile(source / name, tmp)
            tmp.replace(path)
        if checksum(path) != expected:
            raise IOError("Round-four replay input changed")
    return root


def render(exp, *, round_number=4, expected_voices=VOICES_SHA, arm="cue", seed=8173,
           export_name="cue-export.json", prepared_root=None):
    root = prepare_voices(exp) if prepared_root is None else prepared_root
    if checksum(root / "voices/voices.json") != expected_voices:
        raise IOError("The reserved voice manifest has changed")
    (root / "organizer").mkdir(exist_ok=True)
    lock = (root / "organizer/render.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    if (root / "review-ready.json").is_file():
        return
    source = exp.parent / "round2/animated/organizer"
    stage = prepare_stage(source)
    runtime = source / "replay-runtime"
    verification = read(runtime / "verified.json")
    if not verification["identical_pose_and_speech_clock"] or not read(source / "stage-check/comparison.json")["passed"]:
        raise ValueError("The verified native driver and camera are required")
    published = runtime / "assets/v9/models/v10-dualpath-60hz.onnx"
    if checksum(published) != PUBLISHED:
        raise IOError("Control model differs from publication")
    scripts = runtime / "cloud/emotiontalk_full"
    os.environ["V10_PRIVATE_REVIEW_STAGE"] = str(stage)
    start_args = ("powershell", "-NoProfile", "-File", PROJECT / "training/v10_capture_affect/start_stage.ps1",
                  "-PreparedStage", stage, "-LowMemoryReview")
    def capture(edition, model, sha):
        run(sys.executable, "-u", scripts / "round2_animated.py", root, edition, "--model", model, "--sha256", sha)
        records = verified_records(root, edition)
        if {r["model_sha256"] for r in records} != {sha} or {r["driver_sha256"] for r in records} != {verification["driver_sha256"]}:
            raise IOError("Native movie provenance mismatch")
        return records
    def stop():
        run(sys.executable, "-m", "training.v10_capture_affect.native", "quit")
    run(*start_args)
    try:
        control = capture("published", published, PUBLISHED)
    finally:
        stop()
    candidate = exp / "candidate.onnx"
    while not candidate.is_file() or not (exp / export_name).is_file():
        time.sleep(15)
    receipt = read(exp / export_name)
    sha = receipt["export"]["onnx_sha256"]
    if (receipt["registered_arm"], receipt["seed"], checksum(candidate)) != (arm, seed, sha):
        raise IOError("Candidate differs from the preregistered checkpoint")
    # Leave time for the dedicated game to finish closing before starting the second capture.
    time.sleep(8)
    run(*start_args)
    try:
        treated = capture("candidate", candidate, sha)
        ph = exp / "phonetics"
        ph.mkdir(exist_ok=True)
        if not (ph / "replay.json").is_file() or not (ph / "render.json").is_file():
            run(sys.executable, scripts / "round2_phonetics.py", candidate, sha, ph / "replay.json", "--render-job", ph / "render.json")
        if not (ph / "visible.json").is_file():
            run(sys.executable, scripts / "round2_visible.py", ph / "render.json", ph / "visible.json")
        phonetics = read(ph / "replay.json")
        if ((phonetics["candidate_sha256"], phonetics["published_sha256"], len(phonetics["conditions"])) != (sha, PUBLISHED, 9)
                or read(ph / "visible.json")["images"] != 378):
            raise ValueError("Mandarin replay and lip checks are incomplete")
    finally:
        stop()
    rows = control + treated
    if len(rows) != 168 or len({r["anonymous"] for r in rows}) != 168:
        raise ValueError("Missing or duplicate native movies")
    save(root / "review-ready.json", dict(movies=168, recordings=12, speakers=6, fps=30, candidate_round=round_number,
         candidate_sha256=sha, control_sha256=PUBLISHED, driver_sha256=verification["driver_sha256"],
         voices_sha256=expected_voices, verified_frames=sum(r["frames"] for r in rows), finished=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    render(parser.parse_args().experiment.resolve())
