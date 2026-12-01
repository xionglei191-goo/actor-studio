"""Render a qualified third-round candidate and its paired second-round control on new speakers."""

import argparse
import msvcrt
import os
from pathlib import Path
import sys
import time

from round2_animated import save
from round2_replay_queue import FIRST_SHA, PROJECT, checksum, prepare_stage, read, run, verified_records


VOICES_SHA = "578ce47f270da91b03871182069529641dca2e4ef6e3e3041ed79cd86c250a6e"


def render(experiment):
    previous = experiment.parent / "round2"
    root = experiment / "external"
    selection = read(experiment / "result.json")
    if not selection["selected"]:
        print("Neither experiment qualified for independent animation review.", flush=True)
        return
    if selection["selected"] not in selection["passing"] or len(selection["evaluations"][selection["selected"]]) != 3:
        raise ValueError("A verified three-seed decision is required")
    source = previous / "animated/organizer"
    runtime = source / "replay-runtime"
    provenance = read(runtime / "verified.json")
    if not provenance["identical_pose_and_speech_clock"] or not read(source / "stage-check/comparison.json")["passed"]:
        raise ValueError("The paired speech driver and camera have not been verified")
    frozen = prepare_stage(source)
    if checksum(root / "voices/voices.json") != VOICES_SHA:
        raise IOError("The new speaker cohort differs from the preselected manifest")
    controls = read(previous / "evaluation.json")
    contrast = controls["advance_to_blind_review"]
    if (selection["baseline"] == "contrast") != contrast:
        raise ValueError("The proposed comparator differs from the training decision")
    control = previous / ("phonetics/second-round.onnx" if contrast else "phonetics/first-round.onnx")
    control_sha = controls["export"]["onnx_sha256"] if contrast else FIRST_SHA
    candidate = experiment / "candidate.onnx"
    candidate_sha = selection["export"]["onnx_sha256"]
    if checksum(candidate) != candidate_sha or checksum(control) != control_sha:
        raise IOError("Local replay models differ from the verified exports")
    work = root / "organizer"
    work.mkdir(exist_ok=True)
    with (work / "render.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        ready = root / "review-ready.json"
        if ready.is_file():
            stored = read(ready)
            if (stored["control_sha256"], stored["candidate_sha256"]) != (control_sha, candidate_sha):
                raise IOError("The existing holdout was rendered with different models")
            return
        os.environ["V10_PRIVATE_REVIEW_STAGE"] = str(frozen)
        scripts = runtime / "cloud/emotiontalk_full"
        phonetics = experiment / "phonetics"
        phonetics.mkdir(exist_ok=True)
        job = phonetics / "render.json"
        run("powershell", "-NoProfile", "-File", PROJECT / "training/v10_capture_affect/start_stage.ps1",
            "-PreparedStage", frozen, "-LowMemoryReview")
        try:
            for label, model, digest in (("published", control, control_sha), ("candidate", candidate, candidate_sha)):
                run(sys.executable, "-u", scripts / "round2_animated.py", root, label, "--model", model, "--sha256", digest)
            run(sys.executable, scripts / "round2_phonetics.py", candidate, candidate_sha, phonetics / "replay.json", "--render-job", job)
            run(sys.executable, scripts / "round2_visible.py", job, phonetics / "visible.json")
            rows = verified_records(root, "published") + verified_records(root, "candidate")
            if len(rows) != 168 or len({r["anonymous"] for r in rows}) != 168 or {r["driver_sha256"] for r in rows} != {provenance["driver_sha256"]}:
                raise ValueError("Incomplete or inconsistent paired holdout")
            if len(read(phonetics / "replay.json")["conditions"]) != 9 or read(phonetics / "visible.json")["images"] != 378:
                raise ValueError("Incomplete Mandarin phonetic checks")
            save(ready, dict(movies=len(rows), recordings=12, speakers=6, fps=30, candidate_round=3, verified_frames=sum(r["frames"] for r in rows),
                             control_sha256=control_sha, candidate_sha256=candidate_sha, voices_sha256=VOICES_SHA, finished=time.time()))
        finally:
            run(sys.executable, "-m", "training.v10_capture_affect.native", "quit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="Local round3 directory with its verified result and candidate")
    render(parser.parse_args().experiment.resolve())
