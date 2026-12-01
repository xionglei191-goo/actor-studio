"""Continue this private Windows replay job when the Colab evaluation has locked its candidate."""

import argparse
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WSL_PY = "/home/colab/.local/share/uv/tools/google-colab-cli/bin/python"
FIRST_SHA = "30c24430927ca3d8d3513700d1c58bfb187d06d36eea287b017ea3bedd187cde"
NEUTRAL_SHA = "396e0b4b1abd2ab7d6942ecc115286002696a2dc40f9ef12cd05996ff9e84012"


def run(*args):
    subprocess.run([str(a) for a in args], check=True, cwd=PROJECT)


def read(path):
    return json.loads(path.read_bytes())


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified_records(root, edition):
    rows = []
    for batch in sorted((root / "organizer" / edition).glob("*/movies.json")):
        rows.extend(read(batch))
    if len({r["anonymous"] for r in rows}) != 84:
        raise ValueError(f"Missing or duplicate {edition} movies")
    for record in rows:
        if checksum(root / "movies" / (record["anonymous"] + ".mp4")) != record["sha256"]:
            raise IOError("Movie checksum mismatch")
    return rows


def prepare_stage(private):
    frozen = private / "frozen-inputs"
    for relative, expected in read(frozen / "hashes.json").items():
        if checksum(frozen / relative) != expected:
            raise IOError("Frozen replay input changed: " + relative)
    # The native plugin resolves ../../web/neutral.json from the project directory.
    neutral = PROJECT / ".cache/v10-capture-affect/web/neutral.json"
    sidecar = private / "web/neutral.json"
    sidecar.parent.mkdir(exist_ok=True)
    if not sidecar.exists():
        if checksum(neutral) != NEUTRAL_SHA:
            raise IOError("The baseline neutral calibration changed")
        shutil.copyfile(neutral, sidecar)
    if checksum(sidecar) != NEUTRAL_SHA:
        raise IOError("The frozen neutral calibration changed")
    return frozen / "stage"


def stop_original():
    os.environ.pop("V10_PRIVATE_REVIEW_STAGE", None)
    original = PROJECT / ".cache/v10-capture-affect/ue/ActorStudioUE/ActorStudio.uproject"
    env = dict(os.environ, V10_ORIGINAL_REVIEW_PROJECT=str(original))
    query = ("@(Get-CimInstance Win32_Process -Filter \"Name='UnrealEditor.exe'\" | "
             "Where-Object { $_.CommandLine -and $_.CommandLine.Contains($env:V10_ORIGINAL_REVIEW_PROJECT) }).Count")
    def running():
        return int(subprocess.check_output(["powershell", "-NoProfile", "-Command", query], env=env).strip())
    if running():
        run(sys.executable, "-m", "training.v10_capture_affect.native", "quit")
        until = time.monotonic() + 60
        while running():
            if time.monotonic() > until:
                raise TimeoutError("The baseline private renderer has not closed")
            time.sleep(2)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("experiment", type=Path)
    exp = args.parse_args().experiment.resolve()
    root = exp / "animated"
    private = root / "organizer"
    lock = (private / "queue.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    complete = root / "review-ready.json"
    if complete.is_file():
        return
    while len(list((private / "published").glob("*/movies.json"))) < 12:
        time.sleep(20)
    prior = verified_records(root, "published")
    frozen_stage = prepare_stage(private)
    stop_original()
    receipt = exp / "evaluation.json"
    if not receipt.is_file():
        print("84 original movies verified; waiting for model selection", flush=True)
        while not receipt.is_file():
            time.sleep(25)
    result = read(receipt)
    if len(result["trials"]) != 3:
        raise ValueError("Incomplete three-seed receipt")
    promote = result["advance_to_blind_review"]
    phonetics = exp / "phonetics"
    if promote:
        wsl_script = "/mnt/" + HERE.drive[0].lower() + HERE.as_posix()[2:] + "/round2_watch.py"
        for attempt in range(5):
            try:
                run("wsl", "-d", "Colab-Ubuntu", "-u", "colab", "--", WSL_PY, wsl_script, "--fetch-selected-model")
                break
            except subprocess.CalledProcessError:
                if attempt == 4:
                    raise
                time.sleep(10)
        model = phonetics / "second-round.onnx"
        sha = result["export"]["onnx_sha256"]
    else:
        model, sha = phonetics / "first-round.onnx", FIRST_SHA
    if checksum(model) != sha:
        raise IOError("Offline review candidate failed checksum verification")
    runtime = private / "replay-runtime"
    provenance = read(runtime / "verified.json")
    if not provenance["identical_pose_and_speech_clock"] or not read(private / "stage-check/comparison.json")["passed"]:
        raise ValueError("Frozen camera and speech driver verification is incomplete")
    frozen_tools = runtime / "cloud/emotiontalk_full"
    os.environ["V10_PRIVATE_REVIEW_STAGE"] = str(frozen_stage)
    run("powershell", "-NoProfile", "-File", PROJECT / "training/v10_capture_affect/start_stage.ps1",
        "-PreparedStage", frozen_stage, "-LowMemoryReview")
    if promote:
        job = phonetics / "second-render.json"
        run(sys.executable, frozen_tools / "round2_phonetics.py", model, sha, phonetics / "second-round.json", "--render-job", job)
    run(sys.executable, "-u", frozen_tools / "round2_animated.py", root, "candidate", "--model", model, "--sha256", sha)
    new = verified_records(root, "candidate")
    if promote:
        run(sys.executable, frozen_tools / "round2_visible.py", job, phonetics / "second-visible.json")
    if len({r["anonymous"] for r in prior + new}) != 168:
        raise ValueError("The review requires 168 unique movies")
    if {r["driver_sha256"] for r in prior} != {r["driver_sha256"] for r in new}:
        raise ValueError("Driver mismatch between editions")
    temp = complete.with_suffix(".partial")
    temp.write_text(json.dumps(dict(movies=168, speakers=6, recordings=12, fps=30, verified_frames=sum(r["frames"] for r in prior+new),
                                    candidate_round=2 if promote else 1, finished=time.time())), encoding="utf8")
    temp.replace(complete)
    run(sys.executable, "-m", "training.v10_capture_affect.native", "quit")
    print("All 168 paired movies encoded and verified", flush=True)


if __name__ == "__main__":
    main()
