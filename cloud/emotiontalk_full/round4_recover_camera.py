"""Restart only the dedicated native stage and replay its one unfinished, checksummed camera job."""

import argparse
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time

from round2_replay_queue import PROJECT, checksum, prepare_stage, run


def recover(exp):
    exp = exp.resolve()
    shared = exp.parent / "round2/animated/organizer"
    stage = prepare_stage(shared)
    active_project = str((stage / "ActorStudio.uproject").resolve())
    os.environ.update(V10_PRIVATE_REVIEW_STAGE=str(stage), ET_RECOVERY_PROJECT=active_project)
    query = "@(Get-CimInstance Win32_Process -Filter \"Name='UnrealEditor.exe'\" | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($env:ET_RECOVERY_PROJECT) }).Count"
    registered = int(subprocess.check_output(["powershell", "-NoProfile", "-Command", query], text=True).strip())
    if registered:
        raise RuntimeError("The registered camera is still alive")
    organizer = (exp / "external/organizer/candidate").resolve()
    jobs = [p for p in organizer.glob("*/camera-job.json") if not (p.parent / "movies.json").is_file()]
    if len(jobs) != 1:
        raise ValueError("One unfinished registered capture is required")
    job = jobs[0].resolve()
    sha = checksum(job)
    folder = (job.parent / ("frames-" + sha[:16])).resolve()
    stamp = str(int(time.time()))
    parked = (job.parent / ("interrupted-" + sha[:16] + "-" + stamp)).resolve()
    if not (folder.is_relative_to(organizer) and parked.is_relative_to(organizer) and folder.parent == parked.parent
            and not parked.exists() and folder.is_dir() and not (folder / "result.json").is_file()):
        raise ValueError("The unfinished frame folder failed its scope check")
    lock = (exp / "camera-recovery.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    retained = len(list(folder.glob("*.png")))
    folder.rename(parked)
    folder.mkdir()
    receipt = exp / ("camera-recovery-" + stamp + ".json")
    data = dict(job_sha256=sha, previously_captured=retained, partial_folder=str(parked),
                destination=str(folder), expected=len(json.loads(job.read_bytes())["settings"]["images"]), started=time.time())
    receipt.write_text(json.dumps(data, indent=2), encoding="utf8")
    run("powershell", "-NoProfile", "-File", PROJECT / "training/v10_capture_affect/start_stage.ps1",
        "-PreparedStage", stage, "-LowMemoryReview")
    runtime = shared / "replay-runtime"
    sys.path.insert(0, str(runtime / "cloud/emotiontalk_full"))
    from round2_visible import render
    end = time.monotonic() + 230
    while True:
        try:
            render(job, folder)
            break
        except RuntimeError as err:
            if "Private Unreal instance unavailable" not in str(err) or time.monotonic() >= end:
                raise
            time.sleep(2)
    data["resubmitted"] = time.time()
    receipt.write_text(json.dumps(data, indent=2), encoding="utf8")
    print("Exact camera job resubmitted; preserved uncommitted frames", retained, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    recover(parser.parse_args().experiment)
