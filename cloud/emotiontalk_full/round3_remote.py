"""Check the private audiovisual worker and start the third-round trainer after its closure receipt."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def probe():
    base = Path("/content/emotiontalk-full")
    drive = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129")
    if not (drive / "prepared.json").is_file():
        raise IOError("The experiment Drive is unavailable")
    stage2, stage3 = drive / "round2-contrast", drive / "round3-supervised"
    code, av = base / "code-round3", Path("/content/emotiontalk-av-review")
    local = base / "round3"
    local.mkdir(parents=True, exist_ok=True)
    lock = (local / "dispatch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    expected = json.loads(os.environ["ET_NEXT_HASHES"])
    def stage(name, directory):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected[name]:
            return path
        raw = (drive / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected[name]:
            raise IOError("Private Drive program checksum mismatch: " + name)
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(raw)
        tmp.replace(path)
        return path
    def worker(script, python, folder, enabled, complete, cpu_only=False):
        pidfile = folder / "worker.pid"
        pid = pidfile.read_text().strip() if pidfile.is_file() else ""
        proc = Path("/proc") / pid / "cmdline" if pid.isdecimal() else None
        live = bool(proc and proc.is_file() and str(script).encode() in proc.read_bytes())
        logfile = folder / "worker.log"
        state = dict(live=live, complete=complete, enabled=enabled, pid=pid)
        if not complete and not live and enabled:
            if logfile.is_file():
                with logfile.open("rb") as f:
                    f.seek(max(0, logfile.stat().st_size - 1200))
                    state["last_log"] = f.read().decode(errors="replace")[-750:]
            environment = dict(os.environ, OMP_NUM_THREADS="2", PYTHONPATH=str(script.parent))
            if cpu_only:
                # This NumPy dispatch reproduces all 67 archived audio features exactly on the 13 original controls.
                environment.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NPY_DISABLE_CPU_FEATURES="X86_V4")
            with logfile.open("a") as log:
                job = subprocess.Popen([str(python), "-u", str(script)], cwd=script.parent,
                        env=environment,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            pidfile.write_text(str(job.pid))
            state.update(started=True, pid=job.pid)
        return state
    for name in ("bootstrap.py", "prepare.py", "trainer.py", "round2_contrast.py", "round2_evaluate.py", "round3_supervised.py"):
        stage(name, code)
    for name in ("round2_audiovisual.py", "round2_audio_worker.py"):
        stage(name, av)
    out = {}
    calibrated_material = (av / "model-ready.json").is_file() and (av / "controls-key.json").is_file()
    completed_audio = (stage2 / "audio-review/scores.json").is_file()
    votes = av / "animation-votes"
    durable_votes = stage2 / "audio-review/vote-checkpoints"
    if calibrated_material and not completed_audio:
        for path, target in ((votes, durable_votes), (av / "syncnet/movies-results", stage2 / "audio-review/clock-checkpoints")):
            if path.parent.is_dir() and not path.exists() and not path.is_symlink():
                target.mkdir(parents=True, exist_ok=True)
                path.symlink_to(target, target_is_directory=True)
    out["audio"] = worker(av / "round2_audio_worker.py", sys.executable, av, calibrated_material, completed_audio)
    clock_votes = av / "syncnet/movies-results"
    out["audio"].update(calibration_votes=len(list((av / "calibration-votes").glob("C[0-9][0-9][0-9].json"))),
                        animated_votes=len(list(votes.glob("A[0-9][0-9][0-9].json"))),
                        timing_votes=len(list(clock_votes.glob("A[0-9][0-9][0-9].json"))),
                        timing_complete=(stage2 / "audio-review/sync-movies.json").is_file(),
                        individual_votes_in_drive=votes.is_symlink() and votes.resolve() == durable_votes.resolve())
    out["training"] = worker(code / "round3_supervised.py", base / "env/bin/python", local,
                             (stage2 / "batch-complete.json").is_file(), (stage3 / "result.json").is_file())
    if (stage2 / "batch-complete.json").is_file():
        # This data audit reads original training clips and has its own cache and result.
        expected.update({"round3_short_clips.py":"7c77e91b31a05b928e07673c2814b3d2c432253a7fe4801b6d3bfe26ac5bfd14",
                         "short-window-audit.patch":"4e7afa9af42099ba549fb2a754201168bdca3d508ee3e3c92f3ee22644ff7ff5"})
        try:
            for name in ("round3_short_clips.py", "short-window-audit.patch"):
                stage(name, code)
            audit = local / "short-window-audit"
            audit.mkdir(exist_ok=True)
            out["short_clip_audit"] = worker(code / "round3_short_clips.py", base / "env/bin/python", audit, True,
                                            (stage3 / "short-window-audit/result.json").is_file(), cpu_only=True)
        except OSError as exc:
            out["short_clip_audit"] = {"error":str(exc)}
    out["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"], text=True).strip()
    return out


print("NEXT_REVIEW=" + json.dumps(probe()), flush=True)
