"""Idempotently inspect or resume the three workers on the existing user-assigned Colab."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def inspect_or_start():
    root = Path("/content/emotiontalk-full")
    drive = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129")
    stage = drive / "round2-contrast"
    code = root / "code-l4-validation"
    local = root / "round2"
    if not (drive / "prepared.json").is_file():
        raise RuntimeError("The experiment's private Drive is not mounted")
    code.mkdir(parents=True, exist_ok=True)
    local.mkdir(exist_ok=True)
    hashes = json.loads(os.environ["ET_ROUND2_HASHES"])
    start = os.environ.get("ET_ROUND2_START") == "1"
    lock = (local / "dispatch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)

    def stage_code(name, directory):
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]:
            return path
        raw = (drive / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[name]:
            raise IOError("Experiment source digest mismatch: " + name)
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(raw)
        tmp.replace(path)
        return path

    def worker(tag, script, interpreter, done, logfile):
        pidfile = local / (tag + ".pid")
        log = local / logfile
        pid = pidfile.read_text().strip() if pidfile.exists() else ""
        proc = Path("/proc") / pid / "cmdline" if pid.isdecimal() else None
        live = proc is not None and proc.exists() and str(script).encode() in proc.read_bytes()
        result = {"complete": done.is_file(), "live": live, "pid": int(pid) if pid else None}
        if not result["complete"] and not live:
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 550))
                    result["last_log"] = stream.read().decode(errors="replace").strip()
            if start:
                with log.open("a") as output:
                    p = subprocess.Popen([str(interpreter), "-u", str(script)], cwd=code,
                                env=dict(os.environ, PYTHONPATH=str(code), OMP_NUM_THREADS="2"),
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                pidfile.write_text(str(p.pid))
                result.update(started=True, pid=p.pid)
        return result

    base = stage_code("bootstrap.py", code)
    for name in ("trainer.py", "prepare.py"):
        stage_code(name, code)
    python = root / "env/bin/python"
    if not python.is_file() or not (root / "deps-ready").is_file():
        return {"setup": worker("setup", base, sys.executable, root / "deps-ready", "setup.log")}
    result = {}
    for tag, name, done, log in (
        ("train", "round2_contrast.py", stage / "trained.json", "worker.log"),
        ("eval", "round2_evaluate.py", stage / "evaluation.json", "evaluation.log"),
        ("audit", "round2_audit.py", stage / "label-audit/ready.json", "audit.log"),
    ):
        if tag == "audit" and not (root / "full.csv").is_file():
            result[tag] = {"waiting_for_training_manifest": True}
            continue
        result[tag] = worker(tag, stage_code(name, local), python, done, log)
    sample = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used",
                             "--format=csv,noheader"], capture_output=True, text=True, timeout=10, check=True)
    result["gpu"] = sample.stdout.strip()
    return result


print("ROUND2_REMOTE=" + json.dumps(inspect_or_start()), flush=True)
