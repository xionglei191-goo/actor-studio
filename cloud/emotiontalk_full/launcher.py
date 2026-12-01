"""Start or inspect a phase of the private EmotionTalk experiment on the selected Colab VM."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


LOCAL = Path("/content/emotiontalk-full")
RUN = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129")
PHASES = {"prepare": ("prepare.py",), "control": ("legacy.py", "fit.py"), "train": ("trainer.py",)}


def atomic(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


def alive(pid, phase):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return b"work" in args and phase.encode() in args and any(a.endswith(b"/launcher.py") for a in args)


def status(phase):
    path = LOCAL / (phase + "-worker.json")
    info = json.loads(path.read_text()) if path.is_file() else {"state": "absent"}
    info["alive"] = bool(info.get("pid") and alive(info["pid"], phase))
    for name in {"prepare": ("prepare-progress.json",), "control": ("controls/steps-pilot-8173/complete.json",),
                 "train": ("train-progress.json",)}[phase]:
        f = RUN / name
        if f.is_file():
            info["progress"] = json.loads(f.read_text())
    return info


def run(phase):
    local_code = Path(__file__).resolve().parent
    sys.path.insert(0, str(local_code))
    import bootstrap
    journal = LOCAL / (phase + "-worker.json")
    stamp = {"phase": phase, "pid": os.getpid(), "started": time.time()}
    atomic(journal, dict(stamp, state="setup"))
    try:
        bootstrap.setup(prepare=phase == "prepare")
        env = dict(os.environ, PYTHONPATH=str(bootstrap.ROOT), PYTHONUNBUFFERED="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1", TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1",
                   GLOG_minloglevel="2", TF_CPP_MIN_LOG_LEVEL="3")
        atomic(journal, dict(stamp, state="working"))
        subprocess.run([str(bootstrap.PYTHON), "-u", str(local_code / PHASES[phase][0])],
                       env=env, cwd=bootstrap.ROOT, check=True)
    except BaseException as exc:
        atomic(journal, dict(stamp, state="failed", error=str(exc), ended=time.time()))
        traceback.print_exc()
        raise
    atomic(journal, dict(stamp, state="complete", ended=time.time()))


def start(phase):
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / (phase + "-launch.lock")).open("w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        old = status(phase)
        if old["alive"] or old.get("state") == "complete":
            print(json.dumps(old))
            return
        code = LOCAL / ("code-" + phase)
        code.mkdir(exist_ok=True)
        for name in ("bootstrap.py", "launcher.py", *PHASES[phase]):
            shutil.copyfile(RUN / name, code / name)
        with (LOCAL / (phase + ".log")).open("a") as log:
            child = subprocess.Popen([sys.executable, "-u", str(code/"launcher.py"), "work", phase],
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(40):
            info = status(phase)
            if info.get("pid") == child.pid:
                print(json.dumps(info))
                return
            if child.poll() is not None:
                break
            time.sleep(.25)
        raise RuntimeError(f"Phase {phase} did not start, see {LOCAL}/{phase}.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "work"))
    parser.add_argument("phase", choices=PHASES)
    args = parser.parse_args()
    if args.action == "status":
        print(json.dumps(status(args.phase), ensure_ascii=False))
    elif args.action == "work":
        run(args.phase)
    else:
        start(args.phase)
