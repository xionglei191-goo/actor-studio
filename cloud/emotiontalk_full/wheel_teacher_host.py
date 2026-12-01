"""Prepare and run the registered 72-take teacher panel on an existing Colab VM."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile


RUN = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129")
STORE = RUN / "wheel72"
LOCAL = Path("/content/wheel72-host")
DEPENDENCIES = "af9f3b2a81ef5c5b53f4ec8217e6fedbc461767d4d531ed1957fdbfa50730201"


def progress(stage, count=0, **fields):
    file = STORE / "progress.json"
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(stage=stage, completed=count, total=72, utc=time.time(), **fields),
                              ensure_ascii=False), encoding="utf-8")
    tmp.replace(file)


def extract(path, target, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {path.name}")
    with zipfile.ZipFile(path) as archive:
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in archive.namelist()):
            raise ValueError("Invalid archived path")
        archive.extractall(target)


def worker():
    LOCAL.mkdir(exist_ok=True)
    with (LOCAL / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The panel is already running.")
            return
        if (STORE / "teacher-ready.json").exists():
            print("The registered panel has already been archived.")
            return
        try:
            root = LOCAL / "code"
            count = len(list((STORE / "trajectories").glob("*.json")))
            progress("准备 H3 生成环境与权重", count)
            extract(RUN / "round8" / ("r8-" + DEPENDENCIES[:16] + ".zip"), root, DEPENDENCIES)
            sys.path.insert(0, str(root))
            from h3 import affect_colab as setup
            setup.STORE = STORE
            setup.LOCAL.mkdir(exist_ok=True)
            manifest = json.loads((root / "source-manifest.json").read_bytes())
            with ThreadPoolExecutor(max_workers=2) as pool:
                packages = pool.submit(setup.prepare_python, manifest)
                weights = pool.submit(setup.prepare_weights, manifest)
                packages.result()
                weights.result()
            setup.start_server()
            progress("H3 已就绪，读取预先登记的 72 段指令", count)
            package = STORE / "wheel72-panel.zip"
            sha = STORE / "wheel72-panel.sha256"
            while not sha.is_file():
                time.sleep(3)
            extract(package, root, sha.read_text().strip())
            subprocess.run([str(setup.PY), "-m", "h3.wheel_teacher"], cwd=root,
                           env=dict(os.environ, PYTHONPATH=str(root), PYTHONUNBUFFERED="1"), check=True)
        except Exception as error:
            count = len(list((STORE / "trajectories").glob("*.json")))
            prior = json.loads((STORE / "progress.json").read_bytes())
            progress("工作进程中断", count, detail=prior.get("detail") or str(error)[-400:], terminal=True)
            raise


def launch():
    if not (RUN / "round8").is_dir():
        raise OSError("Mount the existing private project Drive in this notebook")
    STORE.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    target = STORE / "wheel_teacher_host.py"
    candidate = Path("/content/wheel_teacher_host.py")
    if candidate.is_file():
        shutil.copyfile(candidate, target)
    with (STORE / "worker.log").open("a") as log:
        proc = subprocess.Popen([sys.executable, "-u", str(target), "--worker"], cwd=LOCAL,
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    print("Wheel teacher worker", proc.pid, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        launch()
