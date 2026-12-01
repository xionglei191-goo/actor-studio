"""Restore the locked project and optionally stage the source archive on Colab's local disk."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


HOME = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk")
LOCAL = Path("/content/emotiontalk-full")
BASE_SHA = "bc7449c8382a1d9c998e8c8d57c1cc1a21927ee9858da7af3ec482904de5af17"
SOURCE_SHA = "905af99e277658eedceefcf7ee283e8041ef62a0335245e140ea953fba45777e"
MANIFEST_SHA = "c690a520b2bad32399497e87a9dc842f5f0b20736b8577350026af2522e6d5ce"
RUN = HOME / "full-20261129"
ROOT = LOCAL / "project"
PYTHON = LOCAL / "env/bin/python"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_file(source, dest, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    marker = dest.with_suffix(dest.suffix + ".verified")
    if dest.is_file() and marker.is_file() and marker.read_text() == f"{expected} {dest.stat().st_size} {dest.stat().st_mtime_ns}":
        return dest
    tmp = dest.with_suffix(dest.suffix + ".partial")
    h = hashlib.sha256()
    with source.open("rb") as src, tmp.open("wb") as out:
        while chunk := src.read(8 * 2**20):
            h.update(chunk)
            out.write(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {source.name}: {h.hexdigest()}")
    tmp.replace(dest)
    marker.write_text(f"{expected} {dest.stat().st_size} {dest.stat().st_mtime_ns}")
    return dest


def setup(prepare=False):
    LOCAL.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(exist_ok=True)
    bundle = stage_file(HOME / "emotiontalk-v10-runtime.zip", LOCAL / "base.zip", BASE_SHA)
    if not (ROOT / ".base-ready").exists():
        with zipfile.ZipFile(bundle) as archive:
            archive.extractall(ROOT)
        (ROOT / ".base-ready").write_text(BASE_SHA)
    if not PYTHON.is_file():
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", str(PYTHON.parents[1])], check=True)
    deps = ["onnx==1.23.2", "onnxruntime==1.32.0", "soundfile", "imageio-ffmpeg", "scipy", "mediapipe==1.2.3"]
    ready = LOCAL / "deps-ready"
    if not ready.is_file():
        subprocess.run([sys.executable, "-m", "pip", "--python", str(PYTHON), "install", "-q", *deps], check=True)
        ready.write_text("\n".join(deps))
    if prepare:
        print("Staging the verified source from private Drive", flush=True)
        stage_file(HOME / "archives/Multimodal.tar", LOCAL / "Multimodal.tar", SOURCE_SHA)
    print("Runtime ready", os.cpu_count(), "CPU(s), available local GiB", round(shutil.disk_usage(LOCAL).free / 2**30, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    setup(parser.parse_args().prepare)
