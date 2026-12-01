"""Run the registered teacher on the connected Colab GPU and save each finished take."""

import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import requests

from h3.affect_pilot import ROOT, WORKFLOW, checkpointed_take, read, register, save, sha


STORE = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round8")
LOCAL = Path("/content/h3-affect-runtime")
COMFY = LOCAL / "ComfyUI"
PY = LOCAL / "env/bin/python"
HTTP = "http://127.0.0.1:8216"
ASR_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
ASR_REV = "2365baeacb507f821a0c8120fcee3d484dba7a07"


def status(stage, **details):
    receipt = {"stage": stage, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **details}
    save(STORE / "status.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def fetch_code(spec, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").is_dir():
        subprocess.run(["git", "init", "-q", str(dest)], check=True)
    actual = subprocess.run(["git", "-C", str(dest), "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    if actual.stdout.strip() != spec["commit"]:
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth=1", spec["url"], spec["commit"]], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--detach", spec["commit"]], check=True)


def prepare_python(manifest):
    fetch_code(manifest["software"]["ComfyUI"], COMFY)
    fetch_code(manifest["software"]["H3 Turbo node"], COMFY / "custom_nodes/ComfyUI-MiniMax-H3-Turbo")
    feature_node = COMFY / "custom_nodes/actor_features"
    if not feature_node.exists():
        feature_node.symlink_to(ROOT / "h3/nodes/actor_features", target_is_directory=True)
    if not PY.exists():
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", str(PY.parents[1])], check=True)
    subprocess.run([sys.executable, "-m", "pip", "--python", str(PY), "install", "--disable-pip-version-check",
                    "-r", str(COMFY / "requirements.txt"), "sherpa-onnx", "mediapipe==1.2.3", "soundfile"], check=True)


def model_path(name):
    if name.endswith(".task"):
        return ROOT / ".cache" / name
    if "/" not in name:
        name = "loras/" + name
    return LOCAL / "weights" / name


def prepare_weights(manifest):
    from colab_support.download import download
    assets = [r for r in manifest["source_files"] if "minimax_h3" in r["name"].lower()
              or r["name"] in ("face_landmarker.task", "pose_landmarker.task")]
    if len(assets) != 7:
        raise ValueError("Expected five H3 weights and two tracking weights")
    def stage(item):
        dest = model_path(item["name"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        drive = Path("/content/drive/MyDrive")
        relative = dest.relative_to(LOCAL / "weights") if dest.is_relative_to(LOCAL / "weights") else Path(item["name"])
        # Reuse only exact bytes from mounted, private workstation caches.
        sources = (drive/"H3_Director_Workstation/models"/relative, drive/"AI_Workstation/models"/relative,
                   drive/"AI_Workstation/ComfyUI/models"/relative)
        if not dest.exists():
            for candidate in sources:
                if candidate.is_file() and candidate.stat().st_size == item["bytes"]:
                    tmp = dest.with_suffix(".copying")
                    shutil.copyfile(candidate, tmp)
                    if sha(tmp) == item["sha256"]:
                        tmp.replace(dest)
                        print("Verified Drive asset", dest.name, flush=True)
                        return
                    tmp.unlink()
        download({**item, "size": item["bytes"]}, dest, workers=4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(stage, assets))
    import urllib.request
    asr = LOCAL / "asr"
    asr.mkdir(exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{ASR_REPO}/revision/{ASR_REV}?blobs=true", timeout=60) as res:
        files = {f["rfilename"]: f for f in json.load(res)["siblings"]}
    for name in ("tokens.txt", "model.int8.onnx"):
        f = files[name]
        url = f"https://huggingface.co/{ASR_REPO}/resolve/{ASR_REV}/{name}"
        if "lfs" in f:
            download({"url": url, "size": f["size"], "sha256": f["lfs"]["sha256"]}, asr/name, workers=3)
        else:
            with urllib.request.urlopen(url, timeout=60) as res:
                data = res.read()
            git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if git_blob != f["blobId"]:
                raise ValueError("ASR vocabulary checksum mismatch")
            (asr/name).write_bytes(data)


def start_server():
    env = dict(os.environ, ACTOR_FEATURES=str(STORE / "teacher"), PYTHONUNBUFFERED="1")
    weights = LOCAL / "weights"
    config = LOCAL / "paths.yaml"
    config.write_text("round8:\n  base_path: " + str(weights) + "\n" +
                      "".join(f"  {name}: {name}\n" for name in ("diffusion_models", "text_encoders", "vae", "loras")))
    if not server_ready():
        with (LOCAL / "comfy.log").open("a") as log:
            proc = subprocess.Popen([str(PY), str(COMFY / "main.py"), "--listen", "127.0.0.1", "--port", "8216",
                                     "--offline", "--reserve-vram", "1.0", "--extra-model-paths-config", str(config),
                                     "--disable-all-custom-nodes", "--whitelist-custom-nodes", "actor_features",
                                     "ComfyUI-MiniMax-H3-Turbo"], cwd=COMFY, env=env, stdout=log, stderr=subprocess.STDOUT)
        until = time.monotonic() + 240
        while not server_ready():
            if proc.poll() is not None or time.monotonic() > until:
                raise RuntimeError("Private ComfyUI did not start; inspect comfy.log")
            time.sleep(2)


def server_ready():
    try:
        return "ActorH3Features" in requests.get(HTTP + "/object_info/ActorH3Features", timeout=3).json()
    except (requests.RequestException, ValueError):
        return False


def generate():
    from h3.label import make_asr, prepare
    os.environ["ACTOR_ASR"] = str(LOCAL / "asr")
    asr = make_asr()
    traces = STORE / "trajectories"
    traces.mkdir(exist_ok=True)
    takes = register(STORE)
    template = read(WORKFLOW)
    with requests.Session() as session:
        for i, take in enumerate(takes):
            folder = STORE / "teacher" / take["id"]
            status("生成与提取", checked=i, total=len(takes))
            checkpointed_take(session, HTTP, folder, take, template, timeout=3600)
            prepare(folder/"take.json", traces, asr, "ffmpeg", require_single_face=True)
    status("等待匿名盲评", checked=len(takes), total=len(takes))


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["extract-and-generate"]:
        generate()
        return
    if not (STORE / "registration.json").is_file() or not (STORE / "organizer/panel.json").is_file():
        raise FileNotFoundError("The fixed panel must be restored from the registered bundle")
    with (LOCAL / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = read(ROOT / "source-manifest.json")
        register(STORE)
        try:
            status("恢复环境和权重", total=24)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                sources = pool.submit(prepare_python, manifest)
                weights = pool.submit(prepare_weights, manifest)
                sources.result()
                weights.result()
            start_server()
            subprocess.run([str(PY), "-m", "h3.affect_colab", "extract-and-generate"], cwd=ROOT, check=True)
        except Exception as error:
            status("工作进程中断", detail=str(error)[-400:])
            raise


if __name__ == "__main__":
    main()
