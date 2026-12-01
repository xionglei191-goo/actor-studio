"""Build the private, self-contained Actor Studio EmotionTalk notebook and its runtime."""

import ast
import hashlib
import json
from pathlib import Path
import textwrap
import zipfile

import nbformat as nb
import requests


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / ".cache/emotiontalk-colab"
NB = ROOT / "cloud/EmotionTalk_V10_Colab.ipynb"
REV = "1b69c059efc3b5448b25897d1c8b716ba4da32c3"
ASSETS = ["assets/rig.json", "assets/v9/arkit51-to-colab-80k-surf.npz"]
ASSETS += ["assets/v9/models/" + n for n in ("v10-dualpath-60hz.pt", "v10-dualpath-60hz.onnx",
           "v9-soft-tissue-field.pt", "v9-soft-tissue-field.onnx", "v9-soft-tissue-basis.npz")]


def dependencies():
    paths = set()
    def visit(name):
        path = Path(*name.split(".")).with_suffix(".py")
        if name.split(".")[0] not in {"training", "runtime", "physics", "tools"} or path in paths or not (ROOT / path).is_file():
            return
        paths.add(path)
        for n in ast.parse((ROOT / path).read_text(encoding="utf-8-sig")).body:
            if isinstance(n, ast.ImportFrom) and n.module:
                visit(n.module)
                for child in n.names:
                    visit(n.module + "." + child.name)
            elif isinstance(n, ast.Import):
                for item in n.names:
                    visit(item.name)
    for module in ["training.v10_capture_affect.emotiontalk", "training.v10_capture_affect.fit"]:
        visit(module)
    return {p.as_posix(): ROOT / p for p in paths}


def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths = dependencies()
    for path in ASSETS:
        paths[path] = ROOT / path
    paths["assets/face_landmarker.task"] = ROOT / ".cache/face_landmarker.task"
    for name in ("video", "mm", "transcription"):
        filename = name + ".csv"
        path = OUTPUT / "labels" / filename
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            response = requests.get(f"https://raw.githubusercontent.com/flageval-baai/EmotionTalk/{REV}/EmotionTalk/dataset/mm-process/{filename}", timeout=45)
            response.raise_for_status()
            path.write_bytes(response.content)
        paths["labels/" + filename] = path
    manifest = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in sorted(paths.items())}
    package = OUTPUT / "emotiontalk-v10-runtime.zip"
    reusable = False
    if package.is_file():
        with zipfile.ZipFile(package) as archive:
            locked = json.loads(archive.read("source-manifest.json"))
            reusable = locked == {"label_commit": REV, "sha256": manifest} and all(
                hashlib.sha256(archive.read(k)).hexdigest() == sha for k, sha in manifest.items())
    if not reusable:
        staged = package.with_suffix(".partial")
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for name, path in sorted(paths.items()):
                archive.write(path, name)
            for pkg in ("training", "training/v10_capture_affect", "tools", "physics", "runtime"):
                archive.writestr(pkg + "/__init__.py", "")
            archive.writestr("source-manifest.json", json.dumps({"label_commit": REV, "sha256": manifest}, indent=2))
        staged.replace(package)
    sha = hashlib.sha256(package.read_bytes()).hexdigest()
    version = "v1-" + manifest["training/v10_capture_affect/emotiontalk.py"][:10] + "-" + manifest["assets/face_landmarker.task"][:8]

    book = nb.v4.new_notebook()
    book.metadata.update(kernelspec={"name": "python3", "language": "python", "display_name": "Python 3"},
                         colab={"name": NB.name, "provenance": []}, language_info={"name": "python"})
    def cell(kind, cell_id, source):
        text = textwrap.dedent(source).strip()
        node = (nb.v4.new_code_cell if kind == "code" else nb.v4.new_markdown_cell)(text)
        node.id = cell_id
        node.metadata["id"] = cell_id
        book.cells.append(node)

    cell("md", "intro", """
        # EmotionTalk 普通话表情微调

        用真人说话时的面部轨迹微调 V10 的表情输出，比较中性、恐惧和惊讶。每段同时使用官方视频标注和多模态标注，两者一致才入选。训练、验证、测试按人隔开。

        原始数据从 Hugging Face 直接下载到 Colab。首次运行时，按第二个代码单元显示的链接和一次性代码，用获批账号授权读取数据。已配置 **HF_TOKEN** 的笔记本会复用密钥。提取后的轨迹保存在私人 Drive，后续微调直接使用缓存。如果 Drive 的 ActorStudio-EmotionTalk/archives 已经有官方原包，程序也能直接读取。

        从上到下运行。可用 CPU 完成数据准备，再切换到 GPU 重新运行全部单元，已有轨迹会自动恢复。测试分数衡量生成表情与视频估计轨迹的接近程度。人工辨认恐惧和惊讶需要另外做盲评。

        [数据和使用条件](https://huggingface.co/datasets/BAAI/Emotiontalk) · [论文附录 A 的说话人编号和文件结构](https://arxiv.org/html/2505.23018v1) · [作者发布的标注](https://github.com/flageval-baai/EmotionTalk/tree/1b69c059efc3b5448b25897d1c8b716ba4da32c3/EmotionTalk/dataset/mm-process)
    """)
    cell("code", "setup", """
        #@title 1. 挂载私人 Drive 并恢复项目
        PROFILE = "pilot" #@param ["quick", "pilot"]
        from pathlib import Path
        import hashlib, json, os, shutil, subprocess, sys, time, zipfile
        from google.colab import drive
        drive.mount("/content/drive")
        home = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk")
        archive_dir = home / "archives"
        archive_dir.mkdir(parents=True, exist_ok=True)
        expected = "EXPECTED_HASH"
        root = Path("/content") / ("actorstudio-emotiontalk-" + expected[:12])
        root.mkdir(parents=True, exist_ok=True)
        bundle = home / "emotiontalk-v10-runtime.zip"
        local_bundle = root / bundle.name
        def digest(path):
            h = hashlib.sha256()
            with path.open("rb") as src:
                for chunk in iter(lambda: src.read(4 * 1024**2), b""):
                    h.update(chunk)
            return h.hexdigest()
        if not local_bundle.is_file() or digest(local_bundle) != expected:
            shutil.copyfile(bundle, local_bundle)
        if digest(local_bundle) != expected:
            raise ValueError("项目包校验失败，请核对当前笔记本和运行包的版本。")
        with zipfile.ZipFile(local_bundle) as z:
            z.extractall(root)
        # 子进程使用新安装的包，避免笔记本内核预加载的库影响面部跟踪。
        venv = Path("/content") / ("emotiontalk-python-" + expected[:12])
        py = venv / "bin/python"
        if not py.is_file():
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", str(venv)], check=True)
        deps = ["mediapipe==1.2.3", "onnx==1.23.2", "onnxruntime==1.32.0", "soundfile", "imageio-ffmpeg",
                "huggingface-hub", "requests", "scipy"]
        subprocess.run([sys.executable, "-m", "pip", "--python", str(py), "install", "-q", *deps], check=True)
        cache = root / "work"
        cache.mkdir(exist_ok=True)
        persistent = home / "cache" / "RECIPE_VERSION"
        persistent.mkdir(parents=True, exist_ok=True)
        for name in ("prepared", "reports"):
            folder = persistent / name
            folder.mkdir(exist_ok=True)
            link = cache / name
            if not link.exists():
                link.symlink_to(folder, target_is_directory=True)
        os.environ["ACTOR_ET_ROOT"] = str(root)
        os.environ["ACTOR_ET_PROFILE"] = PROFILE
        os.environ["ACTOR_ET_HOME"] = str(home)
        print("样本目标", {"quick": "15 训练 / 6 验证 / 6 测试", "pilot": "120 训练 / 30 验证 / 30 测试"}[PROFILE])
        print("项目已校验。临时磁盘可用 GiB", round(shutil.disk_usage("/content").free / 2**30, 1))
    """.replace("EXPECTED_HASH", sha).replace("RECIPE_VERSION", version))
    cell("code", "features", '''
        #@title 2. 获取数据，提取或恢复表情轨迹
        from google.colab import userdata
        source_env = os.environ.copy()
        # 只传给需要读取受控数据的子进程，避免凭据进入输出和 Drive。
        try:
            token = userdata.get("HF_TOKEN")
        except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
            token = None
        if token:
            source_env["HF_TOKEN"] = token
        del token
        prepare_job = r"""
        import hashlib, os, shutil, time
        from functools import lru_cache
        from pathlib import Path
        from training.v10_capture_affect import emotiontalk as et
        from training.v10_capture_affect.data import read, write
        root = Path(os.environ["ACTOR_ET_ROOT"])
        home = Path(os.environ["ACTOR_ET_HOME"])
        profile = os.environ["ACTOR_ET_PROFILE"]
        cache = root / "work"
        report = cache / "reports" / profile
        @lru_cache(maxsize=1)
        def dataset_token():
            if os.environ.get("HF_TOKEN"):
                return os.environ["HF_TOKEN"]
            import requests
            from huggingface_hub import constants
            client = getattr(constants, "DEVICE_CODE_OAUTH_CLIENT_ID", "26be6b09-91c5-47da-9861-d2d2bb7a7e36")
            response = requests.post("https://huggingface.co/oauth/device",
                    data={"client_id":client, "scope":"gated-repos"}, timeout=25)
            response.raise_for_status()
            info = response.json()
            print("请打开", info["verification_uri"], "并输入一次性代码", info["user_code"],
                  "。授权后，下载会在这台 Colab 实例内自动开始。", flush=True)
            deadline = time.monotonic() + info["expires_in"]
            interval = max(5, info.get("interval", 5))
            while time.monotonic() < deadline:
                time.sleep(interval)
                try:
                    auth = requests.post("https://huggingface.co/oauth/token", data={
                        "client_id":client, "device_code":info["device_code"],
                        "grant_type":"urn:ietf:params:oauth:grant-type:device_code"}, timeout=20).json()
                except (requests.RequestException, ValueError):
                    continue
                if auth.get("access_token"):
                    return auth["access_token"]
                if auth.get("error") == "slow_down":
                    interval += 5
                elif auth.get("error") not in (None, "authorization_pending"):
                    raise RuntimeError("Hugging Face 设备授权终止，请重新运行本单元。")
            raise RuntimeError("设备授权码已到期，请重新运行本单元。")
        def archive(name):
            data_dir = cache / "downloads"
            out = data_dir / name
            if out.is_file() and out.stat().st_size == et.SOURCES[name]:
                return out
            existing = home / "archives" / name
            if existing.is_file():
                if existing.stat().st_size != et.SOURCES[name]:
                    raise ValueError(f"{name} 大小与锁定的数据版本不符。请核对下载是否完成。")
                return existing
            from huggingface_hub import hf_hub_download
            if shutil.disk_usage(cache).free < et.SOURCES[name] + 2 * 1024**3:
                raise RuntimeError(f"Colab 实例的临时盘不足以容纳 {name}，请换用可用磁盘更大的运行时，或复用 Drive 中的原包。")
            path = Path(hf_hub_download(repo_id="BAAI/Emotiontalk", repo_type="dataset", filename=name,
                    revision=et.HF_REV, token=dataset_token(), local_dir=data_dir))
            if path.stat().st_size != et.SOURCES[name]:
                raise ValueError(f"{name} 下载不完整")
            return path
        pool = et.annotations(root / "labels")
        rows = et.planned(pool, profile)
        def media(name, selection, tag):
            stamp = cache / (profile + "-" + tag + "-" + name + ".json")
            if stamp.is_file():
                return read(stamp)
            counts = et.stage(archive(name), selection, cache)
            write(stamp, counts)
            return counts
        if (report / "prepared.json").is_file() and (report / "mapping.json").is_file() and all(
            (cache / "prepared" / r["file"]).is_file() for r in read(report / "prepared.json")):
            print("从私人 Drive 恢复", len(read(report / "prepared.json")), "段轨迹。")
        else:
            t0 = time.monotonic()
            if not media("Multimodal.tar", rows, "initial").get("video"):
                raise RuntimeError("Multimodal.tar 中未找到与作者标注对应的视频。")
            print("下载与选取视频耗时", round((time.monotonic() - t0) / 60, 1), "分钟", flush=True)
            et.prepare(rows, profile, cache, root / "assets/face_landmarker.task", lambda: media("Audio.tar", rows, "initial"))
        coverage = read(report / "coverage.json")
        caps = et.PROFILES[profile]
        def shortfalls():
            return {(p, k): caps[p] - n for p, kinds in coverage["counts"].items() for k, n in kinds.items() if n < caps[p]}
        if shortfalls():
            selected = read(report / "prepared.json")
            def tallies():
                return {p:{k:sum(r["part"] == p and r["label"] == k for r in selected)
                           for k in kinds} for p,kinds in coverage["counts"].items()}
            coverage["counts"] = tallies()
            rejected = read(report / "rejected.json")
            attempted = {r["id"] for r in rows + selected + rejected}
            actors = coverage["speaker_split"]
            first_counts = coverage["counts"]
            rounds = []
            while missing := shortfalls():
                # Refill only from speakers already assigned to this split. The fixed test groups and transcript exclusions still apply.
                extra = []
                for (part, label), gap in sorted(missing.items()):
                    candidates = [r for r in pool if (r["part"], r["label"]) == (part, label)
                                  and actors.get(r["speaker"]) == part and r["id"] not in attempted]
                    candidates.sort(key=lambda r: hashlib.sha256(("emotiontalk-refill/" + r["id"]).encode()).digest())
                    extra.extend(candidates[:max(24, gap * 6)])
                if not extra:
                    break
                attempted.update(r["id"] for r in extra)
                tag = hashlib.sha256(" ".join(r["id"] for r in extra).encode()).hexdigest()[:16]
                print("从同一分组补选真人原片", len(extra), flush=True)
                found = media("Multimodal.tar", extra, tag)
                rounds.append({"candidates":[r["id"] for r in extra], "found":found})
                if not found.get("video"):
                    continue
                trial_cache = cache / "refills" / tag
                trial_cache.mkdir(parents=True, exist_ok=True)
                for name in ("raw", "prepared"):
                    if not (trial_cache / name).exists():
                        (trial_cache / name).symlink_to((cache / name).resolve(), target_is_directory=True)
                trial = et.prepare(selected + extra, profile, trial_cache, root / "assets/face_landmarker.task",
                                   lambda: media("Audio.tar", extra, tag))
                prior_ids = {r["id"] for r in selected}
                needed = missing.copy()
                added = []
                for r in read(trial / "prepared.json"):
                    pair = (r["part"], r["label"])
                    if r["id"] not in prior_ids and needed.get(pair, 0) > 0:
                        selected.append(r)
                        needed[pair] -= 1
                        added.append(r["id"])
                rounds[-1]["added"] = added
                coverage["counts"] = tallies()
                coverage["annotated_candidates"] = len(attempted)
                write(report / "prepared.json", selected)
                write(report / "coverage.json", coverage)
                rejected.extend(read(trial / "rejected.json"))
            write(report / "coverage.json", coverage)
            write(report / "rejected.json", rejected)
            write(report / "supplement.json", {"initial_counts":first_counts,"final_counts":coverage["counts"],"rounds":rounds})
        print(coverage["counts"])
        """
        import textwrap
        try:
            subprocess.run([str(py), "-u", "-c", textwrap.dedent(prepare_job)], cwd=root, env=source_env, check=True)
        finally:
            source_env.pop("HF_TOKEN", None)
    ''')
    cell("code", "finetune", '''
        #@title 3. 微调 V10 并在留出的真人片段上比较
        fit_job = r"""
        import os, time, uuid
        from datetime import datetime, timezone
        from pathlib import Path
        import torch
        from training.v10_capture_affect import fit
        from training.v10_capture_affect.data import read, write
        root = Path(os.environ["ACTOR_ET_ROOT"])
        profile = os.environ["ACTOR_ET_PROFILE"]
        cache = root / "work"
        inputs = cache / "reports" / profile
        rows = read(inputs / "prepared.json")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        output = Path(os.environ["ACTOR_ET_HOME"]) / "runs" / (profile + "-" + run_id)
        output.mkdir(parents=True)
        for name in ("prepared.json", "mapping.json", "coverage.json", "rejected.json", "supplement.json"):
            if (inputs / name).is_file():
                (output / name).write_bytes((inputs / name).read_bytes())
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        print(f"{len(rows)} clips | {name} | 160 optimizer steps", flush=True)
        start = time.monotonic()
        fit.train(device, cache=cache, report=output, output_dir=output / "candidate", compare_training_mean=True)
        metrics = read(output / "fit.json")
        seconds = time.monotonic() - start
        write(output / "completed.json", dict(seconds=round(seconds, 2), device=name, clips=len(rows),
              profile=profile, bundle=root.name, source="BAAI/Emotiontalk", prediction="conditioned facial motion"))
        print(f"微调、评估和导出共 {seconds / 60:.1f} 分钟。输出 {output}")
        for model, result in metrics["test"].items():
            print(model, "测试 MAE", round(result["macro_mae"], 4), "情绪相对中性的 MAE", round(result["contrast_mae"], 4))
            print("恐惧 / 惊讶的方向一致性", [(c["speaker"], round(c["cosine"], 3)) for c in result["fear_surprise"]])
        """
        import textwrap
        subprocess.run([str(py), "-u", "-c", textwrap.dedent(fit_job)], cwd=root, check=True)
    ''')
    nb.validate(book)
    nb.write(book, NB)
    print(json.dumps({"notebook": str(NB), "bundle": str(package), "sha256": sha, "files": len(paths),
                      "size": package.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    build()
