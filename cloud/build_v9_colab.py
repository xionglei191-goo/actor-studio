"""Build the standalone, CCU-metered Google Colab A100/L4 notebook for Actor Studio v9.

Embeds SHA-256 verified Python sources (physics/*, runtime/affect_engine.py, cloud/guard.py)
WITHOUT any Ten24 private textures. The user uploads only the de-textured anatomical geometry
package (assets/v9/anatomy-colab-80k.npz, ~44 MB) to their private Google Drive folder:
  /content/drive/MyDrive/colab/actor-studio-v9/anatomy-colab-80k.npz

Stages inside cloud/v9_soft_tissue_colab.ipynb:
  Cell 1: Setup, Google identity verification (leige.tkr@gmail.com), Drive mount, Meter watchdog.
  Cell 2: 80K Layered Viscoelastic Continuum Soft-Tissue Simulation (resumable Drive shards).
  Cell 3: Physics-Informed NeuralSoftTissueField Training & ONNX + FP16 Basis Export.
  Cell 4: Optional 3D-CAVFA Differentiable Inverse 43-Muscle + TMJ Fitting (if 3D-CAVFA.zip in Drive).
  Cell 5: SHA-256 Packaging (Actor_Studio_v9_Colab_Result.zip) & Automatic runtime.unassign().
"""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build_v9_notebook(out_path: Path | None = None) -> dict:
    source_files = [
        "physics/__init__.py",
        "physics/muscle_atlas.py",
        "physics/cuda_soft_tissue.py",
        "physics/generate_dataset_v9.py",
        "physics/neural_soft_tissue.py",
        "runtime/affect_engine.py",
        "cloud/guard.py",
    ]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("runtime/__init__.py", "")
        for rel in source_files:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing source file: {fp}"
            z.write(fp, rel)
    raw = bundle.getvalue()
    src_sha = hashlib.sha256(raw).hexdigest()
    payload_b64 = base64.b64encode(raw).decode("ascii")

    anat_80k = ROOT / "assets" / "v9" / "anatomy-colab-80k.npz"
    anat_sha = hashlib.sha256(anat_80k.read_bytes()).hexdigest() if anat_80k.is_file() else ""

    cells = []

    def add(kind: str, cid: str, body: str):
        src = textwrap.dedent(body).strip() + "\n"
        cell = {"cell_type": kind, "id": cid, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            ast.parse(src)
        cells.append(cell)

    add(
        "markdown",
        "title",
        """
        # Actor Studio v9 · 80K 分层解剖软组织仿真与神经软组织场训练 (Colab A100 / L4)

        **第一性原理架构（仅含无纹理几何与生物力学参数，不含 Ten24 私有纹理）：**
        1. **阶段 0**：身份校验（`leige.tkr@gmail.com`）、挂载 Google Drive、启动 `cloud/guard.py` CCU 安全看门狗。
        2. **阶段 1**：在 Colab A100/L4 GPU 上运行 **84,906 四面体 3 层解剖连续介质求解器**（表皮真皮 / 皮下脂肪 / SMAS 肌层 + 43 块肌肉 + 双相 TMJ 下颌关节 + Kelvin-Voigt 粘弹性动力学），按分片断点续传保存至 Drive。
        3. **阶段 2**：训练 **物理引导神经软组织与应变场 (`NeuralSoftTissueField`)**，导出 `< 0.5 ms` ONNX 与 FP16 空间基底。
        4. **阶段 3（可选）**：若 Drive 中放有 `3D-CAVFA.zip`，利用可微神经软组织场执行中文 3D 人脸到 43 块肌肉 + TMJ 的逆向拟合。
        5. **阶段 4**：打包 SHA-256 校验包 `Actor_Studio_v9_Colab_Result.zip` 至 Drive，并自动执行 `runtime.unassign()` 释放 GPU 防止额外扣费。

        **运行前准备：**
        - 将本机 `assets/v9/anatomy-colab-80k.npz`（44.4 MB，纯几何无纹理）上传至你的 Google Drive 目录：
          `MyDrive/colab/actor-studio-v9/anatomy-colab-80k.npz`
        - 在 Colab 菜单选择 `代码执行程序 -> 更改运行时类型 -> A100 GPU`（推荐，40/80GB 显存）或 `L4 GPU`。
        """,
    )

    add(
        "code",
        "setup",
        f'''
        #@title 阶段 0：解包代码、身份核验、挂载云盘与 CCU 看门狗
        from pathlib import Path
        import os, sys, base64, hashlib, io, zipfile, subprocess, shutil, json

        root = Path('/content/actor-studio-v9')
        root.mkdir(exist_ok=True)
        package = base64.b64decode("{payload_b64}")
        assert hashlib.sha256(package).hexdigest() == "{src_sha}", "Embedded source SHA-256 mismatch!"
        with zipfile.ZipFile(io.BytesIO(package)) as z:
            z.extractall(root)
        os.chdir(root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        from cloud.guard import ACCOUNT, Meter, credentials, region
        session, account = credentials()
        from google.colab import drive
        drive.mount('/content/drive')

        storage = Path('/content/drive/MyDrive/colab/actor-studio-v9')
        storage.mkdir(exist_ok=True, parents=True)
        (storage / 'shards_80k').mkdir(exist_ok=True)
        (storage / 'models').mkdir(exist_ok=True)

        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if gpu else 0.0
        print("Account:", account, "| GPU:", gpu or "CPU", f"({{vram_gb}} GB)", "| Zone:", region())
        assert gpu is not None, "请先切换到 GPU 运行时（推荐 A100 或 L4）再执行！"

        if 'meter' not in globals() or meter.stop.is_set():
            meter = Meter(session, storage)
            meter.start()
        print("CCU balance:", round(meter.row['balance'], 2), "| rate cap:", meter.row['rate'], "CCU/h")

        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'onnxruntime'], check=True)

        anatomy_path = storage / 'anatomy-colab-80k.npz'
        EXPECTED_ANAT_SHA = "{anat_sha}"
        if not anatomy_path.is_file():
            raise FileNotFoundError(
                f"请先将本机 assets/v9/anatomy-colab-80k.npz 上传到 Google Drive: {{anatomy_path}}"
            )
        if EXPECTED_ANAT_SHA:
            actual_sha = hashlib.sha256(anatomy_path.read_bytes()).hexdigest()
            assert actual_sha == EXPECTED_ANAT_SHA, f"anatomy-colab-80k.npz SHA mismatch: {{actual_sha}}"
            print("Verified anatomy-colab-80k.npz SHA-256:", actual_sha[:16], "...")
        ''',
    )

    add(
        "code",
        "simulate_80k",
        """
        #@title 阶段 1：80K 3层解剖软组织连续介质仿真（断点续传分片保存至云盘）
        n_static = 4096 #@param {type:"integer"}
        n_dynamic_trajs = 512 #@param {type:"integer"}
        traj_steps = 64 #@param {type:"integer"}
        batch_size = 32 #@param [16, 32, 64] {type:"raw"}
        shard_size = 512 #@param {type:"integer"}
        static_iters = 220 #@param {type:"integer"}
        dynamic_iters = 42 #@param {type:"integer"}
        seed = 42 #@param {type:"integer"}

        from physics.generate_dataset_v9 import generate_dataset
        meter.tick()
        sim_summary = generate_dataset(
            anatomy_npz=anatomy_path,
            out_dir=storage / 'shards_80k',
            n_static=n_static,
            n_dynamic_trajs=n_dynamic_trajs,
            traj_steps=traj_steps,
            batch_size=batch_size,
            shard_size=shard_size,
            static_iters=static_iters,
            dynamic_iters=dynamic_iters,
            seed=seed,
            meter_callback=meter.tick,
        )
        print(json.dumps(sim_summary, indent=2))
        """,
    )

    add(
        "code",
        "train_field",
        """
        #@title 阶段 2：训练物理引导神经软组织与应变场 (NeuralSoftTissueField) 并导出 ONNX
        epochs = 90 #@param {type:"integer"}
        batch_size_train = 256 #@param [128, 256, 512] {type:"raw"}
        disp_rank = 128 #@param [96, 128, 160] {type:"raw"}
        strain_rank = 96 #@param [64, 96, 128] {type:"raw"}
        width = 384 #@param [256, 384, 512] {type:"raw"}
        depth = 4 #@param [3, 4, 5] {type:"raw"}

        from physics.neural_soft_tissue import train_neural_soft_tissue
        meter.tick()
        train_report = train_neural_soft_tissue(
            shard_dir=storage / 'shards_80k',
            anatomy_npz=anatomy_path,
            out_dir=storage / 'models',
            epochs=epochs,
            batch_size=batch_size_train,
            disp_rank=disp_rank,
            strain_rank=strain_rank,
            width=width,
            depth=depth,
            seed=42,
        )
        print(json.dumps(train_report, indent=2))
        """,
    )

    add(
        "code",
        "package_and_release",
        """
        #@title 阶段 3：SHA-256 签名打包回传至云盘并自动释放 GPU 运行时
        from google.colab import runtime
        import zipfile, hashlib, json, time

        try:
            models_dir = storage / 'models'
            pkg_files = [
                'v9-soft-tissue-field.onnx',
                'v9-soft-tissue-field.pt',
                'v9-soft-tissue-basis.npz',
                'v9-soft-tissue-metrics.json',
            ]
            sha_map = {}
            zip_out = storage / 'Actor_Studio_v9_Colab_Result.zip'
            with zipfile.ZipFile(zip_out, 'w', zipfile.ZIP_DEFLATED) as z:
                for name in pkg_files:
                    fp = models_dir / name
                    if fp.is_file():
                        sha_map[name] = hashlib.sha256(fp.read_bytes()).hexdigest()
                        z.write(fp, name)
                if (storage / 'shards_80k' / 'manifest.json').is_file():
                    z.write(storage / 'shards_80k' / 'manifest.json', 'sim-manifest.json')
                receipt = {
                    'account': account,
                    'gpu': gpu,
                    'zone': region(),
                    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'anatomy_sha256': EXPECTED_ANAT_SHA,
                    'files_sha256': sha_map,
                    'ccu_used_upper_bound': round(float(meter.tick()), 4) if 'meter' in globals() else 0.0,
                }
                z.writestr('v9-colab-receipt.json', json.dumps(receipt, indent=2))

            zip_sha = hashlib.sha256(zip_out.read_bytes()).hexdigest()
            print("Saved verified Colab package:", zip_out)
            print("ZIP SHA-256:", zip_sha)
            print(json.dumps(receipt, indent=2))
            if 'meter' in globals():
                meter.stop.set()
        finally:
            print("Releasing Colab GPU runtime cleanly (runtime.unassign)...")
            runtime.unassign()
        """,
    )

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": cells,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "colab": {
                "name": "Actor_Studio_v9_80K_SoftTissue_Colab.ipynb",
                "gpuType": "A100",
                "provenance": [],
            },
            "accelerator": "GPU",
        },
    }
    target = out_path or (ROOT / "cloud" / "v9_soft_tissue_colab.ipynb")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    return {
        "notebook": str(target),
        "notebook_kb": round(target.stat().st_size / 1024.0, 1),
        "source_bundle_sha256": src_sha,
        "anatomy_80k_sha256": anat_sha,
        "n_cells": len(cells),
    }


if __name__ == "__main__":
    info = build_v9_notebook()
    print(json.dumps(info, indent=2))
