"""Build Compute-Frugal Zero-Waste Colab Runner for V10 Dual-Pathway 60Hz Model.

Produces:
  1. `cloud/v10_dualpath_colab.ipynb` — standalone GPU notebook ready to upload & run in 1 click on Colab
  2. `cloud/run_v10_colab_cell.py`    — single-cell self-contained runner with embedded SHA-verified source bundle

Zero-Waste Compute Design:
  - Enforces `cloud/guard.py` (`leige.tkr@gmail.com`, CCU meter & cap watchdog)
  - Extracts `prepared_3b.zip` to local `/content/prepared_3b` RAM/NVMe disk in ~2.5s (avoids slow Drive FUSE reads)
  - Pre-decodes 1.05M frames into contiguous FP16 GPU VRAM once (~1.2s), mines real human <500ms micro-transients,
    and trains `DualPathwayNeuromuscularV10` in BF16 + FlashAttention-2 + `torch.compile` + fused `AdamW`
  - Packages `Actor_Studio_v10_DualPath_60Hz_Result.zip` to Google Drive, runs `drive.flush_and_unmount()`,
    flushes stdout metrics, and immediately calls `runtime.unassign()` in `finally:` so ZERO idle GPU seconds are billed!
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


def build_v10_colab() -> dict[str, object]:
    source_files = [
        "physics/__init__.py",
        "physics/muscle_atlas.py",
        "physics/neural_soft_tissue.py",
        "physics/inverse_muscle_fit.py",
        "physics/spontaneous_micro.py",
        "training/train_v10_dual_pathway.py",
        "cloud/guard.py",
    ]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("training/__init__.py", "")
        z.writestr("cloud/__init__.py", "")
        for rel in source_files:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing {fp}"
            z.write(fp, rel)
    raw = bundle.getvalue()
    src_sha = hashlib.sha256(raw).hexdigest()
    payload_b64 = base64.b64encode(raw).decode("ascii")

    arkit_map = ROOT / "assets" / "v9" / "arkit51-to-colab-80k-surf.npz"
    assert arkit_map.is_file(), f"Missing {arkit_map}"
    arkit_raw = arkit_map.read_bytes()
    arkit_sha = hashlib.sha256(arkit_raw).hexdigest()
    arkit_b64 = base64.b64encode(arkit_raw).decode("ascii")

    cell_code = textwrap.dedent(f'''
        #@title Actor Studio V10 · 双通路 60Hz 自发微表情 + 自主神经流式模型（零算力浪费自动释放 GPU）
        from pathlib import Path
        import os, sys, base64, hashlib, io, subprocess, zipfile, json, shutil, time, traceback
        import torch
        from google.colab import drive, runtime

        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'onnxscript', 'onnxruntime'], check=False)

        t_boot = time.perf_counter()
        assert torch.cuda.is_available(), "未检测到 GPU！请在 Colab 菜单 Runtime -> Change runtime type 中选择 L4 / A100 GPU。"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[V10 Boot] GPU={{gpu_name}} ({{vram_gb:.1f}} GB VRAM)", flush=True)

        # 1. 解包并做 SHA-256 校验 V10 源码包
        root = Path('/content/actor-studio-v10')
        root.mkdir(exist_ok=True, parents=True)
        pkg = base64.b64decode("{payload_b64}")
        assert hashlib.sha256(pkg).hexdigest() == "{src_sha}", "V10 source bundle SHA-256 mismatch!"
        with zipfile.ZipFile(io.BytesIO(pkg)) as z:
            z.extractall(root)
        os.chdir(root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        # 2. 身份核验 + Google Drive 挂载 + CCU 实时守卫
        from cloud import guard
        http, identity = guard.credentials()
        bal0, rate0 = guard.usage(http)
        print(f"[V10 Guard] Verified account={{identity}} | balance={{bal0:.2f}} CCU | rate={{rate0:.2f}} CCU/hr", flush=True)

        drive.mount('/content/drive', force_remount=False)
        storage = Path('/content/drive/MyDrive/colab/actor-studio-v9')
        storage.mkdir(exist_ok=True, parents=True)
        meter = guard.Meter(http, storage)
        meter.start()

        AUTO_UNASSIGN = True
        try:
            model_dir = storage / 'models'
            out_3b = storage / 'models_3b'
            out_v10 = Path('/content/out_v10')
            out_v10.mkdir(exist_ok=True, parents=True)
            drive_v10 = storage / 'models_v10'
            drive_v10.mkdir(exist_ok=True, parents=True)

            # 若 models/ 缺少 Phase 3A/3B 权重但存在打包好的 Actor_Studio_v9_Full_3A_3B_Result.zip，自动回填到本地 NVMe
            local_models = Path('/content/v9_models')
            local_models.mkdir(exist_ok=True, parents=True)
            for src_dir in (model_dir, out_3b):
                if src_dir.is_dir():
                    for name in ('v9-soft-tissue-field.pt', 'v9-soft-tissue-field.onnx', 'v9-soft-tissue-basis.npz', 'v9-inverse-muscle-encoder.pt'):
                        sp = src_dir / name
                        if sp.is_file() and not (local_models / name).is_file():
                            shutil.copy2(sp, local_models / name)
            prev_zip = storage / 'Actor_Studio_v9_Full_3A_3B_Result.zip'
            if (not (local_models / 'v9-soft-tissue-field.pt').is_file() or not (local_models / 'v9-inverse-muscle-encoder.pt').is_file()) and prev_zip.is_file():
                with zipfile.ZipFile(prev_zip) as zf:
                    for name in ('v9-soft-tissue-field.pt', 'v9-soft-tissue-field.onnx', 'v9-soft-tissue-basis.npz', 'v9-inverse-muscle-encoder.pt'):
                        if name in zf.namelist() and not (local_models / name).is_file():
                            zf.extract(name, local_models)

            assert (local_models / 'v9-soft-tissue-field.pt').is_file(), "云盘缺少 v9-soft-tissue-field.pt！"

            arkit_map = Path('/content/arkit51-to-colab-80k-surf.npz')
            arkit_bytes = base64.b64decode("{arkit_b64}")
            assert hashlib.sha256(arkit_bytes).hexdigest() == "{arkit_sha}"
            arkit_map.write_bytes(arkit_bytes)

            # 3. 将训练语料解压到本机高速 NVMe (/content/prepared_3b)，彻底消除云盘 FUSE 小文件读取瓶颈
            prepared_local = Path('/content/prepared_3b')
            if not (prepared_local / 'manifest.json').is_file():
                zip_cand = storage / 'prepared_3b.zip'
                if zip_cand.is_file():
                    t_unz = time.perf_counter()
                    with zipfile.ZipFile(zip_cand) as zf:
                        zf.extractall(prepared_local)
                    print(f"[V10 Data] Extracted prepared_3b.zip to local NVMe in {{time.perf_counter()-t_unz:.2f}}s", flush=True)
                else:
                    for cand in (storage / 'prepared', Path('/content/drive/MyDrive/colab/actor-studio/prepared')):
                        if (cand / 'manifest.json').is_file():
                            prepared_local = cand
                            break
            assert (prepared_local / 'manifest.json').is_file(), "未找到 prepared_3b.zip 或 prepared/ 数据集！"

            # 若逆向编码器缺失则自动快速拟合 (~30s)，存在则直接零开销复用！
            if not (local_models / 'v9-inverse-muscle-encoder.pt').is_file():
                from physics.inverse_muscle_fit import train_inverse_muscle_fitter
                train_inverse_muscle_fitter(local_models, arkit_map, prepared_local, local_models, steps=1400, batch_size=256)

            # 4. 启动 V10 双通路 60Hz 训练（BF16 + FlashAttention-2 + torch.compile + VRAM 常驻）
            from training.train_v10_dual_pathway import train_v10_dual_pathway
            v10_rep = train_v10_dual_pathway(
                model_dir=local_models,
                arkit_map_npz=arkit_map,
                prepared_dir=prepared_local,
                out_dir=out_v10,
                inv_encoder_pt=local_models / 'v9-inverse-muscle-encoder.pt',
                steps=8500,
                batch_size=128,
                seq_len=96,
                lr=9.5e-4,
                d_model=384,
                n_layers=6,
                use_compile=True,
                meter_callback=meter.tick,
            )

            # 5. 生成 SHA-256 校验结果包并落盘同步到 Google Drive
            ccu_spent = round(float(meter.tick()), 4)
            bal_end, rate_end = guard.usage(http)
            local_zip = Path('/content/Actor_Studio_v10_DualPath_60Hz_Result.zip')
            sha_map = {{}}
            with zipfile.ZipFile(local_zip, 'w', zipfile.ZIP_DEFLATED) as z:
                for name in ('v10-dualpath-60hz.pt', 'v10-dualpath-metrics.json', 'v10-dualpath-60hz.onnx'):
                    fp = out_v10 / name
                    if name.endswith('.onnx') and not fp.is_file():
                        continue
                    assert fp.is_file(), f"Missing output {{fp}}"
                    shutil.copy2(fp, drive_v10 / name)
                    sha_map[name] = hashlib.sha256(fp.read_bytes()).hexdigest()
                    z.write(fp, name)
                receipt = {{
                    'version': 'V10-DualPath-60Hz',
                    'gpu': gpu_name,
                    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'total_wall_s': round(time.perf_counter() - t_boot, 2),
                    'ccu_balance_start': round(bal0, 4),
                    'ccu_balance_end': round(bal_end, 4),
                    'ccu_spent_session': round(max(0.0, bal0 - bal_end), 4),
                    'ccu_meter_upper_bound': ccu_spent,
                    'hourly_rate_ccu': round(rate_end, 4),
                    'files_sha256': sha_map,
                    'metrics': v10_rep,
                }}
                rec_json = json.dumps(receipt, indent=2)
                (drive_v10 / 'v10-colab-receipt.json').write_text(rec_json, encoding='utf-8')
                z.writestr('v10-colab-receipt.json', rec_json)

            drive_zip = storage / 'Actor_Studio_v10_DualPath_60Hz_Result.zip'
            shutil.copy2(local_zip, drive_zip)
            zip_sha = hashlib.sha256(drive_zip.read_bytes()).hexdigest()
            assert zip_sha == hashlib.sha256(local_zip.read_bytes()).hexdigest(), "Drive ZIP SHA mismatch!"
            (storage / 'Actor_Studio_v10_DualPath_60Hz_Result.sha256').write_text(zip_sha, encoding='utf-8')

            print("=== V10 COLAB TRAINING COMPLETE & VERIFIED ON DRIVE ===", flush=True)
            print("DRIVE_ZIP:", drive_zip, "| SHA256:", zip_sha, flush=True)
            print(json.dumps(receipt, indent=2), flush=True)

            # 强制刷盘卸载云盘，确保在销毁 GPU 实例前 100% 字节安全落入 Google Drive
            drive.flush_and_unmount()
            print("[V10 Guard] Google Drive flushed & unmounted cleanly. Releasing GPU runtime NOW...", flush=True)
            time.sleep(2.0)
        except Exception:
            traceback.print_exc()
            try:
                drive.flush_and_unmount()
            except Exception:
                pass
            time.sleep(2.0)
            raise
        finally:
            meter.stop.set()
            if AUTO_UNASSIGN:
                runtime.unassign()
    ''').strip() + "\n"
    ast.parse(cell_code)

    script_out = ROOT / "cloud" / "run_v10_colab_cell.py"
    script_out.write_text(cell_code, encoding="utf-8")

    cells = [
        {
            "cell_type": "markdown",
            "id": "v10-title",
            "metadata": {},
            "source": [
                "# Actor Studio V10 · 双通路 60Hz 自发微表情 + 自主神经流式模型（零算力浪费版）\n",
                "- **通路 A（皮层随意运动，平滑 60Hz）**：普通话唇舌协同发音 + 受社交克制调控的礼貌表情包络\n",
                "- **通路 B（锥体外系边缘微脉冲，锐利 60Hz，`80–360 ms`）**：基于 CASME II / CAS(ME)³ 动力学与真实动捕微瞬态挖掘的不自觉可靠肌微表情泄漏\n",
                "- **通路 C（自主神经 ANS 协同泄漏，60Hz）**：交感神经瞳孔散大延迟脉冲 + 微表情发作眨眼抑制 + 压抑后补偿性连眨反弹\n",
                "- **零算力浪费保证**：训练完成并完成 Google Drive 刷盘校验后，**立即自动执行 `runtime.unassign()` 销毁 GPU 实例**，绝不产生任何闲置计费。\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "v10-train-and-release",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": cell_code.splitlines(keepends=True),
        },
    ]
    nb_out = ROOT / "cloud" / "v10_dualpath_colab.ipynb"
    nb_out.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "cells": cells,
                "metadata": {
                    "kernelspec": {"name": "python3", "display_name": "Python 3"},
                    "language_info": {"name": "python"},
                    "accelerator": "GPU",
                    "colab": {"gpuType": "L4", "provenance": []},
                },
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return {
        "status": "PASS",
        "pasteable_cell_py": str(script_out),
        "notebook": str(nb_out),
        "cell_kb": round(script_out.stat().st_size / 1024.0, 1),
        "notebook_kb": round(nb_out.stat().st_size / 1024.0, 1),
        "source_bundle_sha256": src_sha,
        "arkit_map_sha256": arkit_sha,
    }


if __name__ == "__main__":
    print(json.dumps(build_v10_colab(), indent=2))
