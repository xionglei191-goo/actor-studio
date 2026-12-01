"""Build the Phase 3B Colab Runner (plug-and-play on the user's ALREADY-RUNNING G4 102GB Blackwell VM!).

Produces:
  1. assets/v9/arkit51-to-colab-80k-surf.npz (~2.4 MB pure geometric delta map, ZERO private textures)
  2. cloud/v9_phase3b_bundle.zip (tiny ~35 KB verified source bundle of inverse_muscle_fit.py + train_v9_performance.py)
  3. cloud/v9_phase3b_colab.ipynb (standalone notebook OR single-cell pasteable runner reusing the already-mounted
     /content/drive/MyDrive/colab/actor-studio-v9/models/ from Phase 3A + prepared/ corpus on Drive!)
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


def build_phase3b_colab() -> dict:
    source_files = [
        "physics/__init__.py",
        "physics/muscle_atlas.py",
        "physics/neural_soft_tissue.py",
        "physics/inverse_muscle_fit.py",
        "training/train_v9_performance.py",
        "cloud/guard.py",
    ]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("training/__init__.py", "")
        for rel in source_files:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing {fp}"
            z.write(fp, rel)
    raw = bundle.getvalue()
    src_sha = hashlib.sha256(raw).hexdigest()
    payload_b64 = base64.b64encode(raw).decode("ascii")

    arkit_map = ROOT / "assets" / "v9" / "arkit51-to-colab-80k-surf.npz"
    assert arkit_map.is_file(), f"Missing {arkit_map}; run tools/build-arkit-to-v9-map.py first!"
    arkit_raw = arkit_map.read_bytes()
    arkit_sha = hashlib.sha256(arkit_raw).hexdigest()
    arkit_b64 = base64.b64encode(arkit_raw).decode("ascii")

    # Single-cell self-contained runner that can be pasted directly into a new cell of the LIVE G4 VM!
    cell_code = textwrap.dedent(f'''
        #@title Phase 3B：可微 43 肌逆向拟合 + 普拉奇克情绪轮中文表演 Transformer 训练（直接续跑当前 G4 主机！）
        from pathlib import Path
        import os, sys, base64, hashlib, io, zipfile, json, time, torch

        root = Path('/content/actor-studio-v9')
        root.mkdir(exist_ok=True)
        pkg = base64.b64decode("{payload_b64}")
        assert hashlib.sha256(pkg).hexdigest() == "{src_sha}", "Phase 3B source SHA mismatch!"
        with zipfile.ZipFile(io.BytesIO(pkg)) as z:
            z.extractall(root)
        os.chdir(root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        storage = Path('/content/drive/MyDrive/colab/actor-studio-v9')
        model_dir = storage / 'models'
        out_3b = storage / 'models_3b'
        out_3b.mkdir(exist_ok=True, parents=True)

        assert (model_dir / 'v9-soft-tissue-field.pt').is_file(), "请先等 Phase 3A 阶段 2 训练完成生成 v9-soft-tissue-field.pt！"
        arkit_map = storage / 'arkit51-to-colab-80k-surf.npz'
        arkit_bytes = base64.b64decode("{arkit_b64}")
        assert hashlib.sha256(arkit_bytes).hexdigest() == "{arkit_sha}"
        arkit_map.write_bytes(arkit_bytes)
        print("Unpacked embedded 120KB geometric arkit51->80k map:", arkit_map)

        # Auto-discover prepared Mandarin 3D capture corpus on Google Drive!
        prepared_candidates = [
            storage / 'prepared',
            Path('/content/drive/MyDrive/colab/actor-studio/prepared'),
        ]
        prepared_dir = next((p for p in prepared_candidates if (p / 'manifest.json').is_file()), None)
        if prepared_dir is None:
            zip_cand = storage / 'prepared_3b.zip'
            if zip_cand.is_file():
                prepared_dir = Path('/content/prepared_3b')
                if not (prepared_dir / 'manifest.json').is_file():
                    with zipfile.ZipFile(zip_cand) as zf:
                        zf.extractall(prepared_dir)
        assert prepared_dir is not None and (prepared_dir / 'manifest.json').is_file(), (
            "未在云盘找到 prepared/ 数据集（已检查 MyDrive/colab/actor-studio/prepared 与 MyDrive/colab/actor-studio-v9/prepared_3b.zip）。"
            "请上传本机 prepared_3b.zip 到 MyDrive/colab/actor-studio-v9/prepared_3b.zip！"
        )
        print("Using GPU:", torch.cuda.get_device_name(0), "| prepared corpus:", prepared_dir)

        from physics.inverse_muscle_fit import train_inverse_muscle_fitter
        from training.train_v9_performance import train_phase3b_performance

        meter_cb = meter.tick if 'meter' in globals() else None

        # Step 1: Differentiable Amortized Inverse 43-Muscle + Biphasic TMJ Fitter (~40s on Blackwell G4!)
        inv_rep = train_inverse_muscle_fitter(
            model_dir=model_dir,
            arkit_map_npz=arkit_map,
            prepared_dir=prepared_dir,
            out_dir=out_3b,
            steps=1600,
            batch_size=256,
        )
        print("Inverse 43-Muscle Fit:", json.dumps(inv_rep, indent=2))

        # Step 2: Phase 3B Causal Conformer/Transformer (BF16 Tensor Cores, ~16M params, 9+ hrs Mandarin + Plutchik Wheel!)
        perf_rep = train_phase3b_performance(
            model_dir=model_dir,
            arkit_map_npz=arkit_map,
            prepared_dir=prepared_dir,
            out_dir=out_3b,
            steps=12000,
            batch_size=128,
            seq_len=96,
            d_model=384,
            n_layers=6,
            meter_callback=meter_cb,
        )
        print("Phase 3B Performance Model:", json.dumps(perf_rep, indent=2))

        # Step 3: SHA-256 Verified Combined Package (Phase 3A 70K Soft-Tissue + Phase 3B 43-Muscle Performance!)
        pkg_zip = storage / 'Actor_Studio_v9_Full_3A_3B_Result.zip'
        sha_map = {{}}
        with zipfile.ZipFile(pkg_zip, 'w', zipfile.ZIP_DEFLATED) as z:
            for folder, names in [
                (model_dir, ['v9-soft-tissue-field.onnx', 'v9-soft-tissue-field.pt', 'v9-soft-tissue-basis.npz', 'v9-soft-tissue-metrics.json']),
                (out_3b, ['v9-inverse-muscle-encoder.pt', 'v9-inverse-fit-metrics.json', 'v9-performance-43m.onnx', 'v9-performance-43m.pt', 'v9-phase3b-metrics.json']),
            ]:
                for name in names:
                    fp = folder / name
                    if fp.is_file():
                        sha_map[name] = hashlib.sha256(fp.read_bytes()).hexdigest()
                        z.write(fp, name)
            receipt = {{
                'gpu': torch.cuda.get_device_name(0),
                'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'files_sha256': sha_map,
                'ccu_used_upper_bound': round(float(meter.tick()), 4) if 'meter' in globals() else 0.0,
            }}
            z.writestr('v9-colab-receipt.json', json.dumps(receipt, indent=2))
        print("Saved FULL Phase 3A+3B package:", pkg_zip)
        print("ZIP SHA-256:", hashlib.sha256(pkg_zip.read_bytes()).hexdigest())
        print(json.dumps(receipt, indent=2))
    ''').strip() + "\n"
    ast.parse(cell_code)

    script_out = ROOT / "cloud" / "run_phase3b_colab_cell.py"
    script_out.write_text(cell_code, encoding="utf-8")

    # Also emit standalone .ipynb with optional unassign cell
    cells = [
        {
            "cell_type": "markdown",
            "id": "p3b-title",
            "metadata": {},
            "source": [
                "# Actor Studio v9 · Phase 3B：可微 43 肌逆向拟合 + 普拉奇克情绪轮中文神经表演模型\n",
                "直接粘贴下方代码单元到当前已开启的 G4 主机中运行，**无需释放 GPU**！\n",
            ],
        },
        {"cell_type": "code", "id": "p3b-run", "metadata": {}, "execution_count": None, "outputs": [], "source": cell_code.splitlines(keepends=True)},
        {
            "cell_type": "code",
            "id": "p3b-unassign",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "#@title 确认 Phase 3A+3B 全部完成并核对完 ZIP 后，手动运行此单元释放 GPU\n",
                "from google.colab import runtime\n",
                "if 'meter' in globals(): meter.stop.set()\n",
                "runtime.unassign()\n",
            ],
        },
    ]
    nb_out = ROOT / "cloud" / "v9_phase3b_colab.ipynb"
    nb_out.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "cells": cells,
                "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}, "accelerator": "GPU"},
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
        "source_bundle_sha256": src_sha,
        "arkit_map_sha256": arkit_sha,
    }


if __name__ == "__main__":
    print(json.dumps(build_phase3b_colab(), indent=2))
