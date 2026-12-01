"""Local RTX 4070 end-to-end smoke test of the exact Colab v9 pipeline before spending cloud CCU.

Verifies:
1. 84,906-tetrahedron 3-layer anatomy (anatomy-colab-80k.npz) solves Smile + TMJ 22 deg cleanly on CUDA
   with zero inversions, volume conservation, and measured VRAM/ms per pose.
2. Exact Colab Stage 1 (generate_dataset_v9.py: static + Kelvin-Voigt viscoelastic dynamic trajectories)
   -> Stage 2 (neural_soft_tissue.py: SVD subspace + SiLU Residual MLP + ONNX export + ORT inference)
   runs end-to-end with zero errors and exact rest-zero identity.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.cuda_soft_tissue import CudaSoftTissueSolver, SolverConfig
from physics.generate_dataset_v9 import generate_dataset
from physics.muscle_atlas import MUSCLE_COUNT, MUSCLE_INDEX
from physics.neural_soft_tissue import train_neural_soft_tissue


def test_80k_cuda_smoke() -> dict:
    s = CudaSoftTissueSolver(ROOT / "assets" / "v9" / "anatomy-colab-80k.npz", SolverConfig())
    a = np.zeros((2, MUSCLE_COUNT), dtype=np.float32)
    a[0, MUSCLE_INDEX["zygomaticus_major_L"]] = 0.90
    a[0, MUSCLE_INDEX["zygomaticus_major_R"]] = 0.90
    a[0, MUSCLE_INDEX["orbicularis_oculi_orbital_L"]] = 0.65
    a[0, MUSCLE_INDEX["orbicularis_oculi_orbital_R"]] = 0.65
    a[1, MUSCLE_INDEX["digastric_jaw_open"]] = 0.95
    tmj = np.array([[0.0, 0.0, 0.0], [np.deg2rad(22.0), 1.0, 0.0]], dtype=np.float32)

    if s.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = s.solve(a, tmj, max_iters=320)
    if s.device.type == "cuda":
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if s.device.type == "cuda" else 0.0

    poses = []
    min_expected = {"Smile_80K": 5.0, "TMJ_22deg_80K": 22.0}
    for i, name in enumerate(("Smile_80K", "TMJ_22deg_80K")):
        max_d = float(res["surf_disp"][i].norm(dim=-1).max())
        min_det = float(res["min_det_F"][i])
        vol = float(res["vol_ratio"][i])
        poses.append({"pose": name, "max_disp_mm": round(max_d, 2), "min_det_F": round(min_det, 4), "vol_ratio": round(vol, 4)})
        assert min_det > 0.10, f"80K inverted tet in {name}: min_det_F={min_det}"
        assert 0.95 <= vol <= 1.05, f"80K volume drift in {name}: vol={vol}"
        assert max_d >= min_expected[name], f"80K under-deformed in {name}: max_d={max_d:.2f} < {min_expected[name]}"
    return {
        "n_nodes": s.n_nodes,
        "n_tets": s.n_tets,
        "batch_2_ms": round(dt_ms, 1),
        "ms_per_pose_rtx4070": round(dt_ms / 2.0, 1),
        "peak_vram_gb_b2": round(vram_gb, 2),
        "poses": poses,
    }


def test_local_dataset_and_neural_field() -> dict:
    tmp_dir = ROOT / "assets" / "v9" / "_smoke_test"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shard_dir = tmp_dir / "shards"
    model_dir = tmp_dir / "models"
    anat_12k = ROOT / "assets" / "v9" / "anatomy-local-12k.npz"

    sim_rep = generate_dataset(
        anatomy_npz=anat_12k,
        out_dir=shard_dir,
        n_static=96,
        n_dynamic_trajs=8,
        traj_steps=16,
        batch_size=8,
        shard_size=96,
        static_iters=160,
        dynamic_iters=32,
        seed=123,
    )
    train_rep = train_neural_soft_tissue(
        shard_dir=shard_dir,
        anatomy_npz=anat_12k,
        out_dir=model_dir,
        epochs=25,
        batch_size=32,
        disp_rank=48,
        strain_rank=36,
        width=192,
        depth=3,
        seed=123,
    )
    assert train_rep["exact_rest_zero_err"] < 1e-6
    assert train_rep["onnx_cpu_latency_ms"] < 5.0
    shutil.rmtree(tmp_dir)
    return {"sim_smoke": sim_rep, "train_smoke": train_rep}


def main():
    r80 = test_80k_cuda_smoke()
    rpipe = test_local_dataset_and_neural_field()
    out = {"status": "PASS", "colab_80k_cuda_smoke": r80, "pipeline_e2e_smoke": rpipe}
    (ROOT / "evidence" / "v9-pipeline-smoke.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
