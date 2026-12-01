"""Export a trained v9 NeuralSoftTissueField (local 12K OR Colab A100 70K) into a compact browser Web Pack.

Produces:
  assets/v9/web-pack/v9-field-meta.json
  assets/v9/web-pack/v9-field-data.bin

Hot-swap ready: simply run this script pointing at either assets/v9/models-12k (local preview)
or assets/v9/models (Colab A100 70K production weights), and http://127.0.0.1:8767/ automatically
uses the upgraded neural soft-tissue field with zero frontend code changes!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.anatomy_v9 import DEFAULT_V8_GLB, load_v8_glb_meshes
from physics.muscle_atlas import MUSCLE_NAMES, MUSCLES, TMJ_HINGE_MM, langer_direction_field


def _node_transform_mats(glb_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return per-mesh (local_to_world_4x4, world_to_local_4x4) matrices from v8 GLB."""
    data = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + jlen])
    mats = {}
    for node in gltf["nodes"]:
        if "mesh" not in node:
            continue
        s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        qx, qy, qz, qw = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        R = np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ],
            dtype=np.float64,
        )
        t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R * s[None, :]
        M[:3, 3] = t
        mats[node["name"]] = (M, np.linalg.inv(M))
    return mats


def export_web_pack(
    anatomy_npz: Path,
    model_dir: Path,
    out_dir: Path,
    glb_path: Path = DEFAULT_V8_GLB,
) -> dict:
    anat = np.load(str(anatomy_npz), allow_pickle=False)
    ckpt = torch.load(str(model_dir / "v9-soft-tissue-field.pt"), map_location="cpu", weights_only=False)
    basis = np.load(str(model_dir / "v9-soft-tissue-basis.npz"), allow_pickle=False)

    cfg = ckpt["config"]
    sd = ckpt["state_dict"]
    n_surf = int(anat["n_surf"])
    assert n_surf == int(ckpt["n_surf"]), f"Anatomy n_surf {n_surf} != model n_surf {ckpt['n_surf']}"

    meshes = load_v8_glb_meshes(glb_path)
    mats = _node_transform_mats(glb_path)
    head_pos = meshes["Head"]["pos"]
    brows_pos = meshes["Brows"]["pos"]
    teeth_pos = meshes["Teeth"]["pos"]

    # Bind Brows vertices to nearest outer dermal tet surface vertex (fast KDTree, <0.1s)
    from scipy.spatial import cKDTree

    surf_pos = anat["verts_rest"][:n_surf].astype(np.float64)
    tree_surf = cKDTree(surf_pos)
    brow_dists, brow_vid = tree_surf.query(brows_pos, k=1)
    brow_vid = brow_vid.astype(np.uint16)
    brow_weight = np.clip(1.0 - np.maximum(0.0, brow_dists - 6.0) / 8.0, 0.0, 1.0).astype(np.float32)

    # Compute Langer unit direction & vascular density on outer dermal surface vertices
    surf_langer = langer_direction_field(surf_pos).astype(np.float32)
    surf_vascular = anat["surf_vascular"].astype(np.float32)

    # Quantize Head binding arrays compactly (uint32 v8_idx, uint16 tri_vid, uint16 bary/blend -> ~2.0 MB!)
    bind_v8_idx = anat["bind_v8_idx"].astype(np.uint32)
    bind_tri_vid = anat["bind_tri_vid"].astype(np.uint16)
    bind_bary_u16 = np.round(np.clip(anat["bind_bary"], 0.0, 1.0) * 65535.0).astype(np.uint16)
    bind_blend_u16 = np.round(np.clip(anat["bind_blend"], 0.0, 1.0) * 65535.0).astype(np.uint16)
    lower_oral_idx = (
        anat["lower_oral_idx"].astype(np.uint32)
        if "lower_oral_idx" in anat
        else np.zeros(0, dtype=np.uint32)
    )
    lower_teeth_idx = np.where(anat["lower_teeth_vert_mask"].astype(bool))[0].astype(np.uint32)

    # Pack binary sections (4-byte aligned)
    chunks: list[bytes] = []
    sections: dict[str, dict] = {}
    offset = 0

    def add_arr(name: str, arr: np.ndarray):
        nonlocal offset
        a = np.ascontiguousarray(arr)
        raw = a.tobytes()
        # 4-byte align
        pad = (4 - (len(raw) % 4)) % 4
        sections[name] = {
            "offset": offset,
            "count": int(a.size),
            "shape": list(a.shape),
            "dtype": a.dtype.str,
        }
        chunks.append(raw + (b"\x00" * pad))
        offset += len(raw) + pad

    # 1. NeuralSoftTissueField weights (exact float32 for zero quantization error in browser JS!)
    add_arr("in_scale", sd["in_scale"].numpy().astype(np.float32))
    add_arr("in_proj_w", sd["in_proj.weight"].numpy().astype(np.float32))
    add_arr("in_proj_b", sd["in_proj.bias"].numpy().astype(np.float32))
    for i in range(cfg["depth"]):
        for sub in ("fc1.weight", "fc1.bias", "norm1.weight", "norm1.bias", "fc2.weight", "fc2.bias", "norm2.weight", "norm2.bias"):
            key = f"blocks.{i}.{sub}"
            add_arr(f"b{i}_{sub.replace('.', '_')}", sd[key].numpy().astype(np.float32))
    add_arr("head_disp_w", sd["head_disp.weight"].numpy().astype(np.float32))
    add_arr("head_disp_b", sd["head_disp.bias"].numpy().astype(np.float32))
    add_arr("head_strain_w", sd["head_strain.weight"].numpy().astype(np.float32))
    add_arr("head_strain_b", sd["head_strain.bias"].numpy().astype(np.float32))

    # 2. Zero-centered SVD spatial bases (int16 scaled for compact 2-byte storage & instant JS Float32 decode!)
    bd = basis["basis_disp"].astype(np.float32)     # (Rd, n_surf*3)
    bs = basis["basis_strain"].astype(np.float32)   # (Rs, n_surf*3)
    bd_scale = float(max(np.abs(bd).max(), 1e-6)) / 32767.0
    bs_scale = float(max(np.abs(bs).max(), 1e-6)) / 32767.0
    add_arr("basis_disp_i16", np.round(bd / bd_scale).astype(np.int16))
    add_arr("basis_strain_i16", np.round(bs / bs_scale).astype(np.int16))

    # 3. Surface biophysics & v8 Head / Brows / Teeth / Oral binding
    add_arr("surf_langer", surf_langer)
    add_arr("surf_vascular", surf_vascular)
    add_arr("bind_v8_idx", bind_v8_idx)
    add_arr("bind_tri_vid", bind_tri_vid)
    add_arr("bind_bary_u16", bind_bary_u16)
    add_arr("bind_blend_u16", bind_blend_u16)
    add_arr("lower_oral_idx", lower_oral_idx)
    add_arr("lower_teeth_idx", lower_teeth_idx)
    add_arr("brow_vid", brow_vid)
    add_arr("brow_weight", brow_weight)

    blob = b"".join(chunks)
    sha256 = hashlib.sha256(blob).hexdigest()

    metrics_fp = model_dir / "v9-soft-tissue-metrics.json"
    train_metrics = json.loads(metrics_fp.read_text(encoding="utf-8")) if metrics_fp.is_file() else {}

    meta = {
        "schema": 1,
        "resolution": str(anat["resolution"]),
        "n_tets": int(len(anat["tets"])),
        "n_surf": n_surf,
        "head_count": int(len(head_pos)),
        "brow_count": int(len(brows_pos)),
        "teeth_count": int(len(teeth_pos)),
        "model_config": cfg,
        "basis_disp_scale": bd_scale,
        "basis_strain_scale": bs_scale,
        "tmj_hinge_mm": TMJ_HINGE_MM.tolist(),
        "head_world_from_local": mats["Head"][0].tolist(),
        "head_local_from_world": mats["Head"][1].tolist(),
        "brows_world_from_local": mats["Brows"][0].tolist(),
        "brows_local_from_world": mats["Brows"][1].tolist(),
        "teeth_world_from_local": mats["Teeth"][0].tolist(),
        "teeth_local_from_world": mats["Teeth"][1].tolist(),
        "tongue_world_from_local": mats["Tongue"][0].tolist(),
        "tongue_local_from_world": mats["Tongue"][1].tolist(),
        "muscle_names": list(MUSCLE_NAMES),
        "muscle_tau_act": [float(m.tau_act_s) for m in MUSCLES],
        "muscle_tau_rel": [float(m.tau_rel_s) for m in MUSCLES],
        "data_file": "v9-field-data.bin",
        "data_bytes": len(blob),
        "data_sha256": sha256,
        "train_metrics": train_metrics,
        "sections": sections,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "v9-field-data.bin"
    meta_path = out_dir / "v9-field-meta.json"
    bin_path.write_bytes(blob)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "status": "PASS",
        "resolution": meta["resolution"],
        "n_tets": meta["n_tets"],
        "n_surf": n_surf,
        "bin_mb": round(len(blob) / (1024 * 1024), 2),
        "sha256": sha256,
        "out_dir": str(out_dir),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--anatomy", type=Path, default=ROOT / "assets" / "v9" / "anatomy-local-12k.npz")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "assets" / "v9" / "models-12k")
    ap.add_argument("--out", type=Path, default=ROOT / "assets" / "v9" / "web-pack")
    args = ap.parse_args()
    print(json.dumps(export_web_pack(args.anatomy, args.model_dir, args.out), indent=2))
