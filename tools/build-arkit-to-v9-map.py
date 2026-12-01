"""Extract de-textured geometric 51-ARKit -> 4,078 outer dermal surface displacement basis (mm).

Uses assets/private/ten24-head/runtime/v8/face/face-fields.json + .bin and assets/v9/anatomy-colab-80k.npz
to produce a compact (~2.4 MB) pure-geometry correspondence file `assets/v9/arkit51-to-80k-surf.npz`
containing ZERO private textures, safe to upload to private Drive for Colab Phase 3B inverse muscle fitting.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.anatomy_v9 import DEFAULT_V8_GLB, load_v8_glb_meshes
from physics.muscle_atlas import smoothstep


def build_arkit_to_surf_map(
    anatomy_npz: Path,
    face_dir: Path = ROOT / "assets" / "private" / "ten24-head" / "runtime" / "v8" / "face",
    glb_path: Path = DEFAULT_V8_GLB,
    out_npz: Path | None = None,
) -> dict:
    anat = np.load(str(anatomy_npz), allow_pickle=False)
    n_surf = int(anat["n_surf"])
    surf_rest = anat["verts_rest"][:n_surf].astype(np.float64)

    meta = json.loads((face_dir / "face-fields.json").read_text(encoding="utf-8"))
    raw = (face_dir / meta["dataFile"]).read_bytes()
    dtypes = {"<u4": np.uint32, "<u2": np.uint16, "<i2": np.int16}
    sec = {}
    for k, s in meta["sections"].items():
        arr = np.frombuffer(raw, dtype=dtypes[s["dtype"]], count=s["count"], offset=s["offset"])
        sec[k] = arr.reshape(s["shape"])

    head_ids = sec["headIds"]          # (86054,)
    head_guides = sec["headGuides"]    # (86054, 4)
    head_weights = sec["headWeights"].astype(np.float64) / 65535.0
    head_falloff = sec["headFalloff"].astype(np.float64) / 65535.0
    guide_delta = sec["guideDelta"].astype(np.float64) * float(meta["localUnitsPerCode"])  # (37, 8485, 3)
    driven_channels = meta["drivenChannels"]
    head_mat = np.asarray(meta["headMatrix"], dtype=np.float64)
    R_scale = head_mat[:3, :3]  # converts Head local delta -> canonical mm delta

    # Map each of the 4,078 outer dermal vertices to its nearest active v8 Head vertex
    head_pos = load_v8_glb_meshes(glb_path)["Head"]["pos"]
    active_pos = head_pos[head_ids]
    tree = cKDTree(active_pos)
    dists, nn_row = tree.query(surf_rest, k=1)
    valid_surf = dists < 8.0

    # Reconstruct exact per-ARKit-channel 3D displacement (51, n_surf, 3) in canonical mm!
    # Also fold upperReleaseDelta into jawOpen (channel 24) for accurate open-mouth lip geometry
    n_ch = len(meta["faceChannels"])
    arkit_delta_mm = np.zeros((n_ch, n_surf, 3), dtype=np.float32)

    nn_g = head_guides[nn_row]         # (n_surf, 4)
    nn_w = head_weights[nn_row]        # (n_surf, 4)
    nn_f = head_falloff[nn_row] * valid_surf.astype(np.float64)  # (n_surf,)

    # Pre-unpack upperReleaseDelta onto guide table
    up_rel = np.zeros((meta["guideCount"], 3), dtype=np.float64)
    up_rel[sec["upperReleaseGuides"]] = sec["upperReleaseDelta"].astype(np.float64) * float(meta["localUnitsPerCode"])

    for slot_k, ch_idx in enumerate(driven_channels):
        gd = guide_delta[slot_k]       # (8485, 3)
        if ch_idx == meta["faceChannels"].index("jawOpen"):
            gd = gd + up_rel
        # Interpolate 4 guides -> local delta -> canonical mm delta
        local_d = np.einsum("ij,ijk->ik", nn_w, gd[nn_g]) * nn_f[:, None]
        mm_d = local_d @ R_scale.T
        arkit_delta_mm[ch_idx] = mm_d.astype(np.float32)

    # Build anatomical ROI weight mask for inverse muscle fitting:
    # - Emphasize lips (3.2), chin/mandible midline (2.4), mouth corners (2.2), brow/glabella (2.2), malar/nose (1.6)
    # - Explicitly DOWN-WEIGHT the legacy v8 nutcracker box-cut seam band (|x| in [26, 44], y in [-95, -62])
    #   so inverse fitting matches real human lip/chin/cheek geometry WITHOUT reproducing the v8 puppet cut!
    x, y, z = surf_rest[:, 0], surf_rest[:, 1], surf_rest[:, 2]
    ax = np.abs(x)
    roi_w = np.full(n_surf, 0.7, dtype=np.float64)
    w_lips = (ax < 26.0) & (y > -78.0) & (y < -50.0) & (z > 24.0)
    w_chin = (ax < 22.0) & (y > -104.0) & (y <= -78.0) & (z > 20.0)
    w_brow = (ax < 44.0) & (y > 8.0) & (y < 42.0) & (z > 8.0)
    w_malar = (ax > 16.0) & (ax < 46.0) & (y > -50.0) & (y < -12.0) & (z > 10.0)
    w_nose = (ax < 18.0) & (y > -46.0) & (y < -14.0) & (z > 26.0)
    roi_w[w_malar] = 1.6
    roi_w[w_nose] = 1.8
    roi_w[w_brow] = 2.2
    roi_w[w_chin] = 2.4
    roi_w[w_lips] = 3.2

    # Suppress legacy v8 vertical cut zone (|x| in [27, 43], y in [-94, -64]) so 70K continuum physics heals it!
    v8_cut_band = (
        np.exp(-0.5 * (((ax - 35.0) / 5.5) ** 2))
        * smoothstep(-98.0, -86.0, y)
        * (1.0 - smoothstep(-66.0, -56.0, y))
    )
    roi_w = roi_w * (1.0 - 0.85 * v8_cut_band)

    out_path = out_npz or (ROOT / "assets" / "v9" / f"arkit51-to-{str(anat['resolution']).replace('_', '-')}-surf.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        resolution=anat["resolution"],
        n_surf=np.int32(n_surf),
        face_channels=np.array(meta["faceChannels"]),
        arkit_delta_mm=arkit_delta_mm.astype(np.float16),
        roi_weights=roi_w.astype(np.float32),
    )
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "status": "PASS",
        "out_npz": str(out_path),
        "file_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha,
        "n_surf": n_surf,
        "max_jaw_open_mm": round(float(np.linalg.norm(arkit_delta_mm[24], axis=-1).max()), 2),
        "max_smile_mm": round(float(np.linalg.norm(arkit_delta_mm[43], axis=-1).max()), 2),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--anatomy", type=Path, default=ROOT / "assets" / "v9" / "anatomy-colab-80k.npz")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    print(json.dumps(build_arkit_to_surf_map(args.anatomy, out_npz=args.out), indent=2))
