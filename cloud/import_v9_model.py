"""SHA-256 Verified Local Importer for Colab A100 Trained v9 Soft-Tissue Models.

Usage:
  .\\.env\\Scripts\\python.exe cloud/import_v9_model.py path/to/Actor_Studio_v9_Colab_Result.zip
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.neural_soft_tissue import INPUT_DIM


def import_v9_archive(zip_path: Path, expected_zip_sha: str | None = None) -> dict:
    raw_zip = zip_path.read_bytes()
    actual_zip_sha = hashlib.sha256(raw_zip).hexdigest()
    if expected_zip_sha:
        assert actual_zip_sha == expected_zip_sha, f"ZIP SHA mismatch: {actual_zip_sha} != {expected_zip_sha}"

    dest = ROOT / "assets" / "v9" / "models"
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as z:
        receipt = json.loads(z.read("v9-colab-receipt.json").decode("utf-8"))
        sha_map = receipt["files_sha256"]
        for name, exp_sha in sha_map.items():
            blob = z.read(name)
            got_sha = hashlib.sha256(blob).hexdigest()
            assert got_sha == exp_sha, f"Corrupt file {name}: {got_sha} != {exp_sha}"
            tmp = dest / (name + ".incoming")
            tmp.write_bytes(blob)
            tmp.replace(dest / name)
        if "sim-manifest.json" in z.namelist():
            (dest / "sim-manifest.json").write_bytes(z.read("sim-manifest.json"))

    # Verify ONNX execution & exact rest-zero identity locally
    onnx_fp = dest / "v9-soft-tissue-field.onnx"
    basis_fp = dest / "v9-soft-tissue-basis.npz"
    basis = np.load(str(basis_fp), allow_pickle=False)
    n_surf = int(basis["n_surf"])

    sess = ort.InferenceSession(str(onnx_fp), providers=["CPUExecutionProvider"])
    c_d0, c_s0 = sess.run(None, {"state_vec": np.zeros((1, INPUT_DIM), dtype=np.float32)})
    assert np.isfinite(c_d0).all() and np.isfinite(c_s0).all()
    rest_err = float(np.abs(c_d0).max() + np.abs(c_s0).max())
    assert rest_err < 1e-4, f"Imported ONNX violates exact rest-zero identity: {rest_err}"

    # Verify Phase 3B performance ONNX if included in combined Actor_Studio_v9_Full_3A_3B_Result.zip
    perf_verify = None
    perf_onnx = dest / "v9-performance-43m.onnx"
    if perf_onnx.is_file():
        psess = ort.InferenceSession(str(perf_onnx), providers=["CPUExecutionProvider"])
        in_shapes = {i.name: i.shape for i in psess.get_inputs()}
        d_model = int(in_shapes["state"][2])
        m56, st_next = psess.run(
            None,
            {
                "audio": np.zeros((1, 8, 67), dtype=np.float32),
                "affect": np.zeros((1, 14), dtype=np.float32),
                "state": np.zeros((2, 1, d_model), dtype=np.float32),
            },
        )
        assert m56.shape == (1, 8, 56) and np.isfinite(m56).all() and np.isfinite(st_next).all()
        perf_verify = {"frames": 8, "out_dim": 56, "d_model": d_model, "finite": True}

    receipt["imported_zip_sha256"] = actual_zip_sha
    receipt["local_verify"] = {
        "n_surf": n_surf,
        "disp_rank": int(c_d0.shape[-1]),
        "strain_rank": int(c_s0.shape[-1]),
        "rest_zero_err": rest_err,
        "phase3b_perf": perf_verify,
    }
    # Auto-refresh browser web-pack so http://127.0.0.1:8767/ seamlessly upgrades to Colab 70K weights!
    anat_80k = ROOT / "assets" / "v9" / "anatomy-colab-80k.npz"
    if anat_80k.is_file():
        import importlib.util

        spec = importlib.util.spec_from_file_location("export_v9_web_pack", ROOT / "tools" / "export-v9-web-pack.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        receipt["web_pack"] = mod.export_web_pack(anat_80k, dest, ROOT / "assets" / "v9" / "web-pack")
    (ROOT / "evidence" / "v9-colab-import.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("zip_path", type=Path)
    ap.add_argument("--sha256", type=str, default=None)
    args = ap.parse_args()
    print(json.dumps(import_v9_archive(args.zip_path, args.sha256), indent=2))
