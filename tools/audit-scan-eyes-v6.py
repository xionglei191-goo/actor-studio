"""Inspect the donor or fitted scan's ocular surfaces in canonical millimetres."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_detailed_actor import Gltf

spec = importlib.util.spec_from_file_location("scan_fit", ROOT / "tools/fit-scanned-head.py")
fit = importlib.util.module_from_spec(spec)
sys.modules["scan_fit"] = fit
spec.loader.exec_module(fit)


def srgb_to_linear(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def audit_eyes(head_glb: Path, fit_json: Path | None, out_dir: Path):
    g = Gltf(head_glb)
    nodes = fit.nodes_world(g.doc)
    tex_path = ROOT / "assets/private/ten24-head/Textures/JPG/Eyes/Eyes_Balls_Diffuse.jpg"
    tex = np.asarray(Image.open(tex_path).convert("RGB"))

    fit_info = None
    if fit_json and fit_json.exists():
        fit_info = json.loads(fit_json.read_text(encoding="utf-8"))

    # Measure palpebral aperture X/Y spans on Head if present for anatomical centering diagnostics
    head_aperture = {}
    if "Head" in nodes:
        hm, hprims = nodes["Head"]
        hv = fit.transform(g.array(hprims[0]["attributes"]["POSITION"]), hm)
        for side in ("Left", "Right"):
            if "Lens " + side in nodes:
                lm, lprims = nodes["Lens " + side]
                lv = fit.transform(g.array(lprims[0]["attributes"]["POSITION"]), lm)
                lc = 0.5 * (lv.max(0) + lv.min(0))
                near = hv[(np.abs(hv[:, 0] - lc[0]) < 15.5) & (np.abs(hv[:, 1] - lc[1]) < 6.5) & (hv[:, 2] > lc[2] + 8.0)]
                if len(near):
                    head_aperture[side] = {
                        "rimMedianXY": np.median(near[:, :2], axis=0).tolist(),
                        "rimBoundsXY": [near[:, :2].min(0).tolist(), near[:, :2].max(0).tolist()],
                    }

    report = {}
    raw_axes = {}
    for side in ("Left", "Right"):
        results = {}
        for name in ("Realtime Eyeball " + side, "Lens " + side):
            matrix, primitives = nodes[name]
            p = primitives[0]
            local = g.array(p["attributes"]["POSITION"])
            v = fit.transform(local, matrix)
            center = (v.max(0) + v.min(0)) / 2
            back = v[v[:, 2] < center[2]]
            sol = np.linalg.lstsq(np.c_[2 * back, np.ones(len(back))], (back * back).sum(1), rcond=None)[0]
            sphere_center = sol[:3]
            radius = float(np.sqrt(sol[3] + np.sum(sphere_center**2)))
            delta = np.linalg.norm(v - sphere_center, axis=1) - radius

            top_idx = int(np.argmax(v[:, 2]))
            max_z_pt = v[top_idx]
            bulge_mask = (v[:, 2] > sphere_center[2] + radius * 0.70) & (delta > 0.25)
            if np.any(bulge_mask):
                w = np.maximum(1e-6, delta[bulge_mask])
                bulge_apex = np.average(v[bulge_mask], axis=0, weights=w)
            else:
                bulge_apex = max_z_pt

            info = {
                "vertices": len(v),
                "bounds": [v.min(0).tolist(), v.max(0).tolist()],
                "aabbCenter": center.tolist(),
                "posteriorSphereCenter": sphere_center.tolist(),
                "posteriorSphereRadius": radius,
                "sphereResidualMm": np.percentile(delta, [0, 10, 50, 90, 100]).tolist(),
                "anteriorMaxZPoint": max_z_pt.tolist(),
                "cornealBulgeApex": bulge_apex.tolist(),
            }

            if name.startswith("Realtime"):
                uv = g.array(p["attributes"]["TEXCOORD_0"])
                ij = np.clip(uv, 0, 1) * [tex.shape[1] - 1, tex.shape[0] - 1]
                col = tex[ij[:, 1].astype(int), ij[:, 0].astype(int)].astype(float) / 255.0
                col_lin = srgb_to_linear(col)
                front = v[:, 2] > center[2] + radius * 0.65
                dark = (col.mean(1) < 0.3) & front
                white = (col.mean(1) > 0.65) & front
                for label_name, mask in (("darkFront", dark), ("whiteFront", white)):
                    points = v[mask]
                    info[label_name] = {
                        "count": len(points),
                        "xyRadiusPercentile": (
                            np.percentile(np.linalg.norm(points[:, :2] - sphere_center[:2], axis=1), [0, 10, 50, 90, 100]).tolist()
                            if len(points)
                            else []
                        ),
                    }
                if np.any(dark):
                    uv_center = np.median(uv[dark], axis=0)
                    donor_iris_xyz = np.mean(v[dark], axis=0)
                else:
                    uv_center = np.array([0.5, 0.5])
                    donor_iris_xyz = max_z_pt
                uv_r = np.linalg.norm(uv - uv_center, axis=1)
                clean_sclera = front & (uv_r >= 0.185) & (uv_r <= 0.235)
                info["donorIrisUvCenter"] = uv_center.tolist()
                info["donorIrisCenter"] = donor_iris_xyz.tolist()
                if np.any(clean_sclera):
                    info["scleraSrgbMedian"] = np.median(col[clean_sclera], axis=0).tolist()
                    info["scleraLinearRgbMedian"] = np.median(col_lin[clean_sclera], axis=0).tolist()

                rad = np.linalg.norm(v[:, :2] - sphere_center[:2], axis=1)
                info["radialColor"] = []
                for a in np.arange(0, 11, 0.5):
                    mask = front & (rad >= a) & (rad < a + 0.5)
                    if mask.any():
                        info["radialColor"].append(
                            {
                                "fromMm": float(a),
                                "rgbMedian": np.median(col[mask], axis=0).tolist(),
                                "linearRgbMedian": np.median(col_lin[mask], axis=0).tolist(),
                                "samples": int(mask.sum()),
                            }
                        )
            else:
                # Derive anatomical corneal apex direction relative to posterior sphere center
                apex_blend = 0.68 * max_z_pt + 0.32 * bulge_apex
                rel = apex_blend - sphere_center
                raw_axes[side] = {
                    "yawRad": float(np.arctan2(rel[0], rel[2])),
                    "pitchRad": float(np.arctan2(rel[1], np.hypot(rel[0], rel[2]))),
                    "sphereCenter": sphere_center,
                }

            results[name] = info
        if side in head_aperture:
            results["palpebralAperture"] = head_aperture[side]
        if fit_info and "eyeRigidMotions" in fit_info and side in fit_info["eyeRigidMotions"]:
            results["identityRigidMotion"] = fit_info["eyeRigidMotions"][side]
        report[side] = results

    # Symmetrize horizontal nasal-kappa alignment around the cyclopean midline so
    # yaw=0, pitch=0 gazes cleanly straight forward without pseudo-strabismus.
    if "Left" in raw_axes and "Right" in raw_axes:
        left_sc = raw_axes["Left"]["sphereCenter"]
        right_sc = raw_axes["Right"]["sphereCenter"]
        mean_abs_kappa = 0.5 * (abs(raw_axes["Left"]["yawRad"]) + abs(raw_axes["Right"]["yawRad"]))
        # Account for any slight rigid-fit X asymmetry between Left and Right globes
        mid_x_shift = 0.5 * (left_sc[0] + right_sc[0])
        for side in ("Left", "Right"):
            sign = 1.0 if side == "Left" else -1.0
            sc = raw_axes[side]["sphereCenter"]
            asymmetry_comp = -mid_x_shift / max(12.0, report[side]["Lens " + side]["posteriorSphereRadius"])
            kappa_yaw = float(np.clip(sign * mean_abs_kappa + 0.65 * asymmetry_comp, -0.11, 0.11))
            kappa_pitch = float(np.clip(raw_axes[side]["pitchRad"], -0.035, 0.035))
            report[side]["Lens " + side]["opticalAxisAnglesRad"] = [kappa_yaw, kappa_pitch]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eye-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Audit scanned head ocular surfaces and texture radiometry.")
    parser.add_argument(
        "--head-glb",
        type=Path,
        default=ROOT / "assets/private/ten24-head/runtime/identity-fitted-head.glb",
        help="Path to head GLB file",
    )
    parser.add_argument(
        "--fit-json",
        type=Path,
        default=ROOT / "assets/private/ten24-head/runtime/identity-fit.json",
        help="Optional path to identity-fit.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "assets/private/ten24-head/runtime/v6",
        help="Output directory for eye-audit.json",
    )
    args = parser.parse_args()
    report = audit_eyes(args.head_glb, args.fit_json, args.out_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
