"""Build an isolated, bounded monocular depth-prior candidate for the fitted scan."""

import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from build_detailed_actor import Gltf
from landmarks import detector
from PIL import Image
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "assets/private/ten24-head/runtime"
OUT = BASE / "v7"
PROOF = ROOT / "evidence/identity-depth-v7"
BASE_RENDER = ROOT / "evidence/eyelid-v6/hair/native/v6-actual-reference.png"
RENDER_REPORT = BASE_RENDER.parent / "v6-webgl.json"
REFERENCE = ROOT / "reference/model.png"
TASK = ROOT / ".cache/face_landmarker.task"
spec = importlib.util.spec_from_file_location(
    "scanned", Path(__file__).with_name("fit-scanned-head.py")
)
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)
FRAME = [
    10,
    109,
    338,
    67,
    297,
    103,
    332,
    116,
    345,
    123,
    352,
    117,
    346,
    50,
    280,
    101,
    330,
    205,
    425,
    187,
    411,
    234,
    454,
    93,
    323,
    132,
    361,
]
REGIONS = {
    "noseBridge": [
        168,
        6,
        197,
        195,
        5,
        4,
        1,
        19,
        94,
        2,
        97,
        326,
        45,
        275,
        98,
        327,
        220,
        440,
        115,
        344,
    ],
    "lips": fit.FEATURES["mouth"],
    "periorbital": fit.FEATURES["brows"]
    + [
        226,
        130,
        25,
        110,
        24,
        23,
        22,
        26,
        112,
        243,
        446,
        359,
        255,
        339,
        254,
        253,
        252,
        256,
        341,
        463,
    ],
}
STABLE_TRAIN = range(6)
STABLE_TEST = [6, 7, 8]
# Scale, roll in degrees, x/y translation and gamma. No source D or camera is
# inferred from these crops; they probe only sensitivity of the same estimator.
PERTURB = [
    (1, 0, 0, 0, 1),
    (0.94, 0, 9, -4, 1),
    (1.07, 0, -7, 4, 1),
    (0.98, -3, 0, 2, 0.92),
    (1.02, 2.5, 1, 0, 1.09),
    (1, 0, 0, 0, 0.84),
    (0.92, 2.1, -8, 3, 1.14),
    (1.06, -2, 7, -1, 0.88),
    (1, 0.8, 5, 4, 1.19),
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_image(p):
    return np.asarray(Image.open(p).convert("RGB"))


def detect(model, img):
    r = model.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))
    )
    if len(r.face_landmarks) != 1:
        raise ValueError("The one-face crop is not detectable")
    return np.asarray([[p.x, p.y, p.z] for p in r.face_landmarks[0]])


def extract_variants(model, img, base_points, ipd):
    h, w = img.shape[:2]
    iris = base_points[[468, 473], :2] * [w, h]
    center = iris.mean(0)
    dx = iris[1] - iris[0]
    span = np.linalg.norm(dx)
    angle = np.degrees(np.arctan2(dx[1], dx[0]))
    target_span = 128.0
    records = []
    for scale, roll, tx, ty, gamma in PERTURB:
        mat = cv2.getRotationMatrix2D(
            tuple(center), angle + roll, target_span * scale / span
        )
        mat[:, 2] += np.array([320 + tx, 245 + ty]) - center
        crop = cv2.warpAffine(
            img,
            mat,
            (640, 640),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if gamma != 1:
            lut = np.rint((np.arange(256) / 255) ** gamma * 255).astype("u1")
            crop = cv2.LUT(crop, lut)
        lm = detect(model, crop)
        records.append(-lm[:, 2] * 640 * (ipd / (target_span * scale)))
    return np.array(records)


def robust_fit(x, y):
    w = np.ones(len(y))
    coef = np.zeros(x.shape[1])
    for _ in range(9):
        coef = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]
        e = y - x @ coef
        s = max(0.3, float(1.4826 * np.median(abs(e - np.median(e)))))
        w = np.sqrt(np.minimum(1.0, 1.5 * s / np.maximum(abs(e), 1e-6)))
    return coef


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def skin_anchors(glb, raw_render, project):
    nodes = fit.nodes_world(glb.doc)
    head = fit.make_surface(glb, nodes, "Head", project)
    width, height = Image.open(BASE_RENDER).size
    xy = raw_render[:, :2] * [width, height]
    all_ids = sorted(set(FRAME).union(fit.EYES[0] + fit.EYES[1], *REGIONS.values()))
    world = np.full((478, 3), np.nan)
    miss = np.full(478, np.inf)
    for i in all_ids:
        q, e = head.point(xy[i], 1.8)
        if q is not None:
            world[i] = q
            miss[i] = e
    lenses = {
        side: fit.make_surface(glb, nodes, "Lens " + side, project)
        for side in ["Left", "Right"]
    }
    remapped = fit.snap_visible_lids(world, miss, xy, head, lenses, project)
    return world, remapped


def local_gate(p):
    # Fully lock the openings, lenses, lashes and eyelid margin to preserve
    # ocular contact. Only brow and surrounding orbit tissue may change depth.
    x, y, z = p.T
    eye = np.sqrt(((abs(x) - 29.0) / 15.3) ** 2 + ((y - 0.7) / 6.6) ** 2)
    spread = fit.ramp(1.05, 1.53, eye)[0]
    depth = fit.ramp(-26.0, -4.0, z)[0]
    border = fit.ramp(-102, -79, y)[0] * (1 - fit.ramp(33, 52, y)[0])
    return spread * depth * border * (1 - fit.ramp(51, 70, abs(x))[0])


class DepthField:
    def __init__(self, world, ids, targets, weights):
        # Matched bilateral basis pairs force identity evidence to be symmetric;
        # an asymmetric expression is not baked into the neutral rest depth.
        self.centers = np.asarray(
            [(0, y) for y in [-3, -12, -22, -30, -46, -54, -61, -69]]
            + [(x, y) for x in [9, 20] for y in [-12, -27, -49, -60]]
            + [(x, y) for x in [18, 31, 45] for y in [-13, 13, 23]],
            float,
        )
        self.sigma = np.r_[np.full(8, 8.4), np.full(8, 9.2), np.full(9, 10.0)]
        design = self.basis(world[ids]) * local_gate(world[ids])[:, None]
        w = np.sqrt(weights)
        self.coef = np.linalg.lstsq(
            np.vstack([design * w[:, None], np.diag(np.full(len(self.sigma), 0.76))]),
            np.r_[targets * w, np.zeros(len(self.sigma))],
            rcond=1e-9,
        )[0]

    def basis(self, p):
        xy = p[:, :2]
        s2 = self.sigma**2
        left = np.exp(-0.5 * cdist(xy, self.centers, "sqeuclidean") / s2)
        mirror = self.centers.copy()
        mirror[:, 0] *= -1
        right = np.exp(-0.5 * cdist(xy, mirror, "sqeuclidean") / s2)
        return np.where(self.centers[:, 0] == 0, left, left + right)

    def delta(self, p):
        x, y = p[:, 0], p[:, 1]
        limit = (
            1.45
            + 1.85 * np.exp(-0.5 * ((x / 14) ** 2 + ((y + 20) / 19) ** 2))
            + 0.65 * np.exp(-0.5 * ((x / 24) ** 2 + ((y + 55) / 12) ** 2))
        )
        raw = self.basis(p) @ self.coef
        return limit * np.tanh(raw / limit) * local_gate(p)


def move(position, field, origin):
    z = field.delta(position)
    ray = (position - origin) / (position[:, 2] - origin[2])[:, None]
    return position + ray * z[:, None]


def deform(g, field, camera):
    nodes = fit.nodes_world(g.doc)
    changes = {}
    for name, (mat, prims) in nodes.items():
        distances = []
        min_det = 1.0
        max_det = 1.0
        lateral = 0.0
        for pr in prims:
            attrs = pr["attributes"]
            pos = g.array(attrs["POSITION"])
            norm = g.array(attrs["NORMAL"])
            wp = fit.transform(pos, mat)
            nworld = fit.unit(norm @ np.linalg.inv(mat[:3, :3]))
            if name not in ["Head", "Brows"]:
                distances.extend([0.0])
                continue
            out = wp.copy()
            newn = nworld.copy()
            for start in range(0, len(wp), 4096):
                p = wp[start : start + 4096]
                end = start + len(p)
                out[start:end] = move(p, field, camera)
                jac = np.empty((len(p), 3, 3))
                step = 0.025
                for k in range(3):
                    e = np.eye(3)[k] * step
                    jac[:, :, k] = (
                        move(p + e, field, camera) - move(p - e, field, camera)
                    ) / (2 * step)
                det = np.linalg.det(jac)
                min_det = min(min_det, float(det.min()))
                max_det = max(max_det, float(det.max()))
                newn[start:end] = fit.unit(
                    np.linalg.solve(jac.transpose(0, 2, 1), nworld[start:end, :, None])[
                        :, :, 0
                    ]
                )
            assert min_det > 0.78 and max_det < 1.23
            fit.write_attr(
                g,
                attrs["POSITION"],
                fit.transform(out, np.linalg.inv(mat)),
                limits=True,
            )
            fit.write_attr(g, attrs["NORMAL"], fit.unit(newn @ mat[:3, :3]))
            distances.extend((out[:, 2] - wp[:, 2]).tolist())
            lateral = max(
                lateral, float(np.linalg.norm(out[:, :2] - wp[:, :2], axis=1).max())
            )
        changes[name] = {
            "minimumZmm": min(distances),
            "maximumZmm": max(distances),
            "minimumJacobian": min_det,
            "maximumJacobian": max_det,
            "maximumProjectionPreservingXYMm": lateral,
        }
    return changes


def gauge_differences(target, other, world, frame, scale):
    # Changing camera distance / crop shifts the relative origin. Small roll or
    # pitch errors make a depth ramp. Estimate these nuisance components only
    # on an independent broad support; the nose, lips and orbit are excluded.
    design = np.c_[np.ones(len(world)), world[:, 0] / 60, world[:, 1] / 70]
    all_delta = (target - other) * scale
    return np.array(
        [d - design @ robust_fit(design[frame], d[frame]) for d in all_delta]
    )


def depth_gain_sensitivity(target, source, world, frame, scale, groups):
    """Test whether a global relative-Z gain explains each apparent local change."""
    residuals = []
    gains = []
    for photo, render in zip(target, source):
        design = np.c_[
            np.ones(len(world)),
            world[:, 0] / 60,
            world[:, 1] / 70,
            render - np.median(render[frame]),
        ]
        delta = photo - render
        coef = robust_fit(design[frame], delta[frame])
        residuals.append((delta - design @ coef) * scale)
        gains.append(float(1 + coef[-1]))

    def stable_mask(samples):
        signal = np.median(samples[list(STABLE_TRAIN)], axis=0)
        nuisance = 1.4826 * np.median(abs(samples[list(STABLE_TRAIN)] - signal), axis=0)
        same = (np.sign(samples[list(STABLE_TRAIN)]) == np.sign(signal)).mean(0)
        return signal, (abs(signal) >= np.maximum(0.65, 1.5 * nuisance)) & (same >= 0.8)

    fixed = gauge_differences(target, source, world, frame, scale)
    residuals = np.asarray(residuals)
    a, sa = stable_mask(fixed)
    b, sb = stable_mask(residuals)
    summary = {}
    for region, indices in groups.items():
        keep = sa[indices] & sb[indices] & (np.sign(a[indices]) == np.sign(b[indices]))
        summary[region] = {
            "gaugeFixedMedianRangeMm": [float(min(a[indices])), float(max(a[indices]))],
            "gaugeFreeMedianRangeMm": [float(min(b[indices])), float(max(b[indices]))],
            "gaugeFreeAllNineMedianRangeMm": [
                float(x)
                for x in np.percentile(np.median(residuals, axis=0)[indices], [0, 100])
            ],
            "stableWithSameDirectionUnderBoth": int(keep.sum()),
            "count": len(indices),
        }
    return {
        "anchorLandmarks": frame.tolist(),
        "relativeDepthGainByVariant": gains,
        "relativeGainRange": [min(gains), max(gains)],
        "regionalResiduals": summary,
        "procedure": "Add exactly one depth gain to the robust offset and image-plane tilt. Estimate it using the same broad forehead/cheek frame, excluding all nose, lip and periorbital target landmarks.",
        "matchedScaleCandidateStatus": "negative / research only"
        if all(x["stableWithSameDirectionUnderBoth"] == 0 for x in summary.values())
        else "requires independent depth evidence",
    }


def calibrated_scale(source, world, optical, groups, frame):
    all_points = np.array(sorted(set(frame).union(*groups.values())))
    training = all_points[np.arange(len(all_points)) % 3 != 1]
    hold = all_points[np.arange(len(all_points)) % 3 == 1]
    prior = np.median(source[list(STABLE_TRAIN)], axis=0)
    design = np.c_[np.ones(len(world)), world[:, 0] / 60, world[:, 1] / 70, prior]
    coef = robust_fit(design[training], -optical[training])
    error = design @ coef + optical
    return float(coef[3]), {
        "slopeMmPerPriorMm": float(coef[3]),
        "holdoutCount": len(hold),
        "holdoutRmseMm": rms(error[hold]),
        "trainingCount": len(training),
        "holdoutByRegionMm": {
            region: rms(error[np.intersect1d(ids, hold)])
            for region, ids in groups.items()
            if len(np.intersect1d(ids, hold))
        },
        "note": "Validation against the frozen scanned mesh at matched detector locations. It does not validate the subject in the original photograph.",
    }


def get_data():
    key = json.loads((BASE / "identity-fit.json").read_text("utf8"))
    ipd = key["serializedGeometryChecks"]["fittedEyeCenterDistanceMm"]
    frozen = BASE / "identity-fitted-head.glb"
    if sha(frozen) != key["candidateSHA256"]:
        raise ValueError("Missing the exact prior identity fit")
    view = json.loads(RENDER_REPORT.read_text("utf8"))["shots"][BASE_RENDER.name]
    if sha(BASE_RENDER) != view["pngSHA256"]:
        raise ValueError("Baseline rendering and camera differ")
    cp = view["camera"]
    project, _ = fit.source_projection(
        {"projectionMatrix": cp["projection"], "cameraWorld": cp["world"]},
        (cp["width"], cp["height"]),
    )
    camera = fit.matrix(cp["world"])[:3, 3]
    with detector(TASK) as model:
        portrait = read_image(REFERENCE)
        baseline = read_image(BASE_RENDER)
        target_raw = np.array(
            json.loads((ROOT / ".cache/portrait-landmarks.json").read_text("utf8"))[
                "landmarks"
            ]
        )
        scan_raw = detect(model, baseline)
        target = extract_variants(model, portrait, target_raw, ipd)
        source = extract_variants(model, baseline, scan_raw, ipd)
    glb = Gltf(frozen)
    world, snapped = skin_anchors(glb, scan_raw, project)
    optical = project(world)[1]
    frame = np.array([i for i in FRAME if np.isfinite(world[i, 0])])
    groups = {
        k: [i for i in ids if np.isfinite(world[i, 0])] for k, ids in REGIONS.items()
    }
    return (
        glb,
        world,
        frame,
        groups,
        optical,
        project,
        camera,
        target,
        source,
        ipd,
        snapped,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PROOF.mkdir(parents=True, exist_ok=True)
    (
        glb,
        world,
        frame,
        groups,
        optical,
        project,
        camera,
        target,
        source,
        ipd,
        snapped,
    ) = get_data()
    scale, validation = calibrated_scale(source, world, optical, groups, frame)
    if not 0.35 < scale < 1.8:
        raise ValueError(
            f"Scan-calibrated depth scale outside exploratory bounds: {scale}"
        )
    prior = gauge_differences(target, source, world, frame, scale)
    center = np.median(prior[list(STABLE_TRAIN)], axis=0)
    mad = 1.4826 * np.median(abs(prior[list(STABLE_TRAIN)] - center), axis=0)
    sign = (np.sign(prior[list(STABLE_TRAIN)]) == np.sign(center)).mean(0)
    conversion = (camera[2] - world[:, 2]) / optical
    ids = []
    labels = []
    weights = []
    withheld = {}
    tracks = {}
    for region, indices in groups.items():
        base_weight = {"noseBridge": 1.0, "lips": 0.7, "periorbital": 0.55}[region]
        hold = indices[1::3]
        withheld[region] = hold
        tracks[region] = {}
        for i in indices:
            stable = abs(center[i]) >= max(0.65, 1.5 * mad[i]) and sign[i] >= 0.80
            tracks[region][str(i)] = {
                "referenceMinusScanPriorMm": round(float(center[i]), 4),
                "nuisanceMadMm": round(float(mad[i]), 4),
                "sameDirectionFraction": round(float(sign[i]), 3),
                "stabilityPass": bool(stable),
                "heldOut": i in hold,
            }
            if i in hold:
                continue
            # Stable signed changes are weighted, unreliable features pull the
            # local prior back toward the actual scan. The single-photo target
            # receives a conservative gain even when nuisance stability is high.
            ids.append(i)
            labels.append(float(center[i] * conversion[i] * 0.75) if stable else 0.0)
            weights.append(
                base_weight * (1 if stable else 0.3) / (1 + (mad[i] / 1.6) ** 2)
            )
    field = DepthField(world, np.asarray(ids), np.asarray(labels), np.asarray(weights))
    predicted = np.zeros(478)
    ok = np.flatnonzero(np.isfinite(world[:, 0]))
    predicted[ok] = field.delta(world[ok]) / conversion[ok]
    tests = np.median(prior[STABLE_TEST], axis=0)
    region_info = {}
    for region, indices in groups.items():
        h = withheld[region]
        region_info[region] = {
            "valid": len(indices),
            "stable": sum(x["stabilityPass"] for x in tracks[region].values()),
            "heldOutLandmarks": h,
            "heldOutPriorRmsBeforeMm": rms(tests[h]),
            "heldOutPriorRmsAfterMm": rms(tests[h] - predicted[h]),
            "meanAppliedCanonicalZMm": float(np.mean(field.delta(world[indices]))),
            "maxAbsAppliedCanonicalZMm": float(abs(field.delta(world[indices])).max()),
        }
    component = deform(glb, field, camera)
    dest = OUT / "identity-depth-candidate.glb"
    tmp = OUT / "identity-depth-tmp.glb"
    glb.write(tmp)
    tmp.replace(dest)
    orig = Gltf(BASE / "identity-fitted-head.glb")
    fresh = Gltf(dest)
    reference_nodes = fit.nodes_world(orig.doc)
    new_nodes = fit.nodes_world(fresh.doc)
    reproj = 0.0
    locked = []
    for name, (mat, prims) in reference_nodes.items():
        for a, b in zip(prims, new_nodes[name][1]):
            for k in a["attributes"]:
                if k not in ("POSITION", "NORMAL") or name not in ["Head", "Brows"]:
                    assert np.array_equal(
                        orig.array(a["attributes"][k]), fresh.array(b["attributes"][k])
                    )
            assert np.array_equal(orig.array(a["indices"]), fresh.array(b["indices"]))
            if name in ["Head", "Brows"]:
                p = fit.transform(orig.array(a["attributes"]["POSITION"]), mat)
                q = fit.transform(fresh.array(b["attributes"]["POSITION"]), mat)
                reproj = max(
                    reproj,
                    float(np.linalg.norm(project(p)[0] - project(q)[0], axis=1).max()),
                )
            else:
                locked.append(name)
    if reproj > 0.001:
        raise ValueError(f"Frontal correspondence changed {reproj} pixels")
    rings = [i for i in fit.EYES[0] + fit.EYES[1] if np.isfinite(world[i, 0])]
    lid = max(abs(field.delta(world[rings])))
    diagnostics = {
        "sourceGLBSHA256": sha(BASE / "identity-fitted-head.glb"),
        "candidateSHA256": sha(dest),
        "referenceSHA256": sha(REFERENCE),
        "baselineRenderSHA256": sha(BASE_RENDER),
        "landmarkerSHA256": sha(TASK),
        "sourceCameraFile": str(RENDER_REPORT.relative_to(ROOT)),
        "reference": "https://github.com/google-ai-edge/mediapipe/wiki/MediaPipe-Face-Mesh#face-geometry-module",
        "candidate": "identity-depth-candidate.glb",
        "baselineAssumedInterocularScaleMm": ipd,
        "absoluteScanDepthCalibration": validation,
        "globalDepthGainAblation": depth_gain_sensitivity(
            target, source, world, frame, scale, groups
        ),
        "releaseDecision": "Retain the fixed-Z-scale GLB as an exploratory comparison only. The free relative scale is unobserved and removes or reverses the local signal. Keep the current fitted head for rendering.",
        "regionalTests": region_info,
        "frozenOralAndEyeParts": sorted(set(locked)),
        "componentChanges": component,
        "maxFrontalReprojectionDifferencePx": reproj,
        "sampledLidMarginMaxZMm": float(lid),
        "occludedSourceLidsRemapped": len(snapped),
        "regionSignals": tracks,
        "hypothesis": "Same-model depth residual between portrait and scan render under matched framing. A robust nuisance plane absorbs uncertain offset, camera pitch and yaw. Ocular openings, globes and oral inserts are held fixed. Bilaterally symmetric smooth depth displacements run along the calibrated camera rays.",
        "limits": [
            "A single portrait supplies a relative learned depth prior. Neither absolute nose projection nor the true side profile can be validated for this person.",
            "Inter-eye scale is inherited from the previous fit. Both identity and expression influence the input image. Categorical emotion and zero-expression identity cannot be separated.",
            "Only anterior external brow/under-eye skin is eligible; the bony eye socket and cornea are not recoverable from this portrait.",
            "Perturbations are multiple versions of the same images, not independent photos of the target.",
        ],
    }
    (OUT / "identity-depth.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    np.savez_compressed(
        PROOF / "matched-depth-probes.npz",
        reference=target,
        baseline=source,
        world=world,
        frame=frame,
        predicted=predicted,
        calibratedScale=scale,
        ipd=ipd,
    )
    print(
        json.dumps(
            {
                "candidate": str(dest),
                "sha256": sha(dest),
                "calibration": validation,
                "groups": region_info,
                "head": component["Head"],
                "reprojection": reproj,
                "lid": float(lid),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def evaluate():
    traces = np.load(PROOF / "matched-depth-probes.npz")
    world = traces["world"]
    frame = traces["frame"]
    metric = float(traces["calibratedScale"])
    target = traces["reference"]
    meta = json.loads((OUT / "identity-depth.json").read_text())
    scored = {}
    with detector(TASK) as model:
        for label in ["baseline", "candidate"]:
            im = read_image(PROOF / f"{label}-reference.png")
            raw = detect(model, im)
            z = extract_variants(model, im, raw, float(traces["ipd"]))
            error = np.median(
                gauge_differences(target, z, world, frame, metric)[STABLE_TEST], axis=0
            )
            scored[label] = {
                r: rms(error[v["heldOutLandmarks"]])
                for r, v in meta["regionalTests"].items()
            }
    report = {
        "heldOutSameModelRenderRedetectionRmsMm": scored,
        "note": "Independent rendering and re-detection. The three held-out perturbations and withheld landmark indices were excluded from solving the deformation. This checks estimator consistency, not identity depth accuracy.",
    }
    (PROOF / "redetection.json").write_text(json.dumps(report, indent=2) + "\n", "utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    import sys

    if "--evaluate" in sys.argv:
        evaluate()
    else:
        main()
