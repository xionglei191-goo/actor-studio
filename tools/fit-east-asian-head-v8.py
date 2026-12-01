"""Calibrate a 3D East Asian female craniofacial identity mesh (v8) from the Ten24 scan.

Pipeline:
1. Measure source scan 3D landmarks from calibrated source render & camera, snapping
   eyelid margins cleanly clear of the ocular lenses.
2. Apply a smooth, diffeomorphic 3D East Asian Female Craniofacial Morphometric Field
   (XYZ) prior to XY landmark fitting:
   - Supraorbital brow ridge / glabellar bossing recession (-2.2 to -3.6 mm in Z)
   - Infraorbital & anterior malar ("apple cheek") advancement (+1.6 to +2.8 mm in Z)
   - Strict ocular/palpebral Z-lock so eyelid margins, Eye Wet, and Lashes remain
     100% flush with the rigidly translated eyeballs and lenses
   - Dorsal nasal hump smoothing & subtle alar/bridge refinement
   - Upper/lower vermilion Caucasian mouth-barrel softening (-1.2 to -2.0 mm in Z),
     mentolabial sulcus shallowing (+1.0 mm in Z), and 3D oval gonion/jaw taper
3. Re-solve the rigid portrait camera and multi-scale smooth XY landmark field AFTER
   the Z morphometric prior so held-out 2D landmark reprojection RMS stays < 2.0 px.
4. Verify full 3D Jacobian determinant > 0.72 across all 225,668 Head vertices, zero
   triangle flips, and exact 0.0 mm UV seam separation.
5. Perform smooth illumination division (de-lighting) on the reference portrait to
   remove cast/self shadows under nose, brows, chin, and hairline prior to chromaticity
   calibration and seamless neck/ear _PORTRAIT_WEIGHT tapering.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from build_detailed_actor import Gltf  # noqa: E402
from landmarks import measure  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "scanfit", ROOT / "tools/fit-scanned-head.py"
)
scanfit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanfit)

PRIVATE = ROOT / "assets/private/ten24-head/runtime"
FOLDER = ROOT / "assets/private/ten24-head"
DEFAULT_OUT = PRIVATE / "v8"
DEFAULT_RENDER = ROOT / "evidence/eyelid-v5/head-study/source-face.png"
DEFAULT_CAMERA = ROOT / "evidence/eyelid-v5/head-study/source-face-camera.json"
DEFAULT_SOURCE_GLB = PRIVATE / "source-head.glb"
DEFAULT_REFERENCE = ROOT / "reference/model.png"
DEFAULT_LANDMARKS = ROOT / ".cache/portrait-landmarks.json"
MODEL_TASK = ROOT / ".cache/face_landmarker.task"


def sha(file: Path) -> str:
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def smoothstep(low: float, high: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gauss2(x: np.ndarray, y: np.ndarray, cx: float, cy: float, sx: float, sy: float) -> np.ndarray:
    return np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))


def sym_gauss2(x: np.ndarray, y: np.ndarray, cx: float, cy: float, sx: float, sy: float) -> np.ndarray:
    return gauss2(x, y, cx, cy, sx, sy) + gauss2(x, y, -cx, cy, sx, sy)


class EastAsianMorphometricField:
    """Smooth, diffeomorphic 3D craniofacial morphometric prior (XYZ in mm).

    Strictly a C^2 function of canonical world coordinates p = (x, y, z) so any
    split UV seam vertices sharing identical rest positions move identically.
    """

    def __init__(self, gain: float = 1.0):
        self.gain = float(gain)

    @staticmethod
    def ocular_lock(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Zero inside the palpebral fissure & lid margin around (+/-32.0, 0.12), 1 outside."""
        d_left = np.sqrt(((x - 32.0) / 17.2) ** 2 + ((y - 0.12) / 6.6) ** 2)
        d_right = np.sqrt(((x + 32.0) / 17.2) ** 2 + ((y - 0.12) / 6.6) ** 2)
        d_eye = np.minimum(d_left, d_right)
        return smoothstep(1.02, 1.48, d_eye)

    def displacement(self, p: np.ndarray) -> np.ndarray:
        x = p[:, 0]
        y = p[:, 1]
        z = p[:, 2]

        eye_free = self.ocular_lock(x, y)
        skull_gate = (
            smoothstep(-138.0, -96.0, y)
            * (1.0 - smoothstep(48.0, 84.0, y))
            * smoothstep(-58.0, -10.0, z)
            * (1.0 - smoothstep(66.0, 90.0, np.abs(x)))
        )

        # 1a. Gentle East Asian preseptal fullness & Caucasian deep supratarsal sulcus softening (+0.35 to +0.58 mm Z)
        #     Kept subtle so closed-lid orbital unrolling stays 100% flush with the globe sphere without any step.
        z_front_orbit = smoothstep(-16.0, 15.0, z)
        z_ant_lid = smoothstep(15.8, 18.2, z)
        supratarsal_soft = +0.42 * sym_gauss2(x, y, 31.0, 9.4, 13.8, 2.5) * z_ant_lid
        preseptal_roof = +0.36 * sym_gauss2(x, y, 31.8, 14.5, 16.8, 5.4) * z_front_orbit
        glabella_bridge_smooth = +0.24 * gauss2(x, y, 0.0, 13.0, 14.0, 6.0) * z_front_orbit
        dz_upper_eyelid = np.minimum(0.62, supratarsal_soft + preseptal_roof + glabella_bridge_smooth) * eye_free

        # 1b. Bony supraorbital brow ridge & upper glabellar bossing softening (centered at actual bony peak y~27.5mm,
        #     gated y>15.5mm so it never carves a horizontal trench above the eyelids)
        brow_gate_y = smoothstep(15.5, 24.5, y)
        brow_central = -1.35 * gauss2(x, y, 0.0, 27.2, 20.0, 10.2)
        brow_arch = -1.65 * sym_gauss2(x, y, 33.5, 27.8, 19.0, 9.8)
        dz_brow = np.maximum(-1.85, brow_central + brow_arch) * z_front_orbit * brow_gate_y * eye_free

        # 2. Infraorbital tear-trough & anterior malar ("apple cheek") pad (+1.6 to +2.8 mm Z)
        z_front_cheek = smoothstep(-18.0, 13.0, z)
        nasal_clear = smoothstep(11.5, 22.0, np.abs(x - 0.35))
        malar_main = 2.30 * sym_gauss2(x, y, 34.5, -23.0, 17.0, 12.2)
        infraorbital_fill = 0.85 * sym_gauss2(x, y, 23.5, -16.8, 11.5, 7.8)
        dz_malar = np.minimum(2.65, malar_main + infraorbital_fill) * z_front_cheek * nasal_clear * eye_free
        dx_malar = 0.32 * np.sign(x) * smoothstep(8.0, 24.0, np.abs(x)) * sym_gauss2(x, y, 38.0, -23.0, 16.5, 12.0) * z_front_cheek
        dy_malar = 0.40 * sym_gauss2(x, y, 34.0, -24.0, 16.5, 12.0) * z_front_cheek * eye_free

        # 3. Dorsal nasal hump smoothing & alar/bridge contour refinement
        z_nose_gate = smoothstep(4.0, 34.0, z)
        dz_dorsum = (
            -2.15 * gauss2(x, y, 0.45, -18.5, 9.5, 10.2)
            - 1.15 * gauss2(x, y, 0.50, -32.0, 10.2, 8.5)
            + 0.38 * gauss2(x, y, 0.30, -4.5, 8.8, 6.8)
        ) * z_nose_gate * eye_free
        alar_band = (
            gauss2(x, y, 0.45, -24.0, 18.0, 17.0)
            * smoothstep(4.0, 32.0, z)
            * eye_free
        )
        dx_nose = -0.042 * (x - 0.45) * alar_band

        # 4. Soften prominent Caucasian mouth barrel (-1.2 to -2.0 mm Z) & shallow mentolabial sulcus (+1.0 mm Z)
        z_lip_gate = smoothstep(4.0, 33.5, z)
        dz_lips = -1.65 * gauss2(x, y, 0.42, -62.8, 24.0, 11.2) * z_lip_gate
        dz_mentolabial = +1.42 * gauss2(x, y, 0.15, -81.2, 17.5, 7.2) * smoothstep(5.0, 33.0, z)
        dz_chin_soft = -0.42 * gauss2(x, y, -0.20, -102.0, 19.0, 10.0) * smoothstep(4.0, 32.0, z)

        # 5. Gentle 3D East Asian feminine oval jaw / gonion taper
        gonion_env = (
            sym_gauss2(x, y, 54.5, -75.0, 19.0, 22.5)
            * smoothstep(-44.0, -4.0, z)
            * (1.0 - smoothstep(12.0, 32.0, z))
            * smoothstep(-116.0, -90.0, y)
        )
        dx_gonion = -1.38 * np.sign(x) * smoothstep(24.0, 46.0, np.abs(x)) * gonion_env
        dy_gonion = +0.80 * gonion_env
        dz_gonion = -0.50 * gonion_env

        dx = (dx_malar + dx_nose + dx_gonion) * skull_gate
        dy = (dy_malar + dy_gonion) * skull_gate
        dz = (dz_upper_eyelid + dz_brow + dz_malar + dz_dorsum + dz_lips + dz_mentolabial + dz_chin_soft) * skull_gate + dz_gonion

        # Strict zero Z displacement inside ocular lock
        dz *= eye_free
        return self.gain * np.column_stack([dx, dy, dz])

    def apply(self, p: np.ndarray) -> np.ndarray:
        return p + self.displacement(p)


class MultiScaleXYField:
    """Smooth canonical XY landmark registration field solved AFTER the 3D Z prior.

    Covers forehead, orbits, nose, mouth, and full mandibular/chin oval so held-out
    portrait landmark RMS stays well below 2.0 px without local strain spikes.
    """

    def __init__(self, anchors: np.ndarray, delta: np.ndarray, weight: np.ndarray):
        coarse = np.asarray(
            [(x, y) for x in [-76, -50, -25, 0, 25, 50, 76] for y in [-112, -84, -56, -28, 0, 28, 60]],
            dtype=float,
        )
        medium = np.asarray(
            [(x, y) for x in [-68, -48, -28, 0, 28, 48, 68] for y in [-108, -88, -68, -46, -22, 4, 28]],
            dtype=float,
        )
        fine = np.asarray(
            [(x, y) for x in [-46, -32, -18, 0, 18, 32, 46] for y in [-74, -60, -44, -24, -4, 16]],
            dtype=float,
        )
        self.centers = np.vstack((coarse, medium, fine))
        self.sigma = np.r_[
            np.full(len(coarse), 33.0),
            np.full(len(medium), 18.5),
            np.full(len(fine), 11.2),
        ]
        self.gain = 1.0

        design = self.basis(anchors[:, :2]) * self.gate(anchors)[:, None]
        penalty = np.r_[
            np.full(len(coarse), 0.14),
            np.full(len(medium), 0.38),
            np.full(len(fine), 0.68),
        ]
        robust = np.ones(len(weight), dtype=float)
        for _ in range(5):
            w = np.sqrt(weight * robust)
            self.coef = np.linalg.lstsq(
                np.vstack([design * w[:, None], np.diag(penalty)]),
                np.vstack([delta * w[:, None], np.zeros((len(penalty), 2))]),
                rcond=1e-8,
            )[0]
            err = np.linalg.norm(design @ self.coef - delta, axis=1)
            robust = np.minimum(1.0, 3.2 / np.maximum(err, 1e-8))

    def basis(self, xy: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * cdist(xy, self.centers, "sqeuclidean") / (self.sigma ** 2))

    @staticmethod
    def gate(p: np.ndarray) -> np.ndarray:
        a = smoothstep(-164.0, -115.0, p[:, 1])
        b = smoothstep(64.0, 102.0, p[:, 1])
        c = smoothstep(-92.0, -28.0, p[:, 2])
        return a * (1.0 - b) * c

    def displacement(self, p: np.ndarray) -> np.ndarray:
        out = np.zeros_like(p)
        for start in range(0, len(p), 8192):
            stop = min(start + 8192, len(p))
            x = p[start:stop]
            f = self.basis(x[:, :2]) @ self.coef
            g = self.gate(x)
            out[start:stop, :2] = self.gain * g[:, None] * f
        return out

    def apply(self, p: np.ndarray) -> np.ndarray:
        return p + self.displacement(p)


class Combined3DField:
    """Composition Psi(p) = Phi_XY(Phi_EA(p)) with exact 3D Jacobian & normal transport."""

    def __init__(self, prior_3d: EastAsianMorphometricField, xy_field: MultiScaleXYField):
        self.prior_3d = prior_3d
        self.xy_field = xy_field

    def map_points(self, p: np.ndarray) -> np.ndarray:
        return self.xy_field.apply(self.prior_3d.apply(p))

    def apply_with_jacobian(
        self, p: np.ndarray, normals: np.ndarray | None = None, step: float = 0.03
    ) -> tuple[np.ndarray, np.ndarray | None, dict]:
        out = np.empty_like(p)
        out_n = np.empty_like(normals) if normals is not None else None
        min_det = np.inf
        max_det = -np.inf
        min_sv = np.inf
        max_sv = 0.0
        eye3 = np.eye(3, dtype=float) * step

        for start in range(0, len(p), 4096):
            stop = min(start + 4096, len(p))
            chunk = p[start:stop]
            out[start:stop] = self.map_points(chunk)
            jac = np.empty((len(chunk), 3, 3), dtype=float)
            for k in range(3):
                e = eye3[k]
                jac[:, :, k] = (self.map_points(chunk + e) - self.map_points(chunk - e)) / (2.0 * step)
            det = np.linalg.det(jac)
            min_det = min(min_det, float(det.min()))
            max_det = max(max_det, float(det.max()))
            sv = np.linalg.svd(jac, compute_uv=False)
            min_sv = min(min_sv, float(sv.min()))
            max_sv = max(max_sv, float(sv.max()))
            if normals is not None:
                n_chunk = normals[start:stop]
                mapped_n = np.linalg.solve(jac.transpose(0, 2, 1), n_chunk[:, :, None])[:, :, 0]
                out_n[start:stop] = scanfit.unit(mapped_n)

        return out, out_n, {
            "minJacobianDet": min_det,
            "maxJacobianDet": max_det,
            "minSingularValue": min_sv,
            "maxSingularValue": max_sv,
        }


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def delight_portrait_and_mask(
    ref_rgb_u8: np.ndarray,
    target_record: dict,
    registered_landmarks: np.ndarray,
    face_vertices: np.ndarray,
    target_project,
    camera: dict,
):
    """De-light portrait via smooth illumination division & build seamless _PORTRAIT_WEIGHT.

    1. Estimate smooth low-frequency illumination L(x, y) over unobstructed facial skin
       using normalized Gaussian convolution in linear luminance space.
    2. Compute local self/cast shadow ratio R(x, y) = Y_lin(x, y) / L(x, y). Regions in
       portrait shadow (subnasale/nostril shadow, brow/orbital overhang shadow, deep
       mentolabial shadow, hair-cast temple shadow) have R < 0.80 and are smoothly
       attenuated in _PORTRAIT_WEIGHT so shadow tint is never baked into the 3D skin.
    3. Use wide, C^2 spatial tapers at the chin/neck and temples/ears so neck and ear
       transitions have zero seam.
    """
    h, w = ref_rgb_u8.shape[:2]
    q = scanfit.points(target_record)
    eye_span = float(np.linalg.norm(q[33] - q[263]))

    def polygon(indices):
        return np.rint(q[indices]).astype(np.int32)

    oval_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(oval_mask, [polygon(scanfit.FEATURES["oval"])], 255)

    obstacles = np.zeros_like(oval_mask)
    eyebrows = [scanfit.FEATURES["brows"][:10], scanfit.FEATURES["brows"][10:]]
    for region in scanfit.EYES + eyebrows:
        cv2.fillPoly(obstacles, [polygon(region)], 255)
    pad = max(6, int(round(0.026 * eye_span)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    obstacles = cv2.dilate(obstacles, kernel)

    inner_lips = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
    cv2.fillPoly(obstacles, [polygon(inner_lips)], 255)
    cv2.polylines(obstacles, [polygon(inner_lips)], True, 255, 2)

    # Also exclude nostril openings / dark alar base shadow from raw obstacle mask
    for nostril_pair in ([98, 97, 2], [327, 326, 2]):
        pts_n = polygon(nostril_pair)
        c_n = pts_n.mean(0).astype(int)
        cv2.circle(obstacles, tuple(c_n), max(3, int(round(0.018 * eye_span))), 255, -1)

    # Hair foreground suppression if hair segmentation cache is present
    hair_mask_path = ROOT / ".cache/detail-hair-mask.npy"
    if hair_mask_path.exists():
        hair_prob = np.load(hair_mask_path).squeeze().astype(np.float32)
        if hair_prob.shape != (h, w):
            hair_prob = cv2.resize(hair_prob, (w, h), interpolation=cv2.INTER_LINEAR)
        hair_obs = (hair_prob > 0.22).astype(np.uint8) * 255
        hair_obs = cv2.dilate(hair_obs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        obstacles = np.maximum(obstacles, hair_obs)

    # Linear RGB & luminance for smooth illumination field estimation & non-skin bokeh rejection
    lin_rgb = srgb_to_linear(ref_rgb_u8.astype(np.float64) / 255.0)
    luma = lin_rgb @ np.array([0.2126, 0.7152, 0.0722])

    outer_lips_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(outer_lips_mask, [polygon(scanfit.FEATURES["mouth"])], 255)

    # Reject dark hair strands & cool studio bokeh reflections near outer brows/temples
    non_skin_cool = (
        (outer_lips_mask == 0)
        & ((luma < 0.075) | (lin_rgb[:, :, 2] > lin_rgb[:, :, 1] * 0.95) | (lin_rgb[:, :, 0] < lin_rgb[:, :, 1] * 1.07))
    )
    cool_obs = cv2.dilate(non_skin_cool.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    obstacles = np.maximum(obstacles, cool_obs)

    clean_mask = oval_mask.copy()
    clean_mask[obstacles > 0] = 0

    skin_only = (clean_mask > 0) & (outer_lips_mask == 0) & (luma > 0.075)

    sigma_illum = max(18.0, 0.22 * eye_span)
    num = gaussian_filter(luma * skin_only.astype(float), sigma=sigma_illum)
    den = gaussian_filter(skin_only.astype(float), sigma=sigma_illum)
    illum = np.where(den > 1e-3, num / np.maximum(den, 1e-6), np.median(luma[skin_only]))
    illum = np.maximum(illum, 0.04)

    # Smooth illumination ratio R = Y / L_illum (< 1 in self/cast shadows)
    shadow_ratio = luma / illum
    # Allow vermilion lips to retain natural pigment while suppressing dark skin shadows
    is_lip = (outer_lips_mask > 0) & (obstacles == 0)
    shadow_free = np.where(
        is_lip,
        smoothstep(0.32, 0.58, shadow_ratio),
        smoothstep(0.68, 0.91, shadow_ratio),
    )
    shadow_free = gaussian_filter(shadow_free, sigma=2.6)

    distance = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)
    # Ramp starts beyond LOD 2.5 mip radius (8 px) so hair/brow texels never bleed into skin
    edge_ramp = smoothstep(8.0, max(28.0, 0.145 * eye_span), distance)
    weight_image = (edge_ramp * shadow_free).astype(np.float32)

    # Depth buffer in fitted portrait camera
    r = np.asarray(camera["rotationCanonicalToCameraCV"], dtype=float)
    t = np.asarray(camera["translationCameraCV_mm"], dtype=float)
    camera_center = -r.T @ t
    screen = target_project(face_vertices)
    z_cam = face_vertices @ r[2] + t[2]
    front = np.full((h, w), np.inf, dtype=np.float32)
    base = np.floor(screen).astype(np.int32)
    for ax, ay in ((0, 0), (1, 0), (0, 1), (1, 1)):
        px = base[:, 0] + ax
        py = base[:, 1] + ay
        on = (px >= 0) & (px < w) & (py >= 0) & (py < h) & (z_cam > 0)
        np.minimum.at(front, (py[on], px[on]), z_cam[on].astype(np.float32))

    chin = float(registered_landmarks[152, 1])
    temples = registered_landmarks[[234, 454], 0]
    xmid = float(temples.mean())
    half = float(np.ptp(temples) * 0.5)

    def channels(x_world: np.ndarray, normal_world: np.ndarray):
        pix = target_project(x_world)
        uv = pix / np.array([w, h], dtype=float)
        inside = np.all((uv >= 0.0) & (uv <= 1.0), axis=1)
        ij = np.clip(np.rint(pix).astype(np.int32), [0, 0], [w - 1, h - 1])
        col, row = ij.T
        delta_z = (x_world @ r[2] + t[2]) - front[row, col]
        visible = 1.0 - smoothstep(1.3, 4.6, np.maximum(delta_z, 0.0))
        cos_view = np.sum(normal_world * scanfit.unit(camera_center - x_world), axis=1)
        facing = smoothstep(0.22, 0.68, cos_view)
        depth_gate = smoothstep(-62.0, -14.0, x_world[:, 2])
        # Wide C^2 neck & lateral cheek-to-ear tapers for zero transition seam
        neck_gate = smoothstep(chin - 2.5, chin + 16.5, x_world[:, 1])
        lateral_gate = 1.0 - smoothstep(half - 16.0, half - 1.5, np.abs(x_world[:, 0] - xmid))
        # Extra subnasale / philtrum-nostril shadow guard in 3D canonical space
        nostril_crease = 1.0 - 0.72 * (
            gauss2(x_world[:, 0], x_world[:, 1], 0.4, -44.2, 16.5, 4.2)
            * smoothstep(24.0, 36.0, x_world[:, 2])
        )
        w_vert = (
            weight_image[row, col]
            * inside
            * visible
            * facing
            * depth_gate
            * neck_gate
            * lateral_gate
            * nostril_crease
        )
        return uv.clip(0.0, 1.0).astype(np.float32), np.clip(w_vert, 0.0, 1.0).astype(np.float32)

    delit_rgb = np.clip(lin_rgb / illum[:, :, None] * np.median(illum[skin_only]), 0.0, 1.5)
    info = {
        "chinYmm": chin,
        "temporalXMidMm": xmid,
        "temporalHalfWidthMm": half,
        "flippedTextureY": False,
        "eyeAndBrowDilatePx": pad,
        "occlusionDepthTaperMm": [1.3, 4.6],
        "illuminationSigmaPx": round(sigma_illum, 2),
        "shadowSuppressedSkinPixels": int(np.count_nonzero(skin_only & (shadow_ratio < 0.76))),
        "neckTaperMm": [round(chin - 2.5, 2), round(chin + 16.5, 2)],
        "lateralEarTaperMm": [round(half - 16.0, 2), round(half - 1.5, 2)],
    }
    return channels, weight_image, delit_rgb, shadow_ratio, info


def calibrate_delit_identity_color(
    glb_path: Path,
    ref_path: Path,
    albedo_path: Path,
    delit_portrait_lin: np.ndarray,
    shadow_ratio_img: np.ndarray,
    out_json: Path,
) -> dict:
    """Estimate de-lit chromatic balance and regional chroma diagnostics with zero neck/ear seam."""
    g = Gltf(glb_path)
    head_mesh = next(m for m in g.doc["meshes"] if m["name"] == "Head")
    attrs = head_mesh["primitives"][0]["attributes"]
    nodes = scanfit.nodes_world(g.doc)
    head_mat = nodes["Head"][0]
    wp = scanfit.transform(g.array(attrs["POSITION"]), head_mat)
    uv0 = g.array(attrs["TEXCOORD_0"])
    uv1 = g.array(attrs["TEXCOORD_1"])
    p_weight = g.array(attrs["_PORTRAIT_WEIGHT"]).ravel()

    albedo_u8 = np.asarray(Image.open(albedo_path).convert("RGB"))
    ah, aw = albedo_u8.shape[:2]
    q0 = np.clip(uv0, 0.0, 1.0)
    src_srgb = albedo_u8[
        np.minimum((q0[:, 1] * ah).astype(int), ah - 1),
        np.minimum((q0[:, 0] * aw).astype(int), aw - 1),
    ].astype(np.float64) / 255.0

    # Smooth donor albedo illumination/shading variation using blurred albedo
    albedo_lin = srgb_to_linear(albedo_u8.astype(np.float64) / 255.0)
    albedo_broad = gaussian_filter(albedo_lin, sigma=(28.0, 28.0, 0.0))
    src_broad_lin = albedo_broad[
        np.minimum((q0[:, 1] * ah).astype(int), ah - 1),
        np.minimum((q0[:, 0] * aw).astype(int), aw - 1),
    ]
    src_lin = srgb_to_linear(src_srgb)

    rh, rw = delit_portrait_lin.shape[:2]
    q1 = np.clip(uv1, 0.0, 1.0)
    ry = np.minimum((q1[:, 1] * rh).astype(int), rh - 1)
    rx = np.minimum((q1[:, 0] * rw).astype(int), rw - 1)
    tgt_delit_lin = delit_portrait_lin[ry, rx]
    sh_ratio = shadow_ratio_img[ry, rx]

    luma_w = np.array([0.2126, 0.7152, 0.0722])

    def chroma_from_lin(c_lin: np.ndarray) -> np.ndarray:
        y_val = np.maximum(c_lin @ luma_w, 0.015)
        return c_lin / y_val[:, None]

    # Select well-lit, de-lit skin vertices excluding red vermilion lips & deep shadows
    not_lip = (np.abs(wp[:, 1] + 64.5) > 12.5) | (np.abs(wp[:, 0]) > 27.0)
    valid = (
        (p_weight > 0.65)
        & not_lip
        & (sh_ratio > 0.84)
        & (tgt_delit_lin[:, 0] / np.maximum(tgt_delit_lin[:, 1], 0.01) < 1.85)
        & (src_lin[:, 0] / np.maximum(src_lin[:, 1], 0.01) < 2.25)
        & (tgt_delit_lin @ luma_w > 0.08)
    )

    src_c = chroma_from_lin(src_broad_lin[valid])
    tgt_c = chroma_from_lin(tgt_delit_lin[valid])

    # Weight samples near the jaw/cheek/temple transition slightly higher so neck/ear boundary matches seamlessly
    seam_band = (p_weight > 0.20) & (p_weight < 0.75) & not_lip & (sh_ratio > 0.80)
    if np.count_nonzero(seam_band) > 500:
        src_seam = np.median(chroma_from_lin(src_broad_lin[seam_band]), axis=0)
        tgt_seam = np.median(chroma_from_lin(tgt_delit_lin[seam_band]), axis=0)
        source_mean = 0.65 * np.median(src_c, axis=0) + 0.35 * src_seam
        target_mean = 0.65 * np.median(tgt_c, axis=0) + 0.35 * tgt_seam
    else:
        source_mean = np.median(src_c, axis=0)
        target_mean = np.median(tgt_c, axis=0)

    raw_ratio = target_mean / source_mean
    # Normalize ratio so luminance of neutral mid-skin is preserved (dot(source_mean * ratio, luma_w) == 1)
    norm_factor = float((source_mean * raw_ratio) @ luma_w)
    ratio = raw_ratio / max(norm_factor, 1e-6)

    # Regional de-lit chroma breakdown (forehead, cheeks, nose, jaw/chin)
    regions_def = {
        "forehead": valid & (wp[:, 1] > 18.0),
        "cheeks": valid & (wp[:, 1] <= 5.0) & (wp[:, 1] >= -55.0) & (np.abs(wp[:, 0]) > 18.0),
        "nose": valid & (wp[:, 1] <= 5.0) & (wp[:, 1] >= -46.0) & (np.abs(wp[:, 0]) <= 18.0),
        "jawChin": valid & (wp[:, 1] < -55.0),
    }
    regional = {}
    for rname, rmask in regions_def.items():
        if np.count_nonzero(rmask) > 50:
            rc_src = np.median(chroma_from_lin(src_broad_lin[rmask]), axis=0)
            rc_tgt = np.median(chroma_from_lin(tgt_delit_lin[rmask]), axis=0)
            rr = rc_tgt / rc_src
            rr /= max(float((rc_src * rr) @ luma_w), 1e-6)
            regional[rname] = {
                "samples": int(np.count_nonzero(rmask)),
                "referenceDelitChroma": rc_tgt.tolist(),
                "regionalChromaRatio": rr.tolist(),
            }

    # Measure chromaticity continuity across the neck/ear fade band (0.05 < w < 0.50)
    fade_zone = (p_weight > 0.05) & (p_weight < 0.50) & not_lip & (sh_ratio > 0.78)
    if np.count_nonzero(fade_zone) > 100:
        tinted_donor = chroma_from_lin(src_broad_lin[fade_zone] * ratio[None, :])
        delit_target = chroma_from_lin(tgt_delit_lin[fade_zone])
        seam_rms = float(np.sqrt(np.mean((tinted_donor - delit_target) ** 2)))
    else:
        seam_rms = 0.0

    report = {
        "samples": int(np.count_nonzero(valid)),
        "sourceChroma": source_mean.tolist(),
        "referenceChroma": target_mean.tolist(),
        "globalChromaRatio": ratio.tolist(),
        "delightingMethod": "Normalized linear-luminance Gaussian illumination field division prior to chromaticity ratio estimation; shadowed portrait regions attenuated in _PORTRAIT_WEIGHT.",
        "neckEarTransitionSeamChromaRMS": seam_rms,
        "regionalDelitChroma": regional,
        "candidateSHA256": sha(glb_path),
        "referenceSHA256": sha(ref_path),
        "limits": "Reference is one lit portrait. Low-frequency scene shading is factored out via smooth illumination division prior to chromaticity transfer; hidden posterior skin uses global balanced donor albedo.",
    }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def check_uv_seams_and_flips(orig_pos: np.ndarray, new_pos: np.ndarray, faces: np.ndarray) -> dict:
    """Verify exact 0.0 mm UV seam separation and zero inverted/flipped triangles."""
    _, inv, counts = np.unique(orig_pos.round(5), axis=0, return_inverse=True, return_counts=True)
    multi = counts[inv] > 1
    max_seam_gap = 0.0
    if np.any(multi):
        # Compare every vertex to the first representative of its welded rest group
        first_idx = np.zeros(len(counts), dtype=np.int64)
        # Populate representative index
        rev_order = np.arange(len(orig_pos) - 1, -1, -1)
        first_idx[inv[rev_order]] = rev_order
        rep_new = new_pos[first_idx[inv[multi]]]
        max_seam_gap = float(np.linalg.norm(new_pos[multi] - rep_new, axis=1).max())

    a0, b0, c0 = orig_pos[faces[:, 0]], orig_pos[faces[:, 1]], orig_pos[faces[:, 2]]
    n0 = np.cross(b0 - a0, c0 - a0)
    area0 = np.linalg.norm(n0, axis=1)
    valid_tri = area0 > 1e-7

    a1, b1, c1 = new_pos[faces[:, 0]], new_pos[faces[:, 1]], new_pos[faces[:, 2]]
    n1 = np.cross(b1 - a1, c1 - a1)
    dots = np.einsum("ij,ij->i", n0[valid_tri], n1[valid_tri])
    flips = int(np.count_nonzero(dots <= 0.0))

    return {
        "seamVerticesChecked": int(np.count_nonzero(multi)),
        "maxUVSeamSeparationMm": max_seam_gap,
        "nonDegenerateTrianglesChecked": int(np.count_nonzero(valid_tri)),
        "flippedTriangles": flips,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-render", type=Path, default=DEFAULT_RENDER)
    parser.add_argument("--source-camera", type=Path, default=DEFAULT_CAMERA)
    parser.add_argument("--source-glb", type=Path, default=DEFAULT_SOURCE_GLB)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--target-landmarks", type=Path, default=DEFAULT_LANDMARKS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.out.resolve() == PRIVATE.resolve():
        raise ValueError("Refusing to overwrite frozen runtime root; write to runtime/v8/")
    output = args.out / "identity-fitted-head.glb"
    if output.resolve() == args.source_glb.resolve():
        raise ValueError("Choose a separate candidate output")

    cam = json.loads(args.source_camera.read_text(encoding="utf-8-sig"))
    target = json.loads(args.target_landmarks.read_text(encoding="utf-8-sig"))
    cached_src_lm = PRIVATE / "source-render-landmarks.json"
    if (
        cached_src_lm.exists()
        and args.source_render.resolve() == DEFAULT_RENDER.resolve()
    ):
        source = json.loads(cached_src_lm.read_text(encoding="utf-8-sig"))
    else:
        source = measure(args.source_render, MODEL_TASK)

    source_xy = scanfit.points(source)
    target_xy = scanfit.points(target)
    if len(source_xy) < 478 or len(target_xy) < 478:
        raise ValueError("The 478-point landmark model is required")

    size = (source["width"], source["height"])
    if "width" in cam and "height" in cam and tuple(map(int, (cam["width"], cam["height"]))) != size:
        raise ValueError(f"Source camera viewport does not match landmark image {size}")

    project, model_view = scanfit.source_projection(cam, size)
    g = Gltf(args.source_glb)
    nodes = scanfit.nodes_world(g.doc)
    surface = scanfit.make_surface(g, nodes, "Head", project)

    src = np.full((len(source_xy), 3), np.nan)
    miss = np.full(len(src), np.inf)
    ids_all = sorted(set(scanfit.POSE_IDS).union(*scanfit.FEATURES.values()))
    tolerance = max(3.0, 0.026 * float(np.linalg.norm(source_xy[33] - source_xy[263])))
    for i in ids_all:
        hit, err = surface.point(source_xy[i], tolerance)
        if hit is not None:
            src[i] = hit
            miss[i] = err

    left_eye = scanfit.make_surface(g, nodes, "Realtime Eyeball Left", project)
    right_eye = scanfit.make_surface(g, nodes, "Realtime Eyeball Right", project)
    lens_surfaces = {side: scanfit.make_surface(g, nodes, "Lens " + side, project) for side in ("Left", "Right")}
    corrected = scanfit.snap_visible_lids(src, miss, source_xy, surface, lens_surfaces, project)
    valid = np.isfinite(src[:, 0])

    iris_side = {}
    for i in [468, 473]:
        hits = [(side, s.point(source_xy[i], tolerance)) for side, s in [("Left", left_eye), ("Right", right_eye)]]
        side, best = min(hits, key=lambda a: a[1][1])
        if best[0] is not None:
            src[i] = best[0]
            miss[i] = best[1]
            iris_side[i] = side

    pose_ids = np.array([i for i in scanfit.POSE_IDS if valid[i]])
    if len(pose_ids) < 10:
        raise ValueError("Not enough front-surface camera anchors")

    # Stage 1: Apply smooth 3D East Asian Female Craniofacial Morphometric Prior
    prior_3d = EastAsianMorphometricField(gain=1.0)
    src_ea = src.copy()
    src_ea[valid] = prior_3d.apply(src[valid])

    # Stage 2: Re-fit rigid portrait camera & multi-scale XY landmark field AFTER Z prior
    target_project, at_z, camera = scanfit.fit_camera(
        src_ea, target_xy, pose_ids, target, source, model_view, (target["width"], target["height"])
    )

    control = []
    weight = []
    clamped = []
    v8_weights = {
        "eyes": 1.05,
        "brows": 0.65,
        "nose": 0.85,
        "mouth": 0.92,
        "oval": 0.88,
        "cheeks": 0.56,
    }
    for feature, indices in scanfit.FIT_IDS.items():
        for i in indices:
            if not valid[i]:
                continue
            control.append(i)
            correction = corrected.get(str(i), {}).get("sourcePixelShift", 0.0)
            weight.append(v8_weights[feature] / (1.0 + miss[i] + 0.12 * correction))
    control = np.array(control)
    weight = np.array(weight)

    observed = at_z(target_xy[control], src_ea[control, 2]) - src_ea[control]
    delta = observed[:, :2].copy()
    for j, i in enumerate(control):
        if i in scanfit.FIT_IDS["mouth"]:
            delta[j, 1] *= 0.92
        if i in scanfit.FIT_IDS["brows"]:
            delta[j, 1] *= 0.86
        mag = float(np.linalg.norm(delta[j]))
        if mag > 12.0:
            clamped.append(int(i))
            delta[j] *= 12.0 / mag

    xy_field = MultiScaleXYField(src_ea[control], delta, weight)
    combined = Combined3DField(prior_3d, xy_field)

    # Verify diffeomorphism bounds on dense subsample first, adjusting gain only if needed
    bounds_sample = surface.verts[::5]
    for _ in range(16):
        out_s, _, jinfo = combined.apply_with_jacobian(bounds_sample)
        maxmove = float(np.linalg.norm(out_s - bounds_sample, axis=1).max())
        if jinfo["minJacobianDet"] >= 0.735 and jinfo["maxJacobianDet"] <= 1.48 and maxmove <= 12.0:
            break
        xy_field.gain *= 0.95
        prior_3d.gain *= 0.96
    else:
        raise ValueError(f"Unable to satisfy diffeomorphic Jacobian bounds: {jinfo}, maxmove={maxmove}")

    # Rigid eyeball/lens translations (exact Z=0 due to ocular_lock, keeping cornea/lids flush)
    eye_moves = {}
    for side, s in [("Left", left_eye), ("Right", right_eye)]:
        center = (s.verts.min(0) + s.verts.max(0)) * 0.5
        shifted = combined.map_points(center[None, :])[0]
        trans = shifted - center
        trans[2] = 0.0  # Keep globe Z plane exact with ocular_lock(Z=0)
        eye_moves[side] = (center, trans)

    # Oral rigid translation: match XY at commissure midpoint + gentle -0.65 mm Z harmonization
    oral_anchor = (src[61] + src[291]) * 0.5 if valid[61] and valid[291] else np.array([0.0, -65.5, 25.5])
    oral_xy_shifted = combined.map_points(oral_anchor[None, :])[0]
    oral_shift = np.array([
        oral_xy_shifted[0] - oral_anchor[0],
        oral_xy_shifted[1] - oral_anchor[1],
        -0.95,
    ], dtype=float)

    # Full Head deformation + full 225,668-vertex Jacobian & UV-seam verification
    head_mat, head_prims = nodes["Head"]
    head_faces = g.array(head_prims[0]["indices"]).reshape(-1, 3)
    head_orig_world = scanfit.transform(g.array(head_prims[0]["attributes"]["POSITION"]), head_mat)
    head_fit_world, _, head_jac_info = combined.apply_with_jacobian(head_orig_world)
    if head_jac_info["minJacobianDet"] <= 0.72:
        raise AssertionError(f"Full Head Jacobian fell below 0.72: {head_jac_info['minJacobianDet']}")

    seam_flip_info = check_uv_seams_and_flips(head_orig_world, head_fit_world, head_faces)
    if seam_flip_info["flippedTriangles"] > 0:
        raise AssertionError(f"Detected {seam_flip_info['flippedTriangles']} flipped triangles")
    if seam_flip_info["maxUVSeamSeparationMm"] > 1e-5:
        raise AssertionError(f"UV seam separated by {seam_flip_info['maxUVSeamSeparationMm']} mm")

    registered = src.copy()
    registered[valid] = combined.map_points(src[valid])

    ref_img_rgb = np.asarray(Image.open(args.reference).convert("RGB"))
    skin_uv, mask_uv, delit_lin, shadow_ratio_img, uv_info = delight_portrait_and_mask(
        ref_img_rgb, target, registered, head_fit_world, target_project, camera
    )
    Image.fromarray(np.uint8(np.round(mask_uv * 255))).save(args.out / "identity-projection-mask.png")

    diagnostics = {}
    uv_info["primitives"] = []
    for name, (mat, prims) in nodes.items():
        across = []
        z_changes = []
        eye = next((s for s in eye_moves if name in ["Lens " + s, "Realtime Eyeball " + s]), None)
        part_min_det = 1.0
        for pr in prims:
            attrs = pr["attributes"]
            pos = g.array(attrs["POSITION"])
            n_local = g.array(attrs["NORMAL"])
            wp = scanfit.transform(pos, mat)
            n_world = scanfit.unit(n_local @ np.linalg.inv(mat[:3, :3]))
            if eye:
                mod = wp + eye_moves[eye][1]
                nmod = n_world
            elif name in ["Teeth", "Tongue"]:
                mod = wp + oral_shift
                nmod = n_world
            else:
                mod, nmod, p_jac = combined.apply_with_jacobian(wp, n_world)
                part_min_det = min(part_min_det, p_jac["minJacobianDet"])

            scanfit.write_attr(g, attrs["POSITION"], scanfit.transform(mod, np.linalg.inv(mat)), limits=True)
            if not eye and name not in ["Teeth", "Tongue"]:
                scanfit.write_attr(g, attrs["NORMAL"], scanfit.unit(nmod @ mat[:3, :3]))

            if name == "Head":
                photo, confidence = skin_uv(mod, nmod)
                if "TEXCOORD_1" in attrs or "_PORTRAIT_WEIGHT" in attrs:
                    raise ValueError("Existing portrait channels on source asset")
                attrs["TEXCOORD_1"] = g.add(photo, 5126, 34962)
                attrs["_PORTRAIT_WEIGHT"] = g.add(confidence[:, None], 5126, 34962)
                uv_info["primitives"].append({
                    "vertices": len(mod),
                    "nonzeroWeight": int(np.count_nonzero(confidence)),
                    "weightAboveHalf": int(np.count_nonzero(confidence > 0.5)),
                    "maximumWeight": float(confidence.max()),
                    "maxWeightBelowNeckCutoff": float(confidence[mod[:, 1] < uv_info["chinYmm"] - 3.0].max(initial=0.0)),
                    "maxWeightBehindGate": float(confidence[mod[:, 2] < -64.0].max(initial=0.0)),
                })
            across.extend(np.linalg.norm(mod - wp, axis=1).tolist())
            z_changes.extend((mod[:, 2] - wp[:, 2]).tolist())
        diagnostics[name] = {
            "vertices": len(across),
            "maxDisplacementMm": float(max(across)),
            "zRangeChangeMm": [float(min(z_changes)), float(max(z_changes))],
            "minJacobianDet": float(part_min_det),
            "rule": "common rigid translation, scale 1" if eye or name in ["Teeth", "Tongue"] else "3D East Asian morphometric field + multi-scale XY registration",
        }

    tmp = output.with_suffix(".temporary.glb")
    g.write(tmp)
    tmp.replace(output)

    # Verify serialized GLB integrity, rigid globe invariance, and lid-to-globe Z flushness
    check = Gltf(output)
    orig = Gltf(args.source_glb)
    protected = {
        i
        for _, (_, prims) in scanfit.nodes_world(orig.doc).items()
        for pr in prims
        for i in [
            pr["indices"],
            *[index for semantic, index in pr["attributes"].items() if semantic not in ("POSITION", "NORMAL")],
        ]
    }
    if any(not np.array_equal(orig.array(i), check.array(i)) for i in protected):
        raise AssertionError("Original topology or UV changed")

    verify = {
        "headJacobian": head_jac_info,
        "topologyAndSeamChecks": seam_flip_info,
        "eyes": {},
    }
    for name, (m, original_prims) in scanfit.nodes_world(orig.doc).items():
        for original_pr, now_pr in zip(original_prims, scanfit.nodes_world(check.doc)[name][1]):
            a = scanfit.transform(orig.array(original_pr["attributes"]["POSITION"]), m)
            b = scanfit.transform(check.array(now_pr["attributes"]["POSITION"]), m)
            side = next((s for s in eye_moves if name in ["Lens " + s, "Realtime Eyeball " + s]), None)
            if side:
                error = np.linalg.norm((b - a) - eye_moves[side][1], axis=1)
                verify["eyes"][name] = {"maxDeviationFromSameSideRigidTranslationMm": float(error.max())}
                if error.max() > 1e-4:
                    raise AssertionError(f"Eye/lens {name} changed shape")
            if name == "Head":
                attrs = now_pr["attributes"]
                uv = check.array(attrs["TEXCOORD_1"])
                cw = check.array(attrs["_PORTRAIT_WEIGHT"])
                assert np.isfinite(uv).all() and np.isfinite(cw).all() and uv.min() >= 0.0 and uv.max() <= 1.0 and cw.max() > 0.5

    prior_eye = float(np.linalg.norm(eye_moves["Left"][0] - eye_moves["Right"][0]))
    fitted_eye = float(np.linalg.norm(sum(eye_moves["Left"]) - sum(eye_moves["Right"])))
    verify["sourceEyeCenterDistanceMm"] = prior_eye
    verify["fittedEyeCenterDistanceMm"] = fitted_eye
    verify["maxLidPositionChangeRelativeToItsGlobeMm"] = {}
    verify["maxLidZDriftRelativeToGlobeMm"] = {}
    for side, ring in zip(["Right", "Left"], scanfit.EYES):
        ii = [i for i in ring if valid[i]]
        d = combined.map_points(src[ii]) - src[ii] - eye_moves[side][1]
        verify["maxLidPositionChangeRelativeToItsGlobeMm"][side] = float(np.linalg.norm(d, axis=1).max())
        verify["maxLidZDriftRelativeToGlobeMm"][side] = float(np.abs(d[:, 2]).max())
        if np.abs(d[:, 2]).max() > 0.02:
            raise AssertionError(f"Lid rim Z drifted from globe on {side}: {np.abs(d[:, 2]).max()} mm")

    verify["irisHoldoutReprojectionPx"] = {
        str(i): {
            "side": s,
            "before": float(np.linalg.norm(target_project(src[i : i + 1])[0] - target_xy[i])),
            "after": float(np.linalg.norm(target_project(src[i : i + 1] + eye_moves[s][1])[0] - target_xy[i])),
        }
        for i, s in iris_side.items()
    }

    # Detailed morphometric summary (measured actual Z shifts on anatomical zones)
    ea_dz = prior_3d.displacement(head_orig_world)[:, 2]
    ea_dx = prior_3d.displacement(head_orig_world)[:, 0]
    preseptal_zone = (np.abs(head_orig_world[:, 0]) > 18) & (np.abs(head_orig_world[:, 0]) < 46) & (head_orig_world[:, 1] > 8) & (head_orig_world[:, 1] < 16) & (head_orig_world[:, 2] > 16)
    brow_zone = (np.abs(head_orig_world[:, 0]) < 48) & (head_orig_world[:, 1] > 18) & (head_orig_world[:, 1] < 36) & (head_orig_world[:, 2] > 8)
    malar_zone = (np.abs(head_orig_world[:, 0]) > 20) & (np.abs(head_orig_world[:, 0]) < 48) & (head_orig_world[:, 1] > -34) & (head_orig_world[:, 1] < -14) & (head_orig_world[:, 2] > 8)
    dorsum_zone = (np.abs(head_orig_world[:, 0]) < 8) & (head_orig_world[:, 1] > -34) & (head_orig_world[:, 1] < -10) & (head_orig_world[:, 2] > 38)
    lip_zone = (np.abs(head_orig_world[:, 0]) < 22) & (head_orig_world[:, 1] > -70) & (head_orig_world[:, 1] < -54) & (head_orig_world[:, 2] > 34)
    mento_zone = (np.abs(head_orig_world[:, 0]) < 14) & (head_orig_world[:, 1] > -85) & (head_orig_world[:, 1] < -76) & (head_orig_world[:, 2] > 32)
    gonion_zone = (np.abs(head_orig_world[:, 0]) > 44) & (head_orig_world[:, 1] > -88) & (head_orig_world[:, 1] < -62) & (head_orig_world[:, 2] > -30) & (head_orig_world[:, 2] < 8)

    morphometric_summary = {
        "preseptalUpperLidMaxZMm": float(ea_dz[preseptal_zone].max()),
        "supraorbitalBrowMinZMm": float(ea_dz[brow_zone].min()),
        "infraorbitalMalarMaxZMm": float(ea_dz[malar_zone].max()),
        "nasalDorsumMinZMm": float(ea_dz[dorsum_zone].min()),
        "vermilionMouthBarrelMinZMm": float(ea_dz[lip_zone].min()),
        "mentolabialSulcusMaxZMm": float(ea_dz[mento_zone].max()),
        "gonionMaxInwardTaperXMm": float(np.abs(ea_dx[gonion_zone]).max()),
    }

    # Landmark reprojection metrics (before vs after)
    iv = np.array([i for i in ids_all if valid[i]])
    adapted = combined.map_points(src[iv])
    p0 = target_project(src[iv])
    p1 = target_project(adapted)
    idx = {int(i): j for j, i in enumerate(iv)}

    def metrics(indices):
        ii = [idx[i] for i in indices if i in idx]
        return {
            "beforePx": scanfit.summarize(np.linalg.norm(p0[ii] - target_xy[iv[ii]], axis=1)),
            "afterPx": scanfit.summarize(np.linalg.norm(p1[ii] - target_xy[iv[ii]], axis=1)),
        }

    held_out_ids = [i for i in iv if i not in control and i not in pose_ids]
    held_out_metrics = metrics(held_out_ids)
    if held_out_metrics["afterPx"]["rms"] >= 2.0:
        raise AssertionError(f"Held-out landmark RMS {held_out_metrics['afterPx']['rms']:.4f} px >= 2.0 px")

    groups = {
        key: {
            "all": metrics(v),
            "heldOut": metrics([i for i in v if i not in control and i not in pose_ids]),
        }
        for key, v in scanfit.FEATURES.items()
    }

    # Save diagnostic overlay
    overlay = Image.fromarray(ref_img_rgb.copy())
    draw = ImageDraw.Draw(overlay)
    for i, j in idx.items():
        a = tuple(p0[j])
        b = tuple(p1[j])
        c = tuple(target_xy[i])
        draw.line((a, b), fill=(198, 138, 26), width=1)
        draw.ellipse((c[0] - 2, c[1] - 2, c[0] + 2, c[1] + 2), outline=(42, 200, 244))
        draw.ellipse((b[0] - 1, b[1] - 1, b[0] + 1, b[1] + 1), fill=(80, 255, 93))
    x0, y0 = np.min(target_xy[iv], axis=0)
    x1, y1 = np.max(target_xy[iv], axis=0)
    overlay.crop((int(x0 - 35), int(y0 - 35), int(x1 + 35), int(y1 + 35))).save(
        args.out / "identity-fit-overlay.png"
    )

    # Calibrate de-lit identity-color.json
    color_report = calibrate_delit_identity_color(
        output,
        args.reference,
        FOLDER / "Textures/JPG/Face/Face_Albedo.jpg",
        delit_lin,
        shadow_ratio_img,
        args.out / "identity-color.json",
    )

    report = {
        "version": "v8",
        "candidate": output.name,
        "candidateSHA256": sha(output),
        "sourceGLB": str(args.source_glb),
        "sourceSHA256": sha(args.source_glb),
        "referenceSHA256": sha(args.reference),
        "portraitLandmarksSHA256": sha(args.target_landmarks),
        "sourceRender": str(args.source_render),
        "sourceRenderSHA256": sha(args.source_render),
        "sourceCameraSHA256": sha(args.source_camera),
        "landmarkerSHA256": sha(MODEL_TASK),
        "method": "3D diffeomorphic East Asian female craniofacial morphometric prior (supraorbital recession, infraorbital/malar advancement, dorsal hump smoothing, mouth-barrel softening, mentolabial fill, oval gonion taper) with strict ocular Z-lock, followed by re-calibrated rigid camera pose and multi-scale XY landmark registration.",
        "sourceRenderSize": list(size),
        "portraitSize": [target["width"], target["height"]],
        "camera": camera,
        "sourceSurfaceCount": len(iv),
        "sourceLandmarksMissed": [i for i in ids_all if not valid[i]],
        "sourceHitTolerancePx": tolerance,
        "lidSurfaceOcclusionCorrections": corrected,
        "controlIds": control.tolist(),
        "winsorizedControlIds": clamped,
        "gain": xy_field.gain,
        "sampledPrincipalScaleRange": [head_jac_info["minSingularValue"], head_jac_info["maxSingularValue"]],
        "sampledMaximumSkinMovementMm": diagnostics["Head"]["maxDisplacementMm"],
        "eastAsianMorphometricSummary": morphometric_summary,
        "poseOnly": metrics(pose_ids),
        "fitControls": metrics(control),
        "heldOut": held_out_metrics,
        "byRegion": groups,
        "eyeRigidMotions": {
            s: {"centerMm": p.tolist(), "translationMm": d.tolist(), "scale": 1.0}
            for s, (p, d) in eye_moves.items()
        },
        "oralRigidTranslationMm": oral_shift.tolist(),
        "parts": diagnostics,
        "originalUVIndexAndOtherAttributesRemainExact": True,
        "serializedGeometryChecks": verify,
        "headPhotoProjection": {
            "semantics": {
                "TEXCOORD_1": "Original reference image normalized x/width, y/height, top-left origin; clamp outside the image.",
                "_PORTRAIT_WEIGHT": "Float32 [0,1]. De-lit shadow-attenuated skin and outer lip ramp; cast shadows, eye apertures, eyebrows, inner mouth, hair, ears, rear head and neck smoothly suppressed.",
            },
            "referenceImage": "reference/model.png",
            "referenceTextureFlipY": False,
            "method": "Fitted portrait camera projected from v8 3D geometry; normalized linear illumination division suppresses portrait self/cast shadows; wide C^2 neck and ear tapers eliminate transition seams.",
            **uv_info,
        },
        "colorCalibrationSummary": {
            "globalChromaRatio": color_report["globalChromaRatio"],
            "neckEarTransitionSeamChromaRMS": color_report["neckEarTransitionSeamChromaRMS"],
        },
        "overlayLegend": "cyan rings: portrait landmarks; amber line: source to fitted projection; green centers: v8 fitted landmarks",
    }
    (args.out / "identity-fit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "candidate": str(output),
                "sha256": report["candidateSHA256"],
                "heldOutAfterRmsPx": held_out_metrics["afterPx"]["rms"],
                "minJacobianDet": head_jac_info["minJacobianDet"],
                "maxUVSeamGapMm": seam_flip_info["maxUVSeamSeparationMm"],
                "flippedTriangles": seam_flip_info["flippedTriangles"],
                "morphometric": morphometric_summary,
                "colorRatio": color_report["globalChromaRatio"],
                "neckEarSeamChromaRMS": color_report["neckEarTransitionSeamChromaRMS"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
