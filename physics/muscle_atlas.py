"""Anatomical 43-Muscle Facial Atlas, Biphasic TMJ Kinematics, Langer's Lines & Vascular Perfusion Map.

Canonical coordinate system (millimetres, calibrated to v8 East Asian female scan):
  +X : Subject's Left   (viewer's right)
  +Y : Superior / Up
  +Z : Anterior / Front
Key measured anatomical landmarks on v8/identity-fitted-head.glb:
  - Forehead center:   (  0.0,  +44.6, +24.9)
  - Glabella:          (  0.0,  +14.5, +29.2)
  - Brow mid (L/R):    (±27.3,  +18.4, +22.8)
  - Globe center:      (±29.1,   +0.9,  +0.5), radius 16.1 mm
  - Malar zygoma:      (±33.0,  -27.5, +24.4)
  - Nose tip/subnasale:(  0.0,  -32.6, +50.6) / (0.0, -41.3, +45.4)
  - Mouth center:      (  0.0,  -60.4, +40.9), corners (±21.2, -67.8, +31.7)
  - Modiolus:          (±29.5,  -66.5, +24.5)
  - Mentolabial/Chin:  (  0.0,  -78.4, +37.3) / (0.0, -94.4, +38.0) / bottom (0.0, -106.7, +34.7)
  - Gonion (jaw angle):(±54.1,  -76.9,  -3.0) (bone ~ ±46.5, -75.0, -6.0)
  - TMJ condyle hinge: (±50.0,  -26.5, -36.0)
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


TMJ_HINGE_MM = np.array([0.0, -26.5, -36.0], dtype=np.float64)
MOUTH_CENTER_MM = np.array([0.2, -62.5, 36.0], dtype=np.float64)
EYE_CENTERS_MM = {
    "L": np.array([29.1, 0.4, 0.6], dtype=np.float64),
    "R": np.array([-28.9, 1.4, 0.4], dtype=np.float64),
}


@dataclass(frozen=True)
class MuscleSpec:
    index: int
    name: str
    group: str            # upper | midface | perioral | mandibular
    kind: str             # linear | sphincter | sheet
    side: str             # L | R | M
    origin_mm: tuple[float, float, float]
    insertion_mm: tuple[float, float, float]
    radius_mm: float      # cross-sectional belly radius (mm)
    max_stress_kpa: float # physiological peak isometric stress scale
    target_stretch: float # active contraction rest-length factor (< 1 contracts)
    tau_act_s: float      # calcium activation time constant (s)
    tau_rel_s: float      # relaxation time constant (s)
    mandible_origin: bool = False
    center_mm: tuple[float, float, float] | None = None  # sphincter ring center
    ring_radii_mm: tuple[float, float] | None = None     # (rx, ry) for sphincter
    facs_au: str = ""


def _mirror_pt(pt: tuple[float, float, float], sign: float) -> tuple[float, float, float]:
    return (round(sign * pt[0], 2), pt[1], pt[2])


def _build_43_muscles() -> tuple[MuscleSpec, ...]:
    specs: list[MuscleSpec] = []

    def add(
        name: str,
        group: str,
        kind: str,
        side: str,
        origin: tuple[float, float, float],
        insertion: tuple[float, float, float],
        radius: float,
        stress: float,
        stretch: float = 0.72,
        tau_act: float = 0.065,
        tau_rel: float = 0.115,
        mandible_origin: bool = False,
        center: tuple[float, float, float] | None = None,
        ring_radii: tuple[float, float] | None = None,
        facs_au: str = "",
    ):
        specs.append(
            MuscleSpec(
                index=len(specs),
                name=name,
                group=group,
                kind=kind,
                side=side,
                origin_mm=origin,
                insertion_mm=insertion,
                radius_mm=radius,
                max_stress_kpa=stress,
                target_stretch=stretch,
                tau_act_s=tau_act,
                tau_rel_s=tau_rel,
                mandible_origin=mandible_origin,
                center_mm=center,
                ring_radii_mm=ring_radii,
                facs_au=facs_au,
            )
        )

    def add_pair(
        base: str,
        group: str,
        kind: str,
        origin_L: tuple[float, float, float],
        insertion_L: tuple[float, float, float],
        radius: float,
        stress: float,
        stretch: float = 0.72,
        tau_act: float = 0.065,
        tau_rel: float = 0.115,
        mandible_origin: bool = False,
        center_L: tuple[float, float, float] | None = None,
        ring_radii: tuple[float, float] | None = None,
        facs_au: str = "",
    ):
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            add(
                f"{base}_{side}",
                group,
                kind,
                side,
                _mirror_pt(origin_L, sgn),
                _mirror_pt(insertion_L, sgn),
                radius,
                stress,
                stretch,
                tau_act,
                tau_rel,
                mandible_origin,
                _mirror_pt(center_L, sgn) if center_L is not None else None,
                ring_radii,
                facs_au,
            )

    # =========================================================================
    # 1. UPPER FACE & PERIORBITAL (11 muscles: indices 0..10)
    # =========================================================================
    add_pair(
        "frontalis_medial", "upper", "sheet",
        origin_L=(14.0, 66.0, 12.0), insertion_L=(14.0, 18.0, 25.0),
        radius=16.0, stress=36.0, stretch=0.76, tau_act=0.075, tau_rel=0.130, facs_au="AU1",
    )
    add_pair(
        "frontalis_lateral", "upper", "sheet",
        origin_L=(36.0, 62.0, 2.0), insertion_L=(36.0, 19.0, 18.0),
        radius=16.5, stress=34.0, stretch=0.76, tau_act=0.075, tau_rel=0.130, facs_au="AU2",
    )
    add_pair(
        "corrugator_supercilii", "upper", "linear",
        origin_L=(6.5, 13.5, 25.5), insertion_L=(28.5, 20.5, 20.5),
        radius=8.5, stress=46.0, stretch=0.68, tau_act=0.065, tau_rel=0.120, facs_au="AU4",
    )
    add(
        "procerus", "upper", "linear", "M",
        origin=(0.0, -3.5, 31.0), insertion=(0.0, 17.5, 28.0),
        radius=9.5, stress=34.0, stretch=0.74, tau_act=0.070, tau_rel=0.125, facs_au="AU4/AU9",
    )
    add_pair(
        "orbicularis_oculi_orbital", "upper", "sphincter",
        origin_L=(14.0, 0.5, 18.0), insertion_L=(44.0, 0.5, 10.0),
        radius=9.5, stress=42.0, stretch=0.70, tau_act=0.055, tau_rel=0.095,
        center_L=(30.0, 0.5, 16.0), ring_radii=(19.5, 12.5), facs_au="AU6",
    )
    add_pair(
        "orbicularis_oculi_palpebral", "upper", "sphincter",
        origin_L=(17.0, 0.5, 17.5), insertion_L=(41.0, 0.5, 12.0),
        radius=5.2, stress=30.0, stretch=0.72, tau_act=0.032, tau_rel=0.055,
        center_L=(29.5, 0.5, 17.5), ring_radii=(13.5, 6.2), facs_au="AU7/AU43",
    )

    # =========================================================================
    # 2. MIDFACE & NASAL (10 muscles: indices 11..20)
    # =========================================================================
    add_pair(
        "zygomaticus_major", "midface", "linear",
        origin_L=(47.5, -24.5, 6.0), insertion_L=(26.0, -66.5, 29.0),
        radius=12.5, stress=58.0, stretch=0.66, tau_act=0.065, tau_rel=0.115, facs_au="AU12",
    )
    add_pair(
        "zygomaticus_minor", "midface", "linear",
        origin_L=(35.5, -26.5, 19.5), insertion_L=(17.5, -58.5, 36.0),
        radius=10.0, stress=40.0, stretch=0.72, tau_act=0.065, tau_rel=0.115, facs_au="AU10/AU12",
    )
    add_pair(
        "levator_labii_sup_alaeque_nasi", "midface", "linear",
        origin_L=(10.5, -6.5, 29.5), insertion_L=(13.5, -49.0, 41.0),
        radius=9.5, stress=38.0, stretch=0.72, tau_act=0.060, tau_rel=0.105, facs_au="AU9",
    )
    add_pair(
        "levator_labii_superioris", "midface", "linear",
        origin_L=(23.5, -18.5, 25.0), insertion_L=(15.5, -55.0, 38.5),
        radius=10.5, stress=44.0, stretch=0.70, tau_act=0.060, tau_rel=0.105, facs_au="AU10",
    )
    add_pair(
        "nasalis", "midface", "linear",
        origin_L=(15.5, -42.5, 34.5), insertion_L=(7.0, -35.5, 44.5),
        radius=7.5, stress=28.0, stretch=0.78, tau_act=0.055, tau_rel=0.095, facs_au="AU38",
    )

    # =========================================================================
    # 3. PERIORAL & LOWER FACE (16 muscles: indices 21..36)
    # =========================================================================
    add_pair(
        "orbicularis_oris_upper", "perioral", "sphincter",
        origin_L=(0.0, -56.5, 40.5), insertion_L=(23.0, -66.5, 30.0),
        radius=8.5, stress=54.0, stretch=0.64, tau_act=0.042, tau_rel=0.072,
        center_L=(0.0, -63.0, 34.0), ring_radii=(22.0, 9.5), facs_au="AU18/AU22/AU23",
    )
    add_pair(
        "orbicularis_oris_lower", "perioral", "sphincter",
        origin_L=(0.0, -72.5, 40.0), insertion_L=(23.0, -67.5, 30.0),
        radius=8.5, stress=54.0, stretch=0.64, tau_act=0.042, tau_rel=0.072,
        mandible_origin=True, center_L=(0.0, -65.0, 34.0), ring_radii=(22.0, 9.5), facs_au="AU18/AU22/AU24",
    )
    add_pair(
        "levator_anguli_oris", "perioral", "linear",
        origin_L=(24.5, -35.5, 25.0), insertion_L=(24.5, -66.5, 30.0),
        radius=9.5, stress=42.0, stretch=0.70, tau_act=0.058, tau_rel=0.100, facs_au="AU13",
    )
    add_pair(
        "risorius", "perioral", "linear",
        origin_L=(52.0, -63.5, 4.0), insertion_L=(25.5, -67.5, 29.0),
        radius=10.5, stress=44.0, stretch=0.70, tau_act=0.055, tau_rel=0.095, facs_au="AU20",
    )
    add_pair(
        "buccinator", "perioral", "sheet",
        origin_L=(47.0, -56.0, 6.0), insertion_L=(25.5, -66.5, 28.5),
        radius=13.5, stress=48.0, stretch=0.70, tau_act=0.050, tau_rel=0.088, facs_au="AU14",
    )
    add_pair(
        "depressor_anguli_oris", "perioral", "linear",
        origin_L=(27.5, -96.5, 24.0), insertion_L=(24.0, -67.5, 30.5),
        radius=10.5, stress=48.0, stretch=0.68, tau_act=0.062, tau_rel=0.115,
        mandible_origin=True, facs_au="AU15",
    )
    add_pair(
        "depressor_labii_inferioris", "perioral", "linear",
        origin_L=(17.5, -98.0, 30.0), insertion_L=(11.5, -73.0, 39.0),
        radius=10.0, stress=44.0, stretch=0.70, tau_act=0.050, tau_rel=0.085,
        mandible_origin=True, facs_au="AU16",
    )
    add_pair(
        "mentalis", "perioral", "linear",
        origin_L=(7.5, -83.5, 33.0), insertion_L=(6.5, -96.0, 37.5),
        radius=9.5, stress=46.0, stretch=0.68, tau_act=0.060, tau_rel=0.110,
        mandible_origin=True, facs_au="AU17",
    )

    # =========================================================================
    # 4. MANDIBULAR & PLATYSMAL (6 muscles: indices 37..42)
    # =========================================================================
    add_pair(
        "masseter", "mandibular", "sheet",
        origin_L=(51.0, -32.0, -8.0), insertion_L=(49.5, -76.5, -4.0),
        radius=15.0, stress=52.0, stretch=0.82, tau_act=0.075, tau_rel=0.130,
        mandible_origin=True, facs_au="AU31",
    )
    add(
        "digastric_jaw_open", "mandibular", "linear", "M",
        origin=(0.0, -112.0, -10.0), insertion=(0.0, -98.0, 26.0),
        radius=14.0, stress=36.0, stretch=0.78, tau_act=0.055, tau_rel=0.095,
        mandible_origin=True, facs_au="AU26/AU27",
    )
    add(
        "lateral_pterygoid_protrude", "mandibular", "linear", "M",
        origin=(0.0, -28.0, -24.0), insertion=(0.0, -26.5, -36.0),
        radius=10.0, stress=30.0, stretch=0.82, tau_act=0.065, tau_rel=0.110,
        mandible_origin=True, facs_au="AU29",
    )
    add_pair(
        "platysma", "mandibular", "sheet",
        origin_L=(36.0, -142.0, 8.0), insertion_L=(34.0, -92.0, 18.0),
        radius=18.0, stress=34.0, stretch=0.76, tau_act=0.085, tau_rel=0.150,
        mandible_origin=True, facs_au="AU20/AU21",
    )

    assert len(specs) == 43, f"Expected 43 anatomical muscles, got {len(specs)}"
    return tuple(specs)


MUSCLES: tuple[MuscleSpec, ...] = _build_43_muscles()
MUSCLE_COUNT = len(MUSCLES)
MUSCLE_NAMES: tuple[str, ...] = tuple(m.name for m in MUSCLES)
MUSCLE_INDEX: dict[str, int] = {m.name: m.index for m in MUSCLES}


def smoothstep(
    low: np.ndarray | float, high: np.ndarray | float, x: np.ndarray | float
) -> np.ndarray | float:
    t = np.clip((x - low) / np.maximum(high - low, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def tmj_rigid_transform(
    theta_open_rad: float,
    protrude_mm: float = 0.0,
    lateral_mm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Biphasic physiological Temporomandibular Joint (TMJ) kinematics.

    1. Lower compartment hinge rotation around the inter-condylar X-axis (+theta opens jaw downward).
    2. Upper compartment anterior-inferior condylar translation along the articular eminence
       once opening exceeds ~8 deg (C^2 smooth glide reaching +7.5 mm anterior, -3.8 mm inferior at 26 deg).
    3. Optional mandibular protrusion (+Z) and lateral excursion (+X / slight yaw).

    Returns:
        R: (3, 3) rotation matrix mapping rest mandible coordinates -> posed coordinates
        t: (3,) translation vector such that p_posed = p_rest @ R.T + t
    """
    theta = float(np.clip(theta_open_rad, -0.05, 0.52))
    # Rotate mandible downward (+theta rotates +Z toward -Y in right-handed +X/+Y/+Z coords)
    c, s = np.cos(theta), np.sin(theta)
    R_open = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

    # Subtle yaw coupling for lateral mandibular excursion
    yaw = float(np.clip(lateral_mm / 95.0, -0.10, 0.10))
    cy, sy = np.cos(yaw), np.sin(yaw)
    R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    R = R_yaw @ R_open

    # Biphasic condylar translational glide along the articular eminence (starts gently around 8 deg)
    glide = float(smoothstep(0.14, 0.45, theta))
    condyle_shift = np.array(
        [
            float(np.clip(lateral_mm, -6.0, 6.0)),
            -3.8 * glide,
            7.5 * glide + float(np.clip(protrude_mm, -3.0, 6.0)),
        ],
        dtype=np.float64,
    )
    pivot = TMJ_HINGE_MM
    t = pivot + condyle_shift - R @ pivot
    return R, t


def langer_direction_field(xyz: np.ndarray) -> np.ndarray:
    """Compute anatomical dermal Langer's Lines unit tangent directions at 3D points (mm).

    - Forehead: horizontal (wrinkles form horizontally under vertical frontalis pull)
    - Periorbital: concentric around eye centers (crow's feet radiate / fold perpendicular to orbicularis)
    - Perioral: radial/circumferential around mouth center
    - Midface / Nasolabial & Jawline: oblique inferior-lateral along SMAS & mandibular border
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    ax = np.abs(x)
    sx = np.where(x >= 0.0, 1.0, -1.0)

    # Base oblique midface/mandible field (runs superior-medial to inferior-lateral, i.e., along nasolabial fold)
    dx = 0.62 * sx
    dy = -0.76 * np.ones_like(x)
    dz = -0.18 * sx * smoothstep(20.0, 60.0, ax)

    # Forehead horizontal Langer lines (y > 22 mm)
    w_fore = smoothstep(18.0, 34.0, y)
    dx = (1.0 - w_fore) * dx + w_fore * 1.0
    dy = (1.0 - w_fore) * dy + w_fore * 0.0
    dz = (1.0 - w_fore) * dz + w_fore * (-0.30 * sx * smoothstep(15.0, 55.0, ax))

    # Periorbital concentric lines around both eyes
    for sgn in (1.0, -1.0):
        ex, ey = 29.5 * sgn, 0.6
        rx, ry = x - ex, y - ey
        r = np.hypot(rx / 1.35, ry)
        w_eye = (1.0 - smoothstep(12.0, 23.0, r)) * smoothstep(2.0, 6.0, r)
        # Tangent around eye
        tx, ty = -ry / np.maximum(r, 1e-3), rx / np.maximum(r, 1e-3)
        dx = (1.0 - w_eye) * dx + w_eye * tx
        dy = (1.0 - w_eye) * dy + w_eye * ty

    # Perioral concentric lines around mouth
    mx, my = x - MOUTH_CENTER_MM[0], y - MOUTH_CENTER_MM[1]
    rm = np.hypot(mx / 1.55, my)
    w_mouth = (1.0 - smoothstep(10.0, 22.0, rm)) * smoothstep(2.5, 6.5, rm)
    tmx, tmy = -my / np.maximum(rm, 1e-3), mx / np.maximum(rm, 1e-3)
    dx = (1.0 - w_mouth) * dx + w_mouth * tmx
    dy = (1.0 - w_mouth) * dy + w_mouth * tmy

    # Neck / submental horizontal tension lines (y < -104 mm)
    w_neck = 1.0 - smoothstep(-122.0, -102.0, y)
    dx = (1.0 - w_neck) * dx + w_neck * 1.0
    dy = (1.0 - w_neck) * dy + w_neck * 0.0

    vec = np.column_stack([dx, dy, dz])
    return vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)


def facial_vascular_perfusion_map(xyz: np.ndarray) -> np.ndarray:
    """Anatomical dermal hemoglobin perfusion weight M_vasc(x) in [0, 1].

    Models territorial density of superficial facial/angular/transverse facial arterioles:
    highest on malar cheeks (blush zone), ears, nasal tip/alae, and upper chest/neck;
    moderate on perioral/chin; lower on central forehead & lateral mandible.
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    ax = np.abs(x)
    # Malar cheeks (blush zone)
    malar = 0.92 * np.exp(-0.5 * (((ax - 35.0) / 18.0) ** 2 + ((y + 30.0) / 19.0) ** 2))
    # Nasal tip & alae
    nose = 0.72 * np.exp(-0.5 * ((ax / 14.0) ** 2 + ((y + 34.0) / 13.0) ** 2)) * smoothstep(24.0, 40.0, z)
    # Ears (pinna blush under embarrassment/arousal)
    ears = 0.85 * np.exp(-0.5 * (((ax - 76.0) / 14.0) ** 2 + ((y + 22.0) / 22.0) ** 2)) * (1.0 - smoothstep(-20.0, 10.0, z))
    # Perioral & chin
    oral = 0.48 * np.exp(-0.5 * ((ax / 24.0) ** 2 + ((y + 66.0) / 18.0) ** 2))
    # Forehead & upper neck baseline
    forehead = 0.28 * np.exp(-0.5 * ((ax / 40.0) ** 2 + ((y - 38.0) / 20.0) ** 2))
    neck = 0.50 * (1.0 - smoothstep(-150.0, -112.0, y)) * (1.0 - smoothstep(25.0, 58.0, ax))
    base = 0.14
    return np.clip(base + np.maximum.reduce([malar, nose, ears, oral, forehead, neck]), 0.0, 1.0).astype(np.float32)


def evaluate_muscle_fields(
    tet_centroids: np.ndarray,
    tet_layer_frac: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate per-tetrahedron spatial membership weights W (N_tets, 43) and unit fiber directions F (N_tets, 43, 3).

    Args:
        tet_centroids: (N, 3) tetrahedron centroid coordinates in canonical mm.
        tet_layer_frac: optional (N,) normalized depth in [0=outer dermis, 1=deep periosteum]
                        to bias muscle force density into the muscular mid/deep layer.
    Returns:
        W: (N, 43) float32 normalized volumetric muscle activation weight in [0, 1]
        F: (N, 43, 3) float32 unit fiber direction vector at each tetrahedron
    """
    n = len(tet_centroids)
    W = np.zeros((n, MUSCLE_COUNT), dtype=np.float32)
    F = np.zeros((n, MUSCLE_COUNT, 3), dtype=np.float32)

    # Muscles live primarily in the mid-to-deep subcutaneous/muscular layer, softly inserting into dermis
    if tet_layer_frac is not None:
        depth_bias = 0.65 + 0.35 * smoothstep(0.10, 0.70, tet_layer_frac)
    else:
        depth_bias = np.ones(n, dtype=np.float64)

    for m in MUSCLES:
        p0 = np.asarray(m.origin_mm, dtype=np.float64)
        p1 = np.asarray(m.insertion_mm, dtype=np.float64)

        if m.kind == "sphincter" and m.center_mm is not None and m.ring_radii_mm is not None:
            c = np.asarray(m.center_mm, dtype=np.float64)
            rx, ry = m.ring_radii_mm
            rel = tet_centroids - c[None, :]
            # Bilateral/half-ring gating for upper/lower/left/right orbicularis oris
            if "orbicularis_oris" in m.name:
                side_gate = smoothstep(-4.0, 4.0, rel[:, 0] if m.side == "L" else -rel[:, 0])
                vert_gate = (
                    smoothstep(-2.5, 2.5, rel[:, 1])
                    if "upper" in m.name
                    else smoothstep(-2.5, 2.5, -rel[:, 1])
                )
                z_gate = smoothstep(20.0, 33.0, tet_centroids[:, 2])
                ell_r = np.sqrt((rel[:, 0] / rx) ** 2 + (rel[:, 1] / ry) ** 2)
                ring_w = np.exp(-0.5 * ((ell_r - 0.78) / 0.42) ** 2) * side_gate * vert_gate * z_gate
                # Circumferential sphincter fiber direction conforming to 3D dental arch curvature z(x) ~ z0 - k*x^2
                tx = -rel[:, 1] / max(ry, 1.0)
                ty = rel[:, 0] / max(rx, 1.0)
                tz = -0.044 * rel[:, 0] * tx
                fvec = np.column_stack([tx, ty, tz])
            else:
                # Orbicularis oculi ring around eye center conforming to lateral orbital curvature
                z_gate = smoothstep(5.0, 15.0, tet_centroids[:, 2])
                ell_r = np.sqrt((rel[:, 0] / rx) ** 2 + (rel[:, 1] / ry) ** 2)
                ring_w = np.exp(-0.5 * ((ell_r - 0.92) / 0.34) ** 2) * z_gate
                tx = -rel[:, 1] / max(ry, 1.0)
                ty = rel[:, 0] / max(rx, 1.0)
                tz = -0.028 * tet_centroids[:, 0] * tx
                fvec = np.column_stack([tx, ty, tz])

            fnorm = np.maximum(np.linalg.norm(fvec, axis=1, keepdims=True), 1e-6)
            W[:, m.index] = (ring_w * depth_bias).astype(np.float32)
            F[:, m.index, :] = (fvec / fnorm).astype(np.float32)
        else:
            # Linear or sheet capsule muscle from bone origin p0 to dermis insertion p1
            seg = p1 - p0
            seg_len = float(np.linalg.norm(seg))
            if seg_len < 1e-4:
                continue
            axis = seg / seg_len
            rel = tet_centroids - p0[None, :]
            proj = np.clip(rel @ axis, 0.0, seg_len)
            closest = p0[None, :] + proj[:, None] * axis[None, :]
            dist = np.linalg.norm(tet_centroids - closest, axis=1)

            # Broaden sheet muscles laterally along X/Z while keeping capsule thin in depth
            rad = m.radius_mm * (1.25 if m.kind == "sheet" else 1.0)
            w_rad = np.exp(-0.5 * (dist / rad) ** 2)
            # Smooth longitudinal taper at origin & insertion tendons (slightly broader at dermis insertion)
            u = proj / seg_len
            w_end = smoothstep(0.0, 0.14, u) * (1.0 - 0.15 * smoothstep(0.88, 1.0, u))
            # Respect midline side boundary for paired muscles so left doesn't leak heavily across right
            if m.side == "L":
                w_side = smoothstep(-4.0, 3.0, tet_centroids[:, 0])
            elif m.side == "R":
                w_side = smoothstep(-4.0, 3.0, -tet_centroids[:, 0])
            else:
                w_side = np.ones(n, dtype=np.float64)

            w_total = w_rad * w_end * w_side * depth_bias
            # Slightly fan fiber direction toward insertion centroid for natural pull convergence
            to_ins = p1[None, :] - tet_centroids
            to_ins_norm = np.maximum(np.linalg.norm(to_ins, axis=1, keepdims=True), 1.0)
            f_blend = 0.78 * axis[None, :] + 0.22 * (to_ins / to_ins_norm)
            f_blend /= np.maximum(np.linalg.norm(f_blend, axis=1, keepdims=True), 1e-6)

            W[:, m.index] = w_total.astype(np.float32)
            F[:, m.index, :] = f_blend.astype(np.float32)

    return W, F
