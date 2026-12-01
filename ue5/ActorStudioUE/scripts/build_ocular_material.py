"""build_ocular_material.py — Offline Ocular Asset/LUT Generator & UE5 Material Builder.

Dual-mode script:
  1. Offline mode (`--generate-assets-only`, runs in standard Python + NumPy + Pillow):
     Generates deterministic procedural ocular maps and spectral LUTs under
     `ue5/ActorStudioUE/Staging/OcularAssets/` (cleanly isolated from Ten24 assets):
       - T_IrisStructure.png   (1024 x 160 RGBA, linear polar terrain/crypts/collar)
       - T_IrisFiber.png       (1024 x 160 RGBA, linear suspended collagen tubes)
       - T_IrisPigment.png     (1024 x 160 RGBA, linear melanin/pheomelanin/veins/scatter)
       - T_IrisKM_LUT_2D.png   (32 x 168 RGBA, packed 32 x 14 x 12 Kubelka-Munk LUT)
       - T_IrisKM_LUT_3D.npy   ((12, 14, 32, 4) uint8 volume LUT) + T_IrisKM_LUT_3D.bin
       - T_ScleraAtlas.png     (768 x 384 RGBA, sRGB procedural scleral atlas with 119 veins)
       - ocular_assets_manifest.json
  2. UE5 Editor mode (`if IN_UNREAL:`):
     Creates `MPC_BioFrameOcular` and `MPC_BioFrameAffect`, imports the generated textures
     with proper sRGB/wrap settings, and builds `M_BioOcularEye`, `M_BioSclera`, and
     `M_BioSkinSubstrate` using `MaterialExpressionCustom` nodes referencing
     `/Project/Shaders/BioOcularEye.ush` and `/Project/Shaders/BioSkinSubstrate.ush`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import zlib
from typing import Callable

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:  # pragma: no cover
    Image = None
    HAS_PIL = False

try:
    import unreal  # type: ignore
    IN_UNREAL = True
except ImportError:
    unreal = None
    IN_UNREAL = False

SCRIPT_DIR = Path(__file__).resolve().parent
UE5_DIR = SCRIPT_DIR.parent
DEFAULT_STAGING_DIR = UE5_DIR / "Staging" / "OcularAssets"

TAU = math.pi * 2.0
IRIS_REST_MM = 2.15
IRIS_EDGE_MM = 5.82
IRIS_WIDTH = 1024
IRIS_HEIGHT = 160

KM_MELANIN_DIM = 32
KM_SCATTER_DIM = 14
KM_AMBER_DIM = 12

SCLERA_WIDTH = 768
SCLERA_HEIGHT = 384

MPC_AFFECT_PATH = "/Game/BioFrame/MPC_BioFrameAffect"
MPC_OCULAR_PATH = "/Game/BioFrame/MPC_BioFrameOcular"

MPC_AFFECT_SCALARS: dict[str, float] = {
    "Arousal": 0.25,
    "Valence": 0.15,
    "Restraint": 0.15,
    "BreathPhase": 0.0,
    "BreathHz": 0.24,
    "Vasodilation": 0.02,
    "Sweat": 0.08,
    "TearWetness": 0.35,
    "WrinkleBrowDown": 0.0,
    "WrinkleBrowInnerUp": 0.0,
    "WrinkleCheekSquint": 0.0,
    "WrinkleNoseSneer": 0.0,
    "WrinkleMouthSmile": 0.0,
}

MPC_OCULAR_SCALARS: dict[str, float] = {
    "PupilRadiusMm": 2.15,
    "TearFilm": 0.85,
    "MeniscusWetness": 0.72,
    "BlinkPulse": 0.0,
    "UpperLidL": 0.0,
    "UpperLidR": 0.0,
    "LowerLidL": 0.0,
    "LowerLidR": 0.0,
    "Closure": 0.0,
    "ScleraVasodilation": 0.0,
    "Melanin": 0.89,
    "Amber": 0.35,
    "Steps": 60.0,
}

MPC_OCULAR_VECTORS: dict[str, tuple[float, float, float, float]] = {
    "GazeDirL": (1.0, 0.0, 0.0, 1.0),
    "GazeDirR": (1.0, 0.0, 0.0, 1.0),
}


def _write_png_rgba(path: Path, rgba: np.ndarray) -> None:
    """Write an (H, W, 4) uint8 RGBA image to disk (Pillow with zlib fallback)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if HAS_PIL:
        Image.fromarray(arr).save(path)
        return

    h, w, c = arr.shape
    assert c == 4
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    compressed = zlib.compress(raw_rows, level=6)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def _lcg_stream(seed: int) -> Callable[[], float]:
    """Match web/ocular/iris-maps.js 32-bit LCG (1664525 * a + 1013904223)."""
    state = [seed & 0xFFFFFFFF]

    def _next() -> float:
        state[0] = (state[0] * 1664525 + 1013904223) & 0xFFFFFFFF
        return state[0] / 4294967296.0

    return _next


def _smooth01(x: np.ndarray | float) -> np.ndarray | float:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def _periodic_noise_vec(x: np.ndarray, y: np.ndarray, period: int, seed: int) -> np.ndarray:
    """Vectorized port of noise(x, y, period, seed) from web/ocular/iris-maps.js."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = _smooth01(x - ix)
    fy = _smooth01(y - iy)

    def _hash(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            aa = (np.mod(a, period) + period) % period + 19
            v = ((aa.astype(np.uint32) * np.uint32(374761393)) ^ ((b.astype(np.uint32) + np.uint32(73)) * np.uint32(668265263)) ^ np.uint32(seed & 0xFFFFFFFF))
            v = ((v ^ (v >> np.uint32(13))) * np.uint32(1274126177)) & np.uint32(0xFFFFFFFF)
            v = (v ^ (v >> np.uint32(16))) & np.uint32(0xFFFFFFFF)
            return v.astype(np.float64) / 4294967296.0

    p = _hash(ix, iy) * (1.0 - fx) + _hash(ix + 1, iy) * fx
    q = _hash(ix, iy + 1) * (1.0 - fx) + _hash(ix + 1, iy + 1) * fx
    return p * (1.0 - fy) + q * fy


def _collar_profile(a: np.ndarray | float, seed: int) -> np.ndarray | float:
    a_arr = np.asarray(a, dtype=np.float64)
    return (
        0.325
        + 0.15 * (_periodic_noise_vec(a_arr * 7.0, np.full_like(a_arr, 1.2), 7, seed + 7) - 0.5)
        + 0.092 * (_periodic_noise_vec(a_arr * 16.0, np.full_like(a_arr, 0.2), 16, seed) - 0.5)
        + 0.042 * (_periodic_noise_vec(a_arr * 29.0, np.full_like(a_arr, 0.7), 29, seed + 2) - 0.5)
    )


def generate_iris_maps(seed: int = 7293) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Generate 1024x160 T_IrisStructure, T_IrisFiber, and T_IrisPigment RGBA arrays."""
    rand = _lcg_stream(seed)
    w, h = IRIS_WIDTH, IRIS_HEIGHT
    span = IRIS_EDGE_MM - IRIS_REST_MM

    q = np.full((h, w), 2.0, dtype=np.float64)
    depth = np.full((h, w), 0.23, dtype=np.float64)
    dist = np.full((h, w), 0.23, dtype=np.float64)
    fiber_z = np.zeros((h, w), dtype=np.float64)
    radius = np.zeros((h, w), dtype=np.float64)
    tone = np.zeros((h, w), dtype=np.float64)
    veins = np.zeros((h, w), dtype=np.float64)
    pigment_spots = np.zeros((h, w), dtype=np.float64)

    def _stamp_bounds(a: float, v: float, pad: float):
        v_c = min(1.0, max(0.0, v))
        arc = TAU * (IRIS_REST_MM + span * v_c)
        px = pad * w / arc
        py = pad * h / span
        cx = a * w - 0.5
        cy = v * h - 0.5
        y0 = max(0, math.floor(cy - py))
        y1 = min(h - 1, math.ceil(cy + py))
        x0 = math.floor(cx - px)
        x1 = math.ceil(cx + px)
        if y1 < y0 or x1 < x0:
            return None
        ys = np.arange(y0, y1 + 1, dtype=np.int64)[:, None]
        xs_raw = np.arange(x0, x1 + 1, dtype=np.int64)[None, :]
        xs = np.mod(xs_raw, w)
        lx = (xs_raw - cx) * arc / w
        ly = (ys - cy) * span / h
        return ys, xs, lx, ly

    # 1. 134 stromal crypts
    crypts = 0
    for i in range(134):
        a = rand()
        if i < 79:
            col_v = float(_collar_profile(a, seed))
            v = min(0.75, max(0.12, col_v + 0.23 * rand() - 0.045))
        else:
            v = 0.13 + 0.80 * rand()
        broad = rand() ** 1.6
        rx = 0.045 + 0.19 * broad
        ry = 0.086 + 0.39 * broad * rand() + 0.065 * rand()
        turn = (rand() - 0.5) * 1.15
        cs = math.cos(turn)
        sn = math.sin(turn)
        phase = rand() * TAU
        d = 0.10 + 0.28 * (rand() ** 1.6)
        bounds = _stamp_bounds(a, v, 1.55 * max(rx, ry))
        if bounds is not None:
            ys, xs, lx, ly = bounds
            u_c = (cs * lx + sn * ly) / rx
            w_c = (-sn * lx + cs * ly) / ry
            ang = np.arctan2(w_c, u_c)
            edge = 1.0 + 0.074 * np.sin(phase + 3.0 * ang) + 0.042 * np.sin(phase + 5.0 * ang)
            value = np.hypot(u_c, w_c) / edge
            cur_q = q[ys, xs]
            mask = value < cur_q
            if np.any(mask):
                cur_q[mask] = value[mask]
                q[ys, xs] = cur_q
                cur_d = depth[ys, xs]
                cur_d[mask] = d
                depth[ys, xs] = cur_d
        crypts += 1

    def _deposit(p0: tuple[float, float], p1: tuple[float, float], r: float, z: float, color: float, vessel: bool = False) -> None:
        a = 0.5 * (p0[0] + p1[0])
        v = 0.5 * (p0[1] + p1[1])
        circumference = TAU * (IRIS_REST_MM + span * min(1.0, max(0.0, v)))
        dx = (p1[0] - p0[0]) * circumference
        dy = (p1[1] - p0[1]) * span
        len2 = max(dx * dx + dy * dy, 1e-9)
        pad = math.sqrt(dx * dx + dy * dy) * 0.5 + (0.09 if vessel else 0.15)
        bounds = _stamp_bounds(a, v, pad)
        if bounds is None:
            return
        ys, xs, lx, ly = bounds
        proj = np.clip((lx * dx + ly * dy) / len2 + 0.5, 0.0, 1.0) - 0.5
        local = np.hypot(lx - dx * proj, ly - dy * proj)
        if vessel:
            val = 1.0 - _smooth01((local - r * 0.3) / max(r, 0.004))
            veins[ys, xs] = np.maximum(veins[ys, xs], val)
            return
        cur_dist = dist[ys, xs]
        cur_rad = radius[ys, xs]
        mask = (local - r) < (cur_dist - cur_rad)
        if np.any(mask):
            cur_dist[mask] = local[mask]
            cur_rad[mask] = r
            dist[ys, xs] = cur_dist
            radius[ys, xs] = cur_rad
            cur_z = fiber_z[ys, xs]
            cur_z[mask] = z
            fiber_z[ys, xs] = cur_z
            cur_t = tone[ys, xs]
            cur_t[mask] = color
            tone[ys, xs] = cur_t

    # 2. 262 radial collagen bundles & vessels
    radial_count = 0
    for i in range(262):
        a = rand()
        inner = rand() * 0.10 if (i % 4 == 0) else 0.07 + rand() * 0.47
        end = min(0.98, inner + 0.2 + rand() * 0.56)
        lean = (rand() - 0.5) * 0.016
        bend = (rand() - 0.5) * 0.015
        wobble = rand() * TAU
        lift = 0.027 + rand() * 0.064
        r = 0.010 + rand() * 0.027
        shade = rand()
        is_vessel = (i % 15 == 1)

        def _path_rad(t: float):
            return (
                a + lean * t + bend * math.sin(math.pi * t) + 0.0023 * math.sin(7.0 * t + wobble),
                inner + (end - inner) * t,
            )

        prev = _path_rad(0.0)
        for j in range(1, 25):
            t = j / 24.0
            nxt = _path_rad(t)
            bell = math.sin(math.pi * t)
            _deposit(prev, nxt, r * (0.25 + 0.75 * bell), -0.019 + lift * (bell * bell), shade, is_vessel)
            prev = nxt
        radial_count += 1

    # 3. 59 circumferential collarette collagen arcs
    arc_count = 0
    for _ in range(59):
        a = rand()
        length = 0.009 + 0.042 * rand()
        offset = (rand() - 0.5) * 0.19
        wave = (rand() - 0.4) * 0.072
        r = 0.013 + 0.031 * rand()
        lift = 0.046 + 0.07 * rand()
        shade = 0.20 + rand() * 0.65

        def _path_arc(t: float):
            aa = a + t * length
            return (
                aa,
                float(_collar_profile(aa, seed)) + offset + wave * math.sin(math.pi * t) + 0.016 * math.sin(4.5 * t),
            )

        prev = _path_arc(0.0)
        for j in range(1, 22):
            t = j / 21.0
            nxt = _path_arc(t)
            bell = math.sin(math.pi * t)
            _deposit(prev, nxt, r * (0.35 + 0.65 * bell), -0.015 + lift * bell, shade, False)
            prev = nxt
        arc_count += 1

    # 4. 53 pigment spots / freckles
    for _ in range(53):
        a = rand()
        v = 0.32 + 0.58 * rand()
        rad = 0.023 + 0.08 * rand()
        opacity = 0.12 + 0.77 * rand()
        bounds = _stamp_bounds(a, v, rad * 1.3)
        if bounds is not None:
            ys, xs, lx, ly = bounds
            spot_v = (1.0 - _smooth01(np.hypot(lx, ly * 0.9) / rad)) * opacity
            pigment_spots[ys, xs] = np.maximum(pigment_spots[ys, xs], spot_v)

    # 5. Vectorized pixel synthesis
    x_grid = (np.arange(w, dtype=np.float64)[None, :] + 0.5) / w
    y_grid = (np.arange(h, dtype=np.float64)[:, None] + 0.5) / h
    a_map = np.broadcast_to(x_grid, (h, w))
    v_map = np.broadcast_to(y_grid, (h, w))

    moss = _periodic_noise_vec(a_map * 35.0, v_map * 9.0, 35, seed + 1)
    cloud = _periodic_noise_vec(a_map * 12.0, v_map * 3.0, 12, seed + 8)
    small = _periodic_noise_vec(a_map * 197.0, v_map * 20.0, 197, seed + 3)
    warp = a_map + 0.010 * (moss - 0.5) + 0.008 * (cloud - 0.5)
    needles = _periodic_noise_vec(warp * 243.0, v_map * 5.0, 243, seed + 9)
    fine = _periodic_noise_vec(warp * 438.0, v_map * 24.0, 438, seed + 4)
    stream_n = 1.0 - np.abs(2.0 * _periodic_noise_vec((warp + 0.006 * (small - 0.5)) * 89.0, v_map * 6.3, 89, seed + 15) - 1.0)
    ridges = (stream_n ** 3) * (0.25 + 0.75 * moss)
    granules = _periodic_noise_vec(a_map * 317.0, v_map * 83.0, 317, seed + 17)
    col = np.exp(-np.square((v_map - _collar_profile(a_map, seed)) / 0.067))
    h_field = (
        0.062 * (moss - 0.5)
        + 0.041 * (small - 0.5)
        + 0.044 * (needles - 0.5)
        + 0.076 * col
        + 0.027 * (fine - 0.5)
        + 0.047 * (ridges - 0.29)
        + 0.014 * (granules - 0.5)
    )

    def _to_byte(arr: np.ndarray) -> np.ndarray:
        return np.round(255.0 * np.clip(arr, 0.0, 1.0)).astype(np.uint8)

    struct_rgba = np.stack([
        _to_byte((h_field + 0.10) / 0.32),
        _to_byte(q / 2.0),
        _to_byte((depth - 0.10) / 0.35),
        _to_byte(col),
    ], axis=-1)

    fiber_rgba = np.stack([
        _to_byte(dist / 0.23),
        _to_byte((fiber_z + 0.02) / 0.22),
        _to_byte(radius / 0.065),
        _to_byte(tone),
    ], axis=-1)

    pigment_rgba = np.stack([
        _to_byte(0.06 + 0.42 * cloud + 0.23 * needles + 0.12 * fine + 0.22 * (1.0 - ridges) + 0.30 * pigment_spots),
        _to_byte(0.09 + 0.46 * moss + 0.25 * small + 0.14 * col + 0.07 * granules),
        _to_byte(veins),
        _to_byte(0.07 + 0.33 * needles + 0.24 * fine + 0.13 * small + 0.26 * ridges),
    ], axis=-1)

    meta = {
        "width": w,
        "height": h,
        "crypts": crypts,
        "radialPaths": radial_count,
        "collagenArcs": arc_count,
        "restPupilRadius": IRIS_REST_MM,
    }
    return struct_rgba, fiber_rgba, pigment_rgba, meta


def _slab(absorption: np.ndarray, scattering: np.ndarray, thickness: np.ndarray | float, ground: np.ndarray | float) -> np.ndarray:
    a = 1.0 + absorption / scattering
    b = np.sqrt(np.maximum(0.0, a * a - 1.0))
    z = np.minimum(20.0, b * scattering * thickness)
    sh = np.sinh(z)
    ch = np.cosh(z)
    denom = a * sh + b * ch
    r = sh / denom
    t = b / denom
    return r + (t * t * ground) / (1.0 - r * ground)


def generate_kubelka_munk_lut() -> tuple[np.ndarray, np.ndarray]:
    """Generate Kubelka-Munk two-flux spectral reflectance LUT (32x14x12).

    Returns:
      lut_3d: (12, 14, 32, 4) uint8 RGBA (amber, scatter, melanin, channels)
      lut_2d: (168, 32, 4) uint8 RGBA packed 2D slices matching optic-shader.js
    """
    m, s, warm = KM_MELANIN_DIM, KM_SCATTER_DIM, KM_AMBER_DIM
    lambdas = np.arange(405.0, 706.0, 10.0, dtype=np.float64)

    def _gauss(x: np.ndarray, c: float, w: float) -> np.ndarray:
        return np.exp(-0.5 * np.square((x - c) / w))

    wx = 1.045 * _gauss(lambdas, 599.0, 35.0) + 0.357 * _gauss(lambdas, 445.0, 19.0) - 0.067 * _gauss(lambdas, 503.0, 22.0)
    wy = 0.82 * _gauss(lambdas, 563.0, 45.0) + 0.24 * _gauss(lambdas, 529.0, 19.0)
    wz = 1.57 * _gauss(lambdas, 445.0, 25.0) + 0.36 * _gauss(lambdas, 466.0, 20.0)
    wp = (float(wx.sum()), float(wy.sum()), float(wz.sum()))

    mel = (np.arange(m, dtype=np.float64) / (m - 1.0))[None, None, :, None]
    sc = (np.arange(s, dtype=np.float64) / (s - 1.0))[None, :, None, None]
    amb = (np.arange(warm, dtype=np.float64) / (warm - 1.0))[:, None, None, None]
    lam = lambdas[None, None, None, :]

    eum = np.exp(-(lam - 500.0) / 105.0)
    pheo = np.exp(-(lam - 480.0) / 57.0)
    pigment = 0.07 + mel * (0.53 + 3.95 * eum * (1.0 - 0.48 * amb) + 3.7 * pheo * amb)
    scatter = (0.32 + 1.15 * sc) * np.power(540.0 / lam, 3.2)
    stroma = _slab(0.08 + mel * 0.53 * eum, scatter, 0.70, 0.011)
    refl = _slab(pigment, 0.26 + 0.32 * sc, 0.25 + mel * 0.37, stroma)

    X = 0.95047 * np.sum(refl * wx[None, None, None, :], axis=-1) / wp[0]
    Y = np.sum(refl * wy[None, None, None, :], axis=-1) / wp[1]
    Z = 1.08883 * np.sum(refl * wz[None, None, None, :], axis=-1) / wp[2]

    r_lin = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    g_lin = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
    b_lin = 0.0557 * X - 0.2040 * Y + 1.0570 * Z

    lut_3d = np.empty((warm, s, m, 4), dtype=np.uint8)
    lut_3d[..., 0] = np.round(255.0 * np.clip(r_lin, 0.0, 1.0)).astype(np.uint8)
    lut_3d[..., 1] = np.round(255.0 * np.clip(g_lin, 0.0, 1.0)).astype(np.uint8)
    lut_3d[..., 2] = np.round(255.0 * np.clip(b_lin, 0.0, 1.0)).astype(np.uint8)
    lut_3d[..., 3] = 255

    lut_2d = lut_3d.reshape(warm * s, m, 4)
    return lut_3d, lut_2d


def generate_sclera_atlas(seed: int = 7293) -> np.ndarray:
    """Port of web/ocular/anatomy.js scleralAtlas (768x384, 119 branching veins)."""
    w, h = SCLERA_WIDTH, SCLERA_HEIGHT
    rand = _lcg_stream(seed)
    veins = np.zeros((h, w), dtype=np.float64)

    def _deposit(x: float, y: float, radius: float, strength: float) -> None:
        ix = math.floor(x)
        iy = math.floor(y)
        r = math.ceil(radius * 2.0)
        y0 = max(0, iy - r)
        y1 = min(h - 1, iy + r)
        if y1 < y0:
            return
        ys = np.arange(y0, y1 + 1, dtype=np.int64)[:, None]
        xs_raw = np.arange(ix - r, ix + r + 1, dtype=np.int64)[None, :]
        xs = np.mod(xs_raw + w * 2, w)
        a = (xs_raw - x) / radius
        b = (ys - y) / radius
        val = strength * np.exp(-(a * a + b * b) * 1.4)
        veins[ys, xs] = np.maximum(veins[ys, xs], val)

    for j in range(119):
        root = rand() * w
        end = (0.02 + rand() * 0.30) * h
        start = (0.42 + rand() * 0.50) * h
        drift = (rand() - 0.5) * 91.0
        phase = rand() * TAU
        width = 0.45 + 0.8 * rand()
        branches = 2 if (j % 3 == 0) else 1
        for branch in range(branches):
            start_i = 35 if branch else 0
            for i in range(start_i, 101):
                t = i / 100.0
                x = (
                    root
                    + drift * t
                    + math.sin(phase + t * 10.4) * (2.5 + t * 4.5)
                    + 2.0 * math.sin(phase * 2.0 + t * 23.0)
                    + ((t - 0.35) * 25.0 if branch else 0.0)
                )
                y = start + (end - start) * t
                _deposit(
                    x,
                    y,
                    width * (1.0 - 0.42 * t) * (0.70 if branch else 1.0),
                    (0.38 + 0.36 * (math.cos(j) ** 2)) * (1.0 - 0.57 * t),
                )

    x_idx = np.arange(w, dtype=np.float64)[None, :]
    y_idx = np.arange(h, dtype=np.float64)[:, None]
    a_ang = (x_idx / w) * TAU
    v = y_idx / (h - 1.0)

    per = _smooth01((v - 0.055) / (0.36 - 0.055))
    pink = per * (0.24 + 0.76 * np.power(np.cos(a_ang), 4))
    limbus = 12.5 * np.exp(-(v * v) / 0.0025)
    blue = 2.9 * np.sin(a_ang * 2.5 + v * 6.0)
    vein = veins * _smooth01((v - 0.009) / (0.13 - 0.009))
    rng = np.random.default_rng(seed)
    noise = rng.random((h, w)) * 0.7 - 0.35

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(np.round(211.0 + 8.0 * pink - limbus - vein * 6.0 + noise), 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(np.round(203.0 - 9.0 * pink - limbus - vein * 45.0 + blue * 0.25), 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(np.round(197.0 - 10.0 * pink - limbus * 0.74 - vein * 37.0 + blue), 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def generate_offline_assets(out_dir: Path, seed: int = 7293) -> dict:
    """Generate all procedural ocular textures and LUT files offline."""
    out_dir.mkdir(parents=True, exist_ok=True)
    struct_rgba, fiber_rgba, pigment_rgba, iris_meta = generate_iris_maps(seed=seed)
    lut_3d, lut_2d = generate_kubelka_munk_lut()
    sclera_rgba = generate_sclera_atlas(seed=seed)

    p_struct = out_dir / "T_IrisStructure.png"
    p_fiber = out_dir / "T_IrisFiber.png"
    p_pigment = out_dir / "T_IrisPigment.png"
    p_lut2d = out_dir / "T_IrisKM_LUT_2D.png"
    p_lut3d_npy = out_dir / "T_IrisKM_LUT_3D.npy"
    p_lut3d_bin = out_dir / "T_IrisKM_LUT_3D.bin"
    p_sclera = out_dir / "T_ScleraAtlas.png"

    _write_png_rgba(p_struct, struct_rgba)
    _write_png_rgba(p_fiber, fiber_rgba)
    _write_png_rgba(p_pigment, pigment_rgba)
    _write_png_rgba(p_lut2d, lut_2d)
    np.save(p_lut3d_npy, lut_3d)
    p_lut3d_bin.write_bytes(np.ascontiguousarray(lut_3d, dtype=np.uint8).tobytes())
    _write_png_rgba(p_sclera, sclera_rgba)

    manifest = {
        "schema": "bioocular.assets.v1",
        "seed": seed,
        "license_isolation": "Procedural ocular textures & LUTs generated independently from web/ocular/*; zero Ten24 files touched or included (Ten24 remains strictly under Content/PrivateTen24/).",
        "iris": iris_meta,
        "kubelka_munk_lut": {
            "dims": [KM_MELANIN_DIM, KM_SCATTER_DIM, KM_AMBER_DIM],
            "packed_2d_size": [KM_MELANIN_DIM, KM_SCATTER_DIM * KM_AMBER_DIM],
            "file_2d": p_lut2d.name,
            "file_3d_npy": p_lut3d_npy.name,
            "file_3d_bin": p_lut3d_bin.name,
        },
        "textures": {
            "T_IrisStructure": {"file": p_struct.name, "size": [IRIS_WIDTH, IRIS_HEIGHT], "srgb": False, "wrap_u": "Wrap", "wrap_v": "Clamp"},
            "T_IrisFiber": {"file": p_fiber.name, "size": [IRIS_WIDTH, IRIS_HEIGHT], "srgb": False, "wrap_u": "Wrap", "wrap_v": "Clamp"},
            "T_IrisPigment": {"file": p_pigment.name, "size": [IRIS_WIDTH, IRIS_HEIGHT], "srgb": False, "wrap_u": "Wrap", "wrap_v": "Clamp"},
            "T_IrisKM_LUT_2D": {"file": p_lut2d.name, "size": [KM_MELANIN_DIM, KM_SCATTER_DIM * KM_AMBER_DIM], "srgb": False, "wrap_u": "Clamp", "wrap_v": "Clamp"},
            "T_ScleraAtlas": {"file": p_sclera.name, "size": [SCLERA_WIDTH, SCLERA_HEIGHT], "srgb": True, "wrap_u": "Wrap", "wrap_v": "Clamp"},
        },
        "shaders": [
            "Shaders/BioOcularEye.ush",
            "Shaders/BioSkinSubstrate.ush",
        ],
    }
    manifest_path = out_dir / "ocular_assets_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _create_or_load_mpc(
    asset_path: str,
    scalars: dict[str, float],
    vectors: dict[str, tuple[float, float, float, float]] | None = None,
):
    """Create or update a UE5 MaterialParameterCollection asset."""
    pkg_path, asset_name = asset_path.rsplit("/", 1)
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    if unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        mpc = unreal.EditorAssetLibrary.load_asset(asset_path)
    else:
        factory = unreal.MaterialParameterCollectionFactoryNew()
        mpc = asset_tools.create_asset(asset_name, pkg_path, unreal.MaterialParameterCollection, factory)

    scalar_params = []
    for name, default_val in scalars.items():
        sp = unreal.CollectionScalarParameter()
        sp.set_editor_property("parameter_name", name)
        sp.set_editor_property("default_value", float(default_val))
        scalar_params.append(sp)
    mpc.set_editor_property("scalar_parameters", scalar_params)

    if vectors is not None:
        vec_params = []
        for name, rgba in vectors.items():
            vp = unreal.CollectionVectorParameter()
            vp.set_editor_property("parameter_name", name)
            vp.set_editor_property("default_value", unreal.LinearColor(*rgba))
            vec_params.append(vp)
        mpc.set_editor_property("vector_parameters", vec_params)

    unreal.EditorAssetLibrary.save_loaded_asset(mpc)
    return mpc


def _set_custom_inputs(custom_node, input_names: tuple[str, ...] | list[str]) -> None:
    """Register unreal.CustomInput entries on a MaterialExpressionCustom node."""
    custom_inputs = []
    for name in input_names:
        ci = unreal.CustomInput()
        ci.set_editor_property("input_name", name)
        custom_inputs.append(ci)
    custom_node.set_editor_property("inputs", custom_inputs)


def _make_mpc_param(mel, mat, mpc, param_name: str, x: int, y: int):
    node = mel.create_material_expression(mat, unreal.MaterialExpressionCollectionParameter, x, y)
    node.set_editor_property("collection", mpc)
    node.set_editor_property("parameter_name", param_name)
    return node


def _make_scalar_param(mel, mat, param_name: str, default_val: float, x: int, y: int):
    node = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, x, y)
    node.set_editor_property("parameter_name", param_name)
    node.set_editor_property("default_value", float(default_val))
    return node


def _make_vector_param(mel, mat, param_name: str, rgba: tuple[float, float, float, float], x: int, y: int):
    node = mel.create_material_expression(mat, unreal.MaterialExpressionVectorParameter, x, y)
    node.set_editor_property("parameter_name", param_name)
    node.set_editor_property("default_value", unreal.LinearColor(*rgba))
    return node


def _make_texture_obj(mel, mat, tex_asset, x: int, y: int):
    node = mel.create_material_expression(mat, unreal.MaterialExpressionTextureObject, x, y)
    if tex_asset is not None:
        node.set_editor_property("texture", tex_asset)
    return node


def _make_texture_obj_param(mel, mat, param_name: str, default_tex, x: int, y: int):
    node = mel.create_material_expression(mat, unreal.MaterialExpressionTextureObjectParameter, x, y)
    node.set_editor_property("parameter_name", param_name)
    if default_tex is not None:
        node.set_editor_property("texture", default_tex)
    return node


def _import_ue5_texture(src_png: Path, dest_pkg: str, asset_name: str, srgb: bool, wrap_u: bool, wrap_v: bool):
    task = unreal.AssetImportTask()
    task.filename = str(src_png)
    task.destination_path = dest_pkg
    task.destination_name = asset_name
    task.automated = True
    task.save = True
    task.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])

    tex = unreal.EditorAssetLibrary.load_asset(f"{dest_pkg}/{asset_name}")
    if tex is not None:
        tex.set_editor_property("srgb", bool(srgb))
        tex.set_editor_property("address_x", unreal.TextureAddress.TA_WRAP if wrap_u else unreal.TextureAddress.TA_CLAMP)
        tex.set_editor_property("address_y", unreal.TextureAddress.TA_WRAP if wrap_v else unreal.TextureAddress.TA_CLAMP)
        unreal.EditorAssetLibrary.save_loaded_asset(tex)
    return tex


def build_ue5_materials(staging_dir: Path) -> None:
    """Create UE5 MPCs, import textures, and build M_BioOcularEye / M_BioSkinSubstrate."""
    if not IN_UNREAL:
        raise RuntimeError("build_ue5_materials() requires the UE5 Editor Python `unreal` runtime.")

    # 1. Material Parameter Collections driven by BioFrameLiveLink (unified /Game/BioFrame/ paths)
    mpc_ocular = _create_or_load_mpc(
        MPC_OCULAR_PATH,
        MPC_OCULAR_SCALARS,
        MPC_OCULAR_VECTORS,
    )
    mpc_affect = _create_or_load_mpc(
        MPC_AFFECT_PATH,
        MPC_AFFECT_SCALARS,
    )

    # 2. Import procedural ocular textures (strictly separate from Content/PrivateTen24)
    tex_pkg = "/Game/BioHuman/Ocular/Textures"
    t_struct = _import_ue5_texture(staging_dir / "T_IrisStructure.png", tex_pkg, "T_IrisStructure", False, True, False)
    t_fiber = _import_ue5_texture(staging_dir / "T_IrisFiber.png", tex_pkg, "T_IrisFiber", False, True, False)
    t_pigment = _import_ue5_texture(staging_dir / "T_IrisPigment.png", tex_pkg, "T_IrisPigment", False, True, False)
    t_lut = _import_ue5_texture(staging_dir / "T_IrisKM_LUT_2D.png", tex_pkg, "T_IrisKM_LUT_2D", False, False, False)
    t_sclera = _import_ue5_texture(staging_dir / "T_ScleraAtlas.png", tex_pkg, "T_ScleraAtlas", True, True, False)

    # 3. Build M_BioOcularEye with Custom HLSL node including BioOcularEye.ush
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    mel = unreal.MaterialEditingLibrary
    mat_pkg = "/Game/BioHuman/Ocular/Materials"

    eye_mat_path = f"{mat_pkg}/M_BioOcularEye"
    if unreal.EditorAssetLibrary.does_asset_exist(eye_mat_path):
        eye_mat = unreal.EditorAssetLibrary.load_asset(eye_mat_path)
    else:
        eye_mat = asset_tools.create_asset("M_BioOcularEye", mat_pkg, unreal.Material, unreal.MaterialFactoryNew())

    mel.delete_all_material_expressions(eye_mat)
    custom_eye = mel.create_material_expression(eye_mat, unreal.MaterialExpressionCustom, -180, 0)
    custom_eye.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT4)
    custom_eye.set_editor_property("description", "BioOcularEye Raymarch & Double Corneal Refraction")
    custom_eye.set_editor_property("include_file_paths", ["/Project/BioOcularEye.ush"])

    eye_input_names = (
        "EyeLocalPosMm",
        "ViewDirLocal",
        "PupilRadiusMm",
        "Melanin",
        "Amber",
        "TearFilm",
        "MeniscusWetness",
        "BlinkPulse",
        "UpperLidL",
        "UpperLidR",
        "LowerLidL",
        "LowerLidR",
        "Closure",
        "ScleraVasodilation",
        "Steps",
        "StructureTex",
        "FiberTex",
        "PigmentTex",
        "KMLutTex",
        "LashShadowTex",
        "ScleraTex",
    )
    _set_custom_inputs(custom_eye, eye_input_names)
    custom_eye.set_editor_property(
        "code",
        "\n".join([
            "FBioOcularParams P = MakeDefaultBioOcularParams(",
            "    PupilRadiusMm * 2.0f, Melanin, Amber, TearFilm,",
            "    MeniscusWetness, BlinkPulse, Closure, ScleraVasodilation, (int)Steps);",
            "P.UpperLidL = UpperLidL;",
            "P.UpperLidR = UpperLidR;",
            "P.LowerLidL = LowerLidL;",
            "P.LowerLidR = LowerLidR;",
            "float viewLen2 = dot(ViewDirLocal, ViewDirLocal);",
            "float3 viewToCam = (viewLen2 > 1e-6f) ? (ViewDirLocal * rsqrt(viewLen2)) : float3(0.0f, 0.0f, 1.0f);",
            "P.CameraPos = EyeLocalPosMm + viewToCam * 80.0f;",
            "P.ViewDirection = -viewToCam;",
            "float4 cornea = EvaluateBioOcularEye(",
            "    EyeLocalPosMm, P,",
            "    StructureTex, StructureTexSampler,",
            "    FiberTex, FiberTexSampler,",
            "    PigmentTex, PigmentTexSampler,",
            "    KMLutTex, KMLutTexSampler,",
            "    LashShadowTex, LashShadowTexSampler);",
            "float2 scleraUv = float2(",
            "    frac(atan2(EyeLocalPosMm.y, EyeLocalPosMm.x) / (2.0f * BIO_PI) + 1.0f),",
            "    saturate((length(EyeLocalPosMm.xy) - BIO_LIMBUS) / max(1e-4f, BIO_GLOBE_RADIUS - BIO_LIMBUS)));",
            "float4 scleraSample = ScleraTex.SampleLevel(ScleraTexSampler, scleraUv, 0.0f);",
            "float veinMask = saturate((scleraSample.r - scleraSample.g) * 3.0f);",
            "float3 scleraRgb = EvaluateBioSclera(EyeLocalPosMm, scleraSample.rgb, veinMask, scleraUv, P);",
            "float3 finalRgb = lerp(scleraRgb, cornea.rgb, cornea.a);",
            "return float4(finalRgb, 1.0f);",
        ]),
    )

    # Wire local-space mm position (UE5 LocalPosition is in cm -> * 10.0 to mm)
    local_pos_node = mel.create_material_expression(eye_mat, unreal.MaterialExpressionLocalPosition, -900, -560)
    cm_to_mm_const = mel.create_material_expression(eye_mat, unreal.MaterialExpressionConstant, -900, -440)
    cm_to_mm_const.set_editor_property("r", 10.0)
    eye_pos_mm_mul = mel.create_material_expression(eye_mat, unreal.MaterialExpressionMultiply, -640, -520)
    mel.connect_material_expressions(local_pos_node, "", eye_pos_mm_mul, "A")
    mel.connect_material_expressions(cm_to_mm_const, "", eye_pos_mm_mul, "B")
    mel.connect_material_expressions(eye_pos_mm_mul, "", custom_eye, "EyeLocalPosMm")

    # Wire local-space view direction (CameraVectorWS transformed World -> Local)
    cam_vec_ws = mel.create_material_expression(eye_mat, unreal.MaterialExpressionCameraVectorWS, -900, -320)
    view_dir_local = mel.create_material_expression(eye_mat, unreal.MaterialExpressionTransform, -640, -320)
    view_dir_local.set_editor_property("transform_source_type", unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_WORLD)
    view_dir_local.set_editor_property("transform_type", unreal.MaterialVectorCoordTransform.TRANSFORM_LOCAL)
    mel.connect_material_expressions(cam_vec_ws, "", view_dir_local, "")
    mel.connect_material_expressions(view_dir_local, "", custom_eye, "ViewDirLocal")

    # Wire MPC_BioFrameOcular scalars
    ocular_mpc_inputs = (
        "PupilRadiusMm",
        "Melanin",
        "Amber",
        "TearFilm",
        "MeniscusWetness",
        "BlinkPulse",
        "UpperLidL",
        "UpperLidR",
        "LowerLidL",
        "LowerLidR",
        "Closure",
        "ScleraVasodilation",
        "Steps",
    )
    for idx, param_name in enumerate(ocular_mpc_inputs):
        mpc_node = _make_mpc_param(mel, eye_mat, mpc_ocular, param_name, -640, -180 + idx * 80)
        mel.connect_material_expressions(mpc_node, "", custom_eye, param_name)

    # Wire procedural ocular textures & optional lash shadow atlas parameter
    lash_fallback = unreal.EditorAssetLibrary.load_asset("/Engine/EngineResources/Black.Black")
    if lash_fallback is None:
        lash_fallback = t_struct

    eye_texture_nodes = (
        ("StructureTex", _make_texture_obj(mel, eye_mat, t_struct, -640, 900)),
        ("FiberTex", _make_texture_obj(mel, eye_mat, t_fiber, -640, 1020)),
        ("PigmentTex", _make_texture_obj(mel, eye_mat, t_pigment, -640, 1140)),
        ("KMLutTex", _make_texture_obj(mel, eye_mat, t_lut, -640, 1260)),
        ("LashShadowTex", _make_texture_obj_param(mel, eye_mat, "LashShadowTex", lash_fallback, -640, 1380)),
        ("ScleraTex", _make_texture_obj(mel, eye_mat, t_sclera, -640, 1500)),
    )
    for input_name, tex_node in eye_texture_nodes:
        mel.connect_material_expressions(tex_node, "", custom_eye, input_name)

    mel.connect_material_property(custom_eye, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    mel.recompile_material(eye_mat)
    unreal.EditorAssetLibrary.save_loaded_asset(eye_mat)

    # 4. Build M_BioSkinSubstrate referencing BioSkinSubstrate.ush
    skin_mat_pkg = "/Game/BioHuman/Skin/Materials"
    skin_mat_path = f"{skin_mat_pkg}/M_BioSkinSubstrate"
    if unreal.EditorAssetLibrary.does_asset_exist(skin_mat_path):
        skin_mat = unreal.EditorAssetLibrary.load_asset(skin_mat_path)
    else:
        skin_mat = asset_tools.create_asset("M_BioSkinSubstrate", skin_mat_pkg, unreal.Material, unreal.MaterialFactoryNew())

    mel.delete_all_material_expressions(skin_mat)

    # Shared parameter & MPC nodes driving BaseColor, Normal, and Roughness custom expressions
    vec_base_albedo = _make_vector_param(mel, skin_mat, "BaseAlbedo", (0.72, 0.56, 0.48, 1.0), -720, -640)
    scl_base_rough = _make_scalar_param(mel, skin_mat, "BaseRoughness", 0.42, -720, -480)
    vec_base_geo_n = _make_vector_param(mel, skin_mat, "BaseGeoNormal", (0.0, 0.0, 1.0, 1.0), -720, -380)
    vec_pore_micro_n = _make_vector_param(mel, skin_mat, "PoreMicroNormal", (0.0, 0.0, 1.0, 1.0), -720, -220)
    vec_wrinkle_n = _make_vector_param(mel, skin_mat, "WrinkleNormal", (0.0, 0.0, 1.0, 1.0), -720, -60)

    mpc_vaso = _make_mpc_param(mel, skin_mat, mpc_affect, "Vasodilation", -720, 100)
    mpc_sweat = _make_mpc_param(mel, skin_mat, mpc_affect, "Sweat", -720, 180)
    mpc_brow_down = _make_mpc_param(mel, skin_mat, mpc_affect, "WrinkleBrowDown", -720, 260)
    mpc_brow_inner = _make_mpc_param(mel, skin_mat, mpc_affect, "WrinkleBrowInnerUp", -720, 340)
    mpc_cheek_squint = _make_mpc_param(mel, skin_mat, mpc_affect, "WrinkleCheekSquint", -720, 420)
    mpc_nose_sneer = _make_mpc_param(mel, skin_mat, mpc_affect, "WrinkleNoseSneer", -720, 500)
    mpc_mouth_smile = _make_mpc_param(mel, skin_mat, mpc_affect, "WrinkleMouthSmile", -720, 580)

    scl_vasc_mask = _make_scalar_param(mel, skin_mat, "VascularMask", 1.0, -720, 680)
    scl_sweat_mask = _make_scalar_param(mel, skin_mat, "SweatMask", 1.0, -720, 760)
    scl_skin_comp = _make_scalar_param(mel, skin_mat, "SkinCompression", 0.0, -720, 840)
    scl_skin_stretch = _make_scalar_param(mel, skin_mat, "SkinStretch", 0.0, -720, 920)
    vec_region_masks = _make_vector_param(mel, skin_mat, "RegionMasks", (1.0, 1.0, 1.0, 1.0), -720, 1020)
    region_masks_f4 = mel.create_material_expression(skin_mat, unreal.MaterialExpressionAppendVector, -460, 1020)
    mel.connect_material_expressions(vec_region_masks, "", region_masks_f4, "A")
    mel.connect_material_expressions(vec_region_masks, "A", region_masks_f4, "B")
    scl_mouth_smile_mask = _make_scalar_param(mel, skin_mat, "MouthSmileMask", 1.0, -720, 1180)
    scl_pore_amp = _make_scalar_param(mel, skin_mat, "PoreAmplitude", 1.0, -720, 1260)

    skin_nodes: dict[str, object] = {
        "BaseAlbedo": vec_base_albedo,
        "BaseRoughness": scl_base_rough,
        "BaseGeoNormal": vec_base_geo_n,
        "PoreMicroNormal": vec_pore_micro_n,
        "WrinkleNormal": vec_wrinkle_n,
        "Vasodilation": mpc_vaso,
        "Sweat": mpc_sweat,
        "WrinkleBrowDown": mpc_brow_down,
        "WrinkleBrowInnerUp": mpc_brow_inner,
        "WrinkleCheekSquint": mpc_cheek_squint,
        "WrinkleNoseSneer": mpc_nose_sneer,
        "WrinkleMouthSmile": mpc_mouth_smile,
        "VascularMask": scl_vasc_mask,
        "SweatMask": scl_sweat_mask,
        "SkinCompression": scl_skin_comp,
        "SkinStretch": scl_skin_stretch,
        "RegionMasks": region_masks_f4,
        "MouthSmileMask": scl_mouth_smile_mask,
        "PoreAmplitude": scl_pore_amp,
    }

    custom_skin = mel.create_material_expression(skin_mat, unreal.MaterialExpressionCustom, -180, -160)
    custom_skin.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    custom_skin.set_editor_property("description", "BioSkinSubstrate Hemoglobin, Sweat & Dynamic Wrinkles")
    custom_skin.set_editor_property("include_file_paths", ["/Project/BioSkinSubstrate.ush"])
    skin_input_names = (
        "BaseAlbedo",
        "BaseRoughness",
        "BaseGeoNormal",
        "PoreMicroNormal",
        "WrinkleNormal",
        "Vasodilation",
        "Sweat",
        "WrinkleBrowDown",
        "WrinkleBrowInnerUp",
        "WrinkleCheekSquint",
        "WrinkleNoseSneer",
        "WrinkleMouthSmile",
        "VascularMask",
        "SweatMask",
        "SkinCompression",
        "SkinStretch",
        "RegionMasks",
        "MouthSmileMask",
        "PoreAmplitude",
    )
    _set_custom_inputs(custom_skin, skin_input_names)
    custom_skin.set_editor_property(
        "code",
        "\n".join([
            "FBioSkinSubstrateOut S = EvaluateBioSkinSubstrate(",
            "    BaseAlbedo, BaseRoughness, BaseGeoNormal, PoreMicroNormal, WrinkleNormal,",
            "    Vasodilation, Sweat, VascularMask, SweatMask, SkinCompression, SkinStretch,",
            "    WrinkleBrowDown, WrinkleBrowInnerUp, WrinkleCheekSquint, WrinkleNoseSneer, WrinkleMouthSmile,",
            "    RegionMasks, MouthSmileMask);",
            "float comp = clamp(SkinCompression, 0.0f, 1.0f);",
            "float poreAmp = PoreAmplitude * (1.0f + 1.15f * smoothstep(0.025f, 0.20f, comp));",
            "S.Normal = BlendDynamicWrinkleNormals(",
            "    BaseGeoNormal, PoreMicroNormal, WrinkleNormal,",
            "    WrinkleBrowDown, WrinkleBrowInnerUp, WrinkleCheekSquint, WrinkleNoseSneer, WrinkleMouthSmile,",
            "    RegionMasks, MouthSmileMask, poreAmp);",
            "return S.Albedo;",
        ]),
    )
    for input_name in skin_input_names:
        mel.connect_material_expressions(skin_nodes[input_name], "", custom_skin, input_name)

    # Wire Normal and Roughness custom nodes so dynamic wrinkle blending and micro-sweat roughness also drive UE5 material outputs
    custom_skin_normal = mel.create_material_expression(skin_mat, unreal.MaterialExpressionCustom, -180, 280)
    custom_skin_normal.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    custom_skin_normal.set_editor_property("description", "BioSkinSubstrate Dynamic Wrinkle Normal")
    custom_skin_normal.set_editor_property("include_file_paths", ["/Project/BioSkinSubstrate.ush"])
    skin_normal_inputs = (
        "BaseGeoNormal",
        "PoreMicroNormal",
        "WrinkleNormal",
        "WrinkleBrowDown",
        "WrinkleBrowInnerUp",
        "WrinkleCheekSquint",
        "WrinkleNoseSneer",
        "WrinkleMouthSmile",
        "RegionMasks",
        "MouthSmileMask",
        "SkinCompression",
        "PoreAmplitude",
    )
    _set_custom_inputs(custom_skin_normal, skin_normal_inputs)
    custom_skin_normal.set_editor_property(
        "code",
        "\n".join([
            "float comp = clamp(SkinCompression, 0.0f, 1.0f);",
            "float poreAmp = PoreAmplitude * (1.0f + 1.15f * smoothstep(0.025f, 0.20f, comp));",
            "return BlendDynamicWrinkleNormals(",
            "    BaseGeoNormal, PoreMicroNormal, WrinkleNormal,",
            "    WrinkleBrowDown, WrinkleBrowInnerUp, WrinkleCheekSquint, WrinkleNoseSneer, WrinkleMouthSmile,",
            "    RegionMasks, MouthSmileMask, poreAmp);",
        ]),
    )
    for input_name in skin_normal_inputs:
        mel.connect_material_expressions(skin_nodes[input_name], "", custom_skin_normal, input_name)

    custom_skin_roughness = mel.create_material_expression(skin_mat, unreal.MaterialExpressionCustom, -180, 620)
    custom_skin_roughness.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT1)
    custom_skin_roughness.set_editor_property("description", "BioSkinSubstrate Micro-Sweat Roughness")
    custom_skin_roughness.set_editor_property("include_file_paths", ["/Project/BioSkinSubstrate.ush"])
    skin_rough_inputs = (
        "BaseRoughness",
        "Sweat",
        "SweatMask",
        "SkinCompression",
        "SkinStretch",
    )
    _set_custom_inputs(custom_skin_roughness, skin_rough_inputs)
    custom_skin_roughness.set_editor_property(
        "code",
        "\n".join([
            "float cw = 0.0f;",
            "float cr = 0.0f;",
            "return ComputeMicroSweatRoughness(",
            "    BaseRoughness, Sweat, SweatMask, SkinCompression, SkinStretch, cw, cr);",
        ]),
    )
    for input_name in skin_rough_inputs:
        mel.connect_material_expressions(skin_nodes[input_name], "", custom_skin_roughness, input_name)

    mel.connect_material_property(custom_skin, "", unreal.MaterialProperty.MP_BASE_COLOR)
    mel.connect_material_property(custom_skin_normal, "", unreal.MaterialProperty.MP_NORMAL)
    mel.connect_material_property(custom_skin_roughness, "", unreal.MaterialProperty.MP_ROUGHNESS)
    mel.recompile_material(skin_mat)
    unreal.EditorAssetLibrary.save_loaded_asset(skin_mat)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BioOcularEye assets/LUTs and UE5 materials.")
    parser.add_argument(
        "--generate-assets-only",
        action="store_true",
        help="Run pure-Python/NumPy offline PNG & Kubelka-Munk LUT generation without UE5 Editor.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_STAGING_DIR,
        help="Destination directory for offline generated ocular assets.",
    )
    parser.add_argument("--seed", type=int, default=7293, help="Procedural iris/sclera RNG seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = args.out_dir / "ocular_assets_manifest.json"
    if not args.generate_assets_only and IN_UNREAL and not HAS_NUMPY and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        if not HAS_NUMPY:
            raise RuntimeError("numpy is required to generate offline ocular assets; run --generate-assets-only in project Python first.")
        manifest = generate_offline_assets(args.out_dir, seed=args.seed)
    print(json.dumps({
        "status": "ok",
        "mode": "offline" if (args.generate_assets_only or not IN_UNREAL) else "unreal",
        "out_dir": str(args.out_dir),
        "iris_size": [manifest["iris"]["width"], manifest["iris"]["height"]],
        "lut_dims": manifest["kubelka_munk_lut"]["dims"],
    }, ensure_ascii=False))

    if not args.generate_assets_only and IN_UNREAL:
        build_ue5_materials(args.out_dir)
        print("UE5 materials and MPCs built successfully.")
    elif not args.generate_assets_only and not IN_UNREAL:
        print("Note: `unreal` Python module not detected; offline assets generated (use inside UE5 Editor Python to construct Material assets).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
