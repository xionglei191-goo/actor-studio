"""Full-channel bipolar antagonist unfolding & UE5 85mm inverse rig response calibration.

Bridges the domain gap between MediaPipe FaceLandmarker observations (which encode brow height,
palpebral aperture, and mouth-corner height around a positive resting baseline, and output near-zero
`noseSneer` / compressed `browDown` / `mouthFrown` / `eyeWide` scores) and UE5 MetaHuman ARKit-51
zero-resting antagonist curves (`MHC_EastAsian_Host` at 85 mm portrait camera).

Guarantees:
  1. Exact neutral fixed-point: zero observed delta produces zero change (`max |out - base| == 0`)
     for ANY arbitrary `base` in `[0, 1]^51`.
  2. Bipolar antagonist unfolding: negative excursions in `browInnerUp`, `mouthSmile`, and
     `eyeSquint`/`eyeBlink` below the neutral baseline unfold smoothly onto `browDown`,
     `mouthFrown` + `mouthShrugLower`, and `eyeWide` instead of floor-clamping at `0.0`.
  3. Disgust AU9/10 & Surprise AU26 restoration: fuses landmark `nose_sneer_lift` + FACS AU4+AU7+AU17
     co-activation to drive `noseSneer`/`cheekSquint`, and transfers open-vowel affective `jawOpen`
     and grinning `mouthUpperUp`/`mouthLowerDown` inside the articulatory null-space (`open_null`).
  4. Strict articulatory null-space protection: bilabial (`b/p/m`) and labiodental (`f`) seals
     remain 100% intact with zero added lip parting.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.rig import FACE, ROOT

CALIBRATION_ASSET = ROOT / "assets/ue-rig-response-calibration.json"
FACE_IDX = {name: i for i, name in enumerate(FACE)}

EXPRESSIVE_30_NAMES: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthShrugLower",
    "mouthShrugUpper",
    "jawOpen",
)
EXPRESSIVE_27_NAMES = EXPRESSIVE_30_NAMES
EXPRESSIVE_INDICES = [FACE_IDX[n] for n in EXPRESSIVE_30_NAMES]
GAZE_INDICES = [i for i, n in enumerate(FACE) if n.startswith("eyeLook")]

DEFAULT_CALIBRATION: dict[str, Any] = {
    "version": "1.2",
    "camera_mm": 85,
    "character": "MHC_EastAsian_Host",
    "soft_ceiling": 0.96,
    "forward_knots_x": [0.0, 0.30, 0.60, 0.90],
    "forward_tracker_y": {
        "browInnerUp": [0.0, 0.1744, 0.3218, 0.4167],
        "browOuterUpLeft": [0.0, 0.1160, 0.2989, 0.4269],
        "browOuterUpRight": [0.0, 0.0989, 0.2240, 0.3369],
        "browDownLeft": [0.0, 0.0041, 0.0126, 0.0286],
        "browDownRight": [0.0, 0.0035, 0.0154, 0.0314],
        "eyeSquintLeft": [0.0, 0.0240, 0.0331, 0.0495],
        "eyeSquintRight": [0.0, 0.0265, 0.0520, 0.0504],
        "eyeWideLeft": [0.0, 0.0005, 0.0030, 0.0049],
        "eyeWideRight": [0.0, 0.0009, 0.0024, 0.0038],
        "mouthFrownLeft": [0.0, 0.0004, 0.0013, 0.0029],
        "mouthFrownRight": [0.0, 0.0004, 0.0016, 0.0027],
        "mouthSmileLeft": [0.0, 0.0032, 0.0784, 0.4428],
        "mouthSmileRight": [0.0, 0.0046, 0.0790, 0.3361],
    },
    # Exact bilateral %IOD slopes measured from the 41 isolated 85mm UE5 exposures (`rig-response/frames`)
    "forward_iod_pct_per_unit": {
        "browInnerUp_to_inner_brow_height": 7.15,
        "browOuterUp_to_inner_brow_height": 4.32,
        "browDown_to_inner_brow_height": -6.63,
        "browOuterUp_to_outer_brow_height": 7.89,
        "browInnerUp_to_outer_brow_height": 0.48,
        "browDown_to_outer_brow_height": -5.20,
        "eyeWide_to_eye_aperture": 4.25,
        "eyeSquint_to_eye_aperture": -0.95,
        "tonicLid_to_eye_aperture": -16.50,
        "noseSneer_to_nose_sneer_lift": 2.15,
        "mouthSmile_to_nose_sneer_lift": 2.65,
        "cheekSquint_to_nose_sneer_lift": 0.75,
        "mouthFrown_to_mouth_corner_drop": 3.65,
        "mouthShrugLower_to_mouth_corner_drop": 2.85,
        "mouthSmile_to_mouth_corner_drop": -12.30,
        "jawOpen_to_mouth_corner_drop": 18.50,
        "jawOpen_to_lip_aperture": 44.00,
        "lipRetract_to_lip_aperture": 11.50,
    },
    "gains": {
        "brow_inner_up": 1.85,
        "brow_outer_up": 1.35,
        "brow_down_direct": 2.65,
        "brow_down_from_neg_inner": 1.35,
        "brow_down_inhibits_inner": 0.85,
        "eye_wide_direct": 4.40,
        "eye_wide_from_neg_squint": 2.75,
        "eye_wide_from_neg_blink": 2.25,
        "eye_squint_direct": 2.20,
        "eye_squint_from_tonic_lid": 1.25,
        "smile_linear": 1.78,
        "smile_gamma": 0.74,
        "frown_direct": 4.80,
        "frown_from_neg_smile": 3.10,
        "shrug_lower_direct": 2.75,
        "shrug_lower_from_frown": 0.62,
        "cheek_squint_direct": 1.65,
        "cheek_squint_from_smile": 0.65,
        "nose_sneer_direct": 3.40,
        "nose_sneer_from_landmark_iod": 38.0,
        "nose_sneer_from_au4_au7_au17": 1.85,
        "mouth_stretch_direct": 2.75,
        "mouth_press_direct": 2.40,
        "mouth_upper_up_direct": 1.40,
        "mouth_lower_down_direct": 1.40,
        "mouth_dimple_direct": 1.50,
        "jaw_open_affect_gain": 1.20,
        "tonic_upper_lid_gain": 1.35,
        "tonic_lower_lid_gain": 1.40,
        "head_pitch_gain": 0.90,
        "head_yaw_gain": 0.72,
        "head_roll_gain": 0.72,
        "head_max_deg": [8.5, 9.0, 5.5],
        "gaze_yaw_deg": 24.0,
        "gaze_pitch_deg": 20.0,
    },
}


def write_default_calibration_asset(path: Path = CALIBRATION_ASSET) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(DEFAULT_CALIBRATION, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    load_rig_calibration.cache_clear()
    return path


@lru_cache(maxsize=1)
def load_rig_calibration() -> dict[str, Any]:
    merged = copy.deepcopy(DEFAULT_CALIBRATION)
    if CALIBRATION_ASSET.is_file():
        saved = json.loads(CALIBRATION_ASSET.read_text(encoding="utf-8"))
        for k, v in saved.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k].update(v)
            else:
                merged[k] = v
    return merged


def _apply_smooth_delta(base_col: np.ndarray, signed_delta: np.ndarray, ceiling: float = 0.96) -> np.ndarray:
    """Apply `signed_delta` to `base_col` with exact zero-delta identity (`delta=0 -> base_col`)
    and smooth C1 headroom saturation toward `max(base_col, ceiling)`."""
    b = np.asarray(base_col, dtype=np.float32)
    d = np.asarray(signed_delta, dtype=np.float32)
    eff_ceil = np.maximum(b, ceiling)
    headroom = np.maximum(1e-5, eff_ceil - b)
    knee = 0.62 * headroom
    pos = np.maximum(0.0, d)
    span = np.maximum(1e-5, headroom - knee)
    pos_mapped = np.where(pos <= knee, pos, knee + span * np.tanh((pos - knee) / span))
    neg_mapped = np.maximum(-b, np.minimum(0.0, d))
    return (b + np.where(d >= 0.0, pos_mapped, neg_mapped)).astype(np.float32)


def invert_observed_delta_to_ue_face(
    base_face: np.ndarray,
    obs_delta_51: np.ndarray,
    *,
    geom_delta_iod: np.ndarray | None = None,
    bilabial_seal: np.ndarray | None = None,
    obs_raw_51: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Map neutral-centered 51-ch observed deltas onto `base_face` using bipolar antagonist unfolding."""
    base = np.asarray(base_face, dtype=np.float32)
    delta = np.asarray(obs_delta_51, dtype=np.float32)
    if base.shape != delta.shape or base.ndim != 2 or base.shape[1] != len(FACE):
        raise ValueError(f"Expected matching (N, {len(FACE)}) arrays, got {base.shape} and {delta.shape}")
    n = len(base)
    if n == 0:
        return base.copy(), {"hard_clipped_fraction": 0.0}

    cal = load_rig_calibration()
    g = cal["gains"]
    ceiling = float(cal.get("soft_ceiling", 0.96))
    out = base.copy()
    delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)

    jaw_idx = FACE_IDX["jawOpen"]
    close_idx = FACE_IDX["mouthClose"]
    pucker_idx = FACE_IDX["mouthPucker"]
    funnel_idx = FACE_IDX["mouthFunnel"]
    if bilabial_seal is not None:
        s_bi = np.clip(np.asarray(bilabial_seal, dtype=np.float32).reshape(n), 0.0, 1.0)
    else:
        closed_lips = (base[:, close_idx] >= base[:, jaw_idx] - 0.015) & (base[:, close_idx] > 0.06)
        s_bi = np.where(closed_lips, np.clip(base[:, close_idx] / 0.18, 0.4, 1.0), 0.0).astype(np.float32)
    open_null = np.clip(1.0 - s_bi / 0.35, 0.0, 1.0)
    round_lock = np.clip(np.maximum(base[:, pucker_idx], 0.85 * base[:, funnel_idx]) / 0.55, 0.0, 1.0)
    corner_room = np.clip(1.0 - 0.25 * s_bi - 0.45 * np.maximum(0.0, round_lock - 0.35), 0.35, 1.0)

    untransferred_clamps = 0

    # 1. Upper-Face Bipolar Brow Unfolding (`browInnerUp` / `browOuterUp` <-> `browDown`)
    i_bi = FACE_IDX["browInnerUp"]
    d_bi = delta[:, i_bi]
    scaled_d_bi = np.where(d_bi >= 0.0, g["brow_inner_up"] * d_bi, d_bi)
    neg_inner_overflow = np.maximum(0.0, -(base[:, i_bi] + scaled_d_bi))

    added_bd_sides = []
    for side in ("Left", "Right"):
        i_bo = FACE_IDX["browOuterUp" + side]
        i_bd = FACE_IDX["browDown" + side]
        d_bo = delta[:, i_bo]
        d_bd = delta[:, i_bd]

        scaled_d_bo = np.where(d_bo >= 0.0, g["brow_outer_up"] * d_bo, d_bo)
        neg_outer_overflow = np.maximum(0.0, -(base[:, i_bo] + scaled_d_bo))

        # Suppress corrugator browDown when actor clearly raises medial+lateral brows (Fear/Surprise)
        raise_dominance = np.clip(2.5 * (np.maximum(0.0, d_bi) + np.maximum(0.0, d_bo) - 0.12), 0.0, 0.75)
        bd_delta = (
            g["brow_down_direct"] * np.maximum(0.0, d_bd) * (1.0 - raise_dominance)
            + np.minimum(0.0, d_bd)
            + g["brow_down_from_neg_inner"] * (0.75 * neg_inner_overflow + 0.25 * neg_outer_overflow)
        )
        untransferred_clamps += int(np.count_nonzero(base[:, i_bd] + bd_delta < -1e-4))
        bd_val = _apply_smooth_delta(base[:, i_bd], bd_delta, ceiling)
        out[:, i_bd] = bd_val
        added_bd = np.maximum(0.0, bd_val - base[:, i_bd])
        added_bd_sides.append(added_bd)

        bo_val = _apply_smooth_delta(base[:, i_bo], scaled_d_bo, ceiling)
        out[:, i_bo] = bo_val * (1.0 - 0.55 * added_bd)

    added_bd_mean = 0.5 * (added_bd_sides[0] + added_bd_sides[1])
    bi_val = _apply_smooth_delta(base[:, i_bi], scaled_d_bi, ceiling)
    suppress_inner = np.where(d_bi < -0.02, g["brow_down_inhibits_inner"] * added_bd_mean, 0.20 * added_bd_mean)
    out[:, i_bi] = bi_val * (1.0 - suppress_inner)
    added_bi = np.maximum(0.0, out[:, i_bi] - base[:, i_bi])

    # 2. Periocular Aperture Unfolding (`eyeSquint` + tonic `eyeBlink` <-> `eyeWide`)
    added_sq_sides, added_wd_sides = [], []
    for side in ("Left", "Right"):
        i_sq = FACE_IDX["eyeSquint" + side]
        i_wd = FACE_IDX["eyeWide" + side]
        i_bl = FACE_IDX["eyeBlink" + side]
        d_sq = delta[:, i_sq]
        d_wd = delta[:, i_wd]
        d_bl = delta[:, i_bl]

        if obs_raw_51 is not None:
            is_blinking = obs_raw_51[:, i_bl] > 0.52
        else:
            is_blinking = d_bl > 0.38
        tonic_lid_narrow = np.where(is_blinking, 0.0, np.clip(d_bl, 0.0, 0.30))
        tonic_lid_widen = np.maximum(0.0, -d_bl)

        sq_delta = (
            np.where(d_sq >= 0.0, g["eye_squint_direct"] * d_sq, d_sq)
            + g["eye_squint_from_tonic_lid"] * tonic_lid_narrow
        )
        neg_sq_overflow = np.maximum(0.0, -(base[:, i_sq] + sq_delta))

        wd_delta = (
            g["eye_wide_direct"] * np.maximum(0.0, d_wd)
            + np.minimum(0.0, d_wd)
            + g["eye_wide_from_neg_squint"] * neg_sq_overflow
            + g["eye_wide_from_neg_blink"] * tonic_lid_widen
        )
        wd_delta = np.where(is_blinking, -base[:, i_wd], wd_delta)
        untransferred_clamps += int(np.count_nonzero(base[:, i_wd] + wd_delta < -1e-4))
        wd_val = _apply_smooth_delta(base[:, i_wd], wd_delta, ceiling)
        added_wd = np.maximum(0.0, wd_val - base[:, i_wd])

        sq_val = _apply_smooth_delta(base[:, i_sq], sq_delta, ceiling) * (1.0 - 0.55 * added_wd)
        added_sq = np.maximum(0.0, sq_val - base[:, i_sq])

        out[:, i_wd] = wd_val
        out[:, i_sq] = sq_val
        added_wd_sides.append(added_wd)
        added_sq_sides.append(added_sq)

    # 3. Null-Space Affective Jaw Excursion (Surprise AU26 / Fear gasp, zeroed on bilabials)
    d_jaw = delta[:, jaw_idx]
    jaw_affect_delta = np.where(
        d_jaw > 0.0,
        g["jaw_open_affect_gain"] * np.maximum(0.0, d_jaw - 0.025) * open_null,
        0.0,
    )
    out[:, jaw_idx] = _apply_smooth_delta(base[:, jaw_idx], jaw_affect_delta, ceiling)
    added_jaw = np.maximum(0.0, out[:, jaw_idx] - base[:, jaw_idx])

    # 4. Labial Corner, Cheek & Mentalis Unfolding (`mouthSmile` <-> `mouthFrown` + `mouthShrugLower`)
    i_shrug_lo = FACE_IDX["mouthShrugLower"]
    i_shrug_up = FACE_IDX["mouthShrugUpper"]
    d_shrug_lo = delta[:, i_shrug_lo]
    d_shrug_up = delta[:, i_shrug_up]

    geom_corner_drop = np.zeros(n, dtype=np.float32)
    geom_sneer = np.zeros(n, dtype=np.float32)
    if geom_delta_iod is not None:
        gd = np.nan_to_num(np.asarray(geom_delta_iod, dtype=np.float32), nan=0.0)
        geom_sneer = gd[:, 3]
        geom_corner_drop = gd[:, 4]

    added_frown_sides, added_smile_sides = [], []
    for side in ("Left", "Right"):
        i_sm = FACE_IDX["mouthSmile" + side]
        i_fr = FACE_IDX["mouthFrown" + side]
        i_ck = FACE_IDX["cheekSquint" + side]
        i_dm = FACE_IDX["mouthDimple" + side]
        i_st = FACE_IDX["mouthStretch" + side]
        i_pr = FACE_IDX["mouthPress" + side]

        d_sm = delta[:, i_sm]
        d_fr = delta[:, i_fr]
        # Suppress mild MediaPipe mouthSmile false-positive ONLY during wide Surprise jaw drop (`d_jaw > 0.12` & `d_bi > 0.18` & `d_sm < 0.22`)
        is_surprise_gasp = (d_jaw > 0.10) & (d_bi > 0.15) & (d_sm < 0.24)
        surprise_open_gate = np.where(is_surprise_gasp, 0.15, 1.0)
        pos_sm = np.where(
            d_sm > 0.0,
            g["smile_linear"] * np.power(np.maximum(d_sm, 0.0), g["smile_gamma"]) * surprise_open_gate,
            d_sm,
        )
        sm_delta = pos_sm * corner_room
        neg_sm_overflow = np.maximum(0.0, -(base[:, i_sm] + sm_delta))

        active_corner_drop = geom_corner_drop - 0.18 * np.maximum(0.0, d_jaw)
        corner_drop_assist = np.clip((active_corner_drop - 0.008) * 6.0, 0.0, 0.35) * np.where(d_sm < -1e-4, 1.0, 0.0)

        fr_delta = (
            (
                g["frown_direct"] * np.maximum(0.0, d_fr)
                + g["frown_from_neg_smile"] * neg_sm_overflow
                + corner_drop_assist
            )
            * (1.0 - 0.20 * round_lock)
            + np.minimum(0.0, d_fr)
        )
        untransferred_clamps += int(np.count_nonzero(base[:, i_fr] + fr_delta < -1e-4))
        fr_val = _apply_smooth_delta(base[:, i_fr], fr_delta, ceiling)
        added_fr = np.maximum(0.0, fr_val - base[:, i_fr])

        sm_val = _apply_smooth_delta(base[:, i_sm], sm_delta, ceiling) * (1.0 - 0.70 * added_fr)
        added_sm = np.maximum(0.0, sm_val - base[:, i_sm])

        out[:, i_fr] = fr_val
        out[:, i_sm] = sm_val
        added_frown_sides.append(added_fr)
        added_smile_sides.append(added_sm)

        d_ck = delta[:, i_ck]
        ck_delta = (
            g["cheek_squint_direct"] * np.maximum(0.0, d_ck)
            + np.minimum(0.0, d_ck)
            + g["cheek_squint_from_smile"] * np.maximum(0.0, added_sm - 0.10)
        )
        out[:, i_ck] = _apply_smooth_delta(base[:, i_ck], ck_delta, ceiling)

        d_dm = delta[:, i_dm]
        dm_delta = g["mouth_dimple_direct"] * np.maximum(0.0, d_dm) + np.minimum(0.0, d_dm)
        out[:, i_dm] = _apply_smooth_delta(base[:, i_dm], dm_delta, ceiling)

        d_st = delta[:, i_st]
        fear_au20_synergy = 0.28 * np.minimum(added_wd_sides[0 if side == "Left" else 1], added_bi) * np.clip(1.0 - 3.0 * added_jaw, 0.0, 1.0)
        st_delta = (g["mouth_stretch_direct"] * np.maximum(0.0, d_st) + fear_au20_synergy) * corner_room + np.minimum(0.0, d_st)
        out[:, i_st] = _apply_smooth_delta(base[:, i_st], st_delta, ceiling)

        d_pr = delta[:, i_pr]
        pr_delta = g["mouth_press_direct"] * np.maximum(0.0, d_pr) * (1.0 - 0.5 * open_null) + np.minimum(0.0, d_pr)
        out[:, i_pr] = _apply_smooth_delta(base[:, i_pr], pr_delta, ceiling)

    added_frown_mean = 0.5 * (added_frown_sides[0] + added_frown_sides[1])
    added_smile_mean = 0.5 * (added_smile_sides[0] + added_smile_sides[1])

    shrug_lo_delta = (
        g["shrug_lower_direct"] * np.maximum(0.0, d_shrug_lo) * (1.0 - 0.35 * s_bi)
        + g["shrug_lower_from_frown"] * added_frown_mean * open_null
        + np.minimum(0.0, d_shrug_lo)
    )
    out[:, i_shrug_lo] = _apply_smooth_delta(base[:, i_shrug_lo], shrug_lo_delta, ceiling)
    added_shrug_lo = np.maximum(0.0, out[:, i_shrug_lo] - base[:, i_shrug_lo])

    shrug_up_delta = 1.5 * np.maximum(0.0, d_shrug_up) * open_null + np.minimum(0.0, d_shrug_up)
    out[:, i_shrug_up] = _apply_smooth_delta(base[:, i_shrug_up], shrug_up_delta, ceiling)

    # Grief AU1+4 oblique brow disambiguation: when frown + mentalis (`shrug_lo`) are strong
    # while corrugator (`d_bd`) is moderate (< 0.13, i.e., Sadness rather than Anger/Disgust),
    # retain medial frontalis (`browInnerUp`) counter-tension so inner brow stays oblique above outer brow!
    d_bd_raw_mean = 0.5 * (np.maximum(0.0, delta[:, FACE_IDX["browDownLeft"]]) + np.maximum(0.0, delta[:, FACE_IDX["browDownRight"]]))
    grief_oblique_gate = (
        np.clip((added_frown_mean + 0.55 * added_shrug_lo - 0.25) / 0.35, 0.0, 1.0)
        * np.clip((0.15 - d_bd_raw_mean) / 0.08, 0.0, 1.0)
        * np.clip(1.0 - added_smile_mean / 0.10, 0.0, 1.0)
    )
    if np.any(grief_oblique_gate > 0.0):
        out[:, i_bi] = _apply_smooth_delta(out[:, i_bi], 0.26 * grief_oblique_gate, ceiling)
        for side in ("Left", "Right"):
            i_bd = FACE_IDX["browDown" + side]
            cur_add = np.maximum(0.0, out[:, i_bd] - base[:, i_bd])
            out[:, i_bd] = base[:, i_bd] + cur_add * (1.0 - 0.32 * grief_oblique_gate)
        added_bd_mean = 0.5 * (
            np.maximum(0.0, out[:, FACE_IDX["browDownLeft"]] - base[:, FACE_IDX["browDownLeft"]])
            + np.maximum(0.0, out[:, FACE_IDX["browDownRight"]] - base[:, FACE_IDX["browDownRight"]])
        )

    # 5. Disgust AU9/10 Nasal Sneer & Null-Space Upper/Lower Lip Retractors (including Duchenne grin teeth display)
    added_sq_mean = 0.5 * (added_sq_sides[0] + added_sq_sides[1])
    non_smile_gate = np.clip(1.0 - added_smile_mean / 0.18, 0.0, 1.0)
    au_disgust_quartet = non_smile_gate * np.minimum(added_bd_mean, added_sq_mean) * np.clip(0.35 + 1.8 * added_shrug_lo, 0.0, 1.4)
    sneer_from_geom = non_smile_gate * np.clip(geom_sneer - 0.0025, 0.0, 0.03) * g["nose_sneer_from_landmark_iod"]

    for side in ("Left", "Right"):
        i_sn = FACE_IDX["noseSneer" + side]
        i_uu = FACE_IDX["mouthUpperUp" + side]
        i_ld = FACE_IDX["mouthLowerDown" + side]
        i_ck = FACE_IDX["cheekSquint" + side]

        d_sn = delta[:, i_sn]
        d_uu = delta[:, i_uu]
        d_ld = delta[:, i_ld]

        sn_delta = (
            g["nose_sneer_direct"] * np.maximum(0.0, d_sn)
            + sneer_from_geom
            + g["nose_sneer_from_au4_au7_au17"] * au_disgust_quartet
            + np.minimum(0.0, d_sn)
        )
        sn_val = _apply_smooth_delta(base[:, i_sn], sn_delta, ceiling)
        out[:, i_sn] = sn_val
        added_sn = np.maximum(0.0, sn_val - base[:, i_sn])
        out[:, i_ck] = _apply_smooth_delta(out[:, i_ck], 0.45 * added_sn, ceiling)

        # Allow open-vowel lip parting (`mouthUpperUp` / `mouthLowerDown`) for Joy grin, Fear AU20/25, Disgust AU10,
        # while STRICTLY zeroing whenever `open_null == 0` (bilabial b/p/m closure)!
        uu_delta = (g["mouth_upper_up_direct"] * np.maximum(0.0, d_uu) + 0.35 * added_sn) * open_null + np.minimum(0.0, d_uu) * open_null
        ld_delta = g["mouth_lower_down_direct"] * np.maximum(0.0, d_ld) * open_null + np.minimum(0.0, d_ld) * open_null
        out[:, i_uu] = _apply_smooth_delta(base[:, i_uu], uu_delta, ceiling)
        out[:, i_ld] = _apply_smooth_delta(base[:, i_ld], ld_delta, ceiling)

    tight_bi = s_bi > 0.5
    if np.any(tight_bi):
        oral_changed = np.abs(out[:, jaw_idx] - base[:, jaw_idx]) > 1e-6
        mask_bi = tight_bi & oral_changed
        if np.any(mask_bi):
            out[mask_bi, jaw_idx] = np.minimum(out[mask_bi, jaw_idx], 0.15)
            out[mask_bi, close_idx] = np.maximum(out[mask_bi, close_idx], out[mask_bi, jaw_idx])

    out[:, FACE_IDX["eyeBlinkLeft"]] = base[:, FACE_IDX["eyeBlinkLeft"]]
    out[:, FACE_IDX["eyeBlinkRight"]] = base[:, FACE_IDX["eyeBlinkRight"]]

    expr_vals = out[:, EXPRESSIVE_INDICES]
    added_expr = np.abs(expr_vals - base[:, EXPRESSIVE_INDICES]) > 1e-5
    ceil_hits = int(np.count_nonzero(added_expr & (expr_vals >= ceiling - 1e-4) & (base[:, EXPRESSIVE_INDICES] < ceiling - 1e-3)))
    hard_clip_frac = float((untransferred_clamps + ceil_hits) / max(1, expr_vals.size))
    return out, {"hard_clipped_fraction": round(hard_clip_frac, 5)}


def compute_tonic_lid_offsets(obs_delta_51: np.ndarray, obs_raw_51: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Extract tonic (non-blink) emotional upper/lower eyelid narrowing deltas `(N, 2)` for `l3_organs`.
    Crucial for Disgust (-4.25% eye aperture), Joy Duchenne squint (-2.63%), and Sadness lid droop (-1.28%)."""
    d51 = np.nan_to_num(np.asarray(obs_delta_51, dtype=np.float32), nan=0.0)
    g = load_rig_calibration()["gains"]
    upper = np.zeros((len(d51), 2), dtype=np.float32)
    lower = np.zeros((len(d51), 2), dtype=np.float32)
    for idx, side in enumerate(("Left", "Right")):
        i_bl = FACE_IDX["eyeBlink" + side]
        i_sq = FACE_IDX["eyeSquint" + side]
        d_bl = d51[:, i_bl]
        d_sq = d51[:, i_sq]
        if obs_raw_51 is not None:
            blinking = obs_raw_51[:, i_bl] > 0.52
        else:
            blinking = d_bl > 0.38
        tonic_bl = np.where(blinking, 0.0, np.clip(d_bl, -0.18, 0.30))
        tonic_sq = np.clip(d_sq, -0.22, 0.32)
        upper[:, idx] = np.clip(g["tonic_upper_lid_gain"] * tonic_bl + 0.25 * tonic_sq, -0.10, 0.35)
        lower[:, idx] = np.clip(g["tonic_lower_lid_gain"] * np.maximum(0.0, tonic_sq) + 0.45 * np.maximum(0.0, tonic_bl), 0.0, 0.48)
    return upper, lower


def transfer_head_and_gaze(
    base_head_quat_xyzw: np.ndarray,
    obs_euler_delta_deg: np.ndarray,
    obs_delta_51: np.ndarray,
    *,
    orient_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compose damped affective 3D head posture delta & binocular gaze vectors from observed tracks."""
    quats = np.asarray(base_head_quat_xyzw, dtype=np.float64)
    n = len(quats)
    if n == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
        )
    cal = load_rig_calibration()["gains"]
    eu = np.nan_to_num(np.asarray(obs_euler_delta_deg, dtype=np.float64), nan=0.0)

    smoothed = np.zeros_like(eu)
    state = eu[0].copy()
    alpha = 1.0 - np.exp(-1.0 / (30.0 * 0.20))
    for i in range(n):
        state = state + alpha * (eu[i] - state)
        smoothed[i] = state

    gains = np.array([cal["head_pitch_gain"], cal["head_yaw_gain"], cal["head_roll_gain"]], dtype=np.float64)
    max_deg = np.asarray(cal["head_max_deg"], dtype=np.float64)
    scaled_deg = max_deg * np.tanh((smoothed * gains) / max_deg)
    rotvecs = Rotation.from_euler("xyz", scaled_deg, degrees=True).as_rotvec()
    if orient_matrix is not None:
        rotvecs = rotvecs @ np.asarray(orient_matrix, dtype=np.float64)

    r_base = Rotation.from_quat(quats)
    r_delta = Rotation.from_rotvec(rotvecs)
    composed = (r_delta * r_base).as_quat()
    composed /= np.maximum(1e-8, np.linalg.norm(composed, axis=-1, keepdims=True))

    d51 = np.nan_to_num(np.asarray(obs_delta_51, dtype=np.float32), nan=0.0)
    eye_dirs = []
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        out_v = d51[:, FACE_IDX["eyeLookOut" + side]]
        in_v = d51[:, FACE_IDX["eyeLookIn" + side]]
        up_v = d51[:, FACE_IDX["eyeLookUp" + side]]
        dn_v = d51[:, FACE_IDX["eyeLookDown" + side]]
        yaw = np.deg2rad(np.clip(cal["gaze_yaw_deg"] * (out_v - in_v) * sign, -18.0, 18.0))
        pitch = np.deg2rad(np.clip(cal["gaze_pitch_deg"] * (up_v - dn_v), -15.0, 15.0))
        vec = np.column_stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        vec /= np.maximum(1e-8, np.linalg.norm(vec, axis=-1, keepdims=True))
        eye_dirs.append(vec.astype(np.float32))

    return composed.astype(np.float32), eye_dirs[0], eye_dirs[1]


def predict_ue_visible_geometry_delta_pct_iod(
    cmd_delta_51: np.ndarray,
    tonic_upper_lid: np.ndarray | None = None,
) -> np.ndarray:
    """Predict UE5 85mm visible IOD-% geometry contrast
    `[inner_brow, outer_brow, eye_ap, nose_sneer, corner_drop, lip_aperture]`
    from exact 41-exposure empirically measured bilateral UE5 slopes."""
    d = np.asarray(cmd_delta_51, dtype=np.float32)
    slopes = load_rig_calibration()["forward_iod_pct_per_unit"]

    bd = 0.5 * (d[..., FACE_IDX["browDownLeft"]] + d[..., FACE_IDX["browDownRight"]])
    bi = d[..., FACE_IDX["browInnerUp"]]
    bo = 0.5 * (d[..., FACE_IDX["browOuterUpLeft"]] + d[..., FACE_IDX["browOuterUpRight"]])
    ew = 0.5 * (d[..., FACE_IDX["eyeWideLeft"]] + d[..., FACE_IDX["eyeWideRight"]])
    es = 0.5 * (d[..., FACE_IDX["eyeSquintLeft"]] + d[..., FACE_IDX["eyeSquintRight"]])
    sn = 0.5 * (d[..., FACE_IDX["noseSneerLeft"]] + d[..., FACE_IDX["noseSneerRight"]])
    ck = 0.5 * (d[..., FACE_IDX["cheekSquintLeft"]] + d[..., FACE_IDX["cheekSquintRight"]])
    fr = 0.5 * (d[..., FACE_IDX["mouthFrownLeft"]] + d[..., FACE_IDX["mouthFrownRight"]])
    sm = 0.5 * (d[..., FACE_IDX["mouthSmileLeft"]] + d[..., FACE_IDX["mouthSmileRight"]])
    sh = d[..., FACE_IDX["mouthShrugLower"]]
    jw = d[..., FACE_IDX["jawOpen"]]
    mc = d[..., FACE_IDX["mouthClose"]]
    uu = 0.5 * (d[..., FACE_IDX["mouthUpperUpLeft"]] + d[..., FACE_IDX["mouthUpperUpRight"]])
    ld = 0.5 * (d[..., FACE_IDX["mouthLowerDownLeft"]] + d[..., FACE_IDX["mouthLowerDownRight"]])

    lid = 0.0 if tonic_upper_lid is None else np.asarray(tonic_upper_lid, dtype=np.float32).mean(axis=-1)

    inner_brow = (
        slopes["browInnerUp_to_inner_brow_height"] * bi
        + slopes["browOuterUp_to_inner_brow_height"] * bo
        + slopes["browDown_to_inner_brow_height"] * bd
    )
    outer_brow = (
        slopes["browOuterUp_to_outer_brow_height"] * bo
        + slopes["browInnerUp_to_outer_brow_height"] * bi
        + slopes["browDown_to_outer_brow_height"] * bd
    )
    eye_ap = (
        slopes["eyeWide_to_eye_aperture"] * ew
        + slopes["eyeSquint_to_eye_aperture"] * es
        + slopes["tonicLid_to_eye_aperture"] * lid
    )
    nose_lift = (
        slopes["noseSneer_to_nose_sneer_lift"] * sn
        + slopes["mouthSmile_to_nose_sneer_lift"] * sm
        + slopes["cheekSquint_to_nose_sneer_lift"] * ck
    )
    corner_drop = (
        slopes["mouthFrown_to_mouth_corner_drop"] * fr
        + slopes["mouthShrugLower_to_mouth_corner_drop"] * sh
        + slopes["mouthSmile_to_mouth_corner_drop"] * sm
        + slopes["jawOpen_to_mouth_corner_drop"] * np.maximum(0.0, jw - mc) * np.clip(1.0 - 1.5 * np.maximum(0.0, sm), 0.0, 1.0)
    )
    lip_ap = slopes["jawOpen_to_lip_aperture"] * np.maximum(0.0, jw - 0.85 * mc) + slopes["lipRetract_to_lip_aperture"] * (uu + ld)
    return np.stack([inner_brow, outer_brow, eye_ap, nose_lift, corner_drop, lip_ap], axis=-1).astype(np.float32)
