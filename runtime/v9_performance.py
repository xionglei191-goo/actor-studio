"""Runtime streaming inference bridge for Actor Studio v9 (Phase 3A 70K + Phase 3B 43-Muscle Transformer).

Connects our trained ONNX weights directly into both:
  1. Native 43-muscle + 3-DOF biphasic TMJ streaming (`v9_muscles`, 46-D) for the 70K 3-layer soft-tissue
     WebGL2 stage (`http://127.0.0.1:8767/?identity=v9`), bypassing ARKit-51 approximation completely.
  2. Physics-projected 51-D ARKit `l2_face` + 4-DOF tongue for `BioFrame v1` (`WS /api/bioframe` & UDP 9765),
     serving both the Three.js studio (`:8764`) and UE5 MetaHuman (`BioFrameLiveLink`) with zero schema breakage.

Uses an overlapping 32-frame causal lookback buffer so `v9-performance-43m.onnx`'s causal Conv1d stem,
6-layer AdaLN Transformer, and 2-layer GRU maintain seamless cross-chunk temporal context on CPU (< 1 ms/frame).
"""
from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from physics.muscle_atlas import MUSCLE_COUNT, MUSCLE_INDEX
from runtime.expression_projection import calibrate_expression_curves
from runtime.rig import FACE, ROOT

V9_MODEL_NAME = "V9-Bio-43M"
V10_MODEL_NAME = "V10-DualPath-60Hz"
V9_MODELS_DIR = ROOT / "assets" / "v9" / "models"
V9_PERF_ONNX = V9_MODELS_DIR / "v9-performance-43m.onnx"
V10_PERF_ONNX = V9_MODELS_DIR / "v10-dualpath-60hz.onnx"
V9_FIELD_ONNX = V9_MODELS_DIR / "v9-soft-tissue-field.onnx"
V9_BASIS_NPZ = V9_MODELS_DIR / "v9-soft-tissue-basis.npz"
V9_ARKIT_MAP_NPZ = ROOT / "assets" / "v9" / "arkit51-to-colab-80k-surf.npz"

AUDIO_DIM = 67
AFFECT_DIM = 14
V9_STATE_DIM = MUSCLE_COUNT + 3  # 43 anatomical muscles + 3-DOF biphasic TMJ = 46
V10_ANS_DIM = 4  # [micro_gate, pupil_delta_mm, blink_inhibit, blink_rebound]

PLUTCHIK_NAMES: tuple[str, ...] = (
    "joy",
    "trust",
    "fear",
    "surprise",
    "sadness",
    "disgust",
    "anger",
    "anticipation",
)

# Canonical 14-D vectors: [joy, trust, fear, surprise, sadness, disgust, anger, anticipation,
#                          novelty, valence, coping, restraint, intimacy, subtext_conflict]
PLUTCHIK_PRESETS: dict[str, tuple[float, ...]] = {
    "joy":          (0.90, 0.25, 0.00, 0.15, 0.00, 0.00, 0.00, 0.15, 0.20, 0.92, 0.72, 0.05, 0.85, 0.00),
    "trust":        (0.20, 0.90, 0.00, 0.00, 0.00, 0.00, 0.00, 0.10, 0.05, 0.75, 0.65, 0.10, 0.85, 0.00),
    "fear":         (0.00, 0.00, 0.90, 0.35, 0.15, 0.00, 0.00, 0.20, 0.80, 0.10, 0.15, 0.25, 0.20, 0.15),
    "surprise":     (0.15, 0.00, 0.15, 0.92, 0.00, 0.00, 0.00, 0.25, 0.95, 0.55, 0.45, 0.05, 0.45, 0.00),
    "sadness":      (0.00, 0.00, 0.05, 0.00, 0.90, 0.00, 0.00, 0.00, 0.05, 0.08, 0.18, 0.35, 0.55, 0.15),
    "sorrow":       (0.00, 0.00, 0.05, 0.00, 0.88, 0.00, 0.00, 0.00, 0.05, 0.10, 0.20, 0.45, 0.55, 0.22),
    "disgust":      (0.00, 0.00, 0.00, 0.00, 0.00, 0.90, 0.15, 0.00, 0.20, 0.12, 0.55, 0.20, 0.15, 0.05),
    "anger":        (0.00, 0.00, 0.00, 0.00, 0.00, 0.10, 0.90, 0.25, 0.30, 0.10, 0.75, 0.15, 0.15, 0.05),
    "anticipation": (0.10, 0.10, 0.00, 0.15, 0.00, 0.00, 0.00, 0.90, 0.45, 0.55, 0.70, 0.25, 0.50, 0.05),
    "contempt":     (0.00, 0.00, 0.00, 0.00, 0.00, 0.85, 0.85, 0.15, 0.15, 0.15, 0.75, 0.35, 0.10, 0.20),
    "forced_smile": (0.22, 0.10, 0.00, 0.00, 0.35, 0.00, 0.00, 0.00, 0.05, 0.20, 0.25, 0.85, 0.70, 0.90),
    "shock":        (0.00, 0.00, 0.75, 0.90, 0.00, 0.00, 0.00, 0.15, 0.95, 0.15, 0.20, 0.05, 0.20, 0.05),
}

_FACE_IDX = {name: i for i, name in enumerate(FACE)}
_ENGINE_LOCK = threading.Lock()
_ENGINE_SINGLETON: V9PerformanceEngine | None = None
_V10_ENGINE_SINGLETON: V10PerformanceEngine | None = None


def is_v9_performance_available() -> bool:
    """Return True when all Phase 3A 70K + Phase 3B ONNX weights & geometric bridges exist locally."""
    return (
        V9_PERF_ONNX.is_file()
        and V9_FIELD_ONNX.is_file()
        and V9_BASIS_NPZ.is_file()
        and V9_ARKIT_MAP_NPZ.is_file()
    )


def is_v10_performance_available() -> bool:
    """Return True when V10 60Hz Dual-Pathway ONNX + Phase 3A 70K soft-tissue bridges exist locally."""
    return (
        V10_PERF_ONNX.is_file()
        and V9_FIELD_ONNX.is_file()
        and V9_BASIS_NPZ.is_file()
        and V9_ARKIT_MAP_NPZ.is_file()
    )


def v9_model_report() -> dict[str, Any]:
    """Synthetic model registry entry compatible with runtime/serve.py:models()."""
    return {
        "name": V9_MODEL_NAME,
        "onnx": str(V9_PERF_ONNX),
        "width": 384,
        "v9_native": True,
        "training_device": "Blackwell G4 70K + RTX 4070 BF16",
    }


def v10_model_report() -> dict[str, Any]:
    """Model registry entry for V10 60Hz Dual-Pathway (Cortical Voluntary + Limbic Micro + ANS)."""
    return {
        "name": V10_MODEL_NAME,
        "onnx": str(V10_PERF_ONNX),
        "width": 384,
        "v9_native": True,
        "v10_dualpath": True,
        "fps_out": 60,
        "training_device": "Colab GPU V10 Dual-Pathway 60Hz (CASME II + 70K Soft-Tissue)",
    }


def affect_vector_from_plan(
    plan: Any | None,
    *,
    affect_preset: str | None = None,
    affect: Sequence[float] | Mapping[str, float] | None = None,
) -> np.ndarray:
    """Resolve a 14-D Plutchik + Appraisal + Subtext control vector in [0, 1]^14.

    Priority: explicit `affect` vector/dict > non-'live' `affect_preset` > Stanislavski `ActionPlan`.
    """
    if affect is not None:
        if isinstance(affect, Mapping):
            out = np.zeros(AFFECT_DIM, dtype=np.float32)
            for idx, name in enumerate(PLUTCHIK_NAMES):
                if name in affect:
                    out[idx] = float(affect[name])
            extra_keys = ("novelty", "valence", "coping", "restraint", "intimacy", "subtext_conflict")
            for k_off, k_name in enumerate(extra_keys):
                if k_name in affect:
                    out[8 + k_off] = float(affect[k_name])
            if not np.all(np.isfinite(out)):
                raise ValueError("affect mapping contains non-finite values")
            return np.clip(out, 0.0, 1.0)
        arr = np.asarray(affect, dtype=np.float32).reshape(-1)
        if arr.shape[0] != AFFECT_DIM or not np.all(np.isfinite(arr)):
            raise ValueError(f"affect must be a finite {AFFECT_DIM}-element vector")
        return np.clip(arr, 0.0, 1.0)

    if affect_preset:
        key = str(affect_preset).strip().lower()
        if key in PLUTCHIK_PRESETS:
            return np.asarray(PLUTCHIK_PRESETS[key], dtype=np.float32)
        if key != "live":
            raise ValueError(f"Unknown affect_preset: {affect_preset}")

    stored = plan.get("affect") if isinstance(plan, Mapping) else getattr(plan, "affect", None)
    if stored is not None:
        return affect_vector_from_plan(None, affect=stored)
    out = np.zeros(AFFECT_DIM, dtype=np.float32)
    if plan is None:
        return out

    if isinstance(plan, Mapping):
        val = float(plan.get("valence", 0.15))
        aro = float(plan.get("arousal", 0.28))
        res = float(plan.get("restraint", 0.15))
        arch = str(plan.get("archetype", "calm_routine"))
    else:
        val = float(getattr(plan, "valence", 0.15))
        aro = float(getattr(plan, "arousal", 0.28))
        res = float(getattr(plan, "restraint", 0.15))
        arch = str(getattr(plan, "archetype", "calm_routine"))

    val = max(-1.0, min(1.0, val))
    aro = max(0.0, min(1.0, aro))
    res = max(0.0, min(1.0, res))
    pos = max(0.0, val)
    neg = max(0.0, -val)
    conf = min(1.0, res * abs(val) * 1.15)

    # Map Stanislavski archetype + continuous axes to Plutchik 8-primary weights
    if arch == "joyful_surprise":
        out[0] = min(1.0, 0.65 * pos + 0.20)
        out[3] = min(1.0, 0.55 * aro + 0.20)
    elif arch in ("reassure_relief", "empathetic_listen"):
        out[0] = 0.35 * pos
        out[1] = min(1.0, 0.65 * pos + 0.25)
    elif arch == "concealed_hurt":
        out[4] = min(1.0, 0.65 * neg + 0.15)
        out[0] = 0.18 * res
        conf = max(conf, 0.68 * res)
    elif arch == "disappointed_accept":
        out[4] = min(1.0, 0.60 * neg + 0.12)
    elif arch == "restrained_conflict":
        out[6] = min(1.0, 0.55 * neg + 0.15 * aro)
        out[7] = min(1.0, 0.45 * aro)
        conf = max(conf, 0.55 * res)
    elif arch == "skeptical_probe":
        out[5] = min(1.0, 0.45 * neg + 0.18)
        out[6] = min(1.0, 0.28 * neg + 0.12)
        out[7] = min(1.0, 0.50 * aro + 0.15)
    elif arch == "puzzled_inquiry":
        out[3] = min(1.0, 0.42 * aro + 0.18)
        out[7] = min(1.0, 0.48 * aro + 0.18)
    else:
        # Subtle conversational warmth / attentiveness
        out[0] = 0.38 * pos * (1.0 - 0.4 * res)
        out[1] = 0.32 * pos
        out[4] = 0.38 * neg * (1.0 - 0.3 * aro)
        out[6] = 0.32 * neg * aro
        out[7] = 0.25 * max(0.0, aro - 0.35)

    out[8] = max(0.0, min(1.0, (aro - 0.30) * 0.9))
    out[9] = 0.5 * (val + 1.0)
    out[10] = max(0.0, min(1.0, 0.55 - 0.35 * neg + 0.25 * pos))
    out[11] = res
    out[12] = max(0.0, min(1.0, 0.45 + 0.40 * pos))
    out[13] = conf
    return np.clip(out, 0.0, 1.0)


def _muscles_to_anatomical_arkit51(muscles: np.ndarray, tmj: np.ndarray) -> np.ndarray:
    """Direct anatomical 43-muscle + 3-TMJ -> 51-ARKit mapping preserving asymmetric expressions."""
    n = len(muscles)
    f = np.zeros((n, len(FACE)), dtype=np.float32)

    def m(name: str) -> np.ndarray:
        return muscles[:, MUSCLE_INDEX[name]]

    # Bilateral & unilateral brow/upper-face channels
    f[:, _FACE_IDX["browInnerUp"]] = np.clip(0.5 * (m("frontalis_medial_L") + m("frontalis_medial_R")) * 1.10, 0.0, 1.0)
    f[:, _FACE_IDX["browOuterUpLeft"]] = np.clip(m("frontalis_lateral_L") * 1.05, 0.0, 1.0)
    f[:, _FACE_IDX["browOuterUpRight"]] = np.clip(m("frontalis_lateral_R") * 1.05, 0.0, 1.0)
    procerus = m("procerus")
    f[:, _FACE_IDX["browDownLeft"]] = np.clip(m("corrugator_supercilii_L") * 0.95 + 0.25 * procerus, 0.0, 1.0)
    f[:, _FACE_IDX["browDownRight"]] = np.clip(m("corrugator_supercilii_R") * 0.95 + 0.25 * procerus, 0.0, 1.0)

    # Periocular cheek squint & focused palpebral squint (never touch eyeBlinkLeft/Right — Eyelid Authority Rule)
    f[:, _FACE_IDX["cheekSquintLeft"]] = np.clip(m("orbicularis_oculi_orbital_L") * 1.05, 0.0, 1.0)
    f[:, _FACE_IDX["cheekSquintRight"]] = np.clip(m("orbicularis_oculi_orbital_R") * 1.05, 0.0, 1.0)
    f[:, _FACE_IDX["eyeSquintLeft"]] = np.clip(
        0.75 * m("orbicularis_oculi_palpebral_L") + 0.35 * m("orbicularis_oculi_orbital_L"), 0.0, 1.0
    )
    f[:, _FACE_IDX["eyeSquintRight"]] = np.clip(
        0.75 * m("orbicularis_oculi_palpebral_R") + 0.35 * m("orbicularis_oculi_orbital_R"), 0.0, 1.0
    )

    # Disgust AU9/10 nose sneer & upper lip elevation
    f[:, _FACE_IDX["noseSneerLeft"]] = np.clip(
        0.85 * m("levator_labii_sup_alaeque_nasi_L") + 0.45 * m("nasalis_L"), 0.0, 1.0
    )
    f[:, _FACE_IDX["noseSneerRight"]] = np.clip(
        0.85 * m("levator_labii_sup_alaeque_nasi_R") + 0.45 * m("nasalis_R"), 0.0, 1.0
    )
    f[:, _FACE_IDX["mouthUpperUpLeft"]] = np.clip(
        0.85 * m("levator_labii_superioris_L") + 0.35 * m("levator_labii_sup_alaeque_nasi_L"), 0.0, 1.0
    )
    f[:, _FACE_IDX["mouthUpperUpRight"]] = np.clip(
        0.85 * m("levator_labii_superioris_R") + 0.35 * m("levator_labii_sup_alaeque_nasi_R"), 0.0, 1.0
    )

    # Smile / dimple / unilateral contempt / stretch / frown / lower lip / mentalis
    f[:, _FACE_IDX["mouthSmileLeft"]] = np.clip(
        0.95 * m("zygomaticus_major_L") + 0.25 * m("zygomaticus_minor_L") + 0.25 * m("levator_anguli_oris_L"), 0.0, 1.0
    )
    f[:, _FACE_IDX["mouthSmileRight"]] = np.clip(
        0.95 * m("zygomaticus_major_R") + 0.25 * m("zygomaticus_minor_R") + 0.25 * m("levator_anguli_oris_R"), 0.0, 1.0
    )
    f[:, _FACE_IDX["mouthDimpleLeft"]] = np.clip(0.85 * m("buccinator_L"), 0.0, 1.0)
    f[:, _FACE_IDX["mouthDimpleRight"]] = np.clip(0.85 * m("buccinator_R"), 0.0, 1.0)
    f[:, _FACE_IDX["mouthStretchLeft"]] = np.clip(0.85 * m("risorius_L") + 0.30 * m("platysma_L"), 0.0, 1.0)
    f[:, _FACE_IDX["mouthStretchRight"]] = np.clip(0.85 * m("risorius_R") + 0.30 * m("platysma_R"), 0.0, 1.0)
    f[:, _FACE_IDX["mouthFrownLeft"]] = np.clip(0.95 * m("depressor_anguli_oris_L"), 0.0, 1.0)
    f[:, _FACE_IDX["mouthFrownRight"]] = np.clip(0.95 * m("depressor_anguli_oris_R"), 0.0, 1.0)
    f[:, _FACE_IDX["mouthLowerDownLeft"]] = np.clip(0.90 * m("depressor_labii_inferioris_L"), 0.0, 1.0)
    f[:, _FACE_IDX["mouthLowerDownRight"]] = np.clip(0.90 * m("depressor_labii_inferioris_R"), 0.0, 1.0)

    oo_up = 0.5 * (m("orbicularis_oris_upper_L") + m("orbicularis_oris_upper_R"))
    oo_lo = 0.5 * (m("orbicularis_oris_lower_L") + m("orbicularis_oris_lower_R"))
    oo = 0.5 * (oo_up + oo_lo)
    ment = 0.5 * (m("mentalis_L") + m("mentalis_R"))
    f[:, _FACE_IDX["mouthPucker"]] = np.clip(oo * 0.95, 0.0, 1.0)
    f[:, _FACE_IDX["mouthFunnel"]] = np.clip(oo * 0.65, 0.0, 1.0)
    f[:, _FACE_IDX["mouthShrugLower"]] = np.clip(ment * 0.85, 0.0, 1.0)
    f[:, _FACE_IDX["mouthPressLeft"]] = np.clip(0.45 * m("orbicularis_oris_lower_L") * (1.0 - np.clip(tmj[:, 0] / 0.25, 0.0, 1.0)), 0.0, 1.0)
    f[:, _FACE_IDX["mouthPressRight"]] = np.clip(0.45 * m("orbicularis_oris_lower_R") * (1.0 - np.clip(tmj[:, 0] / 0.25, 0.0, 1.0)), 0.0, 1.0)

    # Biphasic TMJ -> jaw channels
    f[:, _FACE_IDX["jawOpen"]] = np.clip(tmj[:, 0] / 0.36, 0.0, 1.0)
    f[:, _FACE_IDX["jawForward"]] = np.clip(tmj[:, 1] / 3.2, 0.0, 1.0)
    f[:, _FACE_IDX["jawLeft"]] = np.clip(tmj[:, 2] / 3.2, 0.0, 1.0)
    f[:, _FACE_IDX["jawRight"]] = np.clip(-tmj[:, 2] / 3.2, 0.0, 1.0)
    return f


class V9PerformanceEngine:
    """Thread-safe shared ONNX engine for Phase 3B performance + Phase 3A 70K soft-tissue projection."""

    def __init__(
        self,
        perf_onnx: Path = V9_PERF_ONNX,
        field_onnx: Path = V9_FIELD_ONNX,
        basis_npz: Path = V9_BASIS_NPZ,
        arkit_map_npz: Path = V9_ARKIT_MAP_NPZ,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.perf_sess = ort.InferenceSession(str(perf_onnx), opts, providers=["CPUExecutionProvider"])
        self.field_sess = ort.InferenceSession(str(field_onnx), opts, providers=["CPUExecutionProvider"])

        in_shapes = {i.name: i.shape for i in self.perf_sess.get_inputs()}
        self.d_model = int(in_shapes["state"][2])
        self.state_dim_92 = int(self.field_sess.get_inputs()[0].shape[-1])

        # Precompute rest-zero anchor for exact zero displacement at neutral rest
        z92 = np.zeros((1, self.state_dim_92), dtype=np.float32)
        c_d0, _ = self.field_sess.run(None, {"state_vec": z92})
        self._c_disp0 = c_d0[0].astype(np.float32)

        # Build weighted ridge-regularized projection matrix P_arkit: (51, Rd)
        # Projects 70K 3D continuum surface displacement modes cleanly back into 51-ch ARKit weights.
        basis = np.load(str(basis_npz), allow_pickle=False)
        amap = np.load(str(arkit_map_npz), allow_pickle=False)
        b_disp = basis["basis_disp"].astype(np.float32)  # (Rd, n_surf*3)
        arkit_delta = amap["arkit_delta_mm"].astype(np.float32)  # (51, n_surf, 3)
        roi_w = amap["roi_weights"].astype(np.float32)  # (n_surf,)
        map_channels = [str(c) for c in amap["face_channels"].tolist()]
        assert map_channels == list(FACE), "arkit51-to-colab-80k-surf.npz face_channels mismatch!"

        w3 = np.repeat(np.sqrt(np.maximum(roi_w, 1e-4)), 3).astype(np.float32)  # (n_surf*3,)
        # Weighted basis & weighted ARKit delta in 3D space
        B_w = b_disp * w3[None, :]  # (Rd, n_surf*3)
        A_w = arkit_delta.reshape(51, -1) * w3[None, :]  # (51, n_surf*3)
        # Solve min || A_w^T x - B_w^T c ||^2 + lambda ||x||^2 => x = (A_w A_w^T + lam I)^-1 (A_w B_w^T) c
        gram = A_w @ A_w.T  # (51, 51)
        cross = A_w @ B_w.T  # (51, Rd)
        lam = max(12.0, 0.015 * float(np.trace(gram)) / 51.0)
        self._P_arkit = np.linalg.solve(gram + lam * np.eye(51, dtype=np.float32), cross).astype(np.float32)

        # Correct the projection after non-negative clamping. A bounded coordinate step
        # in this small Gram system has the same optimum as a solve over all 4078 sites.
        self._gram = gram + lam * np.eye(51, dtype=np.float32)
        self._cross = cross
        # Preserve the four observed smile/cheek channels used by the bilateral fit.
        self._free = np.array([i for i,name in enumerate(FACE)
                               if name.startswith(('brow','eyeSquint','eyeWide','noseSneer',
                                                   'mouthFrown','mouthUpperUp'))])
        sub = self._gram[np.ix_(self._free,self._free)]
        self._step = .98 / np.linalg.eigvalsh(sub)[-1]

        # Zero out eyelid blink rows so Eyelid Authority Rule (l3_organs) stays authoritative
        self._P_arkit[_FACE_IDX["eyeBlinkLeft"], :] = 0.0
        self._P_arkit[_FACE_IDX["eyeBlinkRight"], :] = 0.0

    def project_to_arkit51(
        self,
        muscles: np.ndarray,
        tmj: np.ndarray,
        muscle_vel: np.ndarray,
        tmj_vel: np.ndarray,
    ) -> np.ndarray:
        face = self._project_uncalibrated(muscles, tmj, muscle_vel, tmj_vel)
        if len(face):
            calibrate_expression_curves(face, muscles)
        return face

    def _surface_controls(self, displacement):
        weights = np.clip(displacement @ self._P_arkit.T, 0., 1.)
        free = self._free
        rhs = displacement @ self._cross[free].T
        for _ in range(3):
            grad = weights @ self._gram[free].T - rhs
            weights[:, free] = np.clip(weights[:, free] - self._step * grad, 0., 1.)
        return weights

    def _project_uncalibrated(
        self,
        muscles: np.ndarray,
        tmj: np.ndarray,
        muscle_vel: np.ndarray,
        tmj_vel: np.ndarray,
    ) -> np.ndarray:
        """Project 43-muscle + 3-TMJ trajectories through 70K NeuralSoftTissueField into 51-D ARKit weights."""
        if len(muscles) == 0:
            return np.empty((0, len(FACE)), dtype=np.float32)
        state_92 = np.concatenate([muscles, tmj, muscle_vel, tmj_vel], axis=-1).astype(np.float32)
        c_disp, _ = self.field_sess.run(None, {"state_vec": state_92})
        c_disp = c_disp - self._c_disp0[None, :]
        arkit_phys = self._surface_controls(c_disp)
        arkit_anat = _muscles_to_anatomical_arkit51(muscles, tmj)

        # Fuse continuum physics projection with direct anatomical muscle channels (preserves exact
        # asymmetric contempt, disgust sneer, and Plutchik upper-face cues on ARKit/UE5 rigs).
        fused = np.clip(0.45 * arkit_phys + 0.55 * arkit_anat, 0.0, 1.0).astype(np.float32)
        # Keep jawOpen tightly anchored to biphasic TMJ angle
        fused[:, _FACE_IDX["jawOpen"]] = np.clip(
            0.35 * arkit_phys[:, _FACE_IDX["jawOpen"]] + 0.65 * arkit_anat[:, _FACE_IDX["jawOpen"]], 0.0, 1.0
        )
        fused[:, _FACE_IDX["eyeBlinkLeft"]] = 0.0
        fused[:, _FACE_IDX["eyeBlinkRight"]] = 0.0
        return fused

    def create_streamer(
        self,
        affect_14: np.ndarray,
        *,
        lookback: int = 32,
        fps: float = 30.0,
    ) -> V9PerformanceStreamer:
        return V9PerformanceStreamer(self, affect_14, lookback=lookback, fps=fps)


class V9PerformanceStreamer:
    """Causal overlapping-lookback streamer for `v9-performance-43m.onnx` (zero future lookahead)."""

    def __init__(
        self,
        engine: V9PerformanceEngine,
        affect_14: np.ndarray,
        *,
        lookback: int = 32,
        fps: float = 30.0,
    ) -> None:
        self.engine = engine
        self.affect = np.asarray(affect_14, dtype=np.float32).reshape(1, AFFECT_DIM)
        self.lookback = max(0, int(lookback))
        self.dt = 1.0 / max(1.0, float(fps))
        self._ring = np.empty((0, AUDIO_DIM), dtype=np.float32)
        self._prev_m: np.ndarray | None = None
        self._prev_q: np.ndarray | None = None

    def push(self, audio_frames: np.ndarray) -> dict[str, np.ndarray]:
        """Decode an incoming chunk of `(N, 67)` 30 Hz audio frames strictly causally."""
        frames = np.asarray(audio_frames, dtype=np.float32)
        if frames.ndim != 2 or frames.shape[1] != AUDIO_DIM:
            raise ValueError(f"Expected audio frames (N, {AUDIO_DIM}), got {frames.shape}")
        n = len(frames)
        if n == 0:
            return {
                "v9_muscles": np.empty((0, V9_STATE_DIM), dtype=np.float32),
                "face_51": np.empty((0, len(FACE)), dtype=np.float32),
                "tongue_4": np.empty((0, 4), dtype=np.float32),
                "head_6d": np.empty((0, 6), dtype=np.float32),
            }

        window = np.concatenate([self._ring, frames], axis=0) if len(self._ring) else frames
        st0 = np.zeros((2, 1, self.engine.d_model), dtype=np.float32)
        out_56, _ = self.engine.perf_sess.run(
            None,
            {"audio": window[None], "affect": self.affect, "state": st0},
        )
        cur = out_56[0, -n:].astype(np.float32)

        # Update rolling causal lookback ring buffer
        if self.lookback > 0:
            self._ring = window[-self.lookback :].copy()

        muscles = np.clip(cur[:, :MUSCLE_COUNT], 0.0, 1.0)
        tmj = cur[:, MUSCLE_COUNT : MUSCLE_COUNT + 3].copy()
        tmj[:, 0] = np.clip(tmj[:, 0], 0.0, 0.46)
        tmj[:, 1] = np.clip(tmj[:, 1], -3.5, 4.5)
        tmj[:, 2] = np.clip(tmj[:, 2], -3.5, 3.5)

        # Phase 3B tongue order: [drop, tipUp, bladeArch, backRetract]
        # Reorder to phonetics.TONGUE_NAMES = ("tongueTipUp", "tongueBladeArch", "tongueBackRetract", "tongueDrop")
        t_raw = np.clip(cur[:, MUSCLE_COUNT + 3 : MUSCLE_COUNT + 7], 0.0, 1.0)
        tongue_4 = np.column_stack([t_raw[:, 1], t_raw[:, 2], t_raw[:, 3], t_raw[:, 0]]).astype(np.float32)
        head_6d = cur[:, MUSCLE_COUNT + 7 : MUSCLE_COUNT + 13].astype(np.float32)

        # Compute continuous velocities across chunk boundaries for 70K viscoelastic NeuralSoftTissueField
        mv = np.zeros_like(muscles)
        qv = np.zeros_like(tmj)
        if self._prev_m is not None:
            mv[0] = (muscles[0] - self._prev_m) / self.dt
            qv[0] = (tmj[0] - self._prev_q) / self.dt
        if n > 1:
            mv[1:] = (muscles[1:] - muscles[:-1]) / self.dt
            qv[1:] = (tmj[1:] - tmj[:-1]) / self.dt
        self._prev_m = muscles[-1].copy()
        self._prev_q = tmj[-1].copy()

        face_51 = self.engine.project_to_arkit51(muscles, tmj, mv, qv)
        v9_muscles = np.concatenate([muscles, tmj], axis=-1).astype(np.float32)
        return {
            "v9_muscles": v9_muscles,
            "face_51": face_51,
            "tongue_4": tongue_4,
            "head_6d": head_6d,
        }


def get_v9_engine() -> V9PerformanceEngine:
    """Return the lazily initialized thread-safe singleton V9PerformanceEngine."""
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None:
        with _ENGINE_LOCK:
            if _ENGINE_SINGLETON is None:
                _ENGINE_SINGLETON = V9PerformanceEngine()
    return _ENGINE_SINGLETON


class V10PerformanceEngine(V9PerformanceEngine):
    """Thread-safe ONNX engine for V10 60Hz Dual-Pathway Micro-Expression + ANS + 70K Soft-Tissue."""

    def __init__(
        self,
        perf_onnx: Path = V10_PERF_ONNX,
        field_onnx: Path = V9_FIELD_ONNX,
        basis_npz: Path = V9_BASIS_NPZ,
        arkit_map_npz: Path = V9_ARKIT_MAP_NPZ,
    ) -> None:
        super().__init__(
            perf_onnx=perf_onnx,
            field_onnx=field_onnx,
            basis_npz=basis_npz,
            arkit_map_npz=arkit_map_npz,
        )

    def create_streamer(
        self,
        affect_14: np.ndarray,
        *,
        lookback: int = 32,
        fps: float = 60.0,
    ) -> V10PerformanceStreamer:
        return V10PerformanceStreamer(self, affect_14, lookback=lookback, fps_out=fps)


class V10PerformanceStreamer:
    """Causal 30Hz-audio -> 60Hz-motion streamer for `v10-dualpath-60hz.onnx`."""

    def __init__(
        self,
        engine: V10PerformanceEngine,
        affect_14: np.ndarray,
        *,
        lookback: int = 32,
        fps_out: float = 60.0,
    ) -> None:
        self.engine = engine
        self.affect = np.asarray(affect_14, dtype=np.float32).reshape(1, AFFECT_DIM)
        self.lookback = max(0, int(lookback))
        self.dt_60 = 1.0 / max(1.0, float(fps_out))
        self._ring = np.empty((0, AUDIO_DIM), dtype=np.float32)
        self._prev_m: np.ndarray | None = None
        self._prev_q: np.ndarray | None = None

    def push(self, audio_frames: np.ndarray, *, affect_curve=None) -> dict[str, np.ndarray]:
        """Decode 30 Hz audio, optionally interpolating the conditioning in the same audio window."""
        frames = np.asarray(audio_frames, dtype=np.float32)
        if frames.ndim != 2 or frames.shape[1] != AUDIO_DIM:
            raise ValueError(f"Expected audio frames (N, {AUDIO_DIM}), got {frames.shape}")
        n = len(frames)
        if n == 0:
            return {
                "v9_muscles": np.empty((0, V9_STATE_DIM), dtype=np.float32),
                "face_51": np.empty((0, len(FACE)), dtype=np.float32),
                "tongue_4": np.empty((0, 4), dtype=np.float32),
                "head_6d": np.empty((0, 6), dtype=np.float32),
                "v9_muscles_60": np.empty((0, V9_STATE_DIM), dtype=np.float32),
                "limbic_43_60": np.empty((0, MUSCLE_COUNT), dtype=np.float32),
                "face_51_60": np.empty((0, len(FACE)), dtype=np.float32),
                "tongue_4_60": np.empty((0, 4), dtype=np.float32),
                "head_6d_60": np.empty((0, 6), dtype=np.float32),
                "autonomic_4_60": np.empty((0, V10_ANS_DIM), dtype=np.float32),
                "autonomic_4": np.empty((0, V10_ANS_DIM), dtype=np.float32),
            }

        window = np.concatenate([self._ring, frames], axis=0) if len(self._ring) else frames
        # Evaluate at most three conditions, never rerun the network for every frame.
        targets = self.affect
        release = None
        if affect_curve is not None:
            curve = np.asarray(affect_curve, dtype=np.float32)
            if (curve.shape != (n,AFFECT_DIM) or not np.isfinite(curve).all()
                    or (curve < 0.).any() or (curve > 1.).any()):
                raise ValueError("Expected 14 finite affect values in [0,1] per audio frame")
            strength = curve[:, :8].max(axis=1)
            varying = np.ptp(curve, axis=0).max() > .025
            anchors = np.unique([0, n//2, n-1]) if varying else [n//2]
            targets = curve[anchors]
            if 0. < strength.max() and strength.min() < .52:
                # Weak targets can still evoke a sustained pose in V10. Reserve
                # one of the three slots for the same audio in a neutral state.
                # Only the expression residual is released. Jaw and tongue retain
                # their original speech trajectory and require no second pass.
                from runtime.phrase_intent import NEUTRAL
                anchors = np.unique([0, n-1]) if varying else [n//2]
                reference = NEUTRAL.copy()
                reference[8] = curve[n//2, 8]
                targets = np.vstack((curve[anchors], reference))
                t = np.minimum(1., strength/.52)
                gain = .20 + .80*t*t*(3.-2.*t)
                release = 1. - np.interp(np.arange(2*n)/2., np.arange(n), gain).astype('f')
        size = len(targets)
        motion_60, limbic_43, _ = self.engine.perf_sess.run(None, {
            "audio": np.repeat(window[None], size, axis=0), "affect": targets,
            "state": np.zeros((2,size,self.engine.d_model), dtype=np.float32)})
        n60 = 2*n
        if size == 1:
            cur, lim_60 = motion_60[0,-n60:].copy(), limbic_43[0,-n60:]
        else:
            times = np.arange(n60)/2.
            count = len(anchors)
            coeff = np.stack([np.interp(times, anchors, v) for v in np.eye(count)]).astype('f')
            cur = np.einsum('bt,btd->td', coeff, motion_60[:count,-n60:])
            lim_60 = np.einsum('bt,btd->td', coeff, limbic_43[:count,-n60:])
            if release is not None:
                muscles = cur[:, :MUSCLE_COUNT]
                muscles += release[:, None] * (motion_60[-1, -n60:, :MUSCLE_COUNT] - muscles)
                lim_60 += release[:, None] * (limbic_43[-1, -n60:] - lim_60)
        lim_60 = np.clip(lim_60, 0., 1.)

        if self.lookback > 0:
            self._ring = window[-self.lookback :].copy()

        muscles_60 = np.clip(cur[:, :MUSCLE_COUNT], 0.0, 1.0)
        tmj_60 = cur[:, MUSCLE_COUNT : MUSCLE_COUNT + 3].copy()
        tmj_60[:, 0] = np.clip(tmj_60[:, 0], 0.0, 0.46)
        tmj_60[:, 1] = np.clip(tmj_60[:, 1], -3.5, 4.5)
        tmj_60[:, 2] = np.clip(tmj_60[:, 2], -3.5, 3.5)

        t_raw = np.clip(cur[:, MUSCLE_COUNT + 3 : MUSCLE_COUNT + 7], 0.0, 1.0)
        tongue_4_60 = np.column_stack([t_raw[:, 1], t_raw[:, 2], t_raw[:, 3], t_raw[:, 0]]).astype(np.float32)
        head_6d_60 = cur[:, MUSCLE_COUNT + 7 : MUSCLE_COUNT + 13].astype(np.float32)

        ans_60 = np.clip(cur[:, MUSCLE_COUNT + 13 : MUSCLE_COUNT + 17], 0.0, 1.0).astype(np.float32)
        ans_60[:, 1] = np.clip(ans_60[:, 1], 0.0, 0.85)  # pupil_delta_mm in [0, 0.85]

        mv_60 = np.zeros_like(muscles_60)
        qv_60 = np.zeros_like(tmj_60)
        if self._prev_m is not None:
            mv_60[0] = (muscles_60[0] - self._prev_m) / self.dt_60
            qv_60[0] = (tmj_60[0] - self._prev_q) / self.dt_60
        if n60 > 1:
            mv_60[1:] = (muscles_60[1:] - muscles_60[:-1]) / self.dt_60
            qv_60[1:] = (tmj_60[1:] - tmj_60[:-1]) / self.dt_60
        self._prev_m = muscles_60[-1].copy()
        self._prev_q = tmj_60[-1].copy()

        face_51_60 = self.engine.project_to_arkit51(muscles_60, tmj_60, mv_60, qv_60)
        v9_muscles_60 = np.concatenate([muscles_60, tmj_60], axis=-1).astype(np.float32)

        # Peak-preserving 60->30 Hz projection for legacy 30 Hz /api/perform WebSocket consumers
        f_even, f_odd = face_51_60[0::2], face_51_60[1::2]
        gate_30 = np.maximum(ans_60[0::2, 0:1], ans_60[1::2, 0:1])
        peak_blend = np.clip(gate_30 * 1.5, 0.0, 0.65)
        face_51_30 = ((1.0 - peak_blend) * 0.5 * (f_even + f_odd) + peak_blend * np.maximum(f_even, f_odd)).astype(np.float32)
        face_51_30[:, _FACE_IDX["jawOpen"]] = 0.5 * (f_even[:, _FACE_IDX["jawOpen"]] + f_odd[:, _FACE_IDX["jawOpen"]])
        face_51_30[:, _FACE_IDX["eyeBlinkLeft"]] = 0.0
        face_51_30[:, _FACE_IDX["eyeBlinkRight"]] = 0.0

        v9_muscles_30 = (0.5 * (v9_muscles_60[0::2] + v9_muscles_60[1::2])).astype(np.float32)
        tongue_4_30 = (0.5 * (tongue_4_60[0::2] + tongue_4_60[1::2])).astype(np.float32)
        head_6d_30 = (0.5 * (head_6d_60[0::2] + head_6d_60[1::2])).astype(np.float32)
        # The ocular system already supplies tonic arousal. Budget the V10 transient
        # separately so that a weak unmasked emotion adds only a small residual.
        budget = self.affect if affect_curve is None else np.repeat(curve, 2, axis=0)
        ans_60 *= (.35 * budget[:, :8].max(1) + .25 * budget[:, 8] + .40 * budget[:, 13])[:, None]
        ans_30 = np.maximum(ans_60[0::2], ans_60[1::2]).astype(np.float32)

        return {
            "v9_muscles": v9_muscles_30,
            "face_51": face_51_30,
            "tongue_4": tongue_4_30,
            "head_6d": head_6d_30,
            "autonomic_4": ans_30,
            "v9_muscles_60": v9_muscles_60,
            "limbic_43_60": lim_60,
            "face_51_60": face_51_60,
            "tongue_4_60": tongue_4_60,
            "head_6d_60": head_6d_60,
            "autonomic_4_60": ans_60,
        }


def get_v10_engine() -> V10PerformanceEngine:
    """Return the lazily initialized thread-safe singleton V10PerformanceEngine."""
    global _V10_ENGINE_SINGLETON
    if _V10_ENGINE_SINGLETON is None:
        with _ENGINE_LOCK:
            if _V10_ENGINE_SINGLETON is None:
                _V10_ENGINE_SINGLETON = V10PerformanceEngine()
    return _V10_ENGINE_SINGLETON
