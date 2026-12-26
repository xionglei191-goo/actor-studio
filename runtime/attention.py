"""L0/L3 Spatial Attention Target Interface for BioFrame v1.

Coordinates fast eye saccade lead (<= 40 ms onset), thresholded eye-head
coordination (120-250 ms head lag, ~72% head+Spine2 follow vs ~28% eye),
VOR-compensated head-local gaze targeting, duration-based smooth return to
the interlocutor baseline [0.0, 1.55, 0.92] m, and ActionDirector 4-stage
dialogue preemption.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Mapping, Sequence
from functools import wraps
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from scipy.spatial.transform import Rotation

from runtime.ocular_physiology import (
    DEFAULT_HEAD_WORLD_M,
    BinocularOcularSystem,
    head_mm_to_world_m,
)
from runtime.rig import FACE, ROOT

DEFAULT_INTERLOCUTOR_WORLD_M: tuple[float, float, float] = (0.0, 1.55, 0.92)
# Matched by a four-height render at the 85 mm portrait camera. The general
# spatial scene uses a taller partner. Never translate user-placed targets.
PORTRAIT_INTERLOCUTOR_M = (0., 1.48, .92)
VALID_SPACES: frozenset[str] = frozenset({"world", "head_mm"})
VALID_STAGES: frozenset[str] = frozenset({"listening", "pre_speech", "speaking", "post_speech"})

MAX_WORLD_COORD_M: float = 1.0e6
MAX_HEAD_MM_COORD: float = 1.0e9

HEAD_YAW_FRAC: float = 0.60
SPINE2_FOLLOW_FRAC: float = 0.20
HEAD_MAX_YAW_DEG: float = 70.0
HEAD_MAX_PITCH_DEG: float = 30.0
SPINE2_MAX_YAW_DEG: float = 14.0
SPINE2_MAX_PITCH_DEG: float = 6.0

SALIENCE_HIGH_THRESHOLD: float = 0.75
ECCENTRICITY_LOW_DEG: float = 8.0
ECCENTRICITY_DEFAULT_DEG: float = 15.0

HEAD_LAG_S: float = 0.15
TAU_HEAD_ON_S: float = 0.18
TAU_HEAD_RETURN_S: float = 0.24
TAU_HEAD_PREEMPT_S: float = 0.12
EXPRESS_SACCADE_ONSET_S: float = 0.015

_JAW_OPEN_IDX: int = FACE.index("jawOpen")
_CONTROLLER_LOCK = threading.RLock()
_DEFAULT_CONTROLLER: SpatialAttentionController | None = None


def _load_neutral_joint_quats() -> tuple[np.ndarray, np.ndarray]:
    """Load relaxed Head and Spine2 quaternions [x, y, z, w] from web/neutral.json."""
    ident = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    head_q = ident.copy()
    spine2_q = ident.copy()
    neutral_path = ROOT / "web" / "neutral.json"
    if neutral_path.is_file():
        try:
            raw = json.loads(neutral_path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                for key, target in (("Head", head_q), ("Spine2", spine2_q)):
                    val = raw.get(key)
                    if isinstance(val, Sequence) and len(val) == 4:
                        q = np.asarray(val, dtype=np.float64)
                        norm = float(np.linalg.norm(q))
                        if np.all(np.isfinite(q)) and norm > 1e-6:
                            target[:] = q / norm
        except (OSError, ValueError, TypeError):
            pass
    return head_q, spine2_q


def _compose_joint_rotvec(quat_xyzw: Sequence[float] | np.ndarray, rotvec: Sequence[float]) -> list[float]:
    q_in = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    norm_in = float(np.linalg.norm(q_in))
    if not np.all(np.isfinite(q_in)) or norm_in <= 1e-8:
        q_in = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    else:
        q_in = q_in / norm_in
    r_base = Rotation.from_quat(q_in)
    r_delta = Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64).reshape(3))
    q = (r_base * r_delta).as_quat()
    norm = float(np.linalg.norm(q))
    if norm <= 1e-8:
        return [0.0, 0.0, 0.0, 1.0]
    q = q / norm
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def _require_finite_float(
    name: str,
    val: Any,
    *,
    lo: float | None = None,
    hi: float | None = None,
    min_exclusive: float | None = None,
) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must not be a boolean")
    if isinstance(val, (str, bytes, bytearray, Mapping)) or not isinstance(val, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite number")
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite number")
    if min_exclusive is not None and fval <= min_exclusive:
        raise ValueError(f"{name} must be > {min_exclusive}")
    if lo is not None and fval < lo:
        raise ValueError(f"{name} must be >= {lo}")
    if hi is not None and fval > hi:
        raise ValueError(f"{name} must be <= {hi}")
    return fval


def _validate_vec3(
    name: str,
    target: Any,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> list[float]:
    if isinstance(target, (str, bytes, bytearray, Mapping)) or not isinstance(target, (Sequence, np.ndarray)):
        raise TypeError(f"{name} must be a 3-element sequence of finite numbers")
    if isinstance(target, np.ndarray) and target.ndim != 1:
        raise ValueError(f"{name} must be a 1D 3-element vector")
    if len(target) != 3:
        raise ValueError(f"{name} must contain exactly 3 coordinates")
    return [_require_finite_float(f"{name}[{idx}]", target[idx], lo=lo, hi=hi) for idx in range(3)]


def project_screen_uv(
    u: float,
    v: float,
    *,
    interlocutor_world: Sequence[float] = DEFAULT_INTERLOCUTOR_WORLD_M,
    half_width_m: float = 0.75,
    half_height_m: float = 0.45,
    plane_z_m: float | None = None,
) -> list[float]:
    """Project normalized screen coordinates (u, v) in [0, 1]^2 into 3D world metres."""
    u_f = _require_finite_float("u", u, lo=0.0, hi=1.0)
    v_f = _require_finite_float("v", v, lo=0.0, hi=1.0)
    center = _validate_vec3("interlocutor_world", interlocutor_world, lo=-MAX_WORLD_COORD_M, hi=MAX_WORLD_COORD_M)
    hw = _require_finite_float("half_width_m", half_width_m, min_exclusive=0.0, hi=MAX_WORLD_COORD_M)
    hh = _require_finite_float("half_height_m", half_height_m, min_exclusive=0.0, hi=MAX_WORLD_COORD_M)
    pz = (
        _require_finite_float("plane_z_m", plane_z_m, lo=-MAX_WORLD_COORD_M, hi=MAX_WORLD_COORD_M)
        if plane_z_m is not None
        else center[2]
    )

    x = center[0] + (2.0 * u_f - 1.0) * hw
    y = center[1] + (1.0 - 2.0 * v_f) * hh
    return _validate_vec3("projected_world", [float(x), float(y), float(pz)], lo=-MAX_WORLD_COORD_M, hi=MAX_WORLD_COORD_M)


def _extract_plan_cues(plan: Any) -> tuple[float, float, dict[str, bool]]:
    if plan is None:
        return 0.20, 0.15, {}
    if isinstance(plan, Mapping):
        raw_arousal = plan.get("arousal", 0.30)
        raw_restraint = plan.get("restraint", 0.20)
        raw_cues = plan.get("discourse_cues") or {}
    else:
        raw_arousal = getattr(plan, "arousal", 0.30)
        raw_restraint = getattr(plan, "restraint", 0.20)
        raw_cues = getattr(plan, "discourse_cues", None) or {}
    arousal = float(np.clip(_require_finite_float("plan.arousal", raw_arousal), 0.0, 1.0))
    restraint = float(np.clip(_require_finite_float("plan.restraint", raw_restraint), 0.0, 1.0))
    cues = {str(k): bool(v) for k, v in raw_cues.items()} if isinstance(raw_cues, Mapping) else {}
    return arousal, restraint, cues


class SpatialAttentionController:
    """Thread-safe L0/L3 spatial attention controller driving coordinated eye + head + Spine2 gaze."""

    def __init__(
        self,
        *,
        head_pos_world_m: Sequence[float] = DEFAULT_HEAD_WORLD_M,
        interlocutor_world_m: Sequence[float] = DEFAULT_INTERLOCUTOR_WORLD_M,
        head_lag_s: float = HEAD_LAG_S,
        tau_head_on_s: float = TAU_HEAD_ON_S,
        tau_head_return_s: float = TAU_HEAD_RETURN_S,
        express_saccade_onset_s: float = EXPRESS_SACCADE_ONSET_S,
        spine2_follow_frac: float = SPINE2_FOLLOW_FRAC,
    ) -> None:
        self._lock = threading.RLock()
        self.head_pos_world_m: list[float] = _validate_vec3(
            "head_pos_world_m", head_pos_world_m, lo=-MAX_WORLD_COORD_M, hi=MAX_WORLD_COORD_M
        )
        self.interlocutor_world_m: list[float] = _validate_vec3(
            "interlocutor_world_m", interlocutor_world_m, lo=-MAX_WORLD_COORD_M, hi=MAX_WORLD_COORD_M
        )
        self.head_lag_s: float = _require_finite_float("head_lag_s", head_lag_s, lo=0.0)
        self.tau_head_on_s: float = _require_finite_float("tau_head_on_s", tau_head_on_s, min_exclusive=0.0)
        self.tau_head_return_s: float = _require_finite_float("tau_head_return_s", tau_head_return_s, min_exclusive=0.0)
        self.express_saccade_onset_s: float = _require_finite_float(
            "express_saccade_onset_s", express_saccade_onset_s, lo=0.0
        )
        self.spine2_follow_frac: float = _require_finite_float("spine2_follow_frac", spine2_follow_frac, lo=0.0, hi=1.0)

        neutral_head, neutral_spine2 = _load_neutral_joint_quats()
        self._neutral_head_quat: np.ndarray = neutral_head
        self._neutral_spine2_quat: np.ndarray = neutral_spine2
        self._current_head_world_quat: np.ndarray = neutral_head.copy()

        self._target_world: list[float] = list(self.interlocutor_world_m)
        self._salience: float = 0.5
        self._label: str = "interlocutor"
        self._duration_s: float | None = None
        self._expires_at: float | None = None
        self._remaining_s: float | None = None
        self._set_wall_time: float = time.perf_counter()
        self._explicit_clock: bool = False
        self._mode: str = "interlocutor"
        self._stage: str = "listening"
        self._plan: Any = None
        self._arousal: float = 0.20
        self._restraint: float = 0.15
        self._discourse_cues: dict[str, bool] = {}

        self._head_yaw_goal: float = 0.0
        self._head_pitch_goal: float = 0.0
        self._head_yaw_cur: float = 0.0
        self._head_pitch_cur: float = 0.0
        self._head_turn_ready_at: float = 0.0
        self._head_lag_remaining_s: float = 0.0
        self._express_saccade_pending: bool = False

    def current_head_world_quat(self) -> list[float]:
        with self._lock:
            return [float(x) for x in self._current_head_world_quat]

    def set_attention(
        self,
        target: Sequence[float],
        *,
        space: str = "world",
        salience: float = 0.8,
        duration_s: float = 4.0,
        label: str | None = "target",
        now: float | None = None,
    ) -> dict[str, Any]:
        # Validate all inputs strictly BEFORE acquiring lock or mutating any state.
        if not isinstance(space, str) or space not in VALID_SPACES:
            raise ValueError(f"Unsupported attention space {space!r}; expected one of {sorted(VALID_SPACES)}")
        coord_limit = MAX_WORLD_COORD_M if space == "world" else MAX_HEAD_MM_COORD
        vec = _validate_vec3("target", target, lo=-coord_limit, hi=coord_limit)
        sal_val = _require_finite_float("salience", salience, lo=0.0, hi=1.0)
        dur_val = _require_finite_float("duration_s", duration_s, min_exclusive=0.0)
        if label is None:
            clean_label = "target"
        elif isinstance(label, str):
            clean_label = label.strip()[:128] or "target"
        else:
            raise TypeError("label must be a string or None")
        explicit_now = _require_finite_float("now", now) if now is not None else None

        with self._lock:
            wall_now = time.perf_counter()
            ref_now = explicit_now if explicit_now is not None else wall_now
            if not math.isfinite(ref_now + float(dur_val)):
                raise ValueError("duration_s produces non-finite expiration timestamp")

            if space == "head_mm":
                world = head_mm_to_world_m(vec, self.head_pos_world_m, self._current_head_world_quat)
                _validate_vec3("target_world", world, lo=-MAX_WORLD_COORD_M, hi=MAX_WORLD_COORD_M)
            else:
                world = [float(vec[0]), float(vec[1]), float(vec[2])]

            dx = world[0] - self.head_pos_world_m[0]
            dy = world[1] - self.head_pos_world_m[1]
            dz = world[2] - self.head_pos_world_m[2]
            dist = math.hypot(dx, dy, dz)

            if dist < 1e-6:
                raw_yaw = 0.0
                raw_pitch = 0.0
                ecc_deg = 0.0
            else:
                raw_yaw = math.atan2(dx, dz)
                raw_pitch = math.atan2(dy, math.hypot(dx, dz))
                cos_ecc = max(-1.0, min(1.0, dz / dist))
                ecc_deg = math.degrees(math.acos(cos_ecc))

            thresh_deg = ECCENTRICITY_LOW_DEG if sal_val >= SALIENCE_HIGH_THRESHOLD else ECCENTRICITY_DEFAULT_DEG
            max_yaw_rad = math.radians(HEAD_MAX_YAW_DEG)
            max_pitch_rad = math.radians(HEAD_MAX_PITCH_DEG)

            if ecc_deg <= thresh_deg:
                head_yaw_goal = 0.0
                head_pitch_goal = 0.0
                mode = "eye_only"
            else:
                head_yaw_goal = float(np.clip(HEAD_YAW_FRAC * raw_yaw, -max_yaw_rad, max_yaw_rad))
                head_pitch_goal = float(np.clip(HEAD_YAW_FRAC * raw_pitch, -max_pitch_rad, max_pitch_rad))
                mode = "eye_head"

            head_shift = math.hypot(head_yaw_goal - self._head_yaw_cur, head_pitch_goal - self._head_pitch_cur)
            apply_lag = mode == "eye_head" and head_shift > math.radians(1.0)

            self._target_world = [float(world[0]), float(world[1]), float(world[2])]
            self._salience = float(sal_val)
            self._label = clean_label
            self._duration_s = float(dur_val)
            self._expires_at = ref_now + float(dur_val)
            self._remaining_s = float(dur_val)
            self._set_wall_time = wall_now
            self._explicit_clock = explicit_now is not None
            self._mode = mode
            self._head_yaw_goal = head_yaw_goal
            self._head_pitch_goal = head_pitch_goal
            if apply_lag:
                self._head_turn_ready_at = ref_now + self.head_lag_s
                self._head_lag_remaining_s = self.head_lag_s
            else:
                self._head_turn_ready_at = ref_now
                self._head_lag_remaining_s = 0.0
            self._express_saccade_pending = True

            return {
                "accepted": True,
                "target_world": list(self._target_world),
                "head_yaw_deg": round(math.degrees(head_yaw_goal), 3),
                "head_pitch_deg": round(math.degrees(head_pitch_goal), 3),
                "mode": mode,
                "label": clean_label,
                "salience": float(sal_val),
                "duration_s": float(dur_val),
            }

    def set_attention_uv(
        self,
        u: float,
        v: float,
        *,
        salience: float = 0.85,
        duration_s: float = 3.5,
        label: str | None = "screen_click",
        half_width_m: float = 0.75,
        half_height_m: float = 0.45,
        plane_z_m: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        world = project_screen_uv(
            u,
            v,
            interlocutor_world=self.interlocutor_world_m,
            half_width_m=half_width_m,
            half_height_m=half_height_m,
            plane_z_m=plane_z_m,
        )
        return self.set_attention(
            world,
            space="world",
            salience=salience,
            duration_s=duration_s,
            label=label,
            now=now,
        )

    def _preempt_to_interlocutor(self) -> None:
        self._target_world = list(self.interlocutor_world_m)
        self._label = "interlocutor"
        self._duration_s = None
        self._expires_at = None
        self._remaining_s = None
        self._head_yaw_goal = 0.0
        self._head_pitch_goal = 0.0
        self._head_lag_remaining_s = 0.0
        self._mode = "preempted"
        self._express_saccade_pending = True

    def on_stage_change(
        self,
        stage: str,
        plan: Any = None,
        now: float | None = None,
    ) -> None:
        if not isinstance(stage, str) or stage not in VALID_STAGES:
            raise ValueError(f"Unsupported dialogue stage {stage!r}; expected one of {sorted(VALID_STAGES)}")
        if now is not None:
            _require_finite_float("now", now)

        with self._lock:
            self._stage = stage
            self._plan = plan
            arousal, restraint, cues = _extract_plan_cues(plan)
            self._arousal = arousal
            self._restraint = restraint
            self._discourse_cues = cues

            if stage in ("pre_speech", "speaking", "post_speech"):
                if (
                    self._mode in ("eye_only", "eye_head", "returning")
                    or abs(self._head_yaw_goal) > 1e-6
                    or abs(self._head_pitch_goal) > 1e-6
                    or any(abs(a - b) > 1e-4 for a, b in zip(self._target_world, self.interlocutor_world_m))
                ):
                    self._preempt_to_interlocutor()
            elif stage == "listening" and self._mode == "preempted":
                if abs(self._head_yaw_cur) < 1e-5 and abs(self._head_pitch_cur) < 1e-5:
                    self._mode = "interlocutor"
                else:
                    self._mode = "returning"

    def reset_head_offsets(self) -> None:
        with self._lock:
            self._head_yaw_cur = 0.0
            self._head_pitch_cur = 0.0
            self._head_yaw_goal = 0.0
            self._head_pitch_goal = 0.0
            self._head_lag_remaining_s = 0.0
            self._current_head_world_quat = self._neutral_head_quat.copy()

    def portrait_partner(self):
        if (tuple(self.interlocutor_world_m) == DEFAULT_INTERLOCUTOR_WORLD_M
                and tuple(self.head_pos_world_m) == DEFAULT_HEAD_WORLD_M):
            return PORTRAIT_INTERLOCUTOR_M
        return self.interlocutor_world_m

    def step(
        self,
        dt: float,
        *,
        stage: str | None = None,
        plan: Any = None,
        head_base_quat_xyzw: Sequence[float] | np.ndarray | None = None,
        spine2_base_quat_xyzw: Sequence[float] | np.ndarray | None = None,
        ocular: BinocularOcularSystem | None = None,
        jaw_open: float = 0.0,
        arousal: float | None = None,
        restraint: float | None = None,
        discourse_cues: Mapping[str, bool] | None = None,
        now: float | None = None,
        speech_time_s: float | None = None,
        speech_active: bool | None = None,
        reaction: Sequence[float] | None = None,
        pupil_delta_mm: float = 0.,
        blink_inhibit: float = 0.,
        blink_rebound: float = 0.,
        portrait_dialogue: bool = False,
    ) -> dict[str, Any]:
        dt_f = _require_finite_float("dt", dt, lo=0.0)
        step_dt = 0.0 if dt_f == 0.0 else float(np.clip(dt_f, 1e-4, 0.25))
        now_val = _require_finite_float("now", now) if now is not None else None
        jaw_val = _require_finite_float("jaw_open", jaw_open, lo=0.0, hi=1.0)
        arousal_val = _require_finite_float("arousal", arousal) if arousal is not None else None
        restraint_val = _require_finite_float("restraint", restraint) if restraint is not None else None

        with self._lock:
            if stage is not None and (
                stage != self._stage
                or plan is not None
                or (stage in ("pre_speech", "speaking", "post_speech") and self._mode in ("eye_only", "eye_head"))
            ):
                self.on_stage_change(stage, plan=plan, now=now_val)

            # 1. Check attention duration expiry
            use_wall = now_val is not None and (self._explicit_clock or now_val >= self._set_wall_time - 1.0)
            if self._expires_at is not None or self._remaining_s is not None:
                if self._remaining_s is not None and step_dt > 0.0:
                    self._remaining_s -= step_dt
                if use_wall and self._expires_at is not None:
                    assert now_val is not None
                    expired = now_val >= self._expires_at
                else:
                    expired = self._remaining_s is not None and self._remaining_s <= 1e-9

                if expired:
                    self._target_world = list(self.interlocutor_world_m)
                    self._label = "interlocutor"
                    self._duration_s = None
                    self._expires_at = None
                    self._remaining_s = None
                    self._explicit_clock = False
                    self._head_yaw_goal = 0.0
                    self._head_pitch_goal = 0.0
                    self._head_lag_remaining_s = 0.0
                    # A short command may expire before its delayed head turn.
                    # Cancel the wall-clock deadline as well as the dt timer.
                    self._head_turn_ready_at = 0.0
                    self._mode = "returning"
                    self._express_saccade_pending = True

            # 2. Advance head lag & smooth head yaw/pitch coordination
            if step_dt > 0.0:
                self._head_lag_remaining_s = max(0.0, self._head_lag_remaining_s - step_dt)
            head_ready = (
                (now_val >= self._head_turn_ready_at)
                if use_wall and now_val is not None
                else (self._head_lag_remaining_s <= 1e-9)
            )

            if head_ready and step_dt > 0.0:
                returning_home = abs(self._head_yaw_goal) < 1e-6 and abs(self._head_pitch_goal) < 1e-6
                if returning_home:
                    tau = TAU_HEAD_PREEMPT_S if self._mode == "preempted" else self.tau_head_return_s
                else:
                    tau = self.tau_head_on_s
                alpha = 1.0 - math.exp(-step_dt / max(tau, 1e-4))
                self._head_yaw_cur += (self._head_yaw_goal - self._head_yaw_cur) * alpha
                self._head_pitch_cur += (self._head_pitch_goal - self._head_pitch_cur) * alpha
                if returning_home:
                    if abs(self._head_yaw_cur) < 1e-5:
                        self._head_yaw_cur = 0.0
                    if abs(self._head_pitch_cur) < 1e-5:
                        self._head_pitch_cur = 0.0
                    if self._mode == "returning" and self._head_yaw_cur == 0.0 and self._head_pitch_cur == 0.0:
                        self._mode = "interlocutor"

            # 3. Compose Head & Spine2 quaternions + VOR-accurate effective world head orientation
            head_base = (
                np.asarray(head_base_quat_xyzw, dtype=np.float64).reshape(4)
                if head_base_quat_xyzw is not None
                else self._neutral_head_quat
            )
            spine2_base = (
                np.asarray(spine2_base_quat_xyzw, dtype=np.float64).reshape(4)
                if spine2_base_quat_xyzw is not None
                else self._neutral_spine2_quat
            )

            spine2_yaw = float(
                np.clip(
                    self.spine2_follow_frac * self._head_yaw_cur,
                    -math.radians(SPINE2_MAX_YAW_DEG),
                    math.radians(SPINE2_MAX_YAW_DEG),
                )
            )
            spine2_pitch = float(
                np.clip(
                    self.spine2_follow_frac * self._head_pitch_cur,
                    -math.radians(SPINE2_MAX_PITCH_DEG),
                    math.radians(SPINE2_MAX_PITCH_DEG),
                )
            )

            head_rv = [-self._head_pitch_cur, self._head_yaw_cur, 0.0]
            spine2_rv = [-spine2_pitch, spine2_yaw, 0.0]
            head_quat = _compose_joint_rotvec(head_base, head_rv)
            spine2_quat = _compose_joint_rotvec(spine2_base, spine2_rv)

            r_spine2_delta = Rotation.from_rotvec(np.asarray(spine2_rv, dtype=np.float64))
            r_head_out = Rotation.from_quat(np.asarray(head_quat, dtype=np.float64))
            q_head_world = (r_spine2_delta * r_head_out).as_quat()
            q_norm = float(np.linalg.norm(q_head_world))
            if q_norm > 1e-8:
                q_head_world = q_head_world / q_norm
            self._current_head_world_quat = q_head_world.copy()

            # 4. Step BinocularOcularSystem with express saccade cap (<= 15 ms) and VOR compensation
            oc_state: dict[str, Any] | None = None
            if ocular is not None:
                eff_arousal = float(np.clip(arousal_val, 0.0, 1.0)) if arousal_val is not None else self._arousal
                eff_restraint = float(np.clip(restraint_val, 0.0, 1.0)) if restraint_val is not None else self._restraint
                eff_cues = dict(discourse_cues) if discourse_cues is not None else self._discourse_cues
                active_plan = plan if plan is not None else self._plan
                if isinstance(active_plan, Mapping):
                    speech_affect, gaze_seed = active_plan.get("affect"), active_plan.get("gaze_seed", 23)
                    blink_scale = active_plan.get("speech_blink_scale", 1.)
                else:
                    speech_affect = getattr(active_plan, "affect", None)
                    gaze_seed = getattr(active_plan, "gaze_seed", 23)
                    blink_scale = getattr(active_plan, "speech_blink_scale", 1.)

                was_in_flight = ocular.left.flight is not None or ocular.right.flight is not None
                if self._express_saccade_pending:
                    for eye in (ocular.left, ocular.right):
                        if eye.flight is None:
                            eye.fire_at = min(eye.fire_at, eye.t + self.express_saccade_onset_s)

                partner = portrait_dialogue and self._mode in ("interlocutor", "preempted")
                oc_state = ocular.step_stage(
                    step_dt,
                    stage=self._stage,
                    target_world_m=self.portrait_partner() if partner else self._target_world,
                    head_pos_world_m=self.head_pos_world_m,
                    head_quat_xyzw=q_head_world,
                    arousal=eff_arousal,
                    restraint=eff_restraint,
                    discourse_cues=eff_cues,
                    affect=speech_affect,
                    gaze_seed=gaze_seed,
                    speech_time_s=speech_time_s,
                    speech_active=speech_active,
                    reaction=reaction,
                    speech_blink_scale=blink_scale,
                    pupil_delta_mm=pupil_delta_mm,
                    blink_inhibit=blink_inhibit,
                    blink_rebound=blink_rebound,
                    jaw_open=jaw_val,
                )

                if self._express_saccade_pending:
                    now_in_flight = ocular.left.flight is not None or ocular.right.flight is not None
                    for eye in (ocular.left, ocular.right):
                        if eye.flight is None and math.isfinite(eye.fire_at):
                            eye.fire_at = min(eye.fire_at, eye.t + self.express_saccade_onset_s)
                    both_non_latency = ocular.left.mode != "latency" and ocular.right.mode != "latency"
                    if (not was_in_flight and (now_in_flight or both_non_latency)) or (
                        was_in_flight and not now_in_flight and both_non_latency
                    ):
                        self._express_saccade_pending = False

            return {
                "head_quat_xyzw": head_quat,
                "spine2_quat_xyzw": spine2_quat,
                "head_world_quat_xyzw": [float(x) for x in q_head_world],
                "head_yaw_deg": round(math.degrees(self._head_yaw_cur), 3),
                "head_pitch_deg": round(math.degrees(self._head_pitch_cur), 3),
                "spine2_yaw_deg": round(math.degrees(spine2_yaw), 3),
                "spine2_pitch_deg": round(math.degrees(spine2_pitch), 3),
                "target_world": list(self._target_world),
                "mode": self._mode,
                "stage": self._stage,
                "ocular": oc_state,
            }

    def get_state(self, now: float | None = None) -> dict[str, Any]:
        now_val = _require_finite_float("now", now) if now is not None else None
        with self._lock:
            expires_in_s: float | None = None
            if self._remaining_s is not None:
                use_wall = now_val is not None and (self._explicit_clock or now_val >= self._set_wall_time - 1.0)
                if use_wall and self._expires_at is not None:
                    assert now_val is not None
                    expires_in_s = max(0.0, round(self._expires_at - now_val, 4))
                else:
                    expires_in_s = max(0.0, round(self._remaining_s, 4))
            return {
                "target_world": list(self._target_world),
                "interlocutor_world": list(self.interlocutor_world_m),
                "head_pos_world": list(self.head_pos_world_m),
                "salience": float(self._salience),
                "label": self._label,
                "mode": self._mode,
                "stage": self._stage,
                "head_yaw_deg": round(math.degrees(self._head_yaw_cur), 3),
                "head_pitch_deg": round(math.degrees(self._head_pitch_cur), 3),
                "head_yaw_goal_deg": round(math.degrees(self._head_yaw_goal), 3),
                "head_pitch_goal_deg": round(math.degrees(self._head_pitch_goal), 3),
                "spine2_yaw_deg": round(math.degrees(self.spine2_follow_frac * self._head_yaw_cur), 3),
                "spine2_pitch_deg": round(math.degrees(self.spine2_follow_frac * self._head_pitch_cur), 3),
                "expires_in_s": expires_in_s,
            }

    def attach_to_broadcaster(self, broadcaster: Any) -> SpatialAttentionController:
        """Attach this controller to a BioFrameBroadcaster without altering runtime/bioframe_stream.py."""
        if getattr(broadcaster, "_attention_controller", None) is self:
            return self

        orig_start_utterance = broadcaster.start_utterance
        orig_interrupt = broadcaster.interrupt
        orig_step_frame = broadcaster.step_frame
        use_internal_base_step = (
            hasattr(broadcaster, "_step_frame_impl")
            and getattr(orig_step_frame, "__func__", None) is getattr(type(broadcaster), "step_frame", None)
        )

        def _sync_broadcaster_fields() -> None:
            broadcaster._attention_world = list(self._target_world)
            broadcaster._attention_salience = float(self._salience)
            broadcaster._attention_label = str(self._label)
            broadcaster._attention_expires_at = self._expires_at
            broadcaster._head_yaw_offset = float(self._head_yaw_cur)
            broadcaster._head_pitch_offset = float(-self._head_pitch_cur)

        def _noop_step_stage(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "gaze_target_mm": [0.0, 0.0, 920.0],
                "gaze_target_world": list(self.interlocutor_world_m),
                "left_eye_dir": [0.0, 0.0, 1.0],
                "right_eye_dir": [0.0, 0.0, 1.0],
                "pupil_mm": 3.5,
                "upper_lid_l": 0.0,
                "upper_lid_r": 0.0,
                "lower_lid_l": 0.0,
                "lower_lid_r": 0.0,
                "blink_pulse": 0.0,
                "tear_film": 0.82,
                "meniscus_wetness": 0.5,
            }

        def wrapped_set_attention(
            target: Sequence[float],
            *,
            space: str = "world",
            salience: float = 0.8,
            duration_s: float = 4.0,
            label: str | None = "target",
        ) -> dict[str, Any]:
            with broadcaster._lock:
                res = self.set_attention(
                    target,
                    space=space,
                    salience=salience,
                    duration_s=duration_s,
                    label=label,
                )
                _sync_broadcaster_fields()
                return res

        @wraps(orig_start_utterance)
        def wrapped_start_utterance(*args, **kwargs) -> str:
            # Keep validation and all performance options on the original bound method.
            with broadcaster._lock:
                utt_id = orig_start_utterance(*args, **kwargs)
                if broadcaster._utterance_id != utt_id:
                    return utt_id
                self.on_stage_change("pre_speech", plan=broadcaster._plan)
                _sync_broadcaster_fields()
                return utt_id

        def wrapped_interrupt(utterance_id: str | None = None) -> None:
            with broadcaster._lock:
                prev_utt = broadcaster._utterance_id
                orig_interrupt(utterance_id)
                if utterance_id is None or prev_utt == utterance_id:
                    self.reset_head_offsets()
                    self.on_stage_change("listening", plan=None)
                _sync_broadcaster_fields()

        def wrapped_step_frame(dt: float | None = None, *, timestamp_now: float | None = None) -> Any:
            raw_dt = _require_finite_float("dt", dt, lo=0.0) if dt is not None else (1.0 / float(broadcaster.fps))
            now_val = _require_finite_float("timestamp_now", timestamp_now) if timestamp_now is not None else None
            with broadcaster._lock:
                step_dt = float(np.clip(raw_dt, 1e-4, 0.25))

                try:
                    if use_internal_base_step:
                        frame = broadcaster._step_frame_impl(dt, timestamp_now=timestamp_now, apply_attention=False)
                    else:
                        # Isolate pure base posture & L0/ANS/speech/breathing inside custom orig_step_frame
                        broadcaster._attention_world = [
                            self.head_pos_world_m[0],
                            self.head_pos_world_m[1],
                            self.head_pos_world_m[2] + 1.0,
                        ]
                        broadcaster._attention_expires_at = None
                        broadcaster._head_yaw_offset = 0.0
                        broadcaster._head_pitch_offset = 0.0

                        orig_ocular_step_stage = broadcaster.ocular.step_stage
                        broadcaster.ocular.step_stage = _noop_step_stage
                        try:
                            frame = orig_step_frame(dt, timestamp_now=timestamp_now)
                        finally:
                            broadcaster.ocular.step_stage = orig_ocular_step_stage

                    gate, pupil, inhibit, rebound = getattr(broadcaster, '_frame_autonomic', (0., 0., 0., 0.))
                    dialogue = getattr(getattr(broadcaster, "_turns", None), "dialogue", None)
                    step_res = self.step(
                        step_dt,
                        portrait_dialogue=bool(dialogue and dialogue.contextual),
                        stage=frame.clock.stage,
                        plan=broadcaster._plan,
                        head_base_quat_xyzw=frame.l1_body["Head"],
                        spine2_base_quat_xyzw=frame.l1_body["Spine2"],
                        ocular=broadcaster.ocular,
                        jaw_open=float(frame.l2_face[_JAW_OPEN_IDX]),
                        speech_time_s=(getattr(broadcaster, '_pre_gaze_cursor', None)
                                       if frame.clock.stage == 'pre_speech' else frame.clock.audio_time_s),
                        speech_active=getattr(broadcaster, '_gaze_speech_active', None),
                        reaction=getattr(broadcaster, '_expression_reaction', None),
                        pupil_delta_mm=pupil,
                        blink_inhibit=inhibit,
                        blink_rebound=rebound,
                        arousal=frame.l0_affect.arousal,
                        restraint=frame.l0_affect.restraint,
                        now=now_val,
                    )

                    frame.l1_body["Head"] = step_res["head_quat_xyzw"]
                    frame.l1_body["Spine2"] = step_res["spine2_quat_xyzw"]
                    oc = step_res["ocular"]
                    if oc is not None:
                        frame.l3_organs.gaze_target_mm = oc["gaze_target_mm"]
                        frame.l3_organs.gaze_target_world = oc["gaze_target_world"]
                        frame.l3_organs.left_eye_dir = oc["left_eye_dir"]
                        frame.l3_organs.right_eye_dir = oc["right_eye_dir"]
                        frame.l3_organs.pupil_mm = oc["pupil_mm"]
                        frame.l3_organs.upper_lid_l = oc["upper_lid_l"]
                        frame.l3_organs.upper_lid_r = oc["upper_lid_r"]
                        frame.l3_organs.lower_lid_l = oc["lower_lid_l"]
                        frame.l3_organs.lower_lid_r = oc["lower_lid_r"]
                        frame.l3_organs.blink_pulse = oc["blink_pulse"]
                        frame.l3_organs.tear_film = oc["tear_film"]
                        tear_sec = float(getattr(broadcaster.affect_engine, "tear_secretion", 0.2))
                        frame.l0_affect.tear_wetness = float(
                            np.clip(0.55 * tear_sec + 0.45 * oc["meniscus_wetness"] + 0.08 * gate, 0.0, 1.0)
                        )

                    return frame
                finally:
                    _sync_broadcaster_fields()

        with broadcaster._lock:
            _sync_broadcaster_fields()
            broadcaster.set_attention = wrapped_set_attention
            broadcaster.start_utterance = wrapped_start_utterance
            broadcaster.interrupt = wrapped_interrupt
            broadcaster.step_frame = wrapped_step_frame
            broadcaster._attention_controller = self
        return self


def get_attention_controller() -> SpatialAttentionController:
    global _DEFAULT_CONTROLLER
    with _CONTROLLER_LOCK:
        if _DEFAULT_CONTROLLER is None:
            _DEFAULT_CONTROLLER = SpatialAttentionController()
        return _DEFAULT_CONTROLLER


def set_attention_controller(controller: SpatialAttentionController) -> SpatialAttentionController:
    global _DEFAULT_CONTROLLER
    if not isinstance(controller, SpatialAttentionController):
        raise TypeError("controller must be a SpatialAttentionController instance")
    with _CONTROLLER_LOCK:
        _DEFAULT_CONTROLLER = controller
        return _DEFAULT_CONTROLLER


def attach_to_broadcaster(
    broadcaster: Any,
    controller: SpatialAttentionController | None = None,
) -> SpatialAttentionController:
    ctrl = controller if controller is not None else get_attention_controller()
    return ctrl.attach_to_broadcaster(broadcaster)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed")


router = APIRouter(prefix="/api")


@router.get("/attention")
def api_get_attention() -> dict[str, Any]:
    return get_attention_controller().get_state()


@router.post("/attention")
async def api_post_attention(request: Request) -> dict[str, Any]:
    raw_bytes = await request.body()
    if not raw_bytes or not raw_bytes.strip():
        raise HTTPException(status_code=422, detail="Request body must be a JSON object")
    try:
        raw_text = raw_bytes.decode("utf-8")
        payload = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Malformed JSON body: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Attention payload must be a JSON object")

    if "target" in payload and "uv" in payload:
        raise HTTPException(
            status_code=422,
            detail="Ambiguous attention payload: specify either 'target' or 'uv', not both",
        )

    if "space" in payload:
        space = payload["space"]
        if not isinstance(space, str) or space not in VALID_SPACES:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported attention space {space!r}; expected one of {sorted(VALID_SPACES)}",
            )
    else:
        space = "world"

    salience = payload.get("salience", 0.8)
    duration_s = payload.get("duration_s", 4.0)
    label = payload.get("label", "target")

    ctrl = get_attention_controller()
    try:
        if "target" in payload:
            return ctrl.set_attention(
                payload["target"],
                space=space,
                salience=salience,
                duration_s=duration_s,
                label=label,
            )
        if "uv" in payload:
            if "space" in payload and space != "world":
                raise ValueError("Screen UV input is incompatible with non-world space")
            uv = payload["uv"]
            if isinstance(uv, (str, bytes, bytearray, Mapping)) or not isinstance(uv, Sequence) or len(uv) != 2:
                raise ValueError("uv must be a 2-element [u, v] sequence")
            uv_label = payload.get("label", "screen_click")
            uv_salience = payload.get("salience", 0.85)
            uv_duration = payload.get("duration_s", 3.5)
            return ctrl.set_attention_uv(
                uv[0],
                uv[1],
                salience=uv_salience,
                duration_s=uv_duration,
                label=uv_label,
            )
        raise KeyError("target")
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
