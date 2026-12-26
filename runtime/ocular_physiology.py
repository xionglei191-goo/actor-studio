"""Autonomic ocular physiology engine (240 Hz sub-stepped 1:1 port of web/ocular/physiology.js)
plus binocular coordination, asymmetric upper/lower eyelid curves, and L0 4-stage dialogue coupling.

Coordinate convention: head-local millimetres, +Z forward, +Y up, +X character-left.
Positive yaw looks toward +X (character left), positive pitch looks up. Time is in seconds.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from runtime.speaking_gaze import SpeakingGaze
from scipy.spatial.transform import Rotation

RAD = math.pi / 180.0
DEG = 180.0 / math.pi
HZ = 240
H = 1.0 / HZ
MAX_STEP_DT = 30.0  # Ceiling per step() call (<= 7200 substeps at 240 Hz) to prevent CPU hang
MASK32 = 0xFFFFFFFF
FORWARD = (0.0, 0.0, 1.0)
ORIGIN = (0.0, 0.0, 0.0)
COGNITIVE_STATES = frozenset(
    {"neutral", "listening", "thinking", "speaking", "emphasizing", "yielding"}
)

# Calibrated v8 East Asian head-local eye centres in mm (assets/private/ten24-head/runtime/v8/eye-audit.json)
EYE_CENTERS_MM: dict[str, tuple[float, float, float]] = {
    "L": (29.083910755180106, 0.2072657785377885, 0.10480607646499607),
    "R": (-28.78909809161825, 1.2172812776808541, -0.10019302237681416),
}
DEFAULT_HEAD_WORLD_M = (0.0, 1.407577, 0.12512)
DEFAULT_GAZE_TARGET_WORLD_M = (0.0, 1.407577, 1.04512)

_UNSET = object()


def partner_feature_world(center, head, feature_mm):
    """One level face plane for both directions of a conversation."""
    dx, dz = center[0] - head[0], center[2] - head[2]
    horizontal = math.hypot(dx, dz)
    right_x, right_z = (dz/horizontal, -dx/horizontal) if horizontal > 1e-8 else (1., 0.)
    x, y = feature_mm
    return [center[0] + .001*x*right_x, center[1] + .001*y, center[2] + .001*x*right_z]


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else min(x, hi)


def _finite(x: Any, fallback: float) -> float:
    if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)):
        return float(x)
    return float(fallback)


def _approach(value: float, goal: float, tau: float) -> float:
    return value + (goal - value) * (-math.expm1(-H / tau))


def _ease(t: float) -> float:
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _smooth01(t: float) -> float:
    u = _clamp(t, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _is_vector3(p: Any) -> bool:
    if p is None:
        return False
    try:
        if len(p) < 3:
            return False
        return all(
            isinstance(p[i], (int, float, np.floating, np.integer))
            and not isinstance(p[i], bool)
            and math.isfinite(float(p[i]))
            for i in range(3)
        )
    except TypeError:
        return False


def _imul32(a: int, b: int) -> int:
    return ((a & MASK32) * (b & MASK32)) & MASK32


class Mulberry32:
    """Bit-exact Python port of web/ocular/physiology.js:65-73 PRNG stream."""

    def __init__(self, seed: int, stream: int) -> None:
        s_init = int(seed) & MASK32
        self.s = (s_init ^ _imul32(int(stream) + 1, 0x9E3779B9)) & MASK32

    def __call__(self) -> float:
        self.s = (self.s + 0x6D2B79F5) & MASK32
        x = _imul32(self.s ^ (self.s >> 15), self.s | 1)
        x = (x ^ ((x + _imul32(x ^ (x >> 7), x | 61)) & MASK32)) & MASK32
        return ((x ^ (x >> 14)) & MASK32) / 4294967296.0


def aim_direction(yaw: float, pitch: float) -> list[float]:
    cp = math.cos(pitch)
    return [math.sin(yaw) * cp, math.sin(pitch), math.cos(yaw) * cp]


def transform_target_to_head(
    point: Sequence[float],
    inverse_head: Sequence[float],
    millimetres_per_unit: float = 1.0,
) -> list[float]:
    """Port of transformTargetToHead using a column-major 4x4 inverse head matrix."""
    if not _is_vector3(point) or inverse_head is None or len(inverse_head) != 16:
        raise TypeError("Expected a point and a column-major inverse head matrix")
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    m = [float(v) for v in inverse_head]
    w = m[3] * x + m[7] * y + m[11] * z + m[15]
    if not math.isfinite(w) or abs(w) < 1e-12:
        raise ValueError("Head transform produced an invalid point")
    scale = float(millimetres_per_unit) / w
    return [
        (m[0] * x + m[4] * y + m[8] * z + m[12]) * scale,
        (m[1] * x + m[5] * y + m[9] * z + m[13]) * scale,
        (m[2] * x + m[6] * y + m[10] * z + m[14]) * scale,
    ]


def solve_eye_aim(
    target: Sequence[float] | None,
    eye_center: Sequence[float] = ORIGIN,
    limits: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    if not _is_vector3(target) or not _is_vector3(eye_center):
        return {
            "yaw": 0.0,
            "pitch": 0.0,
            "direction": list(FORWARD),
            "reachable": False,
            "distance": 0.0,
        }
    assert target is not None
    lim = limits or {}
    x = float(target[0]) - float(eye_center[0])
    y = float(target[1]) - float(eye_center[1])
    z = float(target[2]) - float(eye_center[2])
    distance = math.hypot(x, y, z)
    if distance < 1e-8:
        return {
            "yaw": 0.0,
            "pitch": 0.0,
            "direction": list(FORWARD),
            "reachable": False,
            "distance": distance,
        }
    raw_yaw = math.atan2(x, z)
    raw_pitch = math.atan2(y, math.hypot(x, z))
    max_yaw = float(lim.get("max_yaw", lim.get("maxYaw", 48.0 * RAD)))
    min_pitch = float(lim.get("min_pitch", lim.get("minPitch", -42.0 * RAD)))
    max_pitch = float(lim.get("max_pitch", lim.get("maxPitch", 34.0 * RAD)))
    yaw = _clamp(raw_yaw, -max_yaw, max_yaw)
    pitch = _clamp(raw_pitch, min_pitch, max_pitch)
    return {
        "yaw": yaw,
        "pitch": pitch,
        "direction": aim_direction(yaw, pitch),
        "reachable": (yaw == raw_yaw) and (pitch == raw_pitch),
        "distance": distance,
    }


def solve_binocular_target(
    target: Sequence[float] | None,
    left_center: Sequence[float],
    right_center: Sequence[float],
    limits: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    left = solve_eye_aim(target, left_center, limits)
    right = solve_eye_aim(target, right_center, limits)
    alignment = sum(a * b for a, b in zip(left["direction"], right["direction"]))
    return {
        "left": left,
        "right": right,
        "vergence": math.acos(_clamp(alignment, -1.0, 1.0)),
        "reachable": bool(left["reachable"] and right["reachable"]),
    }


def light_adapted_pupil(
    luminance: float,
    age: float = 32.0,
    field_area_deg2: float = 1800.0,
    entrance_magnification: float = 1.118,
) -> float:
    """Watson & Yellott (2012) steady-state physical iris aperture in mm."""
    flux = _clamp(_finite(luminance, 35.0), 0.0001, 1e6) * _clamp(_finite(field_area_deg2, 1800.0), 1.0, 20000.0)
    scaled = math.pow(flux / 846.0, 0.41)
    reference = 7.75 - 5.75 * scaled / (scaled + 2.0)
    apparent = reference + (_clamp(_finite(age, 32.0), 18.0, 83.0) - 28.58) * (0.02132 - 0.009562 * reference)
    return apparent / _clamp(_finite(entrance_magnification, 1.118), 1.0, 1.35)


def near_vergence_miosis(distance_mm: float) -> float:
    """Near-triad accommodation/vergence miosis up to -0.35 mm inside 450 mm."""
    if not isinstance(distance_mm, (int, float)) or not math.isfinite(distance_mm):
        return 0.0
    if distance_mm <= 1e-6 or distance_mm >= 450.0:
        return 0.0
    return -0.35 * _smooth01((450.0 - float(distance_mm)) / (450.0 - 130.0))


def compute_eyelid_aperture(blink: float, pitch: float) -> tuple[float, float]:
    """Asymmetric upper/lower lid closure & pitch gaze-follow curves (web/ocular/anatomy.js:81-87)."""
    b = _clamp(float(blink), 0.0, 1.0)
    follow = _clamp(float(pitch), -0.58, 0.58)
    upper_blink = _clamp(b + 0.095 * b * (1.0 - b), 0.0, 1.0)
    lower_blink = _clamp(b * (0.63 + 0.37 * b), 0.0, 1.0)
    upper_lid = _clamp(upper_blink - 0.346 * follow * (1.0 - b), 0.0, 1.0)
    lower_lid = _clamp(lower_blink + 0.115 * follow * (1.0 - b), 0.0, 1.0)
    return upper_lid, lower_lid


def compute_blink_pulse(blink: float, blink_phase: str) -> float:
    """Tear-film wipe transient pulse in [0, 1], peaking at 1.0 when blink >= 0.92."""
    b = _clamp(float(blink), 0.0, 1.0)
    if b >= 0.92:
        return 1.0
    if b >= 0.55:
        base = _smooth01((b - 0.55) / 0.37)
        if blink_phase in ("closing", "closed", "override"):
            return base
        return 0.5 * base
    return 0.0


def _sym(rng: Mulberry32) -> float:
    return (rng() + rng() + rng() - 1.5) * 2.0


def _seconds_until_blink(rng: Mulberry32) -> float:
    return 1.05 - 0.98 * math.log(max(1e-10, (1.0 - rng()) * (1.0 - rng()) * (1.0 - rng())))


def _idle_blink_rate(age: float) -> float:
    # The product of three uniforms in _seconds_until_blink gives a shifted
    # Erlang(3) interval. Use its hazard so listening and speech can consume
    # the same random waiting budget without resampling at each boundary.
    x = max(0., (age - 1.05) / .98)
    return x*x / (.98 * (x*x + 2.*x + 2.))


def speaking_blink_rate(age: float, voiced: bool, phase_seconds: float, previous_blink: bool) -> float:
    """Instantaneous blink starts per second, given elapsed time and observed voice activity."""
    if previous_blink:
        recovery = _clamp((age - .20) / .18, 0., 1.)
        rate = recovery * (.18 + .43 * math.exp(-max(0., age - 1.15) / 3.1))
    else:
        # A newly opened performance has no preceding observed blink. Its first
        # interval is a partial interval, without a post-blink refractory period.
        rate = .18 + .35 * math.exp(-age / 2.8)
    if voiced:
        factor = 1.36 if phase_seconds < .25 else 1.
    else:
        factor = .86 if phase_seconds < .45 else .76
    # Balance acted dialogue and ordinary front-camera speech in log-rate space.
    # The camera recordings give a correction of 17.41 / 24.71; each domain has half weight.
    return .84 * rate * factor


def _speaking_blink_phases(rng: Mulberry32, partial: bool) -> tuple[float, float, float]:
    # Half-closure widths from EmotionTalk and BEAT, equal weight per corpus.
    # The quintic closing and opening curves cross half their height at t=.5.
    width = float(np.interp(rng(), (0., .05, .25, .5, .75, .9, .95, 1.),
                           (.070, .076, .096, .116, .154, .213, .265, .30)))
    share = .29 + .21 * rng()
    hold = .006 if partial else .009 + .016 * rng()
    return 2 * share * width - hold, hold, 2 * (1 - share) * width - hold


class OcularPhysiology:
    """Exact 240 Hz sub-stepped physiological eye/pupil/lid/tear-film state machine."""

    def __init__(self, **options: Any) -> None:
        raw_seed = options.get("seed", 7361)
        self.seed = (math.trunc(raw_seed) & MASK32) if isinstance(raw_seed, (int, float)) and math.isfinite(raw_seed) else 7361
        self.default_age = _finite(options.get("age"), 32.0)
        self.initial_light = max(0.0001, _finite(options.get("initial_luminance", options.get("initialLuminance")), 35.0))
        self.initial_arousal = _clamp(_finite(options.get("initial_arousal", options.get("initialArousal")), 0.0), 0.0, 1.0)
        self.min_pupil = _finite(options.get("min_pupil_diameter", options.get("minPupilDiameter")), 1.8)
        self.max_pupil = _finite(options.get("max_pupil_diameter", options.get("maxPupilDiameter")), 7.4)
        if not (self.min_pupil > 0.0 and self.max_pupil > self.min_pupil):
            raise ValueError("Invalid physical pupil diameter bounds")
        self.field_area = _finite(options.get("field_area_deg2", options.get("fieldAreaDeg2")), 1800.0)
        self.mag = _finite(options.get("entrance_magnification", options.get("entranceMagnification")), 1.118)
        self.fixation_enabled = options.get("fixation", True) is not False
        self.blinks_enabled = options.get("spontaneous_blinks", options.get("spontaneousBlinks", True)) is not False
        self.pace_dialogue = False
        self.hippus_gain = max(0.0, _finite(options.get("hippus_amplitude", options.get("hippusAmplitude")), 0.035))
        self.delay_ticks = max(1, round(_clamp(_finite(options.get("pupil_latency", options.get("pupilLatency")), 0.20), 0.04, 0.8) * HZ))
        self.arousal_delay_ticks = max(1, round(_clamp(_finite(options.get("arousal_latency", options.get("arousalLatency")), 0.32), 0.05, 1.2) * HZ))
        self.tau_constriction = _clamp(_finite(options.get("pupil_constriction_tau", options.get("pupilConstrictionTau")), 0.22), 0.05, 1.5)
        self.tau_dilation = _clamp(_finite(options.get("pupil_dilation_tau", options.get("pupilDilationTau")), 0.88), 0.15, 3.0)
        self.tau_arousal = _clamp(_finite(options.get("arousal_tau", options.get("arousalTau")), 0.65), 0.10, 3.0)
        self.arousal_gain_mm = _clamp(_finite(options.get("arousal_dilation_mm", options.get("arousalDilationMm")), 0.65), 0.0, 1.5)
        self.tear_decay_tau = _clamp(_finite(options.get("tear_film_tau", options.get("tearFilmTau")), 6.5), 1.5, 25.0)
        self.initial_yaw = _finite(options.get("initial_yaw", options.get("initialYaw")), 0.0)
        self.initial_pitch = _finite(options.get("initial_pitch", options.get("initialPitch")), 0.0)
        self.max_yaw = _finite(options.get("max_yaw", options.get("maxYaw")), 48.0 * RAD)
        self.min_pitch = _finite(options.get("min_pitch", options.get("minPitch")), -42.0 * RAD)
        self.max_pitch = _finite(options.get("max_pitch", options.get("maxPitch")), 34.0 * RAD)

        ec = options.get("eye_center", options.get("eyeCenter"))
        self.default_eye_center = [float(ec[0]), float(ec[1]), float(ec[2])] if _is_vector3(ec) else list(ORIGIN)
        cc = options.get("cyclopean_center", options.get("cyclopeanCenter"))
        self.cyclopean_center = [float(cc[0]), float(cc[1]), float(cc[2])] if _is_vector3(cc) else list(ORIGIN)
        self.limits = {
            "maxYaw": self.max_yaw,
            "minPitch": self.min_pitch,
            "maxPitch": self.max_pitch,
        }
        self.macro_threshold = 1.25 * RAD
        self.reset()

    def reset(self) -> dict[str, Any]:
        self._rng_macro = Mulberry32(self.seed, 0)
        self._rng_fix = Mulberry32(self.seed, 1)
        self._rng_blink = Mulberry32(self.seed, 2)
        self._rng_linked = Mulberry32(self.seed, 3)
        self._rng_pupil = Mulberry32(self.seed, 4)
        self._rng_cog = Mulberry32(self.seed, 5)
        self._rng_speech_blink = Mulberry32(self.seed, 6)
        self.dialogue_blink_started = False
        self._speech_shape = self._rng_blink
        self.speech_active: bool | None = None
        self.speech_blink_scale = 1.
        self.speech_phase_since = 0.
        self.speech_blink_wait = -math.log1p(-self._rng_speech_blink())

        self.t = 0.0
        self.ticks = 0
        self.accumulator = 0.0
        self.paused = False
        self.age = self.default_age
        self.light = self.delayed_light = self.initial_light
        self.light_history = [self.initial_light] * self.delay_ticks
        self.light_index = 0
        self.arousal = self.delayed_arousal = self.initial_arousal
        self.arousal_history = [self.initial_arousal] * self.arousal_delay_ticks
        self.arousal_index = 0
        self.arousal_dilation = self.arousal_gain_mm * self.initial_arousal
        self.vergence_miosis = 0.0
        self.vergence_miosis_goal = 0.0
        self.micro_pupil_delta = 0.0
        self.micro_pupil_goal = 0.0
        self.blink_inhibit = 0.0
        self.blink_rebound = 0.0
        self.rebound_armed = True

        self.ph1 = self._rng_pupil() * 2.0 * math.pi
        self.ph2 = self._rng_pupil() * 2.0 * math.pi
        self.pupil_base = _clamp(light_adapted_pupil(self.light, self.age, self.field_area, self.mag), self.min_pupil, self.max_pupil)
        self.pupil_goal = self.pupil_base
        self.pupil_composite_goal = _clamp(self.pupil_base + self.arousal_dilation, self.min_pupil, self.max_pupil)
        self.pupil = _clamp(
            self.pupil_composite_goal + self.hippus_gain * (0.67 * math.sin(self.ph1) + 0.33 * math.sin(self.ph2)),
            self.min_pupil,
            self.max_pupil,
        )
        self.pupil_manual: float | None = None
        self.prior_pupil_manual = False
        self.pupil_release = 0.0
        self.pupil_mode = "steady"

        self.eye_center = list(self.default_eye_center)
        self.target: list[float] | None = None
        self.aim = solve_eye_aim(None, self.eye_center, self.limits)
        self.shared_direction: list[float] | None = None

        self.cognitive_mode = "neutral"
        self.planned_gaze = False
        self.restraint = 0.0
        self.aversion_active = False
        self.aversion_yaw = 0.0
        self.aversion_pitch = 0.0
        self.aversion_until = 0.0
        self.next_aversion_check = 0.0

        self.base_yaw = self.yaw = self.initial_yaw
        self.base_pitch = self.pitch = self.initial_pitch
        self.speed = 0.0
        self.mode = "fixation"
        self.flight: dict[str, float] | None = None
        self.fire_at = math.inf
        self.may_saccade = 0.0
        self.saccades = 0

        self.drift_x = self.drift_y = self.drift_vx = self.drift_vy = 0.0
        self.micro_x = self.micro_y = 0.0
        self.micro: dict[str, float] | None = None
        self.micros = 0
        self.may_micro = 0.42 + self._rng_fix()

        self.natural_blink: dict[str, Any] | None = None
        self.next_blink = _seconds_until_blink(self._rng_blink)
        self.last_blink = -4.0
        self.linked_at = math.inf
        self.blink = 0.0
        self.blink_count = 0
        self.blink_release = 0.0
        self.blink_phase = "open"
        self.blink_kind = "none"
        self.blink_manual: float | None = None
        self.prior_blink_manual = False

        self.tear_film = 0.82
        self.blink_wiped = False
        self.meniscus_wetness = _clamp(0.32 + 0.48 * self.tear_film + 0.35 * self.arousal, 0.0, 1.0)
        return self.get_state()

    def _signal_target(self, point: Sequence[float] | None) -> None:
        if point is None:
            self.target = None
            self.shared_direction = None
            self.fire_at = math.inf
            self.linked_at = math.inf
            return
        if not _is_vector3(point):
            raise TypeError("Gaze target must be a finite head-local XYZ point or None")
        self.target = [float(point[0]), float(point[1]), float(point[2])]
        shared = solve_eye_aim(self.target, self.cyclopean_center)["direction"]
        if self.shared_direction is not None:
            cos_v = sum(v * sv for v, sv in zip(shared, self.shared_direction))
            angle = math.acos(_clamp(cos_v, -1.0, 1.0)) / RAD
            if self.blinks_enabled and angle > 16.0 and (self.t - self.last_blink) > 1.15 and self.linked_at == math.inf:
                chance = _clamp((angle - 14.0) / 48.0, 0.03, 0.82)
                if self._rng_linked() < chance:
                    self.linked_at = self.t + 0.095 + self._rng_linked() * 0.043
        self.shared_direction = shared

    def _advance_cognitive_gaze(self) -> None:
        if (
            not self.target
            or self.planned_gaze
            or self.cognitive_mode in ("emphasizing", "yielding", "listening")
            or (self.cognitive_mode == "neutral" and self.restraint < 0.42)
        ):
            if self.aversion_active:
                self.aversion_active = False
                self.aversion_yaw = 0.0
                self.aversion_pitch = 0.0
                self.fire_at = math.inf
            return
        wants_aversion = (
            self.cognitive_mode == "thinking"
            or self.restraint >= 0.42
            or (self.cognitive_mode == "speaking" and self.restraint >= 0.32)
        )
        if not wants_aversion:
            if self.aversion_active:
                self.aversion_active = False
                self.aversion_yaw = 0.0
                self.aversion_pitch = 0.0
                self.fire_at = math.inf
            return
        if self.aversion_active:
            if self.t >= self.aversion_until:
                self.aversion_active = False
                self.aversion_yaw = 0.0
                self.aversion_pitch = 0.0
                self.fire_at = math.inf
                self.next_aversion_check = self.t + 0.45 + 0.65 * self._rng_cog()
            return
        if self.t < self.next_aversion_check:
            return
        drive = _clamp((0.72 if self.cognitive_mode == "thinking" else 0.28) + 0.55 * self.restraint, 0.0, 1.0)
        amp_deg = 8.0 + 8.0 * _clamp(0.35 * drive + 0.65 * self._rng_cog(), 0.0, 1.0)
        side_sign = -1.0 if self._rng_cog() < 0.5 else 1.0
        if self.restraint >= 0.48:
            elev_ratio = -(0.30 + 0.28 * self._rng_cog())
        elif self._rng_cog() < 0.62:
            elev_ratio = 0.18 + 0.28 * self._rng_cog()
        else:
            elev_ratio = -(0.15 + 0.22 * self._rng_cog())
        pitch_part = amp_deg * elev_ratio * RAD
        yaw_part = side_sign * math.sqrt(max(0.0, (amp_deg * RAD) ** 2 - pitch_part * pitch_part))
        self.aversion_yaw = yaw_part
        self.aversion_pitch = pitch_part
        self.aversion_active = True
        self.aversion_until = self.t + (0.62 + 0.95 * self._rng_cog()) * (1.1 if self.cognitive_mode == "thinking" else 0.75)
        self.fire_at = math.inf

    def _move_eye(self) -> None:
        self._advance_cognitive_gaze()
        eff_yaw = _clamp(self.aim["yaw"] + self.aversion_yaw, -self.max_yaw, self.max_yaw)
        eff_pitch = _clamp(self.aim["pitch"] + self.aversion_pitch, self.min_pitch, self.max_pitch)
        if self.flight is not None:
            u = _clamp((self.t - self.flight["start"]) / self.flight["duration"], 0.0, 1.0)
            k = _ease(u)
            self.base_yaw = self.flight["x0"] + (self.flight["x1"] - self.flight["x0"]) * k
            self.base_pitch = self.flight["y0"] + (self.flight["y1"] - self.flight["y0"]) * k
            self.mode = "saccade"
            if u >= 1.0:
                self.flight = None
                self.may_saccade = self.t + 0.065
                self.mode = "fixation"
            return
        if not self.target:
            self.mode = "return"
            self.base_yaw = _approach(self.base_yaw, 0.0, 0.19)
            self.base_pitch = _approach(self.base_pitch, 0.0, 0.19)
            if math.hypot(self.base_yaw, self.base_pitch) < 0.03 * RAD:
                self.mode = "fixation"
            return
        dx = eff_yaw - self.base_yaw
        dy = eff_pitch - self.base_pitch
        arc = math.hypot(dx * math.cos((eff_pitch + self.base_pitch) * 0.5), dy)
        if arc > self.macro_threshold:
            if self.fire_at == math.inf:
                snap_back = self.cognitive_mode in ("emphasizing", "yielding")
                lat = (0.045 + 0.025 * self._rng_macro()) if snap_back else (0.105 + 0.055 * self._rng_macro())
                self.fire_at = max(self.t + lat, self.t if snap_back else self.may_saccade)
            self.mode = "latency"
            if self.t + 1e-10 >= self.fire_at:
                self.flight = {
                    "start": self.t,
                    "duration": 0.028 + 0.0024 * (arc / RAD),
                    "x0": self.base_yaw,
                    "y0": self.base_pitch,
                    "x1": eff_yaw,
                    "y1": eff_pitch,
                }
                self.fire_at = math.inf
                self.mode = "saccade"
                self.saccades += 1
        else:
            self.fire_at = math.inf
            self.base_yaw = _approach(self.base_yaw, eff_yaw, 0.046)
            self.base_pitch = _approach(self.base_pitch, eff_pitch, 0.046)
            self.mode = "pursuit" if arc > 0.2 * RAD else "fixation"

    def _fixation(self) -> None:
        if not self.fixation_enabled:
            return
        decay = math.exp(-H / 0.105)
        jitter = 0.17 * RAD * math.sqrt(1.0 - decay * decay)
        self.drift_vx = self.drift_vx * decay + jitter * _sym(self._rng_fix)
        self.drift_vy = self.drift_vy * decay + jitter * _sym(self._rng_fix)
        self.drift_x = _clamp(self.drift_x + H * (self.drift_vx - self.drift_x / 0.66), -0.095 * RAD, 0.095 * RAD)
        self.drift_y = _clamp(self.drift_y + H * (self.drift_vy - self.drift_y / 0.66), -0.095 * RAD, 0.095 * RAD)
        if self.t >= self.may_micro:
            self.may_micro = self.t + 0.38 - math.log(max(1e-8, 1.0 - self._rng_fix())) * 0.64
            angle = self._rng_fix() * math.pi * 2.0
            amplitude = (0.035 + 0.105 * self._rng_fix()) * RAD
            if self.mode == "fixation" and self.blink < 0.20:
                self.micro = {
                    "start": self.t,
                    "duration": 0.013 + 0.011 * (amplitude / RAD) / 0.14,
                    "x0": self.micro_x,
                    "y0": self.micro_y,
                    "x1": amplitude * math.cos(angle) - 0.4 * self.drift_x,
                    "y1": amplitude * math.sin(angle) - 0.4 * self.drift_y,
                }
                self.micros += 1
        if self.micro is not None:
            u = _clamp((self.t - self.micro["start"]) / self.micro["duration"], 0.0, 1.0)
            k = _ease(u)
            self.micro_x = self.micro["x0"] + (self.micro["x1"] - self.micro["x0"]) * k
            self.micro_y = self.micro["y0"] + (self.micro["y1"] - self.micro["y0"]) * k
            if u >= 1.0:
                self.micro = None
        else:
            self.micro_x = _approach(self.micro_x, 0.0, 0.85)
            self.micro_y = _approach(self.micro_y, 0.0, 0.85)

    def _start_blink(self, kind: str) -> None:
        min_interval = .20 if kind == "speaking" else 1.05
        if self.natural_blink is not None or (self.t - self.last_blink) < min_interval or self.blink_manual is not None:
            return
        rng = self._speech_shape if kind == "speaking" else self._rng_blink
        partial = rng() < 0.21
        peak = (0.50 + 0.37 * rng()) if partial else 1.0
        if kind == "speaking":
            close, hold, opening = _speaking_blink_phases(rng, partial)
        else:
            close = 0.053 + 0.031 * self._rng_blink()
            hold = 0.006 if partial else (0.012 + 0.021 * self._rng_blink())
            opening = 0.103 + 0.072 * self._rng_blink()
        self.natural_blink = {
            "start": self.t,
            "peak": peak,
            "close": close,
            "hold": hold,
            "open": opening,
            "kind": kind,
        }
        self.last_blink = self.t
        self.blink_count += 1

    def _advance_lid(self) -> None:
        previous_count = self.blink_count
        age = self.t - self.last_blink if self.blink_count else self.t
        recovering = self.pace_dialogue and self.blink_count and age < .82
        if self.blinks_enabled and self.blink_inhibit > 0.35 and self.natural_blink is None:
            self.next_blink = max(self.next_blink, self.t + 0.16 * self.blink_inhibit)
        # One release of emotional inhibition can produce one rebound. Consume the
        # edge even during an existing blink so a held level cannot start a train.
        rebound_onset = self.rebound_armed and self.blink_rebound >= 0.40
        if rebound_onset:
            self.rebound_armed = False
        elif self.blink_rebound <= 0.20:
            self.rebound_armed = True
        if (
            self.blinks_enabled
            and rebound_onset
            and not recovering
            and self.natural_blink is None
            and (self.t - self.last_blink) >= 0.45
            and self.blink_manual is None
        ):
            self.natural_blink = {
                "start": self.t,
                "peak": 1.0,
                "close": 0.056,
                "hold": 0.014,
                "open": 0.115,
                "kind": "rebound",
            }
            self.last_blink = self.t
            self.blink_count += 1
            self.next_blink = max(self.next_blink, self.t + 1.15)
        if self.blinks_enabled and self.t >= self.linked_at:
            self.linked_at = math.inf
            self._start_blink("gaze-shift")
        shared = self.pace_dialogue and self.dialogue_blink_started
        if self.blinks_enabled and not shared and self.t >= self.next_blink and not recovering:
            self.next_blink = self.t + _seconds_until_blink(self._rng_blink)
            if self.speech_active is None:
                self._start_blink("spontaneous")
        if (self.blinks_enabled and (self.speech_active is not None or shared) and self.natural_blink is None
                and self.blink_manual is None and self.blink_inhibit <= .35):
            speaking = self.speech_active is not None
            rate = (speaking_blink_rate(age, self.speech_active, self.t - self.speech_phase_since, self.blink_count > 0)
                    if speaking else _idle_blink_rate(age))
            if self.pace_dialogue and speaking:
                # Defer automatic blinks rather than queuing them during closure.
                # Keep director overrides, saccades and emotional releases intact.
                if self.blink_count:
                    rate *= _clamp((age - .82) / .86, 0., 1.)
                rate += .15 * min(4., max(0., age - 5.))
            self.speech_blink_wait -= H * rate * self.speech_blink_scale
            if self.speech_blink_wait <= 0. and not recovering:
                self._start_blink("speaking" if speaking else "spontaneous")
        if self.blink_count != previous_count:
            self.speech_blink_wait = -math.log1p(-self._rng_speech_blink())
            if self.pace_dialogue:
                self.next_blink = max(self.next_blink, self.t + 1.25)

        auto = 0.0
        self.blink_phase = "open"
        self.blink_kind = "none"
        if self.natural_blink is not None:
            b = self.natural_blink
            d = self.t - b["start"]
            self.blink_kind = b["kind"]
            if d < b["close"]:
                self.blink_phase = "closing"
                auto = b["peak"] * _ease(d / b["close"])
            elif d < b["close"] + b["hold"]:
                self.blink_phase = "closed"
                auto = b["peak"]
            elif d < b["close"] + b["hold"] + b["open"]:
                self.blink_phase = "opening"
                auto = b["peak"] * (1.0 - _ease((d - b["close"] - b["hold"]) / b["open"]))
            else:
                self.natural_blink = None
                self.blink_kind = "none"

        if self.blink_manual is not None:
            if abs(self.blink - self.blink_manual) < 0.0008:
                self.blink = self.blink_manual
            else:
                self.blink = _approach(self.blink, self.blink_manual, 0.016 if self.blink_manual > self.blink else 0.037)
            self.blink_phase = "override"
            self.blink_kind = "override"
            self.prior_blink_manual = True
        else:
            if self.prior_blink_manual:
                self.blink_release = self.blink - auto
            self.prior_blink_manual = False
            self.blink_release = _approach(self.blink_release, 0.0, 0.042)
            self.blink = _clamp(auto + self.blink_release, 0.0, 1.0)
            if self.blink_release > 0.005:
                self.blink_phase = "opening"

        if self.blink >= 0.92:
            self.tear_film = 1.0
            self.blink_wiped = True
        elif self.blink >= 0.55:
            self.tear_film = max(self.tear_film, 0.65 + 0.35 * _smooth01((self.blink - 0.55) / 0.37))
        else:
            if self.blink_wiped and self.blink < 0.15:
                self.blink_wiped = False
            basal_floor = _clamp(0.12 + 0.22 * self.delayed_arousal, 0.0, 0.45)
            self.tear_film = basal_floor + (self.tear_film - basal_floor) * math.exp(-H / self.tear_decay_tau)
        self.meniscus_wetness = _clamp(
            0.30 + 0.48 * self.tear_film + 0.38 * self.arousal_dilation / max(0.1, self.arousal_gain_mm),
            0.0,
            1.0,
        )

    def _advance_pupil(self) -> None:
        self.delayed_light = self.light_history[self.light_index]
        self.light_history[self.light_index] = self.light
        self.light_index = (self.light_index + 1) % self.delay_ticks

        self.delayed_arousal = self.arousal_history[self.arousal_index]
        self.arousal_history[self.arousal_index] = self.arousal
        self.arousal_index = (self.arousal_index + 1) % self.arousal_delay_ticks

        # 1. Retinal illuminance reflex
        self.pupil_goal = _clamp(light_adapted_pupil(self.delayed_light, self.age, self.field_area, self.mag), self.min_pupil, self.max_pupil)
        light_delta = self.pupil_goal - self.pupil_base
        self.pupil_base = _approach(self.pupil_base, self.pupil_goal, self.tau_constriction if light_delta < 0.0 else self.tau_dilation)

        # 2. Near-triad / vergence accommodation miosis
        self.vergence_miosis_goal = near_vergence_miosis(self.aim["distance"]) if self.target is not None else 0.0
        self.vergence_miosis = _approach(self.vergence_miosis, self.vergence_miosis_goal, 0.26)

        # 3. Autonomic sympathetic arousal dilation + fast V10 limbic pupil co-leakage
        arousal_goal = self.arousal_gain_mm * self.delayed_arousal
        self.arousal_dilation = _approach(self.arousal_dilation, arousal_goal, self.tau_arousal)
        if self.micro_pupil_goal > 0.0 or self.micro_pupil_delta > 1e-6:
            self.micro_pupil_delta = _approach(self.micro_pupil_delta, self.micro_pupil_goal, 0.14)
        else:
            self.micro_pupil_delta = 0.0

        self.pupil_composite_goal = _clamp(
            self.pupil_goal + self.vergence_miosis_goal + arousal_goal + self.micro_pupil_goal,
            self.min_pupil,
            self.max_pupil,
        )
        net_change = self.pupil_composite_goal - (
            self.pupil_base + self.vergence_miosis + self.arousal_dilation + self.micro_pupil_delta
        )
        self.pupil_mode = "steady" if abs(net_change) < 0.035 else ("constricting" if net_change < 0.0 else "dilating")

        # 4. Dual-frequency physiological hippus
        hippus = self.hippus_gain * (0.67 * math.sin(2.0 * math.pi * 0.32 * self.t + self.ph1) + 0.33 * math.sin(2.0 * math.pi * 0.51 * self.t + self.ph2))
        automatic = _clamp(
            self.pupil_base + self.vergence_miosis + self.arousal_dilation + self.micro_pupil_delta + hippus,
            self.min_pupil,
            self.max_pupil,
        )

        if self.pupil_manual is not None:
            self.pupil = _approach(self.pupil, self.pupil_manual, 0.040)
            if abs(self.pupil - self.pupil_manual) < 0.0005:
                self.pupil = self.pupil_manual
            self.pupil_mode = "override"
            self.prior_pupil_manual = True
        else:
            if self.prior_pupil_manual:
                self.pupil_release = self.pupil - automatic
            self.prior_pupil_manual = False
            self.pupil_release = _approach(self.pupil_release, 0.0, 0.33)
            self.pupil = _clamp(automatic + self.pupil_release, self.min_pupil, self.max_pupil)

    def _tick(self) -> None:
        self.ticks += 1
        self.t = self.ticks / HZ
        self._move_eye()
        self._advance_lid()
        self._fixation()
        self._advance_pupil()
        old_yaw = self.yaw
        old_pitch = self.pitch
        self.yaw = _clamp(self.base_yaw + self.drift_x + self.micro_x, -self.max_yaw, self.max_yaw)
        self.pitch = _clamp(self.base_pitch + self.drift_y + self.micro_y, self.min_pitch, self.max_pitch)
        self.speed = math.hypot((self.yaw - old_yaw) * math.cos((old_pitch + self.pitch) * 0.5), self.pitch - old_pitch) * HZ

    def get_state(self) -> dict[str, Any]:
        upper_lid, lower_lid = compute_eyelid_aperture(self.blink, self.pitch)
        return {
            "time": self.t,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "direction": aim_direction(self.yaw, self.pitch),
            "blink": self.blink,
            "upperLid": upper_lid,
            "lowerLid": lower_lid,
            "blinkPulse": compute_blink_pulse(self.blink, self.blink_phase),
            "pupilDiameter": self.pupil,
            "state": self.mode,
            "paused": self.paused,
            "angularSpeed": self.speed,
            "targetYaw": self.aim["yaw"],
            "targetPitch": self.aim["pitch"],
            "targetReachable": self.aim["reachable"],
            "saccadeCount": self.saccades,
            "microSaccade": self.micro is not None,
            "microSaccadeCount": self.micros,
            "blinkPhase": self.blink_phase,
            "blinkKind": self.blink_kind,
            "blinkCount": self.blink_count,
            "pupilPhase": self.pupil_mode,
            "pupilTargetDiameter": self.pupil_composite_goal,
            "delayedLuminance": self.delayed_light,
            "arousal": self.arousal,
            "arousalDilation": self.arousal_dilation,
            "vergenceMiosis": self.vergence_miosis,
            "tearFilm": self.tear_film,
            "meniscusWetness": self.meniscus_wetness,
            "cognitiveMode": self.cognitive_mode,
            "restraint": self.restraint,
            "gazeAverted": self.aversion_active,
        }

    def set_overrides(self, changes: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = dict(changes or {})
        merged.update(kwargs)
        for key in ("blinkOverride", "blink_override", "pupilOverride", "pupil_override"):
            if key in merged and merged[key] is not None:
                val = merged[key]
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                    raise TypeError(f"{key} must be finite or None")

        if "blinkOverride" in merged or "blink_override" in merged:
            bval = merged.get("blinkOverride", merged.get("blink_override"))
            if bval is not None:
                self.blink = self.blink_manual = _clamp(float(bval), 0.0, 1.0)
                self.prior_blink_manual = True
                self.blink_release = 0.0
                self.blink_phase = "override"
                self.blink_kind = "override"
            else:
                self.blink_manual = None
                if self.prior_blink_manual:
                    self.blink_phase = "held"
                    self.blink_kind = "none"

        if "pupilOverride" in merged or "pupil_override" in merged:
            pval = merged.get("pupilOverride", merged.get("pupil_override"))
            if pval is not None:
                self.pupil = self.pupil_manual = _clamp(float(pval), self.min_pupil, self.max_pupil)
                self.prior_pupil_manual = True
                self.pupil_release = 0.0
                self.pupil_mode = "override"
            else:
                self.pupil_manual = None
                if self.prior_pupil_manual:
                    self.pupil_mode = "held"

        return self.get_state()

    def step(self, dt: float, input_state: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        if (
            not isinstance(dt, (int, float, np.number))
            or isinstance(dt, (bool, np.bool_))
            or not math.isfinite(float(dt))
            or float(dt) < 0.0
        ):
            raise ValueError("Elapsed seconds must be non-negative and finite")
        dt_eff = min(float(dt), MAX_STEP_DT)
        inp: dict[str, Any] = dict(input_state or {})
        inp.update(kwargs)
        self.planned_gaze = bool(inp.get("plannedGaze", False))

        self.paused = bool(inp.get("paused", False))
        if self.paused:
            return self.get_state()

        if "eyeCenter" in inp or "eye_center" in inp:
            ec = inp.get("eyeCenter", inp.get("eye_center"))
            if not _is_vector3(ec):
                raise TypeError("Eye centre must be a finite head-local XYZ point")
            self.eye_center = [float(ec[0]), float(ec[1]), float(ec[2])]

        if "target" in inp:
            self._signal_target(inp["target"])

        self.aim = solve_eye_aim(self.target, self.eye_center, self.limits)
        self.age = _finite(inp.get("age"), self.age)
        self.light = max(0.0001, _finite(inp.get("luminance"), self.light))

        if "arousal" in inp:
            self.arousal = _clamp(_finite(inp["arousal"], 0.0), 0.0, 1.0)
        if "restraint" in inp:
            self.restraint = _clamp(_finite(inp["restraint"], 0.0), 0.0, 1.0)

        cog_key = "cognitiveState" if "cognitiveState" in inp else ("cognitive_state" if "cognitive_state" in inp else None)
        if cog_key is not None:
            raw_mode = inp[cog_key]
            next_mode = "neutral" if raw_mode is None else str(raw_mode).lower()
            if next_mode not in COGNITIVE_STATES:
                raise ValueError(f"Invalid cognitiveState: {raw_mode!r}")
            if next_mode != self.cognitive_mode:
                self.cognitive_mode = next_mode
                if next_mode == "thinking":
                    self.next_aversion_check = self.t

        b_ovr = inp.get("blinkOverride", inp.get("blink_override", _UNSET))
        if b_ovr is not _UNSET and b_ovr is not None and isinstance(b_ovr, (int, float)) and not isinstance(b_ovr, bool) and math.isfinite(float(b_ovr)):
            self.blink_manual = _clamp(float(b_ovr), 0.0, 1.0)
        else:
            self.blink_manual = None

        p_ovr = inp.get("pupilOverride", inp.get("pupil_override", _UNSET))
        if p_ovr is not _UNSET and p_ovr is not None and isinstance(p_ovr, (int, float)) and not isinstance(p_ovr, bool) and math.isfinite(float(p_ovr)):
            self.pupil_manual = _clamp(float(p_ovr), self.min_pupil, self.max_pupil)
        else:
            self.pupil_manual = None

        p_del = inp.get("pupilDeltaMm", inp.get("pupil_delta_mm", 0.0))
        self.micro_pupil_goal = _clamp(_finite(p_del, 0.0), 0.0, 1.2)
        b_inh = inp.get("blinkInhibit", inp.get("blink_inhibit", 0.0))
        self.blink_inhibit = _clamp(_finite(b_inh, 0.0), 0.0, 1.0)
        b_reb = inp.get("blinkRebound", inp.get("blink_rebound", 0.0))
        self.blink_rebound = _clamp(_finite(b_reb, 0.0), 0.0, 1.0)
        speech_active = inp.get("speechActive")
        self.speech_blink_scale = _clamp(_finite(inp.get("speechBlinkScale"), 1.), 0., 1.)
        if speech_active != self.speech_active:
            self.speech_active = bool(speech_active) if speech_active is not None else None
            self.speech_phase_since = self.t

        self.accumulator += dt_eff
        count = min(int(MAX_STEP_DT * HZ) + 1, math.floor(self.accumulator * HZ + 1e-9))
        self.accumulator = max(0.0, self.accumulator - count / HZ)
        for _ in range(count):
            self._tick()
        return self.get_state()


def world_m_to_head_mm(
    target_world_m: Sequence[float],
    head_pos_world_m: Sequence[float] = DEFAULT_HEAD_WORLD_M,
    head_quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
) -> list[float]:
    """Convert a world-space metre coordinate into head-local millimetres (+Z forward, +Y up, +X left)."""
    p_world = np.asarray(target_world_m, dtype=np.float64).reshape(3)
    p_head = np.asarray(head_pos_world_m, dtype=np.float64).reshape(3)
    q = np.asarray(head_quat_xyzw, dtype=np.float64).reshape(4)
    qnorm = float(np.linalg.norm(q))
    r_head = Rotation.from_quat(q / qnorm if qnorm > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0])).as_matrix()
    local_mm = (r_head.T @ (p_world - p_head)) * 1000.0
    return [float(local_mm[0]), float(local_mm[1]), float(local_mm[2])]


def head_mm_to_world_m(
    target_mm: Sequence[float],
    head_pos_world_m: Sequence[float] = DEFAULT_HEAD_WORLD_M,
    head_quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
) -> list[float]:
    """Convert a head-local millimetre coordinate into world-space metres."""
    p_mm = np.asarray(target_mm, dtype=np.float64).reshape(3)
    p_head = np.asarray(head_pos_world_m, dtype=np.float64).reshape(3)
    q = np.asarray(head_quat_xyzw, dtype=np.float64).reshape(4)
    qnorm = float(np.linalg.norm(q))
    r_head = Rotation.from_quat(q / qnorm if qnorm > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0])).as_matrix()
    world_m = p_head + r_head @ (p_mm / 1000.0)
    return [float(world_m[0]), float(world_m[1]), float(world_m[2])]


class BinocularOcularSystem:
    """Binocular L3 ocular controller coupling left/right 240 Hz OcularPhysiology with L0 dialogue stages."""

    def __init__(
        self,
        *,
        seed: int = 9454,
        left_eye_center_mm: Sequence[float] = EYE_CENTERS_MM["L"],
        right_eye_center_mm: Sequence[float] = EYE_CENTERS_MM["R"],
        head_pos_world_m: Sequence[float] = DEFAULT_HEAD_WORLD_M,
        default_target_world_m: Sequence[float] = DEFAULT_GAZE_TARGET_WORLD_M,
        max_pupil_diameter: float = 7.4,
        **options: Any,
    ) -> None:
        self.left_center = [float(x) for x in left_eye_center_mm]
        self.right_center = [float(x) for x in right_eye_center_mm]
        self.head_pos_world_m = [float(x) for x in head_pos_world_m]
        self.default_target_world_m = [float(x) for x in default_target_world_m]

        common = dict(options)
        common.setdefault("seed", seed)
        common.setdefault("cyclopean_center", ORIGIN)
        common["max_pupil_diameter"] = max_pupil_diameter
        self.left = OcularPhysiology(eye_center=self.left_center, **common)
        self.right = OcularPhysiology(eye_center=self.right_center, **common)
        self.speaking_gaze = SpeakingGaze()

        self.luminance = float(options.get("initial_luminance", options.get("initialLuminance", 35.0)))
        self.blink_override: float | None = None
        self.pupil_override: float | None = None

    def reset(self) -> None:
        self.left.reset()
        self.right.reset()
        self.speaking_gaze.reset()

    def prepare_speech(self, seed: int) -> None:
        """Vary future speech blinks together. Do not restart a blink or disturb the idle stream."""
        for eye in (self.left, self.right):
            # Reusing the voice seed for short consecutive lines used to reset
            # the waiting time before it could expire. Draw once per session.
            if eye.pace_dialogue and eye.dialogue_blink_started:
                continue
            eye.dialogue_blink_started = eye.pace_dialogue
            eye._rng_speech_blink = Mulberry32(seed, 6)
            eye._speech_shape = Mulberry32(seed, 7)
            eye.speech_blink_wait = -math.log1p(-eye._rng_speech_blink())

    @staticmethod
    def map_stage_to_cognitive(
        stage: str,
        *,
        restraint: float = 0.0,
        discourse_cues: Mapping[str, bool] | None = None,
        jaw_open: float = 0.0,
    ) -> tuple[str, float]:
        """Map L0 dialogue stage + plan cues -> (cognitiveState, effective_restraint_for_gaze)."""
        cues = discourse_cues or {}
        res = _clamp(float(restraint), 0.0, 1.0)
        if stage == "listening":
            return "listening", res
        if stage == "pre_speech":
            # An explicit pre-voice fixation, when scheduled, supplies its own target.
            return "neutral", 0.0
        if stage == "post_speech":
            # Release the speaking fixation; the eye solver moves back to the partner.
            return "yielding", res
        if stage == "speaking":
            if jaw_open > 0.26 or (cues.get("exclamation") and jaw_open > 0.16):
                return "emphasizing", res
            if cues.get("hesitation") or (jaw_open < 0.045 and (res >= 0.45 or cues.get("subtext_conflict"))):
                return "thinking", res
            return "speaking", res
        raise ValueError(f"Unsupported stage {stage!r}")

    def step_stage(
        self,
        dt: float,
        *,
        stage: str = "listening",
        target_world_m: Sequence[float] | None = None,
        target_mm: Sequence[float] | None = None,
        head_pos_world_m: Sequence[float] | None = None,
        head_quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        arousal: float = 0.2,
        restraint: float = 0.15,
        discourse_cues: Mapping[str, bool] | None = None,
        jaw_open: float = 0.0,
        luminance: float | None = None,
        affect: Sequence[float] | None = None,
        speech_time_s: float | None = None,
        speech_active: bool | None = None,
        speech_blink_scale: float = 1.,
        gaze_seed: int = 23,
        reaction: Sequence[float] | None = None,
        blink_override: float | None | object = _UNSET,
        pupil_override: float | None | object = _UNSET,
        pupil_delta_mm: float = 0.0,
        blink_inhibit: float = 0.0,
        blink_rebound: float = 0.0,
    ) -> dict[str, Any]:
        if (
            not isinstance(dt, (int, float, np.number))
            or isinstance(dt, (bool, np.bool_))
            or not math.isfinite(float(dt))
            or float(dt) < 0.0
        ):
            raise ValueError("Elapsed seconds must be non-negative and finite")
        if luminance is not None:
            if (
                isinstance(luminance, (bool, np.bool_))
                or not isinstance(luminance, (int, float, np.number))
                or not math.isfinite(float(luminance))
            ):
                raise ValueError(f"luminance must be finite, got {luminance!r}")
            lum = max(0.0001, float(luminance))
        else:
            lum = self.luminance
        for param_name, param_val in (("arousal", arousal), ("restraint", restraint), ("jaw_open", jaw_open)):
            if (
                isinstance(param_val, (bool, np.bool_))
                or not isinstance(param_val, (int, float, np.number))
                or not math.isfinite(float(param_val))
            ):
                raise ValueError(f"{param_name} must be finite, got {param_val!r}")

        head_pos = list(head_pos_world_m) if head_pos_world_m is not None else self.head_pos_world_m
        if target_mm is not None:
            gaze_mm = [float(x) for x in target_mm]
            gaze_world = head_mm_to_world_m(gaze_mm, head_pos, head_quat_xyzw)
        else:
            gaze_world = list(target_world_m) if target_world_m is not None else list(self.default_target_world_m)
            gaze_mm = world_m_to_head_mm(gaze_world, head_pos, head_quat_xyzw)

        cog_mode, gaze_restraint = self.map_stage_to_cognitive(
            stage, restraint=restraint, discourse_cues=discourse_cues, jaw_open=jaw_open
        )
        cues = discourse_cues or {}
        preparing = (stage == "pre_speech" and speech_time_s is not None and speech_time_s < 0.
                     and (cues.get('gaze_recall') or cues.get('hesitation') or cues.get('gaze_orient'))
                     and not cues.get('gaze_reassure'))
        planned = affect is not None and (stage == "speaking" or preparing)
        lid_tension = 0.
        if planned:
            partner = gaze_mm.copy()
            cursor = speech_time_s if speech_time_s is not None else (self.speaking_gaze.last or 0.) + dt
            yaw, pitch = self.speaking_gaze.sample(cursor, affect, cues, jaw_open, gaze_seed,
                                                   speech_active=speech_active)
            feature = self.speaking_gaze.face_feature_mm
            outside_event = self.speaking_gaze.target == 'orient' and cues.get('gaze_orient')
            if feature is not None:
                # The partner's eye line stays level in world space as the speaker turns or tilts.
                gaze_world = partner_feature_world(gaze_world, head_pos, feature)
                gaze_mm = world_m_to_head_mm(gaze_world, head_pos, head_quat_xyzw)
            elif outside_event and self.speaking_gaze.orient_world is not None:
                gaze_world = list(self.speaking_gaze.orient_world)
                gaze_mm = world_m_to_head_mm(gaze_world, head_pos, head_quat_xyzw)
            else:
                depth = max(1., gaze_mm[2])
                gaze_mm[0] += depth * math.tan(yaw)
                gaze_mm[1] += depth * math.tan(pitch)
                gaze_world = head_mm_to_world_m(gaze_mm, head_pos, head_quat_xyzw)
                if outside_event:
                    # A single external event can be checked again after looking at the partner.
                    # Cache its first location in the room so a turn of the head cannot move it.
                    self.speaking_gaze.orient_world = tuple(gaze_world)
            if reaction is not None and stage == 'speaking':
                focus, horizontal, vertical, lid_tension, rebound = map(float, reaction)
                if focus > 0 and not outside_event:
                    # Bias the fixation target, leaving saccades, vergence and
                    # head compensation to the existing binocular solver.
                    depth = max(1.,partner[2])
                    for i,angle in enumerate((horizontal,vertical)):
                        aim = partner[i] + depth*math.tan(math.radians(angle))
                        gaze_mm[i] += focus*(aim-gaze_mm[i])
                    gaze_world = head_mm_to_world_m(gaze_mm,head_pos,head_quat_xyzw)
                blink_rebound = max(blink_rebound,rebound)
        else:
            self.speaking_gaze.reset()
            if reaction is not None and stage == 'post_speech':
                focus, horizontal, vertical, lid_tension, _ = map(float, reaction)
                depth = max(1.,gaze_mm[2])
                for i,angle in enumerate((horizontal,vertical)):
                    gaze_mm[i] += focus*depth*math.tan(math.radians(angle))
                gaze_world = head_mm_to_world_m(gaze_mm,head_pos,head_quat_xyzw)
        b_ovr = self.blink_override if blink_override is _UNSET else blink_override
        p_ovr = self.pupil_override if pupil_override is _UNSET else pupil_override

        step_payload: dict[str, Any] = {
            "target": gaze_mm,
            "arousal": _clamp(float(arousal), 0.0, 1.0),
            "restraint": gaze_restraint,
            "cognitiveState": cog_mode,
            "plannedGaze": planned,
            "luminance": lum,
            "blinkOverride": b_ovr,
            "pupilOverride": p_ovr,
            "pupilDeltaMm": _clamp(float(pupil_delta_mm), 0.0, 1.2),
            "blinkInhibit": _clamp(float(blink_inhibit), 0.0, 1.0),
            "blinkRebound": _clamp(float(blink_rebound), 0.0, 1.0),
            "speechActive": speech_active if stage == "speaking" else None,
            "speechBlinkScale": speech_blink_scale if stage == "speaking" else 1.,
        }
        left_state = self.left.step(dt, step_payload)
        right_state = self.right.step(dt, step_payload)

        pupil_mm = _clamp(0.5 * (left_state["pupilDiameter"] + right_state["pupilDiameter"]), 1.8, 8.5)
        upper_lid_l, lower_lid_l = compute_eyelid_aperture(left_state["blink"], left_state["pitch"])
        upper_lid_r, lower_lid_r = compute_eyelid_aperture(right_state["blink"], right_state["pitch"])
        if lid_tension > 0. and b_ovr is None:
            upper_lid_l += (1.-upper_lid_l)*lid_tension
            upper_lid_r += (1.-upper_lid_r)*lid_tension
        blink_pulse = max(left_state["blinkPulse"], right_state["blinkPulse"])
        tear_film = _clamp(0.5 * (left_state["tearFilm"] + right_state["tearFilm"]), 0.0, 1.0)
        meniscus_wetness = _clamp(0.5 * (left_state["meniscusWetness"] + right_state["meniscusWetness"]), 0.0, 1.0)

        return {
            "gaze_target_mm": gaze_mm,
            "gaze_target_world": gaze_world,
            "left_eye_dir": left_state["direction"],
            "right_eye_dir": right_state["direction"],
            "pupil_mm": pupil_mm,
            "upper_lid_l": upper_lid_l,
            "upper_lid_r": upper_lid_r,
            "lower_lid_l": lower_lid_l,
            "lower_lid_r": lower_lid_r,
            "blink_pulse": blink_pulse,
            "tear_film": tear_film,
            "meniscus_wetness": meniscus_wetness,
            "blink": left_state["blink"],
            "cognitive_mode": cog_mode,
            "gaze_focus": self.speaking_gaze.target if planned else "partner",
            "gaze_averted": bool((planned and self.speaking_gaze.target in ("recall", "orient")) or
                                 left_state["gazeAverted"] or right_state["gazeAverted"]),
            "left": left_state,
            "right": right_state,
        }
