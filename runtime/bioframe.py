"""BioFrame v1 unified control contract: dataclasses, validation, compact serialization, and glTF<->UE5 math."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.phonetics import TONGUE_NAMES
from runtime.rig import FACE, JOINTS, OUTPUT_DIM, quaternions

BIOFRAME_VERSION = "bioframe.v1"
UDP_MAX_BYTES = 8192
STAGES = ("listening", "pre_speech", "speaking", "post_speech")
FACE_CHANNELS: tuple[str, ...] = tuple(FACE)
JOINT_NAMES: tuple[str, ...] = ("Head", *JOINTS)
TONGUE_KEYS: tuple[str, ...] = (
    "tongueDrop",
    "tongueTipUp",
    "tongueBladeArch",
    "tongueBackRetract",
)

_EYE_BLINK_LEFT_IDX = FACE_CHANNELS.index("eyeBlinkLeft")
_EYE_BLINK_RIGHT_IDX = FACE_CHANNELS.index("eyeBlinkRight")

# Explicit index map into phonetics.TONGUE_NAMES = ("tongueTipUp", "tongueBladeArch", "tongueBackRetract", "tongueDrop")
_TONGUE_IDX_DROP = TONGUE_NAMES.index("tongueDrop")
_TONGUE_IDX_TIP = TONGUE_NAMES.index("tongueTipUp")
_TONGUE_IDX_BLADE = TONGUE_NAMES.index("tongueBladeArch")
_TONGUE_IDX_RETRACT = TONGUE_NAMES.index("tongueBackRetract")

_TAU = 2.0 * math.pi
_STAGE_SET = frozenset(STAGES)
_JOINT_SET = frozenset(JOINT_NAMES)
_TONGUE_KEY_SET = frozenset(TONGUE_KEYS)

# Orthogonal basis change glTF (RHS Y-up, m) -> UE5 (LHS Z-up, cm / 100), det(M) = -1
GLTF_TO_UE5_BASIS = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _normalize_quat(q: Sequence[float]) -> list[float]:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Quaternion contains non-finite values")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return [0.0, 0.0, 0.0, 1.0]
    arr = arr / norm
    return [float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])]


def _normalize_vec3(v: Sequence[float], default: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> list[float]:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Direction vector contains non-finite values")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return [float(default[0]), float(default[1]), float(default[2])]
    arr = arr / norm
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def identity_l1_body() -> dict[str, list[float]]:
    """Return canonical 42-joint identity quaternions [x, y, z, w] relative to REST6."""
    return {name: [0.0, 0.0, 0.0, 1.0] for name in JOINT_NAMES}


def zero_l2_face() -> list[float]:
    """Return 51-dim zero ARKit weights matching assets/rig.json:face."""
    return [0.0] * len(FACE_CHANNELS)


def suppress_eyelid_blink(l2_face: Sequence[float]) -> list[float]:
    """Enforce Eyelid Authority Rule: zero eyeBlinkLeft/Right when l3_organs lids drive the eyes."""
    if len(l2_face) != len(FACE_CHANNELS):
        raise ValueError(f"Expected {len(FACE_CHANNELS)} l2_face weights, got {len(l2_face)}")
    out = [float(x) for x in l2_face]
    out[_EYE_BLINK_LEFT_IDX] = 0.0
    out[_EYE_BLINK_RIGHT_IDX] = 0.0
    return out


def tongue_dict_from_array(tongue4: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Convert phonetics.py tongue4 [TipUp, BladeArch, BackRetract, Drop] by explicit index."""
    arr = np.asarray(tongue4, dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(arr)):
        raise ValueError("tongue4 contains non-finite values")
    return {
        "tongueDrop": float(np.clip(arr[_TONGUE_IDX_DROP], 0.0, 1.0)),
        "tongueTipUp": float(np.clip(arr[_TONGUE_IDX_TIP], 0.0, 1.0)),
        "tongueBladeArch": float(np.clip(arr[_TONGUE_IDX_BLADE], 0.0, 1.0)),
        "tongueBackRetract": float(np.clip(arr[_TONGUE_IDX_RETRACT], 0.0, 1.0)),
    }


def tongue_array_from_dict(tongue: Mapping[str, float]) -> np.ndarray:
    """Convert BioFrame tongue dict back to phonetics.TONGUE_NAMES [TipUp, BladeArch, BackRetract, Drop] order."""
    out = np.zeros(4, dtype=np.float32)
    out[_TONGUE_IDX_TIP] = float(tongue["tongueTipUp"])
    out[_TONGUE_IDX_BLADE] = float(tongue["tongueBladeArch"])
    out[_TONGUE_IDX_RETRACT] = float(tongue["tongueBackRetract"])
    out[_TONGUE_IDX_DROP] = float(tongue["tongueDrop"])
    return out


def motion_frame_to_l1_l2(frame: Sequence[float] | np.ndarray) -> tuple[list[float], dict[str, list[float]]]:
    """Convert a 219-dim (51 + 42*4 quats) or 303-dim (51 + 42*6 6D) motion frame into (l2_face, l1_body)."""
    arr = np.asarray(frame, dtype=np.float32).reshape(-1)
    n_joints = len(JOINT_NAMES)
    n_face = len(FACE_CHANNELS)
    if arr.shape[0] == OUTPUT_DIM:
        quats = quaternions(arr[n_face:].reshape(n_joints, 6))
    elif arr.shape[0] == n_face + n_joints * 4:
        quats = arr[n_face:].reshape(n_joints, 4)
    else:
        raise ValueError(f"Unsupported motion frame width {arr.shape[0]} (expected {n_face + n_joints * 4} or {OUTPUT_DIM})")

    l2_face = [float(x) for x in np.clip(arr[:n_face], 0.0, 1.0)]
    l1_body = {name: _normalize_quat(quats[idx]) for idx, name in enumerate(JOINT_NAMES)}
    return l2_face, l1_body


def gltf_pos_to_ue5_cm(xyz: Sequence[float]) -> tuple[float, float, float]:
    """Convert glTF right-handed Y-up metres -> UE5 left-handed Z-up centimetres: (Z*100, -X*100, Y*100)."""
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError("Position vector contains non-finite values")
    return (z * 100.0, -x * 100.0, y * 100.0)


def ue5_pos_cm_to_gltf(xyz_ue: Sequence[float]) -> tuple[float, float, float]:
    """Inverse of gltf_pos_to_ue5_cm: UE5 Z-up cm -> glTF Y-up metres."""
    x_ue, y_ue, z_ue = float(xyz_ue[0]), float(xyz_ue[1]), float(xyz_ue[2])
    if not (math.isfinite(x_ue) and math.isfinite(y_ue) and math.isfinite(z_ue)):
        raise ValueError("UE5 position vector contains non-finite values")
    return (-y_ue / 100.0, z_ue / 100.0, x_ue / 100.0)


def gltf_quat_to_ue5(q: Sequence[float]) -> tuple[float, float, float, float]:
    """Convert unit glTF quaternion [x, y, z, w] -> UE5 quaternion (-q_z, +q_x, -q_y, q_w)."""
    qx, qy, qz, qw = _normalize_quat(q)
    return (-qz, qx, -qy, qw)


def ue5_quat_to_gltf(q_ue: Sequence[float]) -> tuple[float, float, float, float]:
    """Inverse of gltf_quat_to_ue5: UE5 quaternion -> glTF quaternion [x, y, z, w]."""
    ux, uy, uz, uw = _normalize_quat(q_ue)
    return (uy, -uz, -ux, uw)


def neutral_delta_quat(q: Sequence[float], q_neutral: Sequence[float]) -> tuple[float, float, float, float]:
    """Compute neutral-subtracted delta rotation q_delta = q * q_neutral^-1 in [x, y, z, w]."""
    r = Rotation.from_quat(_normalize_quat(q))
    r_n = Rotation.from_quat(_normalize_quat(q_neutral))
    dq = (r * r_n.inv()).as_quat()
    return tuple(_normalize_quat(dq))  # type: ignore[return-value]


@dataclass
class BioFrameClock:
    sample_index: int = 0
    sample_rate: int = 24000
    audio_time_s: float = 0.0
    stage: str = "listening"
    utterance_id: str | None = None


@dataclass
class BioFrameAffect:
    arousal: float = 0.20
    valence: float = 0.10
    restraint: float = 0.15
    breath_phase: float = 0.0
    breath_hz: float = 0.24
    vasodilation: float = 0.02
    sweat: float = 0.0
    tear_wetness: float = 0.35
    breath_volume: float | None = None
    nasal_inhale: float | None = None


@dataclass
class BioFrameTongue:
    tongueDrop: float = 0.0
    tongueTipUp: float = 0.0
    tongueBladeArch: float = 0.0
    tongueBackRetract: float = 0.0


@dataclass
class BioFrameOrgans:
    gaze_target_mm: list[float] = field(default_factory=lambda: [0.0, 0.0, 920.0])
    gaze_target_world: list[float] = field(default_factory=lambda: [0.0, 1.407577, 1.04512])
    left_eye_dir: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    right_eye_dir: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    pupil_mm: float = 3.5
    upper_lid_l: float = 0.0
    upper_lid_r: float = 0.0
    lower_lid_l: float = 0.0
    lower_lid_r: float = 0.0
    blink_pulse: float = 0.0
    tear_film: float = 0.82
    tongue: BioFrameTongue = field(default_factory=BioFrameTongue)
    bilabial_seal: float = 0.0
    upper_lip_forward: float = 0.0
    lower_lip_forward: float = 0.0
    tongue_lateral_aperture: float = 0.0
    tongue_tip_height_mm: float | None = None


def _round_nested(obj: Any, digits: int) -> Any:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round_nested(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_nested(v, digits) for v in obj]
    return obj


@dataclass(frozen=True, slots=True)
class ListenerObservation:
    """Completed microphone activity. Never part of a saved or broadcast packet."""
    beat: tuple[int, float, float, int] | None = None
    cue: int = 0
    activity: float = 0.
    directed: bool = False


@dataclass
class BioFrame:
    seq: int = 0
    timestamp_ms: float = 0.0
    clock: BioFrameClock = field(default_factory=BioFrameClock)
    l0_affect: BioFrameAffect = field(default_factory=BioFrameAffect)
    l1_body: dict[str, list[float]] = field(default_factory=identity_l1_body)
    l2_face: list[float] = field(default_factory=zero_l2_face)
    l3_organs: BioFrameOrgans = field(default_factory=BioFrameOrgans)
    version: str = BIOFRAME_VERSION
    # In-process cue carried through dataclass replacement in the live buffer.
    # Only the resolved binocular solution is part of to_dict()/BioFrame v1.
    listener_focus_mm: tuple[float, float] | None = field(default=None, repr=False, compare=False)
    # Completed sound only. These cues never leave the live, in-process buffer.
    listener_observation: ListenerObservation | None = field(default=None, repr=False, compare=False)

    def to_dict(self, *, suppress_face_blink: bool = False) -> dict[str, Any]:
        payload = asdict(self)
        payload["l0_affect"] = {k: v for k, v in payload["l0_affect"].items() if v is not None}
        organs = payload["l3_organs"]
        if not (organs["upper_lip_forward"] or organs["lower_lip_forward"]):
            del organs["upper_lip_forward"], organs["lower_lip_forward"]
        if not organs["tongue_lateral_aperture"]:
            del organs["tongue_lateral_aperture"]
        if organs["tongue_tip_height_mm"] is None:
            del organs["tongue_tip_height_mm"]
        if suppress_face_blink:
            payload["l2_face"] = suppress_eyelid_blink(payload["l2_face"])
        return {
            "version": payload["version"],
            "seq": payload["seq"],
            "timestamp_ms": payload["timestamp_ms"],
            "clock": payload["clock"],
            "l0_affect": payload["l0_affect"],
            "l1_body": payload["l1_body"],
            "l2_face": payload["l2_face"],
            "l3_organs": payload["l3_organs"],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BioFrame:
        validate_bioframe(data)
        clock_d = data["clock"]
        aff_d = data["l0_affect"]
        org_d = data["l3_organs"]
        tng_d = org_d["tongue"]
        return cls(
            version=data["version"],
            seq=int(data["seq"]),
            timestamp_ms=float(data["timestamp_ms"]),
            clock=BioFrameClock(
                sample_index=int(clock_d["sample_index"]),
                sample_rate=int(clock_d["sample_rate"]),
                audio_time_s=float(clock_d["audio_time_s"]),
                stage=str(clock_d["stage"]),
                utterance_id=clock_d["utterance_id"],
            ),
            l0_affect=BioFrameAffect(
                arousal=float(aff_d["arousal"]),
                valence=float(aff_d["valence"]),
                restraint=float(aff_d["restraint"]),
                breath_phase=float(aff_d["breath_phase"]),
                breath_hz=float(aff_d["breath_hz"]),
                breath_volume=aff_d.get("breath_volume"),
                nasal_inhale=aff_d.get("nasal_inhale"),
                vasodilation=float(aff_d["vasodilation"]),
                sweat=float(aff_d["sweat"]),
                tear_wetness=float(aff_d["tear_wetness"]),
            ),
            l1_body={k: [float(x) for x in v] for k, v in data["l1_body"].items()},
            l2_face=[float(x) for x in data["l2_face"]],
            l3_organs=BioFrameOrgans(
                gaze_target_mm=[float(x) for x in org_d["gaze_target_mm"]],
                gaze_target_world=[float(x) for x in org_d["gaze_target_world"]],
                left_eye_dir=[float(x) for x in org_d["left_eye_dir"]],
                right_eye_dir=[float(x) for x in org_d["right_eye_dir"]],
                pupil_mm=float(org_d["pupil_mm"]),
                upper_lid_l=float(org_d["upper_lid_l"]),
                upper_lid_r=float(org_d["upper_lid_r"]),
                lower_lid_l=float(org_d["lower_lid_l"]),
                lower_lid_r=float(org_d["lower_lid_r"]),
                blink_pulse=float(org_d["blink_pulse"]),
                tear_film=float(org_d["tear_film"]),
                tongue=BioFrameTongue(
                    tongueDrop=float(tng_d["tongueDrop"]),
                    tongueTipUp=float(tng_d["tongueTipUp"]),
                    tongueBladeArch=float(tng_d["tongueBladeArch"]),
                    tongueBackRetract=float(tng_d["tongueBackRetract"]),
                ),
                bilabial_seal=float(org_d["bilabial_seal"]),
                upper_lip_forward=float(org_d.get("upper_lip_forward", 0.0)),
                lower_lip_forward=float(org_d.get("lower_lip_forward", 0.0)),
                tongue_lateral_aperture=float(org_d.get("tongue_lateral_aperture",0.0)),
                    tongue_tip_height_mm=float(org_d["tongue_tip_height_mm"]) if "tongue_tip_height_mm" in org_d else None,
            ),
        )

    def to_json_bytes(
        self,
        *,
        max_bytes: int = UDP_MAX_BYTES,
        float_digits: int = 6,
        suppress_face_blink: bool = False,
    ) -> bytes:
        """Serialize frame as compact UTF-8 JSON guaranteed <= max_bytes (8192 B UDP datagram limit)."""
        raw_dict = self.to_dict(suppress_face_blink=suppress_face_blink)
        validate_bioframe(raw_dict)
        for digits in (float_digits, 5, 4, 3):
            rounded = _round_nested(raw_dict, digits)
            # Re-wrap breath_phase safely if rounding pushed it to 2*pi
            if rounded["l0_affect"]["breath_phase"] >= _TAU:
                rounded["l0_affect"]["breath_phase"] = 0.0
            # Clamp breath_hz to validator/schema minimum after low-precision rounding
            rounded["l0_affect"]["breath_hz"] = max(1e-4, float(rounded["l0_affect"]["breath_hz"]))
            encoded = json.dumps(rounded, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if len(encoded) <= max_bytes:
                return encoded
        raise ValueError(f"Serialized BioFrame exceeds {max_bytes} bytes ({len(encoded)} bytes)")


def _check_range(name: str, val: Any, lo: float, hi: float, *, upper_exclusive: bool = False) -> None:
    if not _is_real_number(val):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    fval = float(val)
    if fval < lo or (fval >= hi if upper_exclusive else fval > hi):
        op = "<" if upper_exclusive else "<="
        raise ValueError(f"{name}={fval} out of range [{lo}, {hi}] ({op})")


def validate_bioframe(frame: Mapping[str, Any] | BioFrame) -> bool:
    """Strictly validate a BioFrame v1 dict or dataclass against schemas/bioframe_v1.schema.json."""
    if isinstance(frame, BioFrame):
        data = frame.to_dict()
    elif isinstance(frame, Mapping):
        data = frame
    else:
        raise TypeError(f"BioFrame must be a mapping or BioFrame instance, got {type(frame).__name__}")

    expected_top = {"version", "seq", "timestamp_ms", "clock", "l0_affect", "l1_body", "l2_face", "l3_organs"}
    keys = set(data.keys())
    if keys != expected_top:
        missing = sorted(expected_top - keys)
        extra = sorted(keys - expected_top)
        raise ValueError(f"Invalid top-level keys (missing={missing}, extra={extra})")

    if data["version"] != BIOFRAME_VERSION:
        raise ValueError(f"Invalid version {data['version']!r}, expected {BIOFRAME_VERSION!r}")
    if not _is_int(data["seq"]) or data["seq"] < 0:
        raise ValueError(f"seq must be a non-negative integer, got {data['seq']!r}")
    if not _is_real_number(data["timestamp_ms"]) or float(data["timestamp_ms"]) < 0.0:
        raise ValueError(f"timestamp_ms must be >= 0 and finite, got {data['timestamp_ms']!r}")

    # clock
    clock = data["clock"]
    if not isinstance(clock, Mapping):
        raise TypeError("clock must be an object")
    expected_clock = {"sample_index", "sample_rate", "audio_time_s", "stage", "utterance_id"}
    if set(clock.keys()) != expected_clock:
        raise ValueError(f"clock keys mismatch: {sorted(clock.keys())}")
    if not _is_int(clock["sample_index"]) or clock["sample_index"] < 0:
        raise ValueError(f"clock.sample_index invalid: {clock['sample_index']!r}")
    if not _is_int(clock["sample_rate"]) or clock["sample_rate"] < 1:
        raise ValueError(f"clock.sample_rate invalid: {clock['sample_rate']!r}")
    if not _is_real_number(clock["audio_time_s"]) or float(clock["audio_time_s"]) < 0.0:
        raise ValueError(f"clock.audio_time_s invalid: {clock['audio_time_s']!r}")
    if clock["stage"] not in _STAGE_SET:
        raise ValueError(f"clock.stage {clock['stage']!r} not in {STAGES}")
    if clock["utterance_id"] is not None and not isinstance(clock["utterance_id"], str):
        raise ValueError("clock.utterance_id must be str or None")

    # l0_affect
    aff = data["l0_affect"]
    if not isinstance(aff, Mapping):
        raise TypeError("l0_affect must be an object")
    expected_aff = {"arousal", "valence", "restraint", "breath_phase", "breath_hz", "vasodilation", "sweat", "tear_wetness"}
    optional = {"breath_volume", "nasal_inhale"}
    for name in optional.intersection(aff):
        _check_range("l0_affect." + name, aff[name], 0.0, 1.0)
    if set(aff) - optional != expected_aff:
        raise ValueError(f"l0_affect keys mismatch: {sorted(aff.keys())}")
    _check_range("l0_affect.arousal", aff["arousal"], 0.0, 1.0)
    _check_range("l0_affect.valence", aff["valence"], -1.0, 1.0)
    _check_range("l0_affect.restraint", aff["restraint"], 0.0, 1.0)
    _check_range("l0_affect.breath_phase", aff["breath_phase"], 0.0, _TAU, upper_exclusive=True)
    _check_range("l0_affect.breath_hz", aff["breath_hz"], 1e-4, 2.0)
    _check_range("l0_affect.vasodilation", aff["vasodilation"], -1.0, 1.0)
    _check_range("l0_affect.sweat", aff["sweat"], 0.0, 1.0)
    _check_range("l0_affect.tear_wetness", aff["tear_wetness"], 0.0, 1.0)

    # l1_body
    body = data["l1_body"]
    if not isinstance(body, Mapping):
        raise TypeError("l1_body must be a dict mapping 42 joint names to [x, y, z, w]")
    if set(body.keys()) != _JOINT_SET:
        missing = sorted(_JOINT_SET - set(body.keys()))
        extra = sorted(set(body.keys()) - _JOINT_SET)
        raise ValueError(f"l1_body joint mismatch (missing={missing}, extra={extra})")
    for jname, q in body.items():
        if not isinstance(q, (list, tuple)) or len(q) != 4:
            raise ValueError(f"l1_body[{jname!r}] must have 4 floats")
        for v in q:
            if not _is_real_number(v):
                raise ValueError(f"l1_body[{jname!r}] contains non-finite value {v!r}")
        norm = math.sqrt(sum(float(v) * float(v) for v in q))
        if abs(norm - 1.0) > 1e-3:
            raise ValueError(f"l1_body[{jname!r}] quaternion norm {norm} is not unit")

    # l2_face
    face = data["l2_face"]
    if not isinstance(face, (list, tuple)) or len(face) != len(FACE_CHANNELS):
        raise ValueError(f"l2_face must be a list of {len(FACE_CHANNELS)} floats")
    for idx, v in enumerate(face):
        _check_range(f"l2_face[{idx}]", v, 0.0, 1.0)

    # l3_organs
    org = data["l3_organs"]
    if not isinstance(org, Mapping):
        raise TypeError("l3_organs must be an object")
    expected_org = {
        "gaze_target_mm",
        "gaze_target_world",
        "left_eye_dir",
        "right_eye_dir",
        "pupil_mm",
        "upper_lid_l",
        "upper_lid_r",
        "lower_lid_l",
        "lower_lid_r",
        "blink_pulse",
        "tear_film",
        "tongue",
        "bilabial_seal",
    }
    signed_fields = {"upper_lip_forward", "lower_lip_forward", "tongue_lateral_aperture"}
    if set(org) - signed_fields - {"tongue_tip_height_mm"} != expected_org:
        raise ValueError(f"l3_organs keys mismatch: {sorted(org.keys())}")
    for key in signed_fields.intersection(org):
        _check_range(f"l3_organs.{key}", org[key], -1.0, 1.0)
    if "tongue_tip_height_mm" in org:
        _check_range("l3_organs.tongue_tip_height_mm", org["tongue_tip_height_mm"], -8.0, 8.0)
    for vec_name in ("gaze_target_mm", "gaze_target_world"):
        vec = org[vec_name]
        if not isinstance(vec, (list, tuple)) or len(vec) != 3 or not all(_is_real_number(x) for x in vec):
            raise ValueError(f"l3_organs.{vec_name} must be 3 finite numbers")
    for dir_name in ("left_eye_dir", "right_eye_dir"):
        vec = org[dir_name]
        if not isinstance(vec, (list, tuple)) or len(vec) != 3 or not all(_is_real_number(x) for x in vec):
            raise ValueError(f"l3_organs.{dir_name} must be 3 finite numbers")
        dnorm = math.sqrt(sum(float(x) * float(x) for x in vec))
        if abs(dnorm - 1.0) > 1e-3:
            raise ValueError(f"l3_organs.{dir_name} norm {dnorm} is not unit")
    _check_range("l3_organs.pupil_mm", org["pupil_mm"], 1.8, 8.5)
    for k in ("upper_lid_l", "upper_lid_r", "lower_lid_l", "lower_lid_r", "blink_pulse", "tear_film", "bilabial_seal"):
        _check_range(f"l3_organs.{k}", org[k], 0.0, 1.0)

    tng = org["tongue"]
    if not isinstance(tng, Mapping) or set(tng.keys()) != _TONGUE_KEY_SET:
        raise ValueError(f"l3_organs.tongue keys must equal {TONGUE_KEYS}")
    for tk, tv in tng.items():
        _check_range(f"l3_organs.tongue.{tk}", tv, 0.0, 1.0)

    return True
