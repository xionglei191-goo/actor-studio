"""Shared E2E utilities, pure-Python BioFrame v1 validators, math oracles, and dual-mode helpers."""
from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import requests
from scipy.spatial.transform import Rotation
from websockets.exceptions import InvalidStatus, WebSocketException
from websockets.sync.client import connect as ws_connect

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "tools"
E2E_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
SCHEMAS_DIR = ROOT / "schemas"
RUNTIME_DIR = ROOT / "runtime"
TRAINING_DIR = ROOT / "training"
WEB_DIR = ROOT / "web"
UE5_DIR = ROOT / "ue5" / "ActorStudioUE"
EVIDENCE_DIR = ROOT / "evidence"

VALID_STAGES = ("listening", "pre_speech", "speaking", "post_speech")
TONGUE_KEYS = ("tongueDrop", "tongueTipUp", "tongueBladeArch", "tongueBackRetract")
L3_REQUIRED_KEYS = (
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
)
L0_REQUIRED_KEYS = (
    "arousal",
    "valence",
    "restraint",
    "breath_phase",
    "breath_hz",
    "vasodilation",
    "sweat",
    "tear_wetness",
)
CLOCK_REQUIRED_KEYS = ("sample_index", "sample_rate", "audio_time_s", "stage", "utterance_id")

COORD_M = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class PendingMilestoneSkip(unittest.SkipTest):
    """Raised ONLY in --mode dry-run when an M1-M4 deliverable is not yet deployed."""


def get_mode() -> str:
    return os.environ.get("ACTOR_E2E_MODE", "live").strip().lower()


def is_dry_run() -> bool:
    return get_mode() == "dry-run"


def get_base_url() -> str:
    return os.environ.get("ACTOR_E2E_BASE_URL", "http://127.0.0.1:8764").rstrip("/")


def get_ws_url(path: str) -> str:
    base = get_base_url()
    if base.startswith("https://"):
        ws_base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        ws_base = "ws://" + base[len("http://") :]
    else:
        ws_base = base
    if not path.startswith("/"):
        path = "/" + path
    return ws_base + path


def get_udp_host() -> str:
    return os.environ.get("ACTOR_BIOFRAME_UDP_HOST", "127.0.0.1")


def get_udp_port() -> int:
    return int(os.environ.get("ACTOR_E2E_UDP_PORT", os.environ.get("ACTOR_BIOFRAME_UDP_PORT", "9765")))


def e2e_test(test_id: str, tier: int, feature: str, name: str):
    """Attach structured Tier/Feature/ID metadata to a unittest method."""

    def decorator(fn):
        fn._e2e_meta = {
            "id": test_id,
            "tier": tier,
            "feature": feature,
            "name": name,
        }
        return fn

    return decorator


def pending_or_fail(reason: str) -> None:
    if is_dry_run():
        raise PendingMilestoneSkip(f"PENDING_MILESTONE: {reason}")
    raise AssertionError(f"LIVE_MILESTONE_MISSING: {reason}")


def require_path(path: Path, desc: str) -> Path:
    if not path.exists():
        pending_or_fail(f"missing {desc} ({path.relative_to(ROOT) if path.is_relative_to(ROOT) else path})")
    return path


def require_module(module_name: str, desc: str):
    try:
        return importlib.import_module(module_name)
    except (ModuleNotFoundError, ImportError) as exc:
        pending_or_fail(f"missing {desc} module '{module_name}': {exc}")


def load_rig_contract() -> dict[str, Any]:
    rig_path = ASSETS_DIR / "rig.json"
    rig = json.loads(rig_path.read_text(encoding="utf8"))
    face = rig["face"]
    joints = rig["joints"]
    if len(face) != 51:
        raise AssertionError(f"Expected 51 face channels in assets/rig.json, got {len(face)}")
    if len(joints) != 41:
        raise AssertionError(f"Expected 41 body/finger joints in assets/rig.json, got {len(joints)}")
    return {
        "fps": rig.get("fps", 30),
        "face": face,
        "joints": joints,
        "canonical_joints": ["Head", *joints],
        "smplx_indices": rig.get("smplx_indices", []),
    }


def load_neutral_pose() -> dict[str, list[float]]:
    neutral_path = WEB_DIR / "neutral.json"
    data = json.loads(neutral_path.read_text(encoding="utf8"))
    rig = load_rig_contract()
    expected = set(rig["canonical_joints"])
    if set(data.keys()) != expected:
        raise AssertionError(f"web/neutral.json keys mismatch: {set(data.keys()) ^ expected}")
    return data


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _in_range(val: Any, lo: float, hi: float, inclusive_hi: bool = True) -> bool:
    if not _is_real_number(val):
        return False
    f = float(val)
    if inclusive_hi:
        return lo <= f <= hi
    return lo <= f < hi


def validate_bioframe_v1(
    frame: Any,
    require_active_utterance_id: bool = False,
) -> list[str]:
    """Validate a BioFrame v1 dict against PROJECT.md §5.1 contract. Returns list of error strings."""
    errors: list[str] = []
    if not isinstance(frame, dict):
        return [f"Frame must be dict, got {type(frame).__name__}"]

    required_top = ("version", "seq", "timestamp_ms", "clock", "l0_affect", "l1_body", "l2_face", "l3_organs")
    for k in required_top:
        if k not in frame:
            errors.append(f"Missing top-level key '{k}'")
    extra_top = sorted(set(frame.keys()) - set(required_top))
    if extra_top:
        errors.append(f"Unexpected top-level keys: {extra_top}")
    if errors:
        return errors

    if frame["version"] != "bioframe.v1":
        errors.append(f"Invalid version '{frame['version']}', expected 'bioframe.v1'")

    seq = frame["seq"]
    if not (isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0):
        errors.append(f"Invalid seq: {seq!r}")

    if not (_is_real_number(frame["timestamp_ms"]) and float(frame["timestamp_ms"]) >= 0.0):
        errors.append(f"Invalid timestamp_ms: {frame['timestamp_ms']!r}")

    # clock
    clk = frame["clock"]
    if not isinstance(clk, dict):
        errors.append("clock must be dict")
    else:
        for k in CLOCK_REQUIRED_KEYS:
            if k not in clk:
                errors.append(f"clock missing '{k}'")
        extra_clk = sorted(set(clk.keys()) - set(CLOCK_REQUIRED_KEYS))
        if extra_clk:
            errors.append(f"clock unexpected keys: {extra_clk}")
        if "sample_index" in clk and not (
            isinstance(clk["sample_index"], int) and not isinstance(clk["sample_index"], bool) and clk["sample_index"] >= 0
        ):
            errors.append(f"Invalid clock.sample_index: {clk['sample_index']!r}")
        if "sample_rate" in clk and not (
            isinstance(clk["sample_rate"], int) and not isinstance(clk["sample_rate"], bool) and clk["sample_rate"] > 0
        ):
            errors.append(f"Invalid clock.sample_rate: {clk['sample_rate']!r}")
        if "audio_time_s" in clk and not (_is_real_number(clk["audio_time_s"]) and float(clk["audio_time_s"]) >= 0.0):
            errors.append(f"Invalid clock.audio_time_s: {clk['audio_time_s']!r}")
        stage = clk.get("stage")
        if stage not in VALID_STAGES:
            errors.append(f"Invalid clock.stage: {stage!r}")
        utt_id = clk.get("utterance_id")
        if stage == "listening":
            if utt_id is not None:
                errors.append(f"clock.utterance_id must be null in listening, got {utt_id!r}")
        elif stage in VALID_STAGES:
            if utt_id is not None and not isinstance(utt_id, str):
                errors.append(f"clock.utterance_id must be str or null, got {type(utt_id).__name__}")
            if require_active_utterance_id and (not isinstance(utt_id, str) or not utt_id.strip()):
                errors.append(f"clock.utterance_id must be non-empty string in stage={stage}, got {utt_id!r}")

    # l0_affect
    aff = frame["l0_affect"]
    if not isinstance(aff, dict):
        errors.append("l0_affect must be dict")
    else:
        for k in L0_REQUIRED_KEYS:
            if k not in aff:
                errors.append(f"l0_affect missing '{k}'")
        extra_aff = sorted(set(aff.keys()) - set(L0_REQUIRED_KEYS))
        if extra_aff:
            errors.append(f"l0_affect unexpected keys: {extra_aff}")
        bounds = {
            "arousal": (0.0, 1.0, True),
            "valence": (-1.0, 1.0, True),
            "restraint": (0.0, 1.0, True),
            "breath_phase": (0.0, 2.0 * math.pi, False),
            "vasodilation": (-1.0, 1.0, True),
            "sweat": (0.0, 1.0, True),
            "tear_wetness": (0.0, 1.0, True),
        }
        for k, (lo, hi, inc_hi) in bounds.items():
            if k in aff and not _in_range(aff[k], lo, hi, inclusive_hi=inc_hi):
                errors.append(f"l0_affect.{k}={aff[k]!r} out of bounds [{lo}, {hi}{']' if inc_hi else ')'}")
        if "breath_hz" in aff and not (_is_real_number(aff["breath_hz"]) and 0.0 < float(aff["breath_hz"]) <= 2.0):
            errors.append(f"l0_affect.breath_hz={aff['breath_hz']!r} must be in (0.0, 2.0]")

    # l1_body (canonical dict of 42 joints, NO union type)
    rig = load_rig_contract()
    expected_joints = set(rig["canonical_joints"])
    body = frame["l1_body"]
    if not isinstance(body, dict):
        errors.append(f"l1_body must be canonical dict[str, float[4]], got {type(body).__name__}")
    else:
        actual_keys = set(body.keys())
        if actual_keys != expected_joints:
            missing = sorted(expected_joints - actual_keys)
            extra = sorted(actual_keys - expected_joints)
            errors.append(f"l1_body joint keys mismatch: missing={missing[:5]} extra={extra[:5]}")
        for jname, q in body.items():
            if not isinstance(q, (list, tuple)) or len(q) != 4 or not all(_is_real_number(v) for v in q):
                errors.append(f"l1_body[{jname!r}] must be 4 finite floats")
                break
            norm = math.sqrt(sum(float(v) * float(v) for v in q))
            if not (0.999 <= norm <= 1.001):
                errors.append(f"l1_body[{jname!r}] norm={norm:.6f} not unit quaternion")
                break

    # l2_face
    face = frame["l2_face"]
    if not isinstance(face, list) or len(face) != 51:
        errors.append(f"l2_face must be list of len 51, got {type(face).__name__} len={len(face) if isinstance(face, list) else 'N/A'}")
    else:
        for idx, val in enumerate(face):
            if not _in_range(val, 0.0, 1.0, inclusive_hi=True):
                errors.append(f"l2_face[{idx}]={val!r} not in [0.0, 1.0]")
                break

    # l3_organs
    org = frame["l3_organs"]
    if not isinstance(org, dict):
        errors.append("l3_organs must be dict")
    else:
        for k in L3_REQUIRED_KEYS:
            if k not in org:
                errors.append(f"l3_organs missing '{k}'")
        extra_org = sorted(set(org.keys()) - set(L3_REQUIRED_KEYS))
        if extra_org:
            errors.append(f"l3_organs unexpected keys: {extra_org}")
        for vk in ("gaze_target_mm", "gaze_target_world"):
            if vk in org:
                vec = org[vk]
                if not isinstance(vec, (list, tuple)) or len(vec) != 3 or not all(_is_real_number(v) for v in vec):
                    errors.append(f"l3_organs.{vk} must be 3 finite floats")
        for uk in ("left_eye_dir", "right_eye_dir"):
            if uk in org:
                vec = org[uk]
                if not isinstance(vec, (list, tuple)) or len(vec) != 3 or not all(_is_real_number(v) for v in vec):
                    errors.append(f"l3_organs.{uk} must be 3 finite floats")
                else:
                    norm = math.sqrt(sum(float(v) * float(v) for v in vec))
                    if not (0.99 <= norm <= 1.01):
                        errors.append(f"l3_organs.{uk} norm={norm:.6f} not unit vector")
        if "pupil_mm" in org and not _in_range(org["pupil_mm"], 1.8, 8.5, inclusive_hi=True):
            errors.append(f"l3_organs.pupil_mm={org['pupil_mm']!r} not in [1.8, 8.5]")
        for bk in ("upper_lid_l", "upper_lid_r", "lower_lid_l", "lower_lid_r", "blink_pulse", "tear_film", "bilabial_seal"):
            if bk in org and not _in_range(org[bk], 0.0, 1.0, inclusive_hi=True):
                errors.append(f"l3_organs.{bk}={org[bk]!r} not in [0.0, 1.0]")
        if "tongue" in org:
            tng = org["tongue"]
            if not isinstance(tng, dict) or set(tng.keys()) != set(TONGUE_KEYS):
                errors.append(f"l3_organs.tongue keys must be {TONGUE_KEYS}")
            else:
                for tk in TONGUE_KEYS:
                    if not _in_range(tng[tk], 0.0, 1.0, inclusive_hi=True):
                        errors.append(f"l3_organs.tongue.{tk}={tng[tk]!r} not in [0.0, 1.0]")

    return errors


def _resolve_ref(ref: str, root_schema: dict[str, Any]) -> dict[str, Any]:
    if not ref.startswith("#/"):
        return {}
    node: Any = root_schema
    for part in ref[2:].split("/"):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return {}
    return node if isinstance(node, dict) else {}


def validate_json_schema_lite(instance: Any, schema: dict[str, Any], root_schema: dict[str, Any] | None = None, path: str = "$") -> list[str]:
    """Pure-Python subset JSON Schema validator (Draft-07 / 2020-12) because jsonschema pkg is absent."""
    if root_schema is None:
        root_schema = schema
    if "$ref" in schema:
        resolved = _resolve_ref(schema["$ref"], root_schema)
        merged = {**resolved, **{k: v for k, v in schema.items() if k != "$ref"}}
        return validate_json_schema_lite(instance, merged, root_schema, path)

    errors: list[str] = []
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    for key in ("allOf",):
        if key in schema:
            for sub in schema[key]:
                errors.extend(validate_json_schema_lite(instance, sub, root_schema, path))
    if "anyOf" in schema and not any(
        len(validate_json_schema_lite(instance, sub, root_schema, path)) == 0 for sub in schema["anyOf"]
    ):
        errors.append(f"{path}: failed anyOf")
    if "oneOf" in schema:
        matches = sum(1 for sub in schema["oneOf"] if len(validate_json_schema_lite(instance, sub, root_schema, path)) == 0)
        if matches != 1:
            errors.append(f"{path}: expected exactly 1 match for oneOf, got {matches}")

    expected_type = schema.get("type")
    if expected_type is not None:
        types = expected_type if isinstance(expected_type, list) else [expected_type]
        type_ok = any(
            (t == "null" and instance is None)
            or (t == "boolean" and isinstance(instance, bool))
            or (t == "integer" and isinstance(instance, int) and not isinstance(instance, bool))
            or (t == "number" and _is_real_number(instance))
            or (t == "string" and isinstance(instance, str))
            or (t == "array" and isinstance(instance, list))
            or (t == "object" and isinstance(instance, dict))
            for t in types
        )
        if not type_ok:
            errors.append(f"{path}: expected type {expected_type}, got {type(instance).__name__}")
            return errors

    if _is_real_number(instance):
        fval = float(instance)
        if "minimum" in schema and fval < schema["minimum"]:
            errors.append(f"{path}: {fval} < minimum {schema['minimum']}")
        if "maximum" in schema and fval > schema["maximum"]:
            errors.append(f"{path}: {fval} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema:
            ex = schema["exclusiveMinimum"]
            if isinstance(ex, bool):
                if ex and fval <= schema.get("minimum", 0):
                    errors.append(f"{path}: {fval} <= exclusiveMinimum")
            elif fval <= ex:
                errors.append(f"{path}: {fval} <= exclusiveMinimum {ex}")
        if "exclusiveMaximum" in schema:
            ex = schema["exclusiveMaximum"]
            if isinstance(ex, bool):
                if ex and fval >= schema.get("maximum", 0):
                    errors.append(f"{path}: {fval} >= exclusiveMaximum")
            elif fval >= ex:
                errors.append(f"{path}: {fval} >= exclusiveMaximum {ex}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: len < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: len > maxLength {schema['maxLength']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: len {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: len {len(instance)} > maxItems {schema['maxItems']}")
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, elem in enumerate(instance):
                errors.extend(validate_json_schema_lite(elem, items_schema, root_schema, f"{path}[{idx}]"))
        elif isinstance(items_schema, list):
            for idx, elem in enumerate(instance):
                if idx < len(items_schema):
                    errors.extend(validate_json_schema_lite(elem, items_schema[idx], root_schema, f"{path}[{idx}]"))

    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required key '{req}'")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                errors.extend(validate_json_schema_lite(v, props[k], root_schema, f"{path}.{k}"))
            elif addl is False:
                errors.append(f"{path}: unexpected additionalProperty '{k}'")
            elif isinstance(addl, dict):
                errors.extend(validate_json_schema_lite(v, addl, root_schema, f"{path}.{k}"))

    return errors


def make_synthetic_bioframe(
    stage: str = "listening",
    seq: int = 0,
    utterance_id: str | None = None,
) -> dict[str, Any]:
    rig = load_rig_contract()
    if stage != "listening" and utterance_id is None:
        utterance_id = "utt_synthetic_001"
    if stage == "listening":
        utterance_id = None
    return {
        "version": "bioframe.v1",
        "seq": seq,
        "timestamp_ms": 1000.0 + seq * (1000.0 / 60.0),
        "clock": {
            "sample_index": seq * 400 if stage == "speaking" else 0,
            "sample_rate": 24000,
            "audio_time_s": (seq * 400 / 24000.0) if stage == "speaking" else 0.0,
            "stage": stage,
            "utterance_id": utterance_id,
        },
        "l0_affect": {
            "arousal": 0.35,
            "valence": 0.25,
            "restraint": 0.15,
            "breath_phase": 1.25,
            "breath_hz": 0.255,
            "vasodilation": 0.08,
            "sweat": 0.02,
            "tear_wetness": 0.22,
        },
        "l1_body": {name: [0.0, 0.0, 0.0, 1.0] for name in rig["canonical_joints"]},
        "l2_face": [0.0] * 51,
        "l3_organs": {
            "gaze_target_mm": [0.0, 0.0, 920.0],
            "gaze_target_world": [0.0, 1.55, 0.92],
            "left_eye_dir": [0.0, 0.0, 1.0],
            "right_eye_dir": [0.0, 0.0, 1.0],
            "pupil_mm": 3.8,
            "upper_lid_l": 0.05,
            "upper_lid_r": 0.05,
            "lower_lid_l": 0.02,
            "lower_lid_r": 0.02,
            "blink_pulse": 0.0,
            "tear_film": 0.82,
            "tongue": {
                "tongueDrop": 0.1,
                "tongueTipUp": 0.05,
                "tongueBladeArch": 0.05,
                "tongueBackRetract": 0.02,
            },
            "bilabial_seal": 0.0,
        },
    }


def gltf_pos_to_ue5(pos: Any) -> np.ndarray:
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    return 100.0 * (COORD_M @ p)


def gltf_quat_to_ue5(q: Any) -> np.ndarray:
    qx, qy, qz, qw = [float(x) for x in q]
    out = np.array([-qz, qx, -qy, qw], dtype=np.float64)
    n = np.linalg.norm(out)
    return out / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def quat_to_rotmat(q: Any) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    arr = arr / np.linalg.norm(arr)
    return Rotation.from_quat(arr).as_matrix()


def verify_gltf_to_ue5_transform(p_gltf: Any, q_gltf: Any, tol: float = 1e-5) -> dict[str, Any]:
    p_ue = gltf_pos_to_ue5(p_gltf)
    p_expected = np.array([100.0 * p_gltf[2], -100.0 * p_gltf[0], 100.0 * p_gltf[1]], dtype=np.float64)
    pos_err = float(np.max(np.abs(p_ue - p_expected)))

    q_ue = gltf_quat_to_ue5(q_gltf)
    R_gltf = quat_to_rotmat(q_gltf)
    R_ue_expected = COORD_M @ R_gltf @ COORD_M.T
    R_ue_actual = quat_to_rotmat(q_ue)
    frob_err = float(np.linalg.norm(R_ue_expected - R_ue_actual, ord="fro"))
    return {
        "p_ue": p_ue.tolist(),
        "q_ue": q_ue.tolist(),
        "pos_err": pos_err,
        "frob_err": frob_err,
        "ok": pos_err < tol and frob_err < tol,
    }


def http_get(path_or_url: str, params: dict[str, Any] | None = None, timeout: float = 5.0) -> requests.Response:
    url = path_or_url if path_or_url.startswith("http") else get_base_url() + path_or_url
    return requests.get(url, params=params, timeout=timeout)


def http_post_json(path_or_url: str, payload: dict[str, Any], timeout: float = 5.0) -> requests.Response:
    url = path_or_url if path_or_url.startswith("http") else get_base_url() + path_or_url
    return requests.post(url, json=payload, timeout=timeout)


def require_http_json(
    path: str,
    method: str = "GET",
    params: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    desc: str = "",
    timeout: float = 5.0,
) -> requests.Response:
    try:
        if method.upper() == "GET":
            resp = http_get(path, params=params, timeout=timeout)
        else:
            resp = http_post_json(path, payload or {}, timeout=timeout)
    except requests.RequestException as exc:
        pending_or_fail(f"HTTP {method} {path} ({desc}) unreachable: {exc}")
        raise  # unreachable
    if resp.status_code in (404, 405, 501):
        pending_or_fail(f"HTTP {method} {path} ({desc}) returned {resp.status_code} (not yet deployed)")
    return resp


def open_ws_or_pending(path: str, desc: str = "", open_timeout: float = 4.0):
    url = get_ws_url(path)
    try:
        return ws_connect(url, open_timeout=open_timeout, close_timeout=2.0)
    except InvalidStatus as exc:
        pending_or_fail(f"WS {path} ({desc}) rejected handshake: {exc}")
    except (OSError, TimeoutError, WebSocketException) as exc:
        pending_or_fail(f"WS {path} ({desc}) unavailable: {exc}")


def run_node_esm(script: str, timeout: float = 15.0) -> Any:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        check=False,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf8",
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Node ESM failed ({proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def run_dry_run_self_checks() -> dict[str, Any]:
    """Execute genuine offline self-checks on existing assets, validator, math oracle, and :8764 probe."""
    checks: dict[str, Any] = {}

    # 1. Canonical rig & neutral pose
    rig = load_rig_contract()
    neutral = load_neutral_pose()
    for jname, q in neutral.items():
        norm = math.sqrt(sum(float(x) ** 2 for x in q))
        if not (0.999 <= norm <= 1.001):
            raise AssertionError(f"web/neutral.json[{jname}] non-unit norm={norm}")
    checks["rig_and_neutral"] = {
        "ok": True,
        "face_channels": len(rig["face"]),
        "canonical_joints": len(rig["canonical_joints"]),
    }

    # 2. Blind manifest baseline
    blind_idx_path = WEB_DIR / "blind" / "index.json"
    blind_idx = json.loads(blind_idx_path.read_text(encoding="utf8"))
    pairs = blind_idx.get("pairs", [])
    if len(pairs) != 24:
        raise AssertionError(f"Expected 24 pairs in web/blind/index.json, got {len(pairs)}")
    checks["blind_manifest"] = {
        "ok": True,
        "version": blind_idx.get("version"),
        "pairs": len(pairs),
    }

    # 3. Positive & negative synthetic BioFrame v1 validator checks
    for st in VALID_STAGES:
        good = make_synthetic_bioframe(stage=st, seq=1)
        errs = validate_bioframe_v1(good, require_active_utterance_id=True)
        if errs:
            raise AssertionError(f"Positive BioFrame self-check failed for stage={st}: {errs}")
    bad_union = make_synthetic_bioframe()
    bad_union["l1_body"] = [[0.0, 0.0, 0.0, 1.0]] * 42
    if not validate_bioframe_v1(bad_union):
        raise AssertionError("Negative BioFrame self-check failed to reject list l1_body")
    bad_face = make_synthetic_bioframe()
    bad_face["l2_face"] = [0.0] * 52
    if not validate_bioframe_v1(bad_face):
        raise AssertionError("Negative BioFrame self-check failed to reject len-52 l2_face")
    bad_nan = make_synthetic_bioframe()
    bad_nan["l3_organs"]["pupil_mm"] = float("nan")
    if not validate_bioframe_v1(bad_nan):
        raise AssertionError("Negative BioFrame self-check failed to reject NaN pupil_mm")
    bad_hz = make_synthetic_bioframe()
    bad_hz["l0_affect"]["breath_hz"] = 2.5
    if not validate_bioframe_v1(bad_hz):
        raise AssertionError("Negative BioFrame self-check failed to reject breath_hz=2.5")
    bad_extra = make_synthetic_bioframe()
    bad_extra["rogue_field"] = 1
    if not validate_bioframe_v1(bad_extra):
        raise AssertionError("Negative BioFrame self-check failed to reject extra top-level key")
    checks["bioframe_validator_self_test"] = {"ok": True, "stages_checked": 4, "negatives_rejected": 5}

    # 4. glTF -> UE5 math oracle
    rng = np.random.default_rng(20261126)
    max_frob = 0.0
    for _ in range(10):
        p = rng.normal(size=3)
        q = Rotation.random(random_state=rng).as_quat()
        res = verify_gltf_to_ue5_transform(p, q)
        if not res["ok"]:
            raise AssertionError(f"Math oracle failed: {res}")
        max_frob = max(max_frob, res["frob_err"])
    checks["coord_math_oracle"] = {"ok": True, "max_frob_err": max_frob}

    # 5. Non-destructive :8764 probe + M1-M4 deployment inventory
    server_probe: dict[str, Any] = {"reachable": False}
    try:
        meta_r = http_get("/api/meta", timeout=3.0)
        voice_r = http_get("/api/voice", timeout=3.0)
        if meta_r.status_code == 200 and voice_r.status_code == 200:
            mj = meta_r.json()
            vj = voice_r.json()
            server_probe = {
                "reachable": True,
                "default_model": mj.get("default"),
                "face_len": len(mj.get("face", [])),
                "joints_len": len(mj.get("joints", [])),
                "voice_state": vj.get("state"),
            }
    except requests.RequestException as exc:
        server_probe = {"reachable": False, "error": str(exc)}
    checks["server_8764_probe"] = server_probe

    # 6. Inventory of M1-M4 deliverables
    checks["milestone_presence"] = {
        "schemas/bioframe_v1.schema.json": (SCHEMAS_DIR / "bioframe_v1.schema.json").is_file(),
        "runtime/bioframe.py": (RUNTIME_DIR / "bioframe.py").is_file(),
        "runtime/bioframe_stream.py": (RUNTIME_DIR / "bioframe_stream.py").is_file(),
        "runtime/ocular_physiology.py": (RUNTIME_DIR / "ocular_physiology.py").is_file(),
        "runtime/blind_api.py": (RUNTIME_DIR / "blind_api.py").is_file(),
        "runtime/attention.py": (RUNTIME_DIR / "attention.py").is_file(),
        "ue5/ActorStudioUE/ActorStudio.uproject": (UE5_DIR / "ActorStudio.uproject").is_file(),
        "ue5/ActorStudioUE/Shaders/BioOcularEye.ush": (UE5_DIR / "Shaders" / "BioOcularEye.ush").is_file(),
        "ue5/ActorStudioUE/Shaders/BioSkinSubstrate.ush": (UE5_DIR / "Shaders" / "BioSkinSubstrate.ush").is_file(),
        "training/datasets_dialogue.py": (TRAINING_DIR / "datasets_dialogue.py").is_file(),
        "training/train_dialogue_control.py": (TRAINING_DIR / "train_dialogue_control.py").is_file(),
        "training/eval_dialogue_control.py": (TRAINING_DIR / "eval_dialogue_control.py").is_file(),
    }
    return checks
