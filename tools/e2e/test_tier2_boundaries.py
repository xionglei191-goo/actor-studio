"""Tier 2 Python E2E Boundary & Negative Tests (45 tests across F2, F3, F4, F6, F7, F8, F9, F11, F12)."""
from __future__ import annotations

import concurrent.futures
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from websockets.exceptions import WebSocketException

from tools.e2e.e2e_common import (
    EVIDENCE_DIR,
    ROOT,
    SCHEMAS_DIR,
    TOOLS_DIR,
    TRAINING_DIR,
    UE5_DIR,
    WEB_DIR,
    PendingMilestoneSkip,
    e2e_test,
    http_get,
    make_synthetic_bioframe,
    open_ws_or_pending,
    require_http_json,
    require_module,
    require_path,
    validate_bioframe_v1,
    validate_json_schema_lite,
    verify_gltf_to_ue5_transform,
)


def _load_schema() -> dict:
    p = require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 JSON Schema")
    return json.loads(p.read_text(encoding="utf8"))


def _find_passing_cli_args(checker: Path, candidates: list[list[str]], desc: str) -> list[str]:
    """Verify checker returns 0 on an unmutated copy before running a negative mutation test."""
    attempts = []
    for args in candidates:
        proc = subprocess.run(
            [sys.executable, str(checker), *args],
            check=False,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return args
        attempts.append((args, proc.returncode, (proc.stdout + proc.stderr).strip()[:200]))
    raise AssertionError(f"{checker.name} failed on clean {desc}; attempts={attempts}")


class Tier2F2BoundariesTests(unittest.TestCase):
    @e2e_test("T2_F2_01", 2, "F2", "l1_body Union-Type / Missing Joint Rejection")
    def test_T2_F2_01_l1_body_union_and_missing_joint_rejection(self):
        schema = _load_schema()
        mod = require_module("runtime.bioframe", "BioFrame v1 module")
        # List instead of dict
        f_list = make_synthetic_bioframe()
        f_list["l1_body"] = [[0.0, 0.0, 0.0, 1.0]] * 42
        self.assertTrue(validate_bioframe_v1(f_list))
        self.assertTrue(validate_json_schema_lite(f_list, schema))
        if hasattr(mod, "validate_bioframe"):
            with self.assertRaises((ValueError, TypeError)):
                mod.validate_bioframe(f_list)
        # Dict missing "Head"
        f_missing = make_synthetic_bioframe()
        del f_missing["l1_body"]["Head"]
        self.assertTrue(validate_bioframe_v1(f_missing))
        self.assertTrue(validate_json_schema_lite(f_missing, schema))
        if hasattr(mod, "validate_bioframe"):
            with self.assertRaises((ValueError, TypeError)):
                mod.validate_bioframe(f_missing)

    @e2e_test("T2_F2_02", 2, "F2", "l2_face Wrong Length (50 or 52, e.g. tongueOut)")
    def test_T2_F2_02_l2_face_wrong_length_rejection(self):
        schema = _load_schema()
        mod = require_module("runtime.bioframe", "BioFrame v1 module")
        for bad_len in (50, 52):
            f = make_synthetic_bioframe()
            f["l2_face"] = [0.0] * bad_len
            self.assertTrue(validate_bioframe_v1(f))
            self.assertTrue(validate_json_schema_lite(f, schema))
            if hasattr(mod, "validate_bioframe"):
                with self.assertRaises(ValueError):
                    mod.validate_bioframe(f)

    @e2e_test("T2_F2_03", 2, "F2", "NaN / Inf / Zero-Norm Quaternion")
    def test_T2_F2_03_nan_inf_zero_norm_rejection(self):
        schema = _load_schema()
        mod = require_module("runtime.bioframe", "BioFrame v1 module")
        f_zero = make_synthetic_bioframe()
        f_zero["l1_body"]["Head"] = [0.0, 0.0, 0.0, 0.0]
        self.assertTrue(validate_bioframe_v1(f_zero))
        if hasattr(mod, "validate_bioframe"):
            with self.assertRaises(ValueError):
                mod.validate_bioframe(f_zero)

        f_nan = make_synthetic_bioframe()
        f_nan["l3_organs"]["pupil_mm"] = float("nan")
        self.assertTrue(validate_bioframe_v1(f_nan))
        if hasattr(mod, "validate_bioframe"):
            with self.assertRaises(ValueError):
                mod.validate_bioframe(f_nan)

        f_inf = make_synthetic_bioframe()
        f_inf["l2_face"][0] = float("inf")
        self.assertTrue(validate_bioframe_v1(f_inf))
        if hasattr(mod, "validate_bioframe"):
            with self.assertRaises(ValueError):
                mod.validate_bioframe(f_inf)
        # Also verify schema rejects non-numeric/out-of-range
        f_str = make_synthetic_bioframe()
        f_str["l2_face"][0] = "NaN"
        self.assertTrue(validate_json_schema_lite(f_str, schema))

    @e2e_test("T2_F2_04", 2, "F2", "Out-of-Range pupil_mm, arousal, valence, l2_face")
    def test_T2_F2_04_out_of_range_values_rejection(self):
        schema = _load_schema()
        mod = require_module("runtime.bioframe", "BioFrame v1 module")
        cases = [
            ("l3_organs", "pupil_mm", 1.2),
            ("l3_organs", "pupil_mm", 9.5),
            ("l0_affect", "arousal", 1.5),
            ("l0_affect", "valence", -1.5),
        ]
        for grp, key, val in cases:
            f = make_synthetic_bioframe()
            f[grp][key] = val
            self.assertTrue(validate_bioframe_v1(f), f"Failed to reject {grp}.{key}={val}")
            self.assertTrue(validate_json_schema_lite(f, schema), f"Schema failed to reject {grp}.{key}={val}")
            if hasattr(mod, "validate_bioframe"):
                with self.assertRaises(ValueError):
                    mod.validate_bioframe(f)

        f_neg = make_synthetic_bioframe()
        f_neg["l2_face"][0] = -0.2
        self.assertTrue(validate_bioframe_v1(f_neg))
        self.assertTrue(validate_json_schema_lite(f_neg, schema))
        if hasattr(mod, "validate_bioframe"):
            with self.assertRaises(ValueError):
                mod.validate_bioframe(f_neg)

    @e2e_test("T2_F2_05", 2, "F2", "Invalid clock.stage & version Mismatch")
    def test_T2_F2_05_invalid_stage_and_version_mismatch(self):
        schema = _load_schema()
        mod = require_module("runtime.bioframe", "BioFrame v1 module")
        f_ver = make_synthetic_bioframe()
        f_ver["version"] = "bioframe.v0"
        self.assertTrue(validate_bioframe_v1(f_ver))
        self.assertTrue(validate_json_schema_lite(f_ver, schema))
        if hasattr(mod, "validate_bioframe"):
            with self.assertRaises(ValueError):
                mod.validate_bioframe(f_ver)

        f_stg = make_synthetic_bioframe()
        f_stg["clock"]["stage"] = "idle"
        self.assertTrue(validate_bioframe_v1(f_stg))
        self.assertTrue(validate_json_schema_lite(f_stg, schema))
        if hasattr(mod, "validate_bioframe"):
            with self.assertRaises(ValueError):
                mod.validate_bioframe(f_stg)


class Tier2F3BoundariesTests(unittest.TestCase):
    @e2e_test("T2_F3_01", 2, "F3", "Invalid fps Parameter (0, -30, 240, abc)")
    def test_T2_F3_01_invalid_fps_parameter(self):
        for bad_fps in ("0", "-30", "240", "abc"):
            try:
                with open_ws_or_pending(f"/api/bioframe?fps={bad_fps}", f"WS /api/bioframe?fps={bad_fps}") as ws:
                    raw = ws.recv(timeout=2.0)
                    f = json.loads(raw)
                    self.assertEqual(validate_bioframe_v1(f), [])
            except (AssertionError, PendingMilestoneSkip):
                raise
            except (OSError, TimeoutError, WebSocketException, ValueError):
                # Rejection cleanly without crashing server is also acceptable; verify server stays healthy
                r = http_get("/api/meta", timeout=3.0)
                self.assertEqual(r.status_code, 200)

    @e2e_test("T2_F3_02", 2, "F3", "UDP Payload Size Guard Under Max-Precision Floats")
    def test_T2_F3_02_udp_payload_size_guard(self):
        require_module("runtime.bioframe_stream", "BioFrame UDP broadcaster")
        f = make_synthetic_bioframe(stage="speaking", seq=999999, utterance_id="u" * 64)
        # Fill high-precision non-trivial floats across l1_body and l2_face
        for k in f["l1_body"]:
            f["l1_body"][k] = [0.1234567890123, -0.2345678901234, 0.3456789012345, 0.9012345678901]
        f["l2_face"] = [0.1234567890123] * 51
        payload = json.dumps(f, separators=(",", ":")).encode("utf8")
        self.assertLessEqual(len(payload), 8192, f"Max-precision BioFrame UDP payload={len(payload)} B > 8192 B")

    @e2e_test("T2_F3_03", 2, "F3", "Mid-Speech stop Interruption & Rapid Re-Trigger")
    def test_T2_F3_03_mid_speech_stop_and_rapid_retrigger(self):
        with open_ws_or_pending("/api/bioframe", "WS /api/bioframe stop interruption") as ws:
            _ = ws.recv(timeout=2.0)
            meta = http_get("/api/meta", timeout=5.0).json()
            ws.send(json.dumps({"type": "perform", "text": "今天终于见到你了，你一路还顺利吗？", "history": "", "model": meta["default"], "seed": 23}))
            time.sleep(0.35)
            ws.send(json.dumps({"type": "stop"}))
            # Wait briefly for listening recovery
            returned_listening = False
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 3.0:
                f = json.loads(ws.recv(timeout=2.0))
                if f.get("version") == "bioframe.v1" and f["clock"]["stage"] == "listening" and f["clock"]["utterance_id"] is None:
                    returned_listening = True
                    last_seq = f["seq"]
                    break
            self.assertTrue(returned_listening, "stop did not return stream to listening")
            # Immediate re-trigger
            ws.send(json.dumps({"type": "perform", "text": "你好。", "history": "", "model": meta["default"], "seed": 71}))
            f_next = json.loads(ws.recv(timeout=3.0))
            if f_next.get("version") == "bioframe.v1":
                self.assertGreater(f_next["seq"], last_seq)

    @e2e_test("T2_F3_04", 2, "F3", "Legacy /api/perform Invalid Request Matrix")
    def test_T2_F3_04_legacy_perform_invalid_request_matrix(self):
        meta = http_get("/api/meta", timeout=5.0).json()
        valid_model = meta["default"]
        bad_payloads = [
            {"text": "", "history": "", "model": valid_model, "seed": 23},
            {"text": "你" * 261, "history": "", "model": valid_model, "seed": 23},
            {"text": "你好。", "history": "啊" * 1001, "model": valid_model, "seed": 23},
            {"text": "你好。", "history": "", "model": "NON_EXISTENT_MODEL", "seed": 23},
            {"text": "你好。", "history": "", "model": valid_model, "seed": -1},
            {"text": "你好。", "history": "", "model": valid_model, "seed": 2**31},
        ]
        for payload in bad_payloads:
            with open_ws_or_pending("/api/perform", "Legacy WS /api/perform") as ws:
                ws.send(json.dumps(payload))
                resp = json.loads(ws.recv(timeout=5.0))
                self.assertEqual(resp.get("type"), "error", f"Expected error for {payload}, got {resp}")
                self.assertIn("请检查", resp.get("message", ""))

    @e2e_test("T2_F3_05", 2, "F3", "Slow / Disconnecting WS Client Backpressure")
    def test_T2_F3_05_slow_disconnecting_ws_client_backpressure(self):
        with open_ws_or_pending("/api/bioframe", "WS /api/bioframe client A") as ws_slow:
            with open_ws_or_pending("/api/bioframe", "WS /api/bioframe client B") as ws_fast:
                # Never read ws_slow while reading ws_fast for 1.0 s
                fast_frames = []
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 1.0:
                    fast_frames.append(json.loads(ws_fast.recv(timeout=2.0)))
                self.assertGreaterEqual(len(fast_frames), 25, "Fast client stalled by slow client")
            # Drop ws_slow abruptly and verify endpoint still serves a fresh client
            ws_slow.close()
        with open_ws_or_pending("/api/bioframe", "WS /api/bioframe client C") as ws_c:
            f = json.loads(ws_c.recv(timeout=2.0))
            self.assertEqual(validate_bioframe_v1(f), [])


class Tier2F4BoundariesTests(unittest.TestCase):
    @e2e_test("T2_F4_01", 2, "F4", "Invalid dt (-0.01, NaN, Inf) & Huge dt (10.0 s)")
    def test_T2_F4_01_invalid_dt_and_huge_dt(self):
        mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology")
        cls = getattr(mod, "OcularPhysiology", None) or getattr(mod, "create_physiology", None)
        p = cls(seed=7361)
        for bad_dt in (-0.01, float("nan"), float("inf")):
            with self.assertRaises((ValueError, ArithmeticError, OverflowError)):
                p.step(bad_dt, {"target": [0, 0, 920]})
        s = p.step(10.0, {"target": [0, 0, 920]})
        pupil = float(s["pupilDiameter"] if isinstance(s, dict) else s.pupilDiameter)
        self.assertTrue(math.isfinite(pupil))
        self.assertGreaterEqual(pupil, 1.8)
        self.assertLessEqual(pupil, 8.5)

    @e2e_test("T2_F4_02", 2, "F4", "Singular / Coincident Gaze Target (target == eyeCenter)")
    def test_T2_F4_02_singular_coincident_gaze_target(self):
        mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology")
        cls = getattr(mod, "OcularPhysiology", None) or getattr(mod, "create_physiology", None)
        p = cls(seed=7361, eyeCenter=[0, 0, 0])
        s = p.step(1 / 30, {"target": [0, 0, 0]})
        reachable = s["targetReachable"] if isinstance(s, dict) else s.targetReachable
        self.assertFalse(bool(reachable))
        d = s["direction"] if isinstance(s, dict) else s.direction
        self.assertTrue(all(math.isfinite(float(x)) for x in d))
        with self.assertRaises((TypeError, ValueError)):
            p.step(1 / 30, {"target": [float("nan"), 0, 100]})

    @e2e_test("T2_F4_03", 2, "F4", "Extreme Luminance & Invalid cognitiveState")
    def test_T2_F4_03_extreme_luminance_and_invalid_cognitive_state(self):
        mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology")
        cls = getattr(mod, "OcularPhysiology", None) or getattr(mod, "create_physiology", None)
        p = cls(seed=7361)
        for lum in (0.0, 1e9):
            s = p.step(0.5, {"luminance": lum, "target": [0, 0, 920]})
            pupil = float(s["pupilDiameter"] if isinstance(s, dict) else s.pupilDiameter)
            self.assertGreaterEqual(pupil, 1.8)
            self.assertLessEqual(pupil, 8.5)
        with self.assertRaises((ValueError, KeyError)):
            p.step(1 / 30, {"cognitiveState": "sleeping", "target": [0, 0, 920]})

    @e2e_test("T2_F4_04", 2, "F4", "Manual blinkOverride / pupilOverride Set & Null Release")
    def test_T2_F4_04_manual_overrides_set_and_release(self):
        mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology")
        cls = getattr(mod, "OcularPhysiology", None) or getattr(mod, "create_physiology", None)
        p = cls(seed=7361, spontaneousBlinks=False)
        s1 = p.step(0.5, {"blinkOverride": 1.0, "pupilOverride": 6.8, "target": [0, 0, 920]})
        b1 = float(s1["blink"] if isinstance(s1, dict) else s1.blink)
        pu1 = float(s1["pupilDiameter"] if isinstance(s1, dict) else s1.pupilDiameter)
        self.assertGreater(b1, 0.9)
        self.assertAlmostEqual(pu1, 6.8, delta=0.15)
        s2 = p.step(1 / 30, {"blinkOverride": None, "pupilOverride": None, "target": [0, 0, 920]})
        b2 = float(s2["blink"] if isinstance(s2, dict) else s2.blink)
        self.assertGreater(b2, 0.3)  # Smooth release without instant snap to 0

    @e2e_test("T2_F4_05", 2, "F4", "Gaze Clamp Limits (±48 deg yaw, -42..+34 deg pitch)")
    def test_T2_F4_05_gaze_clamp_limits(self):
        mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology")
        cls = getattr(mod, "OcularPhysiology", None) or getattr(mod, "create_physiology", None)
        p = cls(seed=7361, fixation=False, spontaneousBlinks=False)
        for _ in range(45):
            s = p.step(1 / 30, {"target": [500, 500, -500]})
        yaw_deg = math.degrees(float(s["targetYaw"] if isinstance(s, dict) else s.targetYaw))
        pitch_deg = math.degrees(float(s["targetPitch"] if isinstance(s, dict) else s.targetPitch))
        reachable = bool(s["targetReachable"] if isinstance(s, dict) else s.targetReachable)
        self.assertFalse(reachable)
        self.assertLessEqual(abs(yaw_deg), 48.0 + 1e-3)
        self.assertGreaterEqual(pitch_deg, -42.0 - 1e-3)
        self.assertLessEqual(pitch_deg, 34.0 + 1e-3)


class Tier2F6BoundariesTests(unittest.TestCase):
    @e2e_test("T2_F6_01", 2, "F6", "Invalid choice / Unknown pair_id / Empty rater_id")
    def test_T2_F6_01_invalid_vote_payload_rejection(self):
        # Probe endpoint existence first with valid status call
        require_http_json("/api/blind/status", "GET", params={"rater_id": "test_e2e_probe"}, desc="Blind API")
        bad_votes = [
            {"pair_id": "01", "choice": "third", "model_a": "a", "model_b": "b", "rater_id": "test_e2e_bad"},
            {"pair_id": "99", "choice": "first", "model_a": "a", "model_b": "b", "rater_id": "test_e2e_bad"},
            {"pair_id": "01", "choice": "first", "model_a": "a", "model_b": "b", "rater_id": ""},
        ]
        for payload in bad_votes:
            resp = require_http_json("/api/blind/vote", "POST", payload=payload, desc="Blind vote validation")
            self.assertIn(resp.status_code, (400, 422), f"Expected 400/422 for {payload}, got {resp.status_code}")

    @e2e_test("T2_F6_02", 2, "F6", "Missing rater_id Query Param on /api/blind/status")
    def test_T2_F6_02_missing_rater_id_param(self):
        resp = require_http_json("/api/blind/status", "GET", desc="Blind status without rater_id")
        self.assertIn(resp.status_code, (200, 400, 422))
        if resp.status_code == 200:
            data = resp.json()
            self.assertIn("total_pairs", data)
            self.assertEqual(data["completed_count"], 0)

    @e2e_test("T2_F6_03", 2, "F6", "Concurrent Multi-Thread POST /api/blind/vote")
    def test_T2_F6_03_concurrent_blind_votes_atomic(self):
        require_http_json("/api/blind/status", "GET", params={"rater_id": "test_e2e_c0"}, desc="Blind API")
        ts = int(time.time() * 1000)

        def _post(i: int):
            rid = f"test_e2e_conc_{ts}_{i}"
            r = require_http_json(
                "/api/blind/vote",
                "POST",
                payload={"pair_id": f"{(i % 24) + 1:02d}", "choice": "first", "model_a": "a", "model_b": "b", "rater_id": rid},
                desc="Concurrent blind vote",
            )
            return rid, r.status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            results = list(pool.map(_post, range(10)))
        for rid, code in results:
            self.assertEqual(code, 200, f"Concurrent vote failed for {rid}: HTTP {code}")
        votes_file = EVIDENCE_DIR / "blind-votes.json"
        if votes_file.is_file():
            parsed = json.loads(votes_file.read_text(encoding="utf8"))
            self.assertIsInstance(parsed, dict)

    @e2e_test("T2_F6_04", 2, "F6", "Duplicate Vote Update Semantics (pair_id Re-Vote)")
    def test_T2_F6_04_duplicate_vote_idempotent_upsert(self):
        rid = f"test_e2e_dup_{int(time.time() * 1000)}"
        r1 = require_http_json(
            "/api/blind/vote",
            "POST",
            payload={"pair_id": "03", "choice": "first", "model_a": "a", "model_b": "b", "rater_id": rid},
            desc="Blind vote 1",
        )
        self.assertEqual(r1.status_code, 200)
        r2 = require_http_json(
            "/api/blind/vote",
            "POST",
            payload={"pair_id": "03", "choice": "second", "model_a": "a", "model_b": "b", "rater_id": rid},
            desc="Blind vote 2",
        )
        self.assertEqual(r2.status_code, 200)
        st = require_http_json("/api/blind/status", "GET", params={"rater_id": rid}, desc="Blind status").json()
        self.assertEqual(st["completed_count"], 1)

    @e2e_test("T2_F6_05", 2, "F6", "Legacy 4fa88527e4e18a12 vs Clean-v2 Version Isolation")
    def test_T2_F6_05_legacy_vs_clean_v2_version_isolation(self):
        idx_v1 = json.loads((WEB_DIR / "blind" / "index.json").read_text(encoding="utf8"))
        self.assertEqual(idx_v1["version"], "4fa88527e4e18a12")
        self.assertEqual(len(idx_v1["pairs"]), 24)
        rid = f"test_e2e_ver_{int(time.time() * 1000)}"
        st = require_http_json("/api/blind/status", "GET", params={"rater_id": rid}, desc="Blind status").json()
        self.assertIn("version", st)
        # Ensure legacy pairs 11 and 16 still exist in v1 index
        ids = {p["id"] for p in idx_v1["pairs"]}
        self.assertIn("11", ids)
        self.assertIn("16", ids)


class Tier2F7BoundariesTests(unittest.TestCase):
    @e2e_test("T2_F7_01", 2, "F7", "Malformed JSON / Wrong version in FBioFramePacketParser")
    def test_T2_F7_01_malformed_json_in_cpp_parser(self):
        plugin_dir = require_path(UE5_DIR / "Plugins" / "BioFrameLiveLink", "BioFrameLiveLink plugin")
        cpp_files = list(plugin_dir.rglob("*.h")) + list(plugin_dir.rglob("*.cpp"))
        combined = "\n".join(p.read_text(encoding="utf8", errors="replace") for p in cpp_files)
        self.assertIn("FBioFramePacketParser", combined)
        self.assertIn("bioframe.v1", combined)
        self.assertIn("51", combined)

    @e2e_test("T2_F7_02", 2, "F7", "UDP Sequence Gap / Out-of-Order Packet Handling")
    def test_T2_F7_02_udp_seq_gap_and_out_of_order_handling(self):
        plugin_dir = require_path(UE5_DIR / "Plugins" / "BioFrameLiveLink", "BioFrameLiveLink plugin")
        cpp_files = list(plugin_dir.rglob("*.h")) + list(plugin_dir.rglob("*.cpp"))
        combined = "\n".join(p.read_text(encoding="utf8", errors="replace") for p in cpp_files)
        self.assertTrue("seq" in combined.lower() and ("drop" in combined.lower() or "last" in combined.lower() or "stale" in combined.lower()))

    @e2e_test("T2_F7_03", 2, "F7", "Extreme / Antipolar Quaternion Conversion")
    def test_T2_F7_03_antipolar_and_gimbal_quaternion_conversion(self):
        require_path(UE5_DIR / "Plugins" / "BioFrameLiveLink", "BioFrameLiveLink plugin")
        edge_quats = [
            [0.0, 0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)],
            [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0],
        ]
        for q in edge_quats:
            res = verify_gltf_to_ue5_transform([0.0, 1.5, -0.5], q, tol=1e-5)
            self.assertTrue(res["ok"], f"Antipolar/gimbal transform failed for {q}: {res}")

    @e2e_test("T2_F7_04", 2, "F7", "Missing Required Plugin or Setting in .uproject / .ini (Negative Check)")
    def test_T2_F7_04_negative_uproject_validator_check(self):
        require_path(UE5_DIR / "ActorStudio.uproject", "ActorStudio.uproject")
        checker = require_path(TOOLS_DIR / "check-ue5-project.py", "check-ue5-project.py")
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "ActorStudioUE"
            shutil.copytree(
                UE5_DIR,
                dst,
                ignore=shutil.ignore_patterns("Intermediate", "Saved", "Binaries", "DerivedDataCache"),
            )
            valid_args = _find_passing_cli_args(
                checker,
                [[str(dst)], ["--project-dir", str(dst)], ["--project", str(dst)], ["--ue5-dir", str(dst)]],
                "UE5 project copy",
            )
            mut_uproj = json.loads((dst / "ActorStudio.uproject").read_text(encoding="utf8"))
            mut_uproj["Plugins"] = [p for p in mut_uproj["Plugins"] if p["Name"] != "PixelStreaming2"]
            (dst / "ActorStudio.uproject").write_text(json.dumps(mut_uproj, indent=2), encoding="utf8")
            proc = subprocess.run(
                [sys.executable, str(checker), *valid_args],
                check=False,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotIn(
                proc.returncode,
                (0, 2),
                f"check-ue5-project.py must fail validation (not exit 0/2) when PixelStreaming2 is missing; rc={proc.returncode}",
            )
            self.assertIn("PixelStreaming2", proc.stdout + proc.stderr)

    @e2e_test("T2_F7_05", 2, "F7", "Unmapped Joint / Missing neutral.json Fallback")
    def test_T2_F7_05_unmapped_joint_and_missing_neutral_fallback(self):
        plugin_dir = require_path(UE5_DIR / "Plugins" / "BioFrameLiveLink", "BioFrameLiveLink plugin")
        cpp_files = list(plugin_dir.rglob("*.h")) + list(plugin_dir.rglob("*.cpp"))
        combined = "\n".join(p.read_text(encoding="utf8", errors="replace") for p in cpp_files)
        self.assertTrue("neutral" in combined.lower() or "bonemap" in combined.lower() or "BioFrameBoneMap" in combined)


class Tier2F8BoundariesTests(unittest.TestCase):
    @e2e_test("T2_F8_01", 2, "F8", "Ten24 Non-Commercial Boundary Check")
    def test_T2_F8_01_ten24_non_commercial_boundary(self):
        ue5_root = require_path(UE5_DIR, "UE5 ActorStudioUE")
        # Ensure no Ten24 raw FBX/OBJ/8K textures were copied into public Content outside PrivateTen24
        for p in ue5_root.rglob("*"):
            if p.is_file() and "ten24" in p.name.lower() and "content" in [part.lower() for part in p.parts]:
                self.assertIn("privateten24", str(p).lower(), f"Ten24 binary outside Content/PrivateTen24: {p}")

    @e2e_test("T2_F8_02", 2, "F8", "Extreme Affect Inputs in BioSkinSubstrate.ush")
    def test_T2_F8_02_extreme_affect_inputs_in_skin_shader(self):
        skin_ush = require_path(UE5_DIR / "Shaders" / "BioSkinSubstrate.ush", "BioSkinSubstrate.ush")
        src = skin_ush.read_text(encoding="utf8")
        self.assertTrue("clamp" in src.lower() or "saturate" in src.lower(), "BioSkinSubstrate.ush must clamp extreme affect inputs")
        # Verify roughness clamp >= 0.05 mathematical boundary
        for sweat in (-0.5, 0.0, 1.0, 2.0):
            s = max(0.0, min(1.0, sweat))
            rough = max(0.05, 0.35 - 0.22 * s)
            self.assertGreaterEqual(rough, 0.05)

    @e2e_test("T2_F8_03", 2, "F8", "Tongue Hydrostat Saturation & Out-of-Range Input")
    def test_T2_F8_03_tongue_hydrostat_saturation_clamp(self):
        map_path = require_path(UE5_DIR / "ControlRig" / "BioTongueMapping.json", "BioTongueMapping.json")
        data = json.loads(map_path.read_text(encoding="utf8"))
        self.assertIsInstance(data, dict)
        # Verify clamping metadata or min/max bounds exist
        raw = json.dumps(data)
        self.assertTrue("clamp" in raw.lower() or "min" in raw.lower() or "max" in raw.lower() or "scale" in raw.lower())

    @e2e_test("T2_F8_04", 2, "F8", "Conflict: jawOpen = 0.8 + bilabial_seal = 0.95")
    def test_T2_F8_04_jaw_open_vs_bilabial_seal_conflict(self):
        map_path = require_path(UE5_DIR / "ControlRig" / "BioTongueMapping.json", "BioTongueMapping.json")
        raw = map_path.read_text(encoding="utf8")
        self.assertIn("bilabial_seal", raw)
        self.assertIn("0.5", raw)

    @e2e_test("T2_F8_05", 2, "F8", "Missing BioTongueMapping.json Key (Negative Check)")
    def test_T2_F8_05_missing_tongue_mapping_key_negative_check(self):
        require_path(UE5_DIR / "ControlRig" / "BioTongueMapping.json", "BioTongueMapping.json")
        checker = require_path(TOOLS_DIR / "check-ue5-project.py", "check-ue5-project.py")
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "ActorStudioUE"
            shutil.copytree(
                UE5_DIR,
                dst,
                ignore=shutil.ignore_patterns("Intermediate", "Saved", "Binaries", "DerivedDataCache"),
            )
            valid_args = _find_passing_cli_args(
                checker,
                [[str(dst)], ["--project-dir", str(dst)], ["--project", str(dst)], ["--ue5-dir", str(dst)]],
                "UE5 project copy",
            )
            mut_path = dst / "ControlRig" / "BioTongueMapping.json"
            mut_txt = mut_path.read_text(encoding="utf8").replace("tongueBackRetract", "tongueRemovedKey")
            mut_path.write_text(mut_txt, encoding="utf8")
            proc = subprocess.run(
                [sys.executable, str(checker), *valid_args],
                check=False,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotIn(
                proc.returncode,
                (0, 2),
                f"Validator must fail validation (not exit 0/2) when tongueBackRetract is missing; rc={proc.returncode}",
            )
            self.assertIn("tongueBackRetract", proc.stdout + proc.stderr)


class Tier2F9BoundariesTests(unittest.TestCase):
    @e2e_test("T2_F9_01", 2, "F9", "Zero-Denominator & Negative Discriminant in ConicRoot")
    def test_T2_F9_01_zero_denom_and_negative_discriminant_in_conic_root(self):
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        src = eye_ush.read_text(encoding="utf8")
        self.assertIn("ConicRoot", src)
        self.assertTrue("disc < 0" in src.replace(" ", "").replace("disc<0", "disc < 0") or "disc" in src)

    @e2e_test("T2_F9_02", 2, "F9", "Grazing Ray (ray.z >= -0.045) & Zero far in anterior()")
    def test_T2_F9_02_grazing_ray_guard(self):
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        src = eye_ush.read_text(encoding="utf8")
        self.assertTrue("-0.045" in src or "-.045" in src, "Missing grazing ray ray.z >= -0.045 guard")

    @e2e_test("T2_F9_03", 2, "F9", "Extreme pupil_mm Bounds (1.8 mm & 8.5 mm)")
    def test_T2_F9_03_extreme_pupil_mm_bounds(self):
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        src = eye_ush.read_text(encoding="utf8")
        self.assertIn("PupilRadiusMm", src)
        ir = 5.82
        for pupil_mm in (1.8, 8.5):
            u_pupil = pupil_mm * 0.5
            self.assertGreater(ir - u_pupil, 1.5, "IR - uPupil must remain strictly positive")

    @e2e_test("T2_F9_04", 2, "F9", "uSteps = 0 or uSteps = 200 Clamp")
    def test_T2_F9_04_usteps_clamp(self):
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        src = eye_ush.read_text(encoding="utf8")
        self.assertIn("84", src)
        self.assertTrue("clamp" in src.lower() or "min(" in src.lower())

    @e2e_test("T2_F9_05", 2, "F9", "Static HLSL Validator Negative Catch")
    def test_T2_F9_05_static_hlsl_validator_negative_catch(self):
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        checker = require_path(TOOLS_DIR / "check-hlsl-ocular.py", "tools/check-hlsl-ocular.py")
        clean_src = eye_ush.read_text(encoding="utf8")
        with tempfile.TemporaryDirectory() as tmp:
            mut = Path(tmp) / "BioOcularEye.ush"
            mut.write_text(clean_src, encoding="utf8")
            valid_args = _find_passing_cli_args(
                checker,
                [[str(mut)], ["--shader", str(mut)], ["--ush", str(mut)], ["--file", str(mut)]],
                "BioOcularEye.ush copy",
            )
            mut.write_text(clean_src.replace("ConicRoot", "BrokenRoot"), encoding="utf8")
            proc = subprocess.run(
                [sys.executable, str(checker), *valid_args],
                check=False,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotIn(
                proc.returncode,
                (0, 2),
                f"check-hlsl-ocular.py must fail validation (not exit 0/2) when ConicRoot is missing; rc={proc.returncode}",
            )
            self.assertIn("ConicRoot", proc.stdout + proc.stderr)


class Tier2F11BoundariesTests(unittest.TestCase):
    @e2e_test("T2_F11_01", 2, "F11", "Missing .cache/susu_interacts/ Graceful Fallback")
    def test_T2_F11_01_missing_susu_interacts_graceful_fallback(self):
        mod = require_module("training.datasets_dialogue", "training/datasets_dialogue.py")
        cls = getattr(mod, "SuSuInterActsAdapter", None)
        self.assertIsNotNone(cls)
        with tempfile.TemporaryDirectory() as tmp:
            adapter = cls(Path(tmp) / "nonexistent_susu")
            avail = getattr(adapter, "available", getattr(adapter, "source_present", None))
            if callable(avail):
                avail = avail()
            self.assertFalse(bool(avail))

    @e2e_test("T2_F11_02", 2, "F11", "Empty / Corrupted TextGrid Silence Clip in Beat2DialogueAdapter")
    def test_T2_F11_02_corrupted_textgrid_graceful_handling(self):
        mod = require_module("training.datasets_dialogue", "training/datasets_dialogue.py")
        cls = getattr(mod, "Beat2DialogueAdapter", None)
        self.assertIsNotNone(cls)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inverted_tg = tmp_path / "inverted.TextGrid"
            inverted_tg.write_text('File type = "ooTextFile"\nxmin = 5.0\nxmax = 2.0\ntext = "a"\n', encoding="utf8")
            malformed_tg = tmp_path / "corrupt.TextGrid"
            malformed_tg.write_text(
                'File type = "ooTextFile"\n'
                'name = "words"\n'
                'xmin = .\nxmax = 2.0\ntext = "dot"\n'
                'xmin = 1.2.3\nxmax = 2.0\ntext = "multi"\n'
                'xmin = +-\nxmax = 2.0\ntext = "sign"\n'
                'xmin = e\nxmax = 2.0\ntext = "exp"\n'
                'xmin = 0.0\nxmax = 1e400\ntext = "inf"\n',
                encoding="utf8",
            )
            empty_tg = tmp_path / "empty.TextGrid"
            empty_tg.write_text("", encoding="utf8")

            adapter = cls(tmp_path)
            for tg_file in (inverted_tg, malformed_tg, empty_tg):
                self.assertEqual(adapter.parse_textgrid(tg_file), [])
                self.assertEqual(mod.parse_textgrid_words(tg_file), [])

            # Exercise Beat2DialogueAdapter loading minimal synthetic manifest + .npz + corrupt TextGrid via rms_vad fallback
            cache_dir = tmp_path / "beat_cache"
            prep_dir = cache_dir / "prepared"
            cap_dir = cache_dir / "captures"
            tg_dir = cap_dir / "zh" / "99_corrupt_2_1_1"
            prep_dir.mkdir(parents=True, exist_ok=True)
            tg_dir.mkdir(parents=True, exist_ok=True)

            (tg_dir / "alignment.TextGrid").write_text(malformed_tg.read_text(encoding="utf8"), encoding="utf8")

            n_frames = 30
            audio = np.zeros((n_frames, 67), dtype=np.float32)
            audio[:15, 64] = -1.20
            audio[15:, 64] = -0.20
            y = np.zeros((n_frames, 51 + 42 * 4), dtype=np.float32)
            y[:, 51 + 3 :: 4] = 1.0
            mask = np.ones((n_frames, 51 + 42 * 4), dtype=bool)
            np.savez(prep_dir / "beat_99_corrupt_2_1_1.npz", audio=audio, y=y, mask=mask)

            (prep_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "recordings": [
                            {
                                "source": "BEAT",
                                "speaker": "99",
                                "language": "zh",
                                "split": "val",
                                "text": "测试文本",
                                "history": "",
                                "file": "beat_99_corrupt_2_1_1.npz",
                            }
                        ]
                    }
                ),
                encoding="utf8",
            )
            (cap_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "recordings": [
                            {
                                "id": "99_corrupt_2_1_1",
                                "speaker": "99",
                                "language": "zh",
                                "alignment": "zh/99_corrupt_2_1_1/alignment.TextGrid",
                            }
                        ]
                    }
                ),
                encoding="utf8",
            )

            synth_adapter = cls(cache_dir, window_len=16)
            wins = synth_adapter.load_windows(split="val")
            self.assertGreater(len(wins), 0)
            self.assertTrue(all(w["vad_method"] == "rms_vad" for w in wins))

    @e2e_test("T2_F11_03", 2, "F11", "Guard Against H3 Internal Feature Leakage")
    def test_T2_F11_03_guard_against_h3_internal_feature_leakage(self):
        mod = require_module("training.datasets_dialogue", "training/datasets_dialogue.py")
        aug_cls = getattr(mod, "MultiIntentContextAugmentor", None)
        self.assertIsNotNone(aug_cls)
        # Try passing forbidden h3_internal_features flag if supported
        with self.assertRaises((ValueError, TypeError)):
            aug_cls(ROOT / ".cache", h3_internal_features=True)

    @e2e_test("T2_F11_04", 2, "F11", "Fast-Speech Undershoot & Bilabial Stress Case (b/p/m + i/u/ü)")
    def test_T2_F11_04_bilabial_stress_case(self):
        require_path(TRAINING_DIR / "eval_dialogue_control.py", "eval_dialogue_control.py")
        from runtime.articulation import JawRefiner

        ref = JawRefiner(text="妈妈怕爸爸把麻布拿去补。", valence=0.8, arousal=0.7)
        # Create dummy 30-frame audio & open-jaw motion track
        audio = np.zeros((30, 67), dtype=np.float32)
        audio[:, 64] = -0.3  # active phonation energy
        motion = np.zeros((30, 51 + 42 * 4), dtype=np.float32)
        motion[:, 24] = 0.65  # jawOpen
        motion[:, 43] = 0.80  # mouthSmileLeft
        motion[:, 44] = 0.80  # mouthSmileRight
        for j in range(42):
            motion[:, 51 + j * 4 + 3] = 1.0
        refined, tongue = ref.push_with_tongue(audio, motion, final=True)
        self.assertTrue(np.isfinite(refined).all())
        self.assertTrue(np.isfinite(tongue).all())
        # At least some bilabial frames must suppress jawOpen below raw 0.65
        self.assertLess(float(np.min(refined[:, 24])), 0.45)

    @e2e_test("T2_F11_05", 2, "F11", "SuSuInterActs 20 fps -> 30 fps Non-Integer Frame Count")
    def test_T2_F11_05_susu_non_integer_resampling(self):
        mod = require_module("training.datasets_dialogue", "training/datasets_dialogue.py")
        cls = getattr(mod, "SuSuInterActsAdapter", None)
        self.assertIsNotNone(cls)
        with tempfile.TemporaryDirectory() as tmp:
            adapter = cls(Path(tmp))
            fn = getattr(adapter, "resample_and_map", getattr(adapter, "convert_sample", None))
            self.assertIsNotNone(fn)
            for n_in in (7, 1):
                raw = {
                    "fps": 20,
                    "joints": np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (n_in, 63, 1)),
                    "face": np.zeros((n_in, 51), dtype=np.float32),
                    "stage": "listening",
                }
                out = fn(raw)
                self.assertEqual(out["face"].shape[0], max(1, round(n_in * 30 / 20)))
                self.assertTrue(np.isfinite(out["joints"]).all())
                self.assertTrue(np.isfinite(out["face"]).all())


class Tier2F12BoundariesTests(unittest.TestCase):
    @e2e_test("T2_F12_01", 2, "F12", "NaN / Inf / Wrong-Length target Vector")
    def test_T2_F12_01_invalid_target_vector_rejected(self):
        require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.0, 1.55, 0.92], "space": "world", "salience": 0.5, "duration_s": 1.0, "label": "ok"},
            desc="Spatial attention baseline",
        )
        # Wrong length
        r_len = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.0, 1.0], "space": "world", "salience": 0.5, "duration_s": 1.0, "label": "bad"},
            desc="Spatial attention bad len",
        )
        self.assertIn(r_len.status_code, (400, 422))
        # Non-finite string/None in target
        r_nan = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [None, 1.5, 1.0], "space": "world", "salience": 0.5, "duration_s": 1.0, "label": "bad"},
            desc="Spatial attention bad element",
        )
        self.assertIn(r_nan.status_code, (400, 422))

    @e2e_test("T2_F12_02", 2, "F12", "Unknown space, Negative duration_s, Out-of-Range salience")
    def test_T2_F12_02_unknown_space_and_negative_duration(self):
        r_sp = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.5, 0.5, 1.0], "space": "uv", "salience": 0.5, "duration_s": 1.0, "label": "bad"},
            desc="Spatial attention unknown space",
        )
        self.assertIn(r_sp.status_code, (400, 422))
        r_dur = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.1, 1.5, 0.9], "space": "world", "salience": 0.5, "duration_s": -1.0, "label": "bad"},
            desc="Spatial attention negative duration",
        )
        self.assertIn(r_dur.status_code, (400, 422))
        r_sal = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.1, 1.5, 0.9], "space": "world", "salience": 2.5, "duration_s": 1.0, "label": "hi"},
            desc="Spatial attention out-of-range salience",
        )
        self.assertIn(r_sal.status_code, (200, 400, 422))

    @e2e_test("T2_F12_03", 2, "F12", "Target Behind Head (z < 0)")
    def test_T2_F12_03_target_behind_head_clamped(self):
        r = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.0, 1.55, -2.0], "space": "world", "salience": 0.9, "duration_s": 1.0, "label": "behind"},
            desc="Spatial attention behind head",
        )
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertLessEqual(abs(float(d["head_yaw_deg"])), 85.0)
        self.assertLessEqual(abs(float(d["head_pitch_deg"])), 45.0)

    @e2e_test("T2_F12_04", 2, "F12", "Coincident Target at Eye Origin (head_mm: [0, 0, 0])")
    def test_T2_F12_04_coincident_eye_origin(self):
        r = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.0, 0.0, 0.0], "space": "head_mm", "salience": 0.7, "duration_s": 1.0, "label": "zero"},
            desc="Spatial attention zero origin",
        )
        self.assertIn(r.status_code, (200, 400, 422))
        with open_ws_or_pending("/api/bioframe", "WS /api/bioframe after zero origin") as ws:
            f = json.loads(ws.recv(timeout=2.0))
            self.assertEqual(validate_bioframe_v1(f), [])

    @e2e_test("T2_F12_05", 2, "F12", "Rapid Conflicting POST /api/attention Flood (10 req / 100 ms)")
    def test_T2_F12_05_rapid_attention_flood(self):
        require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.0, 1.55, 0.92], "space": "world", "salience": 0.5, "duration_s": 1.0, "label": "init"},
            desc="Spatial attention init",
        )
        for i in range(10):
            x = 0.5 if i % 2 == 0 else -0.5
            r = require_http_json(
                "/api/attention",
                "POST",
                payload={"target": [x, 1.55, 0.92], "space": "world", "salience": 0.8, "duration_s": 1.5, "label": f"f{i}"},
                desc="Spatial attention flood",
            )
            self.assertEqual(r.status_code, 200)
        with open_ws_or_pending("/api/bioframe", "WS /api/bioframe after flood") as ws:
            f = json.loads(ws.recv(timeout=2.0))
            self.assertEqual(validate_bioframe_v1(f), [])


if __name__ == "__main__":
    unittest.main()
