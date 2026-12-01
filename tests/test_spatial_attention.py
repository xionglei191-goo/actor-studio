"""Automated unit & integration tests for F12: L0/L3 Spatial Attention Target Interface."""
from __future__ import annotations

import math
import threading
import time
import unittest

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation

from runtime.action_director import ActionPlan
from runtime.attention import (
    DEFAULT_HEAD_WORLD_M,
    DEFAULT_INTERLOCUTOR_WORLD_M,
    MAX_HEAD_MM_COORD,
    MAX_WORLD_COORD_M,
    SpatialAttentionController,
    attach_to_broadcaster,
    get_attention_controller,
    project_screen_uv,
    router,
    set_attention_controller,
)
from runtime.bioframe import JOINT_NAMES, validate_bioframe
from runtime.bioframe_stream import _NEUTRAL_FRAME_219, BioFrameBroadcaster
from runtime.ocular_physiology import BinocularOcularSystem, world_m_to_head_mm


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    return app


def _angle_between_deg(v1: list[float], v2: list[float]) -> float:
    a = np.asarray(v1, dtype=np.float64)
    b = np.asarray(v2, dtype=np.float64)
    a /= max(1e-12, float(np.linalg.norm(a)))
    b /= max(1e-12, float(np.linalg.norm(b)))
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


class SpatialAttentionCoordinateTests(unittest.TestCase):
    def test_project_screen_uv_mapping_and_validation(self) -> None:
        center = project_screen_uv(0.5, 0.5)
        for a, b in zip(center, DEFAULT_INTERLOCUTOR_WORLD_M):
            self.assertAlmostEqual(a, b, places=6)

        left_pt = project_screen_uv(0.85, 0.5)
        self.assertGreater(left_pt[0], center[0])
        self.assertAlmostEqual(left_pt[1], center[1], places=6)

        up_pt = project_screen_uv(0.5, 0.15)
        self.assertAlmostEqual(up_pt[0], center[0], places=6)
        self.assertGreater(up_pt[1], center[1])

        down_pt = project_screen_uv(0.5, 0.90)
        self.assertLess(down_pt[1], center[1])

        for bad_u, bad_v in (
            (-0.01, 0.5),
            (1.01, 0.5),
            (0.5, -0.1),
            (0.5, 1.2),
            (True, 0.5),
            (0.5, False),
            (float("nan"), 0.5),
            (0.5, float("inf")),
            ("0.5", 0.5),
            (None, 0.5),
        ):
            with self.assertRaises((ValueError, TypeError)):
                project_screen_uv(bad_u, bad_v)  # type: ignore[arg-type]

    def test_head_mm_roundtrip_with_rotated_head(self) -> None:
        ctrl = SpatialAttentionController()
        ocular = BinocularOcularSystem()
        # Turn head right/left via lateral attention
        ctrl.set_attention([0.55, 1.55, 0.92], space="world", salience=0.9, duration_s=4.0, now=0.0)
        t = 0.0
        for _ in range(45):
            t += 1.0 / 60.0
            res = ctrl.step(1.0 / 60.0, ocular=ocular, now=t)

        # Now specify a target directly in head_mm (e.g. [0, 0, 900]) and check roundtrip
        out = ctrl.set_attention([120.0, -30.0, 850.0], space="head_mm", salience=0.7, duration_s=2.0, now=t)
        self.assertTrue(out["accepted"])
        q_head = res["head_world_quat_xyzw"]
        back_mm = world_m_to_head_mm(out["target_world"], DEFAULT_HEAD_WORLD_M, q_head)
        for got, exp in zip(back_mm, [120.0, -30.0, 850.0]):
            self.assertAlmostEqual(got, exp, places=4)

    def test_set_attention_uv_delegation(self) -> None:
        ctrl = SpatialAttentionController()
        res = ctrl.set_attention_uv(0.9, 0.25, salience=0.88, duration_s=3.0, label="poster", now=1.0)
        self.assertTrue(res["accepted"])
        self.assertEqual(res["label"], "poster")
        self.assertGreater(res["target_world"][0], DEFAULT_INTERLOCUTOR_WORLD_M[0])
        self.assertGreater(res["target_world"][1], DEFAULT_INTERLOCUTOR_WORLD_M[1])
        self.assertGreater(res["head_yaw_deg"], 12.0)


class SpatialAttentionRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_ctrl = get_attention_controller()
        self.ctrl = SpatialAttentionController()
        set_attention_controller(self.ctrl)
        self.client = TestClient(_build_test_app())

    def tearDown(self) -> None:
        set_attention_controller(self._prev_ctrl)

    def test_post_and_get_attention_world_and_head_mm(self) -> None:
        r0 = self.client.get("/api/attention")
        self.assertEqual(r0.status_code, 200)
        self.assertEqual(r0.json()["target_world"], list(DEFAULT_INTERLOCUTOR_WORLD_M))

        r1 = self.client.post(
            "/api/attention",
            json={"target": [0.45, 1.50, 0.85], "space": "world", "salience": 0.85, "duration_s": 2.0, "label": "cup"},
        )
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertTrue(d1["accepted"])
        self.assertEqual(d1["target_world"], [0.45, 1.50, 0.85])
        self.assertGreater(d1["head_yaw_deg"], 12.0)
        self.assertIn("head_pitch_deg", d1)
        self.assertEqual(d1["mode"], "eye_head")

        r_get = self.client.get("/api/attention")
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(r_get.json()["label"], "cup")
        self.assertEqual(r_get.json()["target_world"], [0.45, 1.50, 0.85])

        r2 = self.client.post(
            "/api/attention",
            json={"target": [120.0, -30.0, 850.0], "space": "head_mm", "salience": 0.6, "duration_s": 1.0, "label": "desk"},
        )
        self.assertEqual(r2.status_code, 200)
        d2 = r2.json()
        self.assertTrue(d2["accepted"])
        self.assertEqual(len(d2["target_world"]), 3)

        # Optional uv field without space="uv" works when target is absent
        r_uv = self.client.post(
            "/api/attention",
            json={"uv": [0.2, 0.4], "salience": 0.9, "duration_s": 2.5, "label": "screen_left"},
        )
        self.assertEqual(r_uv.status_code, 200)
        self.assertLess(r_uv.json()["target_world"][0], 0.0)

    def test_strict_validation_zero_state_mutation(self) -> None:
        r_ok = self.client.post(
            "/api/attention",
            json={"target": [0.22, 1.50, 0.95], "space": "world", "salience": 0.65, "duration_s": 5.0, "label": "anchor"},
        )
        self.assertEqual(r_ok.status_code, 200)
        snap = self.client.get("/api/attention").json()

        invalid_json_bodies = (
            {},
            {"target": [0.0, 1.0]},
            {"target": [0.0, 1.0, 2.0, 3.0]},
            {"target": [None, 1.5, 1.0]},
            {"target": [True, 1.5, 1.0]},
            {"target": ["0.1", 1.5, 1.0]},
            {"target": "not_a_vec"},
            {"target": {"x": 0.1, "y": 1.5, "z": 1.0}},
            {"target": [0.5, 0.5, 1.0], "space": "uv", "salience": 0.5, "duration_s": 1.0},
            {"uv": [0.5, 0.5], "space": "uv", "salience": 0.5, "duration_s": 1.0},
            {"target": [0.1, 1.5, 0.9], "space": None},
            {"target": [0.1, 1.5, 0.9], "space": 123},
            {"target": [0.1, 1.5, 0.9], "space": "world", "duration_s": -1.0},
            {"target": [0.1, 1.5, 0.9], "space": "world", "duration_s": 0.0},
            {"target": [0.1, 1.5, 0.9], "space": "world", "duration_s": True},
            {"target": [0.1, 1.5, 0.9], "space": "world", "duration_s": "2.0"},
            {"target": [0.1, 1.5, 0.9], "space": "world", "salience": 2.5},
            {"target": [0.1, 1.5, 0.9], "space": "world", "salience": -0.1},
            {"target": [0.1, 1.5, 0.9], "space": "world", "salience": True},
            {"target": [0.1, 1.5, 0.9], "space": "world", "salience": "0.5"},
            {"target": [0.1, 1.5, 0.9], "space": "world", "label": True},
            {"target": [0.1, 1.5, 0.9], "space": "world", "label": 99},
            ["not", "an", "object"],
        )
        for bad_payload in invalid_json_bodies:
            resp = self.client.post("/api/attention", json=bad_payload)
            self.assertEqual(resp.status_code, 422, f"Expected 422 for {bad_payload!r}, got {resp.status_code}: {resp.text}")
            cur = self.client.get("/api/attention").json()
            self.assertEqual(cur["target_world"], snap["target_world"])
            self.assertEqual(cur["salience"], snap["salience"])
            self.assertEqual(cur["label"], snap["label"])
            self.assertEqual(cur["mode"], snap["mode"])

        # Raw non-finite JSON constants & malformed JSON
        for raw_text, expected_status in (
            ('{"target":[NaN,1.5,1.0],"space":"world"}', 422),
            ('{"target":[0.0,Infinity,1.0],"space":"world"}', 422),
            ('{"target":[0.0,1.5,-Infinity],"space":"world"}', 422),
            ('{"target":[0.0,1.5,1.0],"salience":NaN}', 422),
            ('{malformed json', 400),
            ('', 422),
        ):
            resp = self.client.post("/api/attention", content=raw_text, headers={"Content-Type": "application/json"})
            self.assertEqual(resp.status_code, expected_status, f"Unexpected status for raw={raw_text!r}")
            cur = self.client.get("/api/attention").json()
            self.assertEqual(cur["target_world"], snap["target_world"])
            self.assertEqual(cur["label"], snap["label"])

    def test_extreme_float_bounds_and_ambiguous_target_uv_zero_mutation(self) -> None:
        r_ok = self.client.post(
            "/api/attention",
            json={"target": [0.18, 1.52, 0.96], "space": "world", "salience": 0.7, "duration_s": 5.0, "label": "safe"},
        )
        self.assertEqual(r_ok.status_code, 200)
        snap = self.client.get("/api/attention").json()

        ocular = BinocularOcularSystem()
        rejected_payloads = (
            {"target": [10**400, 1.5, 1.0]},
            {"target": [0.1, 1.5, 1.0], "salience": 10**400},
            {"target": [1e308, 1e308, 1e308]},
            {"target": [1e9, 0.0, 0.0]},
            {"target": [-(MAX_WORLD_COORD_M * 1.01), 0.0, 0.0], "space": "world"},
            {"target": [-1e10, 0.0, 0.0], "space": "head_mm"},
            {"target": [MAX_HEAD_MM_COORD, MAX_HEAD_MM_COORD, MAX_HEAD_MM_COORD], "space": "head_mm"},
            {"target": [0.1, 1.5, 1.0], "uv": [0.5, 0.5]},
            {"target": [0.1, 1.5, 1.0], "uv": [999.0, -5.0]},
            {"target": [0.1, 1.5, 1.0], "uv": None},
        )
        for bad_payload in rejected_payloads:
            resp = self.client.post("/api/attention", json=bad_payload)
            self.assertEqual(
                resp.status_code,
                422,
                f"Expected 422 for {bad_payload!r}, got {resp.status_code}: {resp.text}",
            )
            cur = self.client.get("/api/attention").json()
            self.assertEqual(cur["target_world"], snap["target_world"])
            self.assertEqual(cur["salience"], snap["salience"])
            self.assertEqual(cur["label"], snap["label"])
            self.assertEqual(cur["mode"], snap["mode"])
            step_out = self.ctrl.step(1.0 / 60.0, ocular=ocular)
            self.assertEqual(step_out["target_world"], snap["target_world"])
            self.assertTrue(all(math.isfinite(x) for x in step_out["ocular"]["gaze_target_mm"]))
            self.assertTrue(all(math.isfinite(x) for x in step_out["ocular"]["left_eye_dir"]))

        # Boundary valid coordinate at MAX_WORLD_COORD_M must step without overflow or TypeError
        r_max = self.client.post(
            "/api/attention",
            json={"target": [MAX_WORLD_COORD_M, 0.0, 1.0], "space": "world", "salience": 0.9, "duration_s": 2.0},
        )
        self.assertEqual(r_max.status_code, 200)
        step_max = self.ctrl.step(1.0 / 60.0, ocular=ocular)
        self.assertTrue(all(math.isfinite(x) for x in step_max["ocular"]["gaze_target_mm"]))
        self.assertTrue(math.isfinite(step_max["ocular"]["pupil_mm"]))

        # Step scalar hygiene: reject non-finite/bool arousal or restraint
        for bad_kw in (
            {"arousal": float("nan")},
            {"arousal": float("inf")},
            {"arousal": True},
            {"restraint": float("nan")},
            {"restraint": float("-inf")},
            {"restraint": False},
        ):
            with self.assertRaises((ValueError, TypeError)):
                self.ctrl.step(1.0 / 60.0, ocular=ocular, **bad_kw)  # type: ignore[arg-type]

    def test_rear_target_coincident_origin_and_rapid_flood(self) -> None:
        # Rear target z < 0 must trigger clamped head turn instead of collapsing to 0
        r_rear = self.client.post(
            "/api/attention",
            json={"target": [0.0, 1.55, -2.0], "space": "world", "salience": 0.9, "duration_s": 1.0, "label": "behind"},
        )
        self.assertEqual(r_rear.status_code, 200)
        d_rear = r_rear.json()
        self.assertGreater(abs(d_rear["head_yaw_deg"]), 45.0)
        self.assertLessEqual(abs(d_rear["head_yaw_deg"]), 70.0)
        self.assertLessEqual(abs(d_rear["head_pitch_deg"]), 30.0)

        # Coincident origin [0, 0, 0] in head_mm
        r_zero = self.client.post(
            "/api/attention",
            json={"target": [0.0, 0.0, 0.0], "space": "head_mm", "salience": 0.7, "duration_s": 1.0, "label": "zero"},
        )
        self.assertEqual(r_zero.status_code, 200)
        self.assertTrue(all(math.isfinite(x) for x in r_zero.json()["target_world"]))

        # Rapid 10-request conflicting flood
        for i in range(10):
            x = 0.5 if i % 2 == 0 else -0.5
            r_flood = self.client.post(
                "/api/attention",
                json={"target": [x, 1.55, 0.92], "space": "world", "salience": 0.8, "duration_s": 1.5, "label": f"f{i}"},
            )
            self.assertEqual(r_flood.status_code, 200)
        st = self.client.get("/api/attention").json()
        self.assertEqual(st["label"], "f9")
        self.assertEqual(st["target_world"], [-0.5, 1.55, 0.92])


class SpatialAttentionBiomechanicsTests(unittest.TestCase):
    def test_fast_eye_lead_and_thresholded_eye_head_vor_coordination(self) -> None:
        ctrl = SpatialAttentionController()
        ocular = BinocularOcularSystem()

        # Stabilize on interlocutor first
        t = 0.0
        for _ in range(30):
            t += 1.0 / 60.0
            res_base = ctrl.step(1.0 / 60.0, ocular=ocular, now=t)
        base_dir = res_base["ocular"]["left_eye_dir"]

        # 1. Small target [0.08, 1.55, 0.92] with salience=0.4 -> eye-only (< 1.5 deg head turn)
        small = ctrl.set_attention([0.08, 1.55, 0.92], space="world", salience=0.4, duration_s=1.0, label="near", now=t)
        self.assertEqual(small["mode"], "eye_only")
        self.assertLess(abs(small["head_yaw_deg"]), 1.5)
        for _ in range(30):
            t += 1.0 / 60.0
            r_small = ctrl.step(1.0 / 60.0, ocular=ocular, now=t)
        self.assertEqual(r_small["head_yaw_deg"], 0.0)

        # Reset to interlocutor
        ctrl.set_attention(DEFAULT_INTERLOCUTOR_WORLD_M, space="world", salience=0.5, duration_s=1.0, label="center", now=t)
        for _ in range(30):
            t += 1.0 / 60.0
            base_res = ctrl.step(1.0 / 60.0, ocular=ocular, now=t)
        base_dir = base_res["ocular"]["left_eye_dir"]

        # 2. Large target [0.55, 1.55, 0.92], salience=0.85 -> fast eye lead + 150ms head lag + 72% head+spine follow
        t_onset = t
        big = ctrl.set_attention([0.55, 1.55, 0.92], space="world", salience=0.85, duration_s=2.0, label="door", now=t_onset)
        self.assertEqual(big["mode"], "eye_head")
        self.assertGreater(big["head_yaw_deg"], 12.0)

        eye_moved_ms = None
        saccade_onset_ms = None
        head_before_lag_deg = 0.0
        for _ in range(90):
            t += 1.0 / 60.0
            elapsed_ms = (t - t_onset) * 1000.0
            res = ctrl.step(1.0 / 60.0, ocular=ocular, now=t)
            if saccade_onset_ms is None and ocular.left.mode == "saccade":
                saccade_onset_ms = elapsed_ms
            ang = _angle_between_deg(base_dir, res["ocular"]["left_eye_dir"])
            if eye_moved_ms is None and ang > 2.0:
                eye_moved_ms = elapsed_ms
            if elapsed_ms <= 120.0:
                head_before_lag_deg = max(head_before_lag_deg, abs(res["head_yaw_deg"]))

        self.assertIsNotNone(saccade_onset_ms)
        self.assertLessEqual(saccade_onset_ms, 40.0)
        self.assertIsNotNone(eye_moved_ms)
        self.assertLessEqual(eye_moved_ms, 60.0)
        # Head must wait during the 120-250 ms lag window
        self.assertAlmostEqual(head_before_lag_deg, 0.0, places=5)

        # After 1.5s, head + spine2 should cover ~72% (65%-75%) of total angle & VOR keeps world target locked
        raw_yaw_deg = math.degrees(
            math.atan2(0.55 - DEFAULT_HEAD_WORLD_M[0], 0.92 - DEFAULT_HEAD_WORLD_M[2])
        )
        total_turn_deg = res["head_yaw_deg"] + res["spine2_yaw_deg"]
        follow_ratio = total_turn_deg / raw_yaw_deg
        self.assertGreaterEqual(follow_ratio, 0.65)
        self.assertLessEqual(follow_ratio, 0.75)
        self.assertEqual(res["ocular"]["gaze_target_world"], [0.55, 1.55, 0.92])
        # With VOR head+spine turn, eye-in-head gaze_target_mm is brought closer to center (within ~25%..35% residual)
        eye_in_head_yaw_deg = math.degrees(
            math.atan2(res["ocular"]["gaze_target_mm"][0], res["ocular"]["gaze_target_mm"][2])
        )
        self.assertLess(abs(eye_in_head_yaw_deg), 0.40 * raw_yaw_deg)

    def test_expiry_returns_to_interlocutor_and_broadcaster_4stage_preemption(self) -> None:
        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        ctrl = SpatialAttentionController()
        attach_to_broadcaster(bc, ctrl)

        t = time.perf_counter()
        res_set = bc.set_attention([0.50, 1.55, 0.92], space="world", salience=0.85, duration_s=0.8, label="tmp")
        self.assertTrue(res_set["accepted"])

        # Step 0.4s (active) -> gaze_target_world should be [0.50, 1.55, 0.92]
        for _ in range(24):
            t += 1.0 / 60.0
            f = bc.step_frame(1.0 / 60.0, timestamp_now=t)
            self.assertTrue(validate_bioframe(f.to_dict()))
        self.assertAlmostEqual(f.l3_organs.gaze_target_world[0], 0.50, places=4)

        # Step another 1.2s (total 1.6s > 0.8s duration) -> must return within 0.15m of [0.0, 1.55, 0.92]
        for _ in range(72):
            t += 1.0 / 60.0
            f = bc.step_frame(1.0 / 60.0, timestamp_now=t)
            self.assertTrue(validate_bioframe(f.to_dict()))
        dist = float(np.linalg.norm(np.asarray(f.l3_organs.gaze_target_world) - np.asarray(DEFAULT_INTERLOCUTOR_WORLD_M)))
        self.assertLess(dist, 0.15)
        self.assertLess(abs(bc._head_yaw_offset), 0.02)

        # Now test ActionDirector 4-stage preemption & smoothness
        bc.set_attention([0.60, 1.55, 0.92], space="world", salience=0.9, duration_s=4.0, label="lamp")
        for _ in range(45):
            t += 1.0 / 60.0
            f = bc.step_frame(1.0 / 60.0, timestamp_now=t)
        self.assertGreater(f.l3_organs.gaze_target_world[0], 0.3)

        neutral_head = Rotation.from_quat(_NEUTRAL_FRAME_219[51:55])
        neutral_spine2_idx = JOINT_NAMES.index("Spine2")
        neutral_spine2 = Rotation.from_quat(
            _NEUTRAL_FRAME_219[51 + neutral_spine2_idx * 4 : 51 + (neutral_spine2_idx + 1) * 4]
        )
        head_angle_before_speech = math.degrees((Rotation.from_quat(f.l1_body["Head"]) * neutral_head.inv()).magnitude())
        spine2_angle_before_speech = math.degrees((Rotation.from_quat(f.l1_body["Spine2"]) * neutral_spine2.inv()).magnitude())
        self.assertGreater(head_angle_before_speech, 8.0)
        self.assertGreater(spine2_angle_before_speech, 1.5)

        plan = ActionPlan(
            objective="试探并回应",
            arousal=0.65,
            valence=-0.35,
            restraint=0.78,
            tts_instruct="克制试探",
            archetype="restrained_conflict",
            discourse_cues={"hesitation": True, "subtext_conflict": True},
        )
        utt_id = bc.start_utterance("utt_preempt", plan, pre_duration_s=0.30, post_duration_s=0.60)
        bc.push_speech_chunk(
            utt_id,
            np.tile(_NEUTRAL_FRAME_219, (18, 1)),
            np.zeros((18, 4), dtype=np.float32),
            np.zeros(18, dtype=np.float32),
            sample_start=0,
            pcm_samples=14400,
            sample_rate=24000,
        )
        bc.finish_utterance(utt_id)

        saw_pre_speech_preempt = False
        saw_speaking_preempt = False
        prev_stage = None
        prev_yaw = None
        boundary_jump_deg = None

        for _ in range(110):
            t += 1.0 / 60.0
            f = bc.step_frame(1.0 / 60.0, timestamp_now=t)
            fd = f.to_dict()
            self.assertTrue(validate_bioframe(fd))
            stage = fd["clock"]["stage"]
            if stage == "pre_speech" and abs(fd["l3_organs"]["gaze_target_world"][0]) < 0.2:
                saw_pre_speech_preempt = True
            if stage == "speaking" and abs(fd["l3_organs"]["gaze_target_world"][0]) < 0.2:
                saw_speaking_preempt = True
            yaw = float((Rotation.from_quat(fd["l1_body"]["Head"]) * neutral_head.inv()).as_euler("yxz", degrees=True)[0])
            if prev_stage == "post_speech" and stage == "listening":
                boundary_jump_deg = abs(yaw - prev_yaw)
            prev_stage = stage
            prev_yaw = yaw

        self.assertTrue(saw_pre_speech_preempt)
        self.assertTrue(saw_speaking_preempt)
        self.assertIsNotNone(boundary_jump_deg)
        self.assertLessEqual(boundary_jump_deg, 1.0)

        # Interrupt clears head offsets cleanly
        bc.set_attention([0.60, 1.55, 0.92], space="world", salience=0.9, duration_s=4.0, label="lamp2")
        for _ in range(30):
            t += 1.0 / 60.0
            bc.step_frame(1.0 / 60.0, timestamp_now=t)
        bc.interrupt()
        self.assertEqual(bc._head_yaw_offset, 0.0)
        self.assertEqual(bc._head_pitch_offset, 0.0)

    def test_pure_dt_stepping_without_now_expiry_and_lag(self) -> None:
        ctrl = SpatialAttentionController()
        ocular = BinocularOcularSystem()
        ctrl.set_attention([0.55, 1.55, 0.92], space="world", salience=0.85, duration_s=0.8, label="dt_only")
        # First 6 frames (0.10 s < 0.15 s lag) must keep head at 0 deg
        for _ in range(6):
            res = ctrl.step(1.0 / 60.0, ocular=ocular)
            self.assertEqual(res["head_yaw_deg"], 0.0)
        # Step to 0.60 s (< 0.80 s) -> head is turning toward target
        for _ in range(30):
            res = ctrl.step(1.0 / 60.0, ocular=ocular)
        self.assertGreater(res["head_yaw_deg"], 10.0)
        # Step another 1.0 s (total 1.6 s > 0.8 s) -> expired back to interlocutor
        for _ in range(60):
            res = ctrl.step(1.0 / 60.0, ocular=ocular)
        self.assertEqual(res["target_world"], list(DEFAULT_INTERLOCUTOR_WORLD_M))
        self.assertLess(abs(res["head_yaw_deg"]), 1.0)

    def test_pitch_signs_thread_safety_and_broadcaster_no_mutation_on_error(self) -> None:
        ctrl = SpatialAttentionController()
        up = ctrl.set_attention([0.0, 2.20, 0.92], space="world", salience=0.9, duration_s=2.0, label="up", now=0.0)
        self.assertGreater(up["head_pitch_deg"], 10.0)
        down = ctrl.set_attention([0.0, 0.70, 0.92], space="world", salience=0.9, duration_s=2.0, label="down", now=0.1)
        self.assertLess(down["head_pitch_deg"], -10.0)

        # Attached broadcaster validation preserves attributes on bad input
        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        attach_to_broadcaster(bc, ctrl)
        bc.set_attention([0.20, 1.50, 0.95], space="world", salience=0.65, duration_s=5.0, label="baseline")
        snap_world = list(bc._attention_world)
        snap_sal = bc._attention_salience
        snap_lbl = bc._attention_label
        snap_exp = bc._attention_expires_at
        for bad_kwargs in (
            {"target": [0.1, 1.5, 0.9], "space": "uv"},
            {"target": [0.1, 1.5, 0.9], "salience": True},
            {"target": [0.1, 1.5, 0.9], "salience": 1.5},
            {"target": [0.1, 1.5, 0.9], "duration_s": 0.0},
            {"target": [0.1, float("nan"), 0.9]},
            {"target": [0.1, 1.5, 0.9], "label": False},
        ):
            with self.assertRaises((ValueError, TypeError)):
                bc.set_attention(**bad_kwargs)  # type: ignore[arg-type]
            self.assertEqual(bc._attention_world, snap_world)
            self.assertEqual(bc._attention_salience, snap_sal)
            self.assertEqual(bc._attention_label, snap_lbl)
            self.assertEqual(bc._attention_expires_at, snap_exp)

        # Concurrent set_attention / step_frame / get_state stress check
        errors: list[Exception] = []

        def _writer() -> None:
            try:
                for i in range(40):
                    x = 0.45 if i % 2 == 0 else -0.45
                    bc.set_attention([x, 1.55, 0.92], space="world", salience=0.85, duration_s=1.0, label=f"w{i}")
                    time.sleep(0.001)
            except (ValueError, TypeError, RuntimeError, AssertionError) as exc:  # pragma: no cover
                errors.append(exc)

        def _stepper() -> None:
            try:
                for _ in range(60):
                    fr = bc.step_frame(1.0 / 60.0)
                    if not validate_bioframe(fr.to_dict()):
                        raise AssertionError("Invalid BioFrame under concurrent attention updates")
                    _ = ctrl.get_state()
                    time.sleep(0.001)
            except (ValueError, TypeError, RuntimeError, AssertionError) as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=_writer)
        t2 = threading.Thread(target=_stepper)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
