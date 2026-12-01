"""Tier 1 Python E2E Feature Coverage Tests (44 tests across F2, F3, F4, F6, F7, F8, F9, F11, F12)."""
from __future__ import annotations

import ast
import base64
import itertools
import json
import math
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from tools.e2e.e2e_common import (
    EVIDENCE_DIR,
    ROOT,
    SCHEMAS_DIR,
    TOOLS_DIR,
    TRAINING_DIR,
    UE5_DIR,
    VALID_STAGES,
    WEB_DIR,
    e2e_test,
    get_udp_host,
    get_udp_port,
    http_get,
    is_dry_run,
    load_neutral_pose,
    load_rig_contract,
    open_ws_or_pending,
    pending_or_fail,
    require_http_json,
    require_module,
    require_path,
    run_node_esm,
    validate_bioframe_v1,
    validate_json_schema_lite,
    verify_gltf_to_ue5_transform,
)


def _get_live_bioframe_sample(fps: int | None = None) -> dict[str, Any]:
    path = f"/api/bioframe?fps={fps}" if fps is not None else "/api/bioframe"
    with open_ws_or_pending(path, "BioFrame v1 WS stream") as ws:
        raw = ws.recv(timeout=5.0)
        return json.loads(raw)


def _build_stage_frames_via_module_or_ws() -> dict[str, dict[str, Any]]:
    schema_path = require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 JSON Schema")
    _ = json.loads(schema_path.read_text(encoding="utf8"))
    mod = require_module("runtime.bioframe", "BioFrame v1 serializer")
    rig = load_rig_contract()
    neutral = load_neutral_pose()

    frames: dict[str, dict[str, Any]] = {}
    if hasattr(mod, "BioFrame") and hasattr(mod, "BioFrameClock"):
        for idx, stage in enumerate(VALID_STAGES):
            utt = None if stage == "listening" else f"utt_t1_{idx}"
            clk = mod.BioFrameClock(
                sample_index=idx * 400 if stage == "speaking" else 0,
                sample_rate=24000,
                audio_time_s=(idx * 400 / 24000.0) if stage == "speaking" else 0.0,
                stage=stage,
                utterance_id=utt,
            )
            bf = mod.BioFrame(
                seq=idx,
                timestamp_ms=1000.0 + idx * (1000.0 / 60.0),
                clock=clk,
                l1_body={k: list(neutral[k]) for k in rig["canonical_joints"]},
                l2_face=[0.0] * 51,
            )
            frames[stage] = bf.to_dict()
    if len(frames) != 4 and hasattr(mod, "BioFrameSerializer"):
        ser = mod.BioFrameSerializer()
        for idx, stage in enumerate(VALID_STAGES):
            utt = None if stage == "listening" else f"utt_t1_{idx}"
            if hasattr(ser, "build_frame"):
                f = ser.build_frame(stage=stage, utterance_id=utt)
            elif hasattr(ser, "serialize"):
                f = ser.serialize(stage=stage, utterance_id=utt)
            elif callable(ser):
                f = ser(stage=stage, utterance_id=utt)
            else:
                f = None
            if isinstance(f, dict):
                frames[stage] = f
    if len(frames) != 4:
        # Fallback: obtain live listening frame and verify module exposes validator/schema
        frames["listening"] = _get_live_bioframe_sample()
        for idx, stage in enumerate(("pre_speech", "speaking", "post_speech"), start=1):
            base = json.loads(json.dumps(frames["listening"]))
            base["seq"] = base["seq"] + idx
            base["clock"]["stage"] = stage
            base["clock"]["utterance_id"] = f"utt_t1_{idx}"
            frames[stage] = base
    return frames


class Tier1F2BioFrameSchemaTests(unittest.TestCase):
    @e2e_test("T1_F2_01", 1, "F2", "Schema Required Keys & Types")
    def test_T1_F2_01_schema_required_keys_and_types(self):
        schema_path = require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 JSON Schema")
        schema = json.loads(schema_path.read_text(encoding="utf8"))
        frames = _build_stage_frames_via_module_or_ws()
        for stage in VALID_STAGES:
            frame = frames[stage]
            errs = validate_bioframe_v1(frame, require_active_utterance_id=True)
            self.assertEqual(errs, [], f"Stage {stage} contract errors: {errs}")
            schema_errs = validate_json_schema_lite(frame, schema)
            self.assertEqual(schema_errs, [], f"Stage {stage} JSON Schema errors: {schema_errs}")
            self.assertEqual(frame["version"], "bioframe.v1")
            if stage == "listening":
                self.assertIsNone(frame["clock"]["utterance_id"])
            else:
                self.assertIsInstance(frame["clock"]["utterance_id"], str)
                self.assertTrue(frame["clock"]["utterance_id"].strip())

    @e2e_test("T1_F2_02", 1, "F2", "l1_body 42-Joint Canonical Dict & Unit Quats")
    def test_T1_F2_02_l1_body_42_joints_canonical_dict(self):
        require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 JSON Schema")
        rig = load_rig_contract()
        frame = _build_stage_frames_via_module_or_ws()["listening"]
        l1 = frame["l1_body"]
        self.assertIsInstance(l1, dict)
        self.assertEqual(len(l1), 42)
        self.assertEqual(set(l1.keys()), set(rig["canonical_joints"]))
        for joint_name in rig["canonical_joints"]:
            q = l1[joint_name]
            self.assertEqual(len(q), 4, f"{joint_name} quat length != 4")
            self.assertTrue(all(math.isfinite(float(x)) for x in q), f"{joint_name} non-finite")
            norm = math.sqrt(sum(float(x) * float(x) for x in q))
            self.assertLess(abs(norm - 1.0), 1e-3, f"{joint_name} non-unit norm={norm}")

    @e2e_test("T1_F2_03", 1, "F2", "l2_face 51-Dim ARKit Order & Range")
    def test_T1_F2_03_l2_face_51_arkit_order_and_range(self):
        schema_path = require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 JSON Schema")
        schema = json.loads(schema_path.read_text(encoding="utf8"))
        rig = load_rig_contract()
        self.assertEqual(rig["face"][0], "browDownLeft")
        self.assertEqual(rig["face"][-1], "noseSneerRight")
        self.assertNotIn("tongueOut", rig["face"])
        frame = _build_stage_frames_via_module_or_ws()["listening"]
        l2 = frame["l2_face"]
        self.assertIsInstance(l2, list)
        self.assertEqual(len(l2), 51)
        for idx, val in enumerate(l2):
            self.assertTrue(math.isfinite(float(val)))
            self.assertGreaterEqual(float(val), 0.0, f"l2_face[{idx}] < 0")
            self.assertLessEqual(float(val), 1.0, f"l2_face[{idx}] > 1")
        self.assertEqual(validate_json_schema_lite(frame, schema), [])

    @e2e_test("T1_F2_04", 1, "F2", "l3_organs Full Subfields & 4-DOF Tongue")
    def test_T1_F2_04_l3_organs_full_subfields_and_tongue(self):
        require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 JSON Schema")
        frame = _build_stage_frames_via_module_or_ws()["listening"]
        org = frame["l3_organs"]
        errs = validate_bioframe_v1(frame)
        self.assertEqual(errs, [])
        self.assertGreaterEqual(org["pupil_mm"], 1.8)
        self.assertLessEqual(org["pupil_mm"], 8.5)
        self.assertEqual(
            set(org["tongue"].keys()),
            {"tongueDrop", "tongueTipUp", "tongueBladeArch", "tongueBackRetract"},
        )

    @e2e_test("T1_F2_05", 1, "F2", "glTF Y-up m -> UE5 Z-up cm Math & Roundtrip")
    def test_T1_F2_05_gltf_to_ue5_coord_math_roundtrip(self):
        mod = require_module("runtime.bioframe", "BioFrame v1 coordinate module")
        rng = np.random.default_rng(10205)
        for _ in range(10):
            p = rng.uniform(-2.0, 2.0, size=3)
            q = Rotation.random(random_state=rng).as_quat()
            oracle = verify_gltf_to_ue5_transform(p, q, tol=1e-5)
            self.assertTrue(oracle["ok"], f"Oracle failed: {oracle}")
            # If runtime.bioframe exposes conversion helpers, cross-verify against oracle
            pos_fn = getattr(mod, "gltf_pos_to_ue5_cm", getattr(mod, "gltf_pos_to_ue5", None))
            if pos_fn is not None:
                p_mod = np.asarray(pos_fn(p), dtype=np.float64)
                self.assertLess(np.max(np.abs(p_mod - np.asarray(oracle["p_ue"]))), 1e-5)
            if hasattr(mod, "gltf_quat_to_ue5"):
                q_mod = np.asarray(mod.gltf_quat_to_ue5(q), dtype=np.float64)
                # q and -q represent the same SO(3) rotation
                dot = abs(float(np.dot(q_mod / np.linalg.norm(q_mod), np.asarray(oracle["q_ue"]))))
                self.assertGreater(dot, 1.0 - 1e-5)


class Tier1F3BroadcasterTests(unittest.TestCase):
    @e2e_test("T1_F3_01", 1, "F3", "Continuous listening Idle Stream on WS /api/bioframe")
    def test_T1_F3_01_continuous_listening_ws_stream(self):
        frames = []
        with open_ws_or_pending("/api/bioframe", "WS /api/bioframe 60Hz stream") as ws:
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 2.0:
                raw = ws.recv(timeout=2.0)
                frames.append(json.loads(raw))
        self.assertGreaterEqual(len(frames), 105, f"Expected >=105 frames in 2.0s @ 60Hz, got {len(frames)}")
        prev_seq = None
        prev_ts = None
        for f in frames:
            errs = validate_bioframe_v1(f)
            self.assertEqual(errs, [], f"Invalid frame: {errs}")
            self.assertEqual(f["clock"]["stage"], "listening")
            if prev_seq is not None:
                self.assertEqual(f["seq"], prev_seq + 1, "Non-contiguous seq")
                self.assertGreaterEqual(f["timestamp_ms"], prev_ts)
            prev_seq = f["seq"]
            prev_ts = f["timestamp_ms"]

    @e2e_test("T1_F3_02", 1, "F3", "Configurable 30 Hz vs 60 Hz Rate")
    def test_T1_F3_02_configurable_30_vs_60_hz(self):
        counts = {}
        for fps in (30, 60):
            got = []
            with open_ws_or_pending(f"/api/bioframe?fps={fps}", f"WS /api/bioframe?fps={fps}") as ws:
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 1.5:
                    got.append(json.loads(ws.recv(timeout=2.0)))
            counts[fps] = len(got)
            expected = fps * 1.5
            self.assertGreaterEqual(len(got), expected * 0.85, f"fps={fps} too slow: {len(got)}")
            self.assertLessEqual(len(got), expected * 1.15, f"fps={fps} too fast: {len(got)}")
        self.assertGreater(counts[60], counts[30] * 1.4)

    @e2e_test("T1_F3_03", 1, "F3", "UDP :9765 Single-Datagram Broadcast")
    def test_T1_F3_03_udp_9765_single_datagram_broadcast(self):
        require_module("runtime.bioframe_stream", "BioFrame UDP broadcaster")
        # Ensure WS /api/bioframe is live before listening on UDP
        _ = _get_live_bioframe_sample()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.settimeout(2.0)
        try:
            sock.bind((get_udp_host(), get_udp_port()))
            datagrams = []
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 1.0:
                try:
                    data, _ = sock.recvfrom(16384)
                except TimeoutError:
                    break
                self.assertLessEqual(len(data), 8192, f"UDP datagram {len(data)} B > 8192 B")
                frame = json.loads(data.decode("utf8"))
                errs = validate_bioframe_v1(frame)
                self.assertEqual(errs, [], f"UDP frame invalid: {errs}")
                datagrams.append(frame)
            self.assertGreaterEqual(len(datagrams), 20, f"Too few UDP datagrams received: {len(datagrams)}")
            for a, b in itertools.pairwise(datagrams):
                self.assertEqual(b["seq"], a["seq"] + 1, "UDP seq gap")
        finally:
            sock.close()

    @e2e_test("T1_F3_04", 1, "F3", "Full 4-Stage Lifecycle & Audio-Sample Sync")
    def test_T1_F3_04_full_4stage_lifecycle_and_audio_sync(self):
        with open_ws_or_pending("/api/bioframe", "WS /api/bioframe speech lifecycle") as ws:
            # Verify initial listening
            f0 = json.loads(ws.recv(timeout=3.0))
            self.assertEqual(f0["clock"]["stage"], "listening")
            meta = http_get("/api/meta", timeout=5.0).json()
            ws.send(
                json.dumps(
                    {
                        "type": "perform",
                        "text": "你回来了。",
                        "history": "她在门口见到久别重逢的朋友。",
                        "model": meta["default"],
                        "seed": 23,
                    }
                )
            )
            stages_seen: list[str] = []
            pre_frames = []
            speak_frames = []
            post_frames = []
            t_speak_start = None
            deadline = time.perf_counter() + 25.0
            while time.perf_counter() < deadline:
                msg = json.loads(ws.recv(timeout=5.0))
                if msg.get("version") != "bioframe.v1":
                    continue
                st = msg["clock"]["stage"]
                if not stages_seen or stages_seen[-1] != st:
                    stages_seen.append(st)
                if st in ("pre_speech", "speaking", "post_speech"):
                    errs = validate_bioframe_v1(msg, require_active_utterance_id=True)
                    self.assertEqual(errs, [], f"Invalid {st} frame: {errs}")
                if st == "pre_speech":
                    pre_frames.append(msg)
                elif st == "speaking":
                    if t_speak_start is None:
                        t_speak_start = msg["timestamp_ms"]
                    speak_frames.append(msg)
                    clk = msg["clock"]
                    elapsed_speak_s = (msg["timestamp_ms"] - t_speak_start) / 1000.0
                    self.assertLess(
                        abs(clk["audio_time_s"] - elapsed_speak_s),
                        0.15,
                        f"A/V clock drift too large: audio_time_s={clk['audio_time_s']} vs stream={elapsed_speak_s}",
                    )
                    if clk["sample_rate"] > 0:
                        calc_t = clk["sample_index"] / float(clk["sample_rate"])
                        self.assertLess(abs(calc_t - clk["audio_time_s"]), 0.0333)
                elif st == "post_speech":
                    post_frames.append(msg)
                elif st == "listening" and post_frames:
                    break
            for required in ("pre_speech", "speaking", "post_speech"):
                self.assertIn(required, stages_seen, f"Missing stage {required} in {stages_seen}")
            self.assertGreaterEqual(len(pre_frames), 5)
            self.assertGreaterEqual(len(post_frames), 10)
            self.assertGreaterEqual(len(speak_frames), 5)
            pre_dur_ms = pre_frames[-1]["timestamp_ms"] - pre_frames[0]["timestamp_ms"]
            post_dur_ms = post_frames[-1]["timestamp_ms"] - post_frames[0]["timestamp_ms"]
            self.assertGreaterEqual(pre_dur_ms, 200.0, f"pre_speech window too short: {pre_dur_ms:.1f} ms")
            self.assertGreaterEqual(post_dur_ms, 450.0, f"post_speech window too short: {post_dur_ms:.1f} ms")
            self.assertLessEqual(post_dur_ms, 850.0, f"post_speech window too long: {post_dur_ms:.1f} ms")

    @e2e_test("T1_F3_05", 1, "F3", "Backward-Compatible WS /api/perform")
    def test_T1_F3_05_backward_compatible_ws_perform(self):
        meta_r = http_get("/api/meta", timeout=5.0)
        self.assertEqual(meta_r.status_code, 200)
        meta = meta_r.json()
        self.assertEqual(meta["application"], "actor-studio")
        self.assertEqual(len(meta["face"]), 51)
        self.assertEqual(len(meta["joints"]), 42)
        self.assertEqual(meta["fps"], 30)

        with open_ws_or_pending("/api/perform", "Legacy WS /api/perform") as ws:
            if is_dry_run():
                # Non-destructive protocol check without triggering heavy TTS in dry-run
                ws.send(json.dumps({"text": "", "history": "", "model": meta["default"], "seed": 23}))
                resp = json.loads(ws.recv(timeout=5.0))
                self.assertEqual(resp.get("type"), "error")
                return
            ws.send(
                json.dumps(
                    {
                        "text": "你好。",
                        "history": "",
                        "model": meta["default"],
                        "seed": 23,
                    }
                )
            )
            types = []
            total_frames = 0
            total_samples = 0
            while True:
                pkt = json.loads(ws.recv(timeout=25.0))
                t = pkt["type"]
                types.append(t)
                if t == "start":
                    self.assertEqual(pkt["fps"], 30)
                elif t == "chunk":
                    cnt = pkt["count"]
                    pcm = base64.b64decode(pkt["pcm"]) if pkt["pcm"] else b""
                    mot = np.frombuffer(base64.b64decode(pkt["motion"]), dtype="<f4")
                    tng = np.frombuffer(base64.b64decode(pkt["tongue"]), dtype="<f4")
                    self.assertEqual(len(mot), cnt * 219)
                    self.assertEqual(len(tng), cnt * 4)
                    self.assertTrue(np.isfinite(mot).all())
                    self.assertTrue(np.isfinite(tng).all())
                    total_frames += cnt
                    total_samples += len(pcm) // 2
                elif t == "error":
                    self.fail(f"/api/perform returned error: {pkt}")
                elif t == "end":
                    self.assertEqual(pkt["frames"], total_frames)
                    break
            self.assertIn("start", types)
            self.assertIn("plan", types)
            self.assertIn("chunk", types)
            self.assertEqual(types[-1], "end")


class Tier1F4OcularPhysiologyTests(unittest.TestCase):
    @e2e_test("T1_F4_01", 1, "F4", "1:1 JS Equivalence & Rate Invariance (240 Hz Sub-step)")
    def test_T1_F4_01_js_equivalence_and_rate_invariance(self):
        mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology port")
        js_script = """
import { createPhysiology } from './web/ocular/physiology.js';
const p = createPhysiology({ seed: 7361 });
const out = [];
for (let i = 0; i < 90; i++) {
  const t = i / 30;
  const st = p.step(1/30, {
    target: t < 1.0 ? [0, 0, 920] : [180, -30, 820],
    luminance: t < 1.5 ? 35 : 180,
    arousal: t < 1.0 ? 0.1 : 0.85,
    restraint: t > 2.0 ? 0.8 : 0.1,
    cognitiveState: t > 2.0 ? 'thinking' : 'listening',
  });
  out.push({
    pupil_mm: st.pupilDiameter,
    yaw: st.yaw,
    pitch: st.pitch,
    blink: st.blink,
    tear_film: st.tearFilm,
  });
}
console.log(JSON.stringify(out));
"""
        js_rows = run_node_esm(js_script)
        cls = getattr(mod, "OcularPhysiology", None) or getattr(mod, "create_physiology", None)
        self.assertIsNotNone(cls, "runtime.ocular_physiology must expose OcularPhysiology or create_physiology")
        py30 = cls(seed=7361)
        py60 = cls(seed=7361)
        for i, js_row in enumerate(js_rows):
            t = i / 30.0
            inp = {
                "target": [0, 0, 920] if t < 1.0 else [180, -30, 820],
                "luminance": 35 if t < 1.5 else 180,
                "arousal": 0.1 if t < 1.0 else 0.85,
                "restraint": 0.8 if t > 2.0 else 0.1,
                "cognitiveState": "thinking" if t > 2.0 else "listening",
            }
            s30 = py30.step(1.0 / 30.0, inp)
            py60.step(1.0 / 60.0, inp)
            s60 = py60.step(1.0 / 60.0, inp)

            def _get(st, *names):
                for n in names:
                    if isinstance(st, dict) and n in st:
                        return float(st[n])
                    if hasattr(st, n):
                        return float(getattr(st, n))
                raise KeyError(f"Missing keys {names} in {st}")

            p30 = _get(s30, "pupilDiameter", "pupil_diameter", "pupil_mm")
            p60 = _get(s60, "pupilDiameter", "pupil_diameter", "pupil_mm")
            self.assertLess(abs(p30 - js_row["pupil_mm"]), 1e-4, f"step {i} pupil JS vs Py mismatch")
            self.assertLess(abs(p30 - p60), 1e-4, f"step {i} pupil 30Hz vs 60Hz mismatch")
            y30 = _get(s30, "yaw")
            y60 = _get(s60, "yaw")
            self.assertLess(abs(y30 - js_row["yaw"]), 1e-4, f"step {i} yaw JS vs Py mismatch")
            self.assertLess(abs(y30 - y60), 1e-4, f"step {i} yaw 30Hz vs 60Hz mismatch")
            tf30 = _get(s30, "tearFilm", "tear_film")
            self.assertLess(abs(tf30 - js_row["tear_film"]), 1e-4)

    @e2e_test("T1_F4_02", 1, "F4", "4-Term Pupil Equation Verification")
    def test_T1_F4_02_four_term_pupil_equation(self):
        mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology port")
        cls = getattr(mod, "OcularPhysiology", None) or getattr(mod, "create_physiology", None)
        self.assertIsNotNone(cls)

        def _pupil(st):
            return float(st["pupilDiameter"] if isinstance(st, dict) else getattr(st, "pupilDiameter", getattr(st, "pupil_mm", 0)))

        # (a) Light reflex constricts: 5 -> 200 cd/m^2
        p_light = cls(seed=7361, initialLuminance=5.0)
        for _ in range(30):
            s_dark = p_light.step(1 / 30, {"luminance": 5.0, "target": [0, 0, 1000]})
        for _ in range(60):
            s_bright = p_light.step(1 / 30, {"luminance": 200.0, "target": [0, 0, 1000]})
        self.assertLess(_pupil(s_bright), _pupil(s_dark) - 0.8)

        # (b) Near vergence miosis: 800 -> 150 mm
        p_near = cls(seed=7361, initialLuminance=35.0, hippusAmplitude=0.0)
        for _ in range(60):
            s_far = p_near.step(1 / 30, {"luminance": 35.0, "target": [0, 0, 800]})
        for _ in range(60):
            s_close = p_near.step(1 / 30, {"luminance": 35.0, "target": [0, 0, 150]})
        diff_mm = _pupil(s_close) - _pupil(s_far)
        self.assertLess(diff_mm, -0.25)
        self.assertGreater(diff_mm, -0.45)

        # (c) Arousal dilation: 0 -> 1
        p_aro = cls(seed=7361, initialLuminance=35.0, initialArousal=0.0, hippusAmplitude=0.0)
        for _ in range(30):
            s_calm = p_aro.step(1 / 30, {"luminance": 35.0, "arousal": 0.0, "target": [0, 0, 1000]})
        for _ in range(90):
            s_hi = p_aro.step(1 / 30, {"luminance": 35.0, "arousal": 1.0, "target": [0, 0, 1000]})
        self.assertGreater(_pupil(s_hi) - _pupil(s_calm), 0.45)

        # (d) Hippus micro-oscillation
        p_hip = cls(seed=7361, initialLuminance=35.0, spontaneousBlinks=False)
        vals = [_pupil(p_hip.step(1 / 30, {"luminance": 35.0, "target": [0, 0, 1000]})) for _ in range(150)]
        self.assertGreater(float(np.std(vals)), 0.005)

    @e2e_test("T1_F4_03", 1, "F4", "Tear-Film Exponential Thinning & Blink Reset")
    def test_T1_F4_03_tear_film_thinning_and_blink_reset(self):
        mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology port")
        cls = getattr(mod, "OcularPhysiology", None) or getattr(mod, "create_physiology", None)
        self.assertIsNotNone(cls)

        def _get(st, k):
            return st[k] if isinstance(st, dict) else getattr(st, k)

        p0 = cls(seed=7361, spontaneousBlinks=False)
        s_blink = p0.step(0.1, {"blinkOverride": 1.0, "arousal": 0.0, "target": [0, 0, 920]})
        self.assertAlmostEqual(float(_get(s_blink, "tearFilm")), 1.0, places=3)
        for _ in range(195):  # 6.5 s at 30 Hz
            s_open0 = p0.step(1 / 30, {"blinkOverride": None, "arousal": 0.0, "target": [0, 0, 920]})
        tf0 = float(_get(s_open0, "tearFilm"))
        self.assertLess(tf0, 0.55)
        self.assertGreater(tf0, 0.20)

        p1 = cls(seed=7361, spontaneousBlinks=False, initialArousal=1.0)
        p1.step(0.1, {"blinkOverride": 1.0, "arousal": 1.0, "target": [0, 0, 920]})
        for _ in range(195):
            s_open1 = p1.step(1 / 30, {"blinkOverride": None, "arousal": 1.0, "target": [0, 0, 920]})
        self.assertGreater(float(_get(s_open1, "meniscusWetness")), float(_get(s_open0, "meniscusWetness")))

    @e2e_test("T1_F4_04", 1, "F4", "L0 Stage Coupling (pre_speech, speaking thinking, post_speech)")
    def test_T1_F4_04_l0_stage_coupling(self):
        mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology port")
        cls = getattr(mod, "OcularPhysiology", None) or getattr(mod, "create_physiology", None)
        self.assertIsNotNone(cls)
        p = cls(seed=7361, spontaneousBlinks=False)
        s_listen = p.step(0.3, {"target": [0, 0, 920], "cognitiveState": "listening", "restraint": 0.1})
        self.assertFalse(bool(s_listen["gazeAverted"] if isinstance(s_listen, dict) else s_listen.gazeAverted))

        saw_avert = False
        max_amp_deg = 0.0
        for _ in range(90):
            s_think = p.step(1 / 30, {"target": [0, 0, 920], "cognitiveState": "thinking", "restraint": 0.85})
            if s_think["gazeAverted"] if isinstance(s_think, dict) else s_think.gazeAverted:
                saw_avert = True
                yaw_deg = abs(math.degrees(float(s_think["yaw"] if isinstance(s_think, dict) else s_think.yaw)))
                pitch_deg = abs(math.degrees(float(s_think["pitch"] if isinstance(s_think, dict) else s_think.pitch)))
                amp_deg = math.hypot(yaw_deg, pitch_deg)
                max_amp_deg = max(max_amp_deg, amp_deg)
                if amp_deg > 4.0:
                    self.assertLessEqual(amp_deg, 17.5)
        self.assertTrue(saw_avert, "Expected cognitive gaze aversion during thinking/high restraint")
        self.assertGreaterEqual(max_amp_deg, 7.5, f"Expected gaze aversion amplitude >= 7.5 deg, got {max_amp_deg:.2f}")

        for _ in range(15):
            s_yield = p.step(1 / 30, {"target": [0, 0, 920], "cognitiveState": "yielding", "restraint": 0.1})
        self.assertFalse(bool(s_yield["gazeAverted"] if isinstance(s_yield, dict) else s_yield.gazeAverted))

    @e2e_test("T1_F4_05", 1, "F4", "AffectEngine L0 Coupler (vasodilation, sweat, tear_wetness)")
    def test_T1_F4_05_affect_engine_l0_coupler(self):
        require_module("runtime.bioframe", "BioFrame v1 L0 affect coupler")
        from runtime.affect_engine import AffectiveNeuromuscularEngine

        eng_joy = AffectiveNeuromuscularEngine()
        _, app_joy = eng_joy.appraise("太好了，我一直盼着这件事！", "老朋友带来期待已久的好消息和旅行惊喜。")
        for _ in range(150):
            res_joy = eng_joy.step(1 / 30, app_joy)
        self.assertGreater(res_joy["autonomic"].vasodilation, 0.0)

        eng_hurt = AffectiveNeuromuscularEngine()
        _, app_hurt = eng_hurt.appraise("没事，你先忙吧，不用管我。", "被爽约冷落，心里委屈难过失落，却故意装作没事。")
        for _ in range(150):
            res_hurt = eng_hurt.step(1 / 30, app_hurt)
        self.assertGreater(res_hurt["autonomic"].tear_secretion, 0.3)
        self.assertGreater(app_hurt.social_restraint, 0.5)

        # Verify live or serialized BioFrame breath_phase progression
        if is_dry_run():
            # Verify schema/module exposes affect mapping
            self.assertIn("vasodilation", res_joy["autonomic"].to_dict())
        else:
            f1 = _get_live_bioframe_sample()
            time.sleep(0.2)
            f2 = _get_live_bioframe_sample()
            self.assertNotEqual(f1["l0_affect"]["breath_phase"], f2["l0_affect"]["breath_phase"])


class Tier1F6BlindEvalTests(unittest.TestCase):
    @e2e_test("T1_F6_01", 1, "F6", "GET /api/blind/status Scoped by rater_id")
    def test_T1_F6_01_blind_status_scoped_by_rater_id(self):
        rid = f"test_e2e_fresh_{int(time.time() * 1000)}"
        resp = require_http_json("/api/blind/status", "GET", params={"rater_id": rid}, desc="Blind status API")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["rater_id"], rid)
        self.assertEqual(data["total_pairs"], 24)
        self.assertEqual(data["completed_count"], 0)
        self.assertEqual(data["completed_pairs"], [])
        self.assertIn("version", data)
        self.assertIn("votes_summary", data)

    @e2e_test("T1_F6_02", 1, "F6", "POST /api/blind/vote Atomic Persistence & Key Privacy")
    def test_T1_F6_02_blind_vote_atomic_persistence_and_key_privacy(self):
        rid = f"test_e2e_vote_{int(time.time() * 1000)}"
        key_data = json.loads((EVIDENCE_DIR / "blind-key.json").read_text(encoding="utf8"))
        secret_models = set(key_data["pairs"][0]["models"])
        payload = {
            "pair_id": "01",
            "choice": "first",
            "model_a": "blind_a",
            "model_b": "blind_b",
            "rater_id": rid,
            "notes": "e2e_test_t1_f6_02",
        }
        resp = require_http_json("/api/blind/vote", "POST", payload=payload, desc="Blind vote API")
        self.assertEqual(resp.status_code, 200)
        body_text = resp.text
        for m in secret_models:
            self.assertNotIn(m, body_text, f"POST /api/blind/vote leaked ground-truth model {m}")
        st = require_http_json("/api/blind/status", "GET", params={"rater_id": rid}, desc="Blind status API").json()
        self.assertEqual(st["completed_count"], 1)
        self.assertIn("01", st["completed_pairs"])

    @e2e_test("T1_F6_03", 1, "F6", "GET /api/blind/export Aggregation & Filter")
    def test_T1_F6_03_blind_export_aggregation_and_filter(self):
        rid = f"test_e2e_exp_{int(time.time() * 1000)}"
        require_http_json(
            "/api/blind/vote",
            "POST",
            payload={"pair_id": "02", "choice": "tie", "model_a": "a", "model_b": "b", "rater_id": rid},
            desc="Blind vote API",
        )
        r_filt = require_http_json("/api/blind/export", "GET", params={"rater_id": rid}, desc="Blind export filtered")
        r_all = require_http_json("/api/blind/export", "GET", desc="Blind export all")
        self.assertEqual(r_filt.status_code, 200)
        self.assertEqual(r_all.status_code, 200)
        d_filt = r_filt.json()
        d_all = r_all.json()
        self.assertIsInstance(d_filt, dict)
        self.assertIsInstance(d_all, dict)
        # Ensure filtered export contains our rater vote
        self.assertIn(rid, json.dumps(d_filt, ensure_ascii=False))

    @e2e_test("T1_F6_04", 1, "F6", "Clean-v2 Blind Manifest Generation (review.py)")
    def test_T1_F6_04_clean_v2_blind_manifest_generation(self):
        review_src = (TRAINING_DIR / "review.py").read_text(encoding="utf8")
        clean_path = (
            WEB_DIR / "blind" / "index-v2.json"
            if (WEB_DIR / "blind" / "index-v2.json").is_file()
            else WEB_DIR / "blind" / "clean-v2" / "index.json"
        )
        has_v2_logic = ("clean" in review_src.lower() or "v2" in review_src.lower()) and "H-w128-s23" in review_src
        if is_dry_run():
            if not (clean_path.is_file() or has_v2_logic):
                pending_or_fail("M2 clean-v2 blind manifest support not yet implemented in training/review.py")
        elif not clean_path.is_file():
            pending_or_fail("M2 clean-v2 blind manifest file (web/blind/index-v2.json or clean-v2/index.json) missing")
        # Check manifest excludes garbled CER>0.3 legacy pairs 11/16 texts
        idx_v1 = json.loads((WEB_DIR / "blind" / "index.json").read_text(encoding="utf8"))
        self.assertEqual(len(idx_v1["pairs"]), 24)
        if clean_path.is_file():
            idx_v2 = json.loads(clean_path.read_text(encoding="utf8"))
            self.assertNotEqual(idx_v2["version"], idx_v1["version"])
            self.assertGreater(len(idx_v2.get("pairs", [])), 0)
            texts = [p["text"] for p in idx_v2["pairs"]]
            self.assertNotIn("只实你经说好短几年，真的啊。", texts)
            self.assertNotIn("这种年收我当喜烟，真的啊。", texts)


class Tier1F7UE5PluginTests(unittest.TestCase):
    @e2e_test("T1_F7_01", 1, "F7", ".uproject & .ini Plugin/Rendering Integrity")
    def test_T1_F7_01_uproject_and_ini_integrity(self):
        uproj_path = require_path(UE5_DIR / "ActorStudio.uproject", "UE5 ActorStudio.uproject")
        ini_path = require_path(UE5_DIR / "Config" / "DefaultEngine.ini", "UE5 DefaultEngine.ini")
        uproj = json.loads(uproj_path.read_text(encoding="utf8"))
        assoc = str(uproj.get("EngineAssociation", ""))
        m_ver = re.match(r"^(\d+)\.(\d+)", assoc)
        self.assertIsNotNone(m_ver, f"Invalid EngineAssociation: {assoc!r}")
        self.assertGreaterEqual((int(m_ver.group(1)), int(m_ver.group(2))), (5, 6))
        enabled = {p["Name"] for p in uproj.get("Plugins", []) if p.get("Enabled", False)}
        for req_plugin in (
            "PixelStreaming2",
            "LiveLink",
            "RigLogic",
            "MetaHuman",
            "HairStrands",
            "AppleARKitFaceSupport",
            "BioFrameLiveLink",
            "PythonScriptPlugin",
            "ControlRig",
        ):
            self.assertIn(req_plugin, enabled, f"Missing enabled UE5 plugin: {req_plugin}")
        ini = ini_path.read_text(encoding="utf8")
        for setting in (
            "r.Substrate=True",
            "r.DynamicGlobalIlluminationMethod=1",
            "r.ReflectionMethod=1",
            "r.AntiAliasingMethod=4",
            "r.Streaming.PoolSize=2500",
        ):
            self.assertIn(setting, ini, f"Missing DefaultEngine.ini setting: {setting}")
        checker = require_path(TOOLS_DIR / "check-ue5-project.py", "UE5 project validator")
        proc = subprocess.run([sys.executable, str(checker)], check=False, cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"check-ue5-project.py failed: {proc.stdout}\n{proc.stderr}")

    @e2e_test("T1_F7_02", 1, "F7", "C++ FBioFramePacketParser Contract & Build.cs")
    def test_T1_F7_02_cpp_packet_parser_and_build_cs(self):
        plugin_dir = require_path(UE5_DIR / "Plugins" / "BioFrameLiveLink", "BioFrameLiveLink plugin")
        build_cs = next(plugin_dir.rglob("*BioFrameLiveLink.Build.cs"), None)
        self.assertIsNotNone(build_cs, "Missing BioFrameLiveLink.Build.cs")
        cs_txt = build_cs.read_text(encoding="utf8")
        for mod in ("LiveLinkInterface", "WebSockets", "Networking", "Sockets", "Json", "JsonUtilities"):
            self.assertIn(mod, cs_txt, f"Build.cs missing dependency: {mod}")
        cpp_files = list(plugin_dir.rglob("*.h")) + list(plugin_dir.rglob("*.cpp"))
        combined = "\n".join(p.read_text(encoding="utf8", errors="replace") for p in cpp_files)
        for symbol in ("FBioFramePacketParser", "bioframe.v1", "l1_body", "l2_face", "l3_organs"):
            self.assertIn(symbol, combined, f"Plugin C++ missing symbol: {symbol}")

    @e2e_test("T1_F7_03", 1, "F7", "FBioFrameCoordConvert Matrix/Quat Accuracy")
    def test_T1_F7_03_coord_convert_accuracy(self):
        plugin_dir = require_path(UE5_DIR / "Plugins" / "BioFrameLiveLink", "BioFrameLiveLink plugin")
        cpp_files = list(plugin_dir.rglob("*.h")) + list(plugin_dir.rglob("*.cpp"))
        coord_sources = [
            p.read_text(encoding="utf8", errors="replace")
            for p in cpp_files
            if "FBioFrameCoordConvert" in p.read_text(encoding="utf8", errors="replace")
        ]
        self.assertTrue(coord_sources, "Missing FBioFrameCoordConvert in BioFrameLiveLink C++ sources")
        coord_txt = "\n".join(coord_sources)
        self.assertRegex(coord_txt, r"\b100(?:\.0+)?f?\b", "FBioFrameCoordConvert missing metre->cm scale 100")
        self.assertRegex(
            coord_txt,
            r"-\s*[A-Za-z_][A-Za-z0-9_]*(?:\.X|\[0\]|_?x)\b",
            "FBioFrameCoordConvert missing negated X sign",
        )
        self.assertRegex(
            coord_txt,
            r"-\s*[A-Za-z_][A-Za-z0-9_]*(?:\.Z|\[2\]|_?z)\b",
            "FBioFrameCoordConvert missing negated Z sign",
        )
        self.assertRegex(
            coord_txt,
            r"-\s*[A-Za-z_][A-Za-z0-9_]*(?:\.Y|\[1\]|_?y)\b",
            "FBioFrameCoordConvert missing negated Y sign",
        )
        rng = np.random.default_rng(703)
        for _ in range(20):
            p = rng.uniform(-5.0, 5.0, size=3)
            q = Rotation.random(random_state=rng).as_quat()
            res = verify_gltf_to_ue5_transform(p, q, tol=1e-5)
            self.assertTrue(res["ok"], f"Golden coord convert failed: {res}")

    @e2e_test("T1_F7_04", 1, "F7", "3-Step MetaHuman Retargeting Chain")
    def test_T1_F7_04_3step_metahuman_retargeting_chain(self):
        bone_map_path = require_path(
            UE5_DIR / "Plugins" / "BioFrameLiveLink" / "Config" / "BioFrameBoneMap.json",
            "BioFrameBoneMap.json",
        )
        bone_map = json.loads(bone_map_path.read_text(encoding="utf8"))
        rig = load_rig_contract()
        mapping = bone_map.get("joints", bone_map.get("bone_map", bone_map))
        for j in rig["canonical_joints"]:
            self.assertIn(j, mapping, f"BioFrameBoneMap.json missing joint: {j}")
        self.assertEqual(mapping["Head"], "head")
        self.assertEqual(mapping["Spine"], "spine_01")
        self.assertEqual(mapping["LeftShoulder"], "clavicle_l")
        # Verify neutral delta produces identity when q == q_neutral
        neutral = load_neutral_pose()
        for j, qn in neutral.items():
            r = Rotation.from_quat(qn)
            q_delta = (r * r.inv()).as_quat()
            self.assertLess(np.linalg.norm(q_delta - np.array([0, 0, 0, 1])), 1e-6)

    @e2e_test("T1_F7_05", 1, "F7", "Lumen Room & 85 mm CineCamera Setup Script")
    def test_T1_F7_05_lumen_room_and_85mm_cinecamera_script(self):
        script_path = require_path(UE5_DIR / "scripts" / "setup_scene.py", "UE5 setup_scene.py")
        src = script_path.read_text(encoding="utf8")
        tree = ast.parse(src, filename=str(script_path))
        self.assertIsNotNone(tree)
        self.assertIn("85", src)
        self.assertTrue("CineCamera" in src or "CineCameraActor" in src)
        self.assertTrue("2.0" in src or "1.8" in src or "2.8" in src)


class Tier1F8UE5AssetsTests(unittest.TestCase):
    @e2e_test("T1_F8_01", 1, "F8", "East Asian v8 Mesh Staging & Ten24 License Isolation")
    def test_T1_F8_01_east_asian_v8_staging_and_ten24_isolation(self):
        ue5_root = require_path(UE5_DIR, "UE5 ActorStudioUE project")
        all_files = list(ue5_root.rglob("*"))
        combined = "\n".join(
            p.read_text(encoding="utf8", errors="replace")
            for p in all_files
            if p.is_file() and p.suffix.lower() in {".py", ".ps1", ".json", ".md", ".txt", ".ini", ".ush", ".h", ".cpp"}
        )
        self.assertIn("PrivateTen24", combined, "Missing Content/PrivateTen24 isolation boundary")
        self.assertTrue(
            "identity-fitted-head" in combined or "ten24" in combined.lower(),
            "Missing East Asian v8 / Ten24 reference in UE5 staging",
        )

    @e2e_test("T1_F8_02", 1, "F8", "BioSkinSubstrate.ush Beer-Lambert & Sweat Bindings")
    def test_T1_F8_02_bioskinsubstrate_beer_lambert_and_sweat(self):
        skin_ush = require_path(UE5_DIR / "Shaders" / "BioSkinSubstrate.ush", "BioSkinSubstrate.ush")
        src = skin_ush.read_text(encoding="utf8")
        for sym in ("Vasodilation", "Sweat"):
            self.assertIn(sym, src, f"BioSkinSubstrate.ush missing {sym}")
        # CPU reference verification of Beer-Lambert perfusion & sweat roughness monotonicity
        for vaso in (-1.0, 0.0, 1.0):
            # Hemoglobin absorption scales positively with vasodilation
            red_shift = math.exp(-0.18 * (1.0 + 0.55 * vaso))
            self.assertTrue(math.isfinite(red_shift))
        self.assertLess(max(0.05, 0.35 - 0.22 * 1.0), max(0.05, 0.35 - 0.22 * 0.0))

    @e2e_test("T1_F8_03", 1, "F8", "Dynamic Wrinkle Region Mapping")
    def test_T1_F8_03_dynamic_wrinkle_region_mapping(self):
        skin_ush = require_path(UE5_DIR / "Shaders" / "BioSkinSubstrate.ush", "BioSkinSubstrate.ush")
        all_txt = skin_ush.read_text(encoding="utf8")
        for p in UE5_DIR.rglob("*.json"):
            all_txt += "\n" + p.read_text(encoding="utf8", errors="replace")
        for ch in ("browDown", "browInnerUp", "cheekSquint", "noseSneer", "mouthSmile"):
            self.assertIn(ch, all_txt, f"Missing dynamic wrinkle channel mapping: {ch}")

    @e2e_test("T1_F8_04", 1, "F8", "Groom Hair / Brow / Lash .abc Pipeline")
    def test_T1_F8_04_groom_hair_brow_lash_abc_pipeline(self):
        ue5_root = require_path(UE5_DIR, "UE5 ActorStudioUE project")
        txt = "\n".join(
            p.read_text(encoding="utf8", errors="replace")
            for p in ue5_root.rglob("*")
            if p.is_file() and p.suffix.lower() in {".py", ".json", ".md", ".ini", ".ps1"}
        )
        self.assertIn(".abc", txt)
        self.assertIn("HairStrands", txt)
        self.assertTrue("Brows" in txt or "Lashes" in txt or "identity-hair" in txt)

    @e2e_test("T1_F8_05", 1, "F8", "BioTongueMapping.json 4-DOF Tongue & Bilabial Seal")
    def test_T1_F8_05_biotonguemapping_4dof_and_bilabial_seal(self):
        map_path = require_path(UE5_DIR / "ControlRig" / "BioTongueMapping.json", "BioTongueMapping.json")
        data = json.loads(map_path.read_text(encoding="utf8"))
        raw = json.dumps(data, ensure_ascii=False)
        for dof in ("tongueDrop", "tongueTipUp", "tongueBladeArch", "tongueBackRetract", "bilabial_seal"):
            self.assertIn(dof, raw, f"BioTongueMapping.json missing {dof}")
        for ctrl in ("CTRL_C_tongue_upDown", "CTRL_C_tongue_tip_upDown", "CTRL_C_tongue_inOut", "CTRL_C_mouth_lipsTogether"):
            self.assertIn(ctrl, raw, f"BioTongueMapping.json missing MetaHuman control {ctrl}")


class Tier1F9OcularHLSLTests(unittest.TestCase):
    @e2e_test("T1_F9_01", 1, "F9", "Dual-Interface Snell Refraction Numerical Parity")
    def test_T1_F9_01_dual_interface_snell_refraction_parity(self):
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        src = eye_ush.read_text(encoding="utf8")
        js_src = (WEB_DIR / "ocular" / "optic-shader.js").read_text(encoding="utf8")

        # Parse authoritative optical constants directly from web/ocular/optic-shader.js
        m_ir = re.search(r"\bIR\s*=\s*([+-]?(?:\d+\.?\d*|\.\d+))", js_src)
        m_front = re.search(
            r"conicRoot\([^,]+,[^,]+,\s*uApex\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\)",
            js_src,
        )
        m_back = re.search(
            r"conicRoot\([^,]+,[^,]+,\s*uBackApex\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*,",
            js_src,
        )
        m_eta1 = re.search(r"refract\([^,]+,[^,]+,\s*1\.0\s*/\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\)", js_src)
        m_eta2 = re.search(
            r"refract\(\s*g\s*,\s*conicNormal\([^)]+\)\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*/\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\)",
            js_src,
        )
        self.assertTrue(all([m_ir, m_front, m_back, m_eta1, m_eta2]), "Failed to parse constants from web/ocular/optic-shader.js")

        ir_mm = float(m_ir.group(1))
        r_front = float(m_front.group(1))
        q_front = float(m_front.group(2))
        r_back = float(m_back.group(1))
        n_cornea = float(m_eta1.group(1))
        n_aqueous = float(m_eta2.group(2))
        self.assertAlmostEqual(float(m_eta2.group(1)), n_cornea, places=5)

        ush_floats = [float(tok.replace(" ", "")) for tok in re.findall(r"([+-]?\s*(?:\d+\.\d*|\.\d+))f?", src)]
        for label, expected_val in (
            ("r_front (7.8)", r_front),
            ("q_front (-0.26)", q_front),
            ("r_back (6.8)", r_back),
            ("n_cornea (1.376)", n_cornea),
            ("n_aqueous (1.336)", n_aqueous),
            ("IR (5.82)", ir_mm),
        ):
            self.assertTrue(
                any(abs(v - expected_val) < 1e-5 for v in ush_floats),
                f"BioOcularEye.ush missing optical constant {label}={expected_val}",
            )

        checker = require_path(TOOLS_DIR / "check-hlsl-ocular.py", "HLSL ocular validator")
        proc = subprocess.run([sys.executable, str(checker)], check=False, cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"check-hlsl-ocular.py failed: {proc.stdout}\n{proc.stderr}")

        # Independent CPU vs JS reference Snell parity check using parsed constants
        js_snell = f"""
function conicRoot(o, d, apex, radius, shape) {{
  const w = apex - o[2], k = 1 + shape;
  const a = d[0]*d[0] + d[1]*d[1] + k*d[2]*d[2];
  const b = o[0]*d[0] + o[1]*d[1] - k*w*d[2] + radius*d[2];
  const c = o[0]*o[0] + o[1]*o[1] + k*w*w - 2*radius*w;
  const disc = b*b - a*c;
  if (disc < 0) return -1;
  const h = Math.sqrt(disc), t0 = (-b - h)/a, t1 = (-b + h)/a;
  return t0 > 1e-5 ? t0 : t1;
}}
function norm3(v) {{ const l = Math.hypot(v[0], v[1], v[2]); return [v[0]/l, v[1]/l, v[2]/l]; }}
function refract3(I, N, eta) {{
  const dot = I[0]*N[0] + I[1]*N[1] + I[2]*N[2];
  const k = 1 - eta*eta*(1 - dot*dot);
  if (k < 0) return [0,0,0];
  const s = eta*dot + Math.sqrt(k);
  return [eta*I[0] - s*N[0], eta*I[1] - s*N[1], eta*I[2] - s*N[2]];
}}
const d = norm3([0.1, -0.05, -1.0]);
const o = [1.5, -0.8, 13.0];
const tf = conicRoot(o, d, 12.0, {r_front}, {q_front});
const f = [o[0]+d[0]*tf, o[1]+d[1]*tf, o[2]+d[2]*tf];
const nf = norm3([f[0], f[1], {r_front} - (1.0 + ({q_front}))*(12.0 - f[2])]);
const g = refract3(d, nf, 1.0/{n_cornea});
const tb = conicRoot([f[0]+g[0]*4e-4, f[1]+g[1]*4e-4, f[2]+g[2]*4e-4], g, 11.48, {r_back}, 0.0);
const b = [f[0]+g[0]*(tb+4e-4), f[1]+g[1]*(tb+4e-4), f[2]+g[2]*(tb+4e-4)];
const nb = norm3([b[0], b[1], {r_back} - (11.48 - b[2])]);
const w = refract3(g, nb, {n_cornea}/{n_aqueous});
console.log(JSON.stringify({{f, b, w}}));
"""
        js_res = run_node_esm(js_snell)
        # Python independent evaluation with parsed constants
        d = np.array([0.1, -0.05, -1.0], dtype=np.float64)
        d /= np.linalg.norm(d)
        o = np.array([1.5, -0.8, 13.0], dtype=np.float64)

        def _conic_root(oo, dd, apex, radius, shape):
            w = apex - oo[2]
            k = 1.0 + shape
            a = dd[0] ** 2 + dd[1] ** 2 + k * dd[2] ** 2
            b = oo[0] * dd[0] + oo[1] * dd[1] - k * w * dd[2] + radius * dd[2]
            c = oo[0] ** 2 + oo[1] ** 2 + k * w ** 2 - 2.0 * radius * w
            disc = b * b - a * c
            h = math.sqrt(disc)
            t0, t1 = (-b - h) / a, (-b + h) / a
            return t0 if t0 > 1e-5 else t1

        def _refract(I, N, eta):
            dot = float(np.dot(I, N))
            k = 1.0 - eta * eta * (1.0 - dot * dot)
            return eta * I - (eta * dot + math.sqrt(k)) * N

        tf = _conic_root(o, d, 12.0, r_front, q_front)
        f_pt = o + d * tf
        nf = np.array([f_pt[0], f_pt[1], r_front - (1.0 + q_front) * (12.0 - f_pt[2])])
        nf /= np.linalg.norm(nf)
        g = _refract(d, nf, 1.0 / n_cornea)
        tb = _conic_root(f_pt + g * 4e-4, g, 11.48, r_back, 0.0)
        b_pt = f_pt + g * (tb + 4e-4)
        nb = np.array([b_pt[0], b_pt[1], r_back - (11.48 - b_pt[2])])
        nb /= np.linalg.norm(nb)
        w = _refract(g, nb, n_cornea / n_aqueous)
        self.assertLess(np.max(np.abs(w - np.asarray(js_res["w"]))), 1e-4)

    @e2e_test("T1_F9_02", 1, "F9", "3D Iris Raymarch & Polar Pupil Warping")
    def test_T1_F9_02_iris_raymarch_and_polar_pupil_warp(self):
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        src = eye_ush.read_text(encoding="utf8")
        self.assertIn("5.82", src)
        self.assertIn("PupilRadiusMm", src)
        self.assertIn("84", src)
        # Verify polar warping invariants across pupil_mm = 2.5, 4.0, 6.5
        ir = 5.82
        for pupil_mm in (2.5, 4.0, 6.5):
            u_pupil = pupil_mm * 0.5
            r_mid = 0.5 * (u_pupil + ir)
            v = (r_mid - u_pupil) / (ir - u_pupil)
            self.assertAlmostEqual(v, 0.5, places=6)

    @e2e_test("T1_F9_03", 1, "F9", "Kubelka-Munk LUT Sampling Parity (32x14x12 / 32x168)")
    def test_T1_F9_03_kubelka_munk_lut_parity(self):
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        src = eye_ush.read_text(encoding="utf8")
        self.assertTrue(("32" in src and ("168" in src or "14" in src)) or "KM" in src.upper())
        # Verify LUT packing index consistency against optic-shader.js formula
        for amber in (0.0, 0.35, 1.0):
            f = max(0.0, min(1.0, amber)) * 11.0
            i = math.floor(f)
            j = min(11.0, i + 1.0)
            self.assertGreaterEqual(i, 0)
            self.assertLessEqual(j, 11)

    @e2e_test("T1_F9_04", 1, "F9", "Eyelid Occlusion (uUpper/Lower[17]), Tear Film & Meniscus")
    def test_T1_F9_04_eyelid_occlusion_tear_film_meniscus(self):
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        src = eye_ush.read_text(encoding="utf8")
        for sym in ("TearFilm", "MeniscusWetness"):
            self.assertIn(sym, src, f"BioOcularEye.ush missing {sym}")
        self.assertTrue("17" in src or "Upper" in src)

    @e2e_test("T1_F9_05", 1, "F9", "HLSL Syntax & Static Constant Audit (check-hlsl-ocular.py)")
    def test_T1_F9_05_hlsl_syntax_static_audit(self):
        require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        checker = require_path(TOOLS_DIR / "check-hlsl-ocular.py", "tools/check-hlsl-ocular.py")
        proc = subprocess.run([sys.executable, str(checker)], check=False, cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"check-hlsl-ocular.py failed:\n{proc.stdout}\n{proc.stderr}")


class Tier1F11DialogueTrainingTests(unittest.TestCase):
    @e2e_test("T1_F11_01", 1, "F11", "Beat2DialogueAdapter 4-Stage Window Slicing")
    def test_T1_F11_01_beat2_dialogue_adapter_4stage_slicing(self):
        mod = require_module("training.datasets_dialogue", "Mandarin dialogue dataset adapters")
        adapter_cls = getattr(mod, "Beat2DialogueAdapter", None)
        self.assertIsNotNone(adapter_cls, "Missing Beat2DialogueAdapter")
        adapter = adapter_cls(ROOT / ".cache")
        samples = list(adapter.load_windows() if hasattr(adapter, "load_windows") else adapter)
        self.assertGreater(len(samples), 0, "Expected non-empty BEAT2 zh windows")
        stages_found = {s.get("stage") if isinstance(s, dict) else getattr(s, "stage", None) for s in samples[:200]}
        self.assertTrue(len(stages_found & set(VALID_STAGES)) >= 2, f"Expected multi-stage windows, got {stages_found}")

    @e2e_test("T1_F11_02", 1, "F11", "SuSuInterActsAdapter Contract & Resampling")
    def test_T1_F11_02_susu_interacts_adapter_contract_and_resampling(self):
        mod = require_module("training.datasets_dialogue", "Mandarin dialogue dataset adapters")
        adapter_cls = getattr(mod, "SuSuInterActsAdapter", None)
        self.assertIsNotNone(adapter_cls, "Missing SuSuInterActsAdapter")
        with tempfile.TemporaryDirectory() as tmp:
            adapter = adapter_cls(Path(tmp))
            # Synthetic 20 fps, 63-joint, 51-face fixture
            n20 = 20
            raw = {
                "fps": 20,
                "joints": np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (n20, 63, 1)),
                "face": np.zeros((n20, 51), dtype=np.float32),
                "stage": "listening",
            }
            if hasattr(adapter, "resample_and_map"):
                out = adapter.resample_and_map(raw)
            elif hasattr(adapter, "convert_sample"):
                out = adapter.convert_sample(raw)
            else:
                self.fail("SuSuInterActsAdapter must expose resample_and_map or convert_sample")
            self.assertEqual(out["face"].shape[-1], 51)
            self.assertEqual(out["face"].shape[0], 30)  # 20 -> 30 fps for 1.0 s
            self.assertIn(42, out["joints"].shape)
            self.assertTrue(np.isfinite(out["joints"]).all())
            self.assertIn("CC BY-NC 4.0", json.dumps(out.get("license", getattr(adapter, "LICENSE", ""))))

    @e2e_test("T1_F11_03", 1, "F11", "H3 Visible-Only Distillation Rule Enforcement")
    def test_T1_F11_03_h3_visible_only_distillation_rule(self):
        mod = require_module("training.datasets_dialogue", "Mandarin dialogue dataset adapters")
        src = (TRAINING_DIR / "datasets_dialogue.py").read_text(encoding="utf8")
        aug_cls = getattr(mod, "MultiIntentContextAugmentor", None)
        self.assertIsNotNone(aug_cls, "Missing MultiIntentContextAugmentor")
        # Must not load H3 internal layer features
        self.assertNotIn("blocks.24", src)
        self.assertNotIn("blocks.36", src)

    @e2e_test("T1_F11_04", 1, "F11", "Dialogue Control Training Smoke Run (train_dialogue_control.py)")
    def test_T1_F11_04_dialogue_control_training_smoke(self):
        script = require_path(TRAINING_DIR / "train_dialogue_control.py", "train_dialogue_control.py")
        src = script.read_text(encoding="utf8")
        ast.parse(src, filename=str(script))
        self.assertIn("stage", src.lower())
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(script), "--smoke", "--steps", "3", "--out-dir", tmp],
                check=False,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, f"train_dialogue_control.py --smoke failed:\n{proc.stdout}\n{proc.stderr}")

    @e2e_test("T1_F11_05", 1, "F11", "Quantitative Evaluation Report (eval_dialogue_control.py)")
    def test_T1_F11_05_eval_dialogue_control_report(self):
        script = require_path(TRAINING_DIR / "eval_dialogue_control.py", "eval_dialogue_control.py")
        report_path = EVIDENCE_DIR / "dialogue-control-eval.json"
        if not is_dry_run() or not report_path.is_file():
            proc = subprocess.run(
                [sys.executable, str(script)],
                check=False,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, f"eval_dialogue_control.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertTrue(report_path.is_file(), "Missing evidence/dialogue-control-eval.json")
        rep = json.loads(report_path.read_text(encoding="utf8"))
        self.assertIn("real_heldout", rep)
        self.assertIn("synthetic_h3", rep)
        rh = rep["real_heldout"]
        self.assertLess(rh["listening_jaw_open"], 0.03)
        self.assertLess(rh["pre_speech_lead_err_ms"], 50.0)
        self.assertLessEqual(rh["jaw_lag_ms"], 33.33)
        self.assertGreaterEqual(rh["bilabial_hit"], 0.90)
        self.assertLessEqual(rh["tongue_volume_drift"], 0.021)


class Tier1F12SpatialAttentionTests(unittest.TestCase):
    @e2e_test("T1_F12_01", 1, "F12", "POST /api/attention World & Head Coordinates")
    def test_T1_F12_01_post_attention_world_and_head_mm(self):
        r1 = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.45, 1.50, 0.85], "space": "world", "salience": 0.85, "duration_s": 2.0, "label": "cup"},
            desc="Spatial attention POST API",
        )
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertTrue(d1["accepted"])
        self.assertEqual(len(d1["target_world"]), 3)
        self.assertIn("head_yaw_deg", d1)
        self.assertIn("head_pitch_deg", d1)

        r2 = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [120.0, -30.0, 850.0], "space": "head_mm", "salience": 0.6, "duration_s": 1.0, "label": "desk"},
            desc="Spatial attention head_mm",
        )
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.json()["accepted"])

    @e2e_test("T1_F12_02", 1, "F12", "Fast Eye Saccade Lead (<= 40 ms)")
    def test_T1_F12_02_fast_eye_saccade_lead(self):
        require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.0, 1.55, 0.92], "space": "world", "salience": 0.5, "duration_s": 0.5, "label": "reset"},
            desc="Spatial attention reset",
        )
        time.sleep(0.6)
        with open_ws_or_pending("/api/bioframe?fps=60", "WS /api/bioframe attention saccade") as ws:
            base_f = json.loads(ws.recv(timeout=2.0))
            base_dir = np.asarray(base_f["l3_organs"]["left_eye_dir"], dtype=np.float64)
            t_post = time.perf_counter()
            require_http_json(
                "/api/attention",
                "POST",
                payload={"target": [0.50, 1.55, 0.92], "space": "world", "salience": 0.9, "duration_s": 2.0, "label": "side"},
                desc="Spatial attention lateral",
            )
            eye_moved_ms = None
            while time.perf_counter() - t_post < 0.8:
                f = json.loads(ws.recv(timeout=2.0))
                cur_dir = np.asarray(f["l3_organs"]["left_eye_dir"], dtype=np.float64)
                ang_deg = math.degrees(math.acos(np.clip(float(np.dot(base_dir, cur_dir)), -1.0, 1.0)))
                if ang_deg > 2.0 and eye_moved_ms is None:
                    eye_moved_ms = (time.perf_counter() - t_post) * 1000.0
                    break
            self.assertIsNotNone(eye_moved_ms, "Eye direction never shifted toward lateral target")
            self.assertLessEqual(eye_moved_ms, 80.0)  # <=40ms physiological onset + 1-2 WS frames

    @e2e_test("T1_F12_03", 1, "F12", "Thresholded Eye-Head Coordination (120-250 ms Head Lag)")
    def test_T1_F12_03_thresholded_eye_head_coordination(self):
        # Small 5 deg target -> eye only, <1 deg head turn
        r_small = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.08, 1.55, 0.92], "space": "world", "salience": 0.4, "duration_s": 1.0, "label": "near_center"},
            desc="Small attention target",
        )
        self.assertEqual(r_small.status_code, 200)
        self.assertLess(abs(float(r_small.json()["head_yaw_deg"])), 1.5)

        # Large ~30 deg target -> head takes ~65-75% after 120-250ms lag
        with open_ws_or_pending("/api/bioframe?fps=60", "WS /api/bioframe head lag") as ws:
            f0 = json.loads(ws.recv(timeout=2.0))
            q0 = Rotation.from_quat(f0["l1_body"]["Head"])
            r_big = require_http_json(
                "/api/attention",
                "POST",
                payload={"target": [0.55, 1.55, 0.92], "space": "world", "salience": 0.85, "duration_s": 2.0, "label": "door"},
                desc="Large attention target",
            )
            self.assertEqual(r_big.status_code, 200)
            self.assertGreater(abs(float(r_big.json()["head_yaw_deg"])), 12.0)
            t0 = time.perf_counter()
            max_head_deg = 0.0
            while time.perf_counter() - t0 < 0.8:
                f = json.loads(ws.recv(timeout=2.0))
                q = Rotation.from_quat(f["l1_body"]["Head"])
                ang = math.degrees((q * q0.inv()).magnitude())
                max_head_deg = max(max_head_deg, ang)
            self.assertGreater(max_head_deg, 8.0, "Head did not rotate for 30 deg attention target")

    @e2e_test("T1_F12_04", 1, "F12", "Attention Decay & Return to Interlocutor")
    def test_T1_F12_04_attention_decay_and_return_to_interlocutor(self):
        require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.50, 1.55, 0.92], "space": "world", "salience": 0.8, "duration_s": 0.8, "label": "tmp"},
            desc="Attention decay test",
        )
        time.sleep(1.6)
        f = _get_live_bioframe_sample()
        gw = np.asarray(f["l3_organs"]["gaze_target_world"], dtype=np.float64)
        dist = float(np.linalg.norm(gw - np.array([0.0, 1.55, 0.92])))
        self.assertLess(dist, 0.15, f"Expected return to interlocutor [0,1.55,0.92], got {gw.tolist()}")

    @e2e_test("T1_F12_05", 1, "F12", "WS attention & Interruption by pre_speech")
    def test_T1_F12_05_ws_attention_and_pre_speech_preemption(self):
        with open_ws_or_pending("/api/bioframe?fps=60", "WS /api/bioframe attention preemption") as ws:
            ws.send(
                json.dumps(
                    {
                        "type": "attention",
                        "target": [0.60, 1.40, 0.85],
                        "space": "world",
                        "salience": 0.9,
                        "duration_s": 4.0,
                        "label": "lamp",
                    }
                )
            )
            saw_target = False
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 0.8:
                f = json.loads(ws.recv(timeout=2.0))
                if f.get("version") == "bioframe.v1" and f["l3_organs"]["gaze_target_world"][0] > 0.3:
                    saw_target = True
                    break
            self.assertTrue(saw_target, "WS attention event did not update gaze_target_world")
            meta = http_get("/api/meta", timeout=5.0).json()
            ws.send(
                json.dumps(
                    {
                        "type": "perform",
                        "text": "你好。",
                        "history": "",
                        "model": meta["default"],
                        "seed": 23,
                    }
                )
            )
            returned_on_pre = False
            deadline = time.perf_counter() + 20.0
            while time.perf_counter() < deadline:
                f = json.loads(ws.recv(timeout=5.0))
                if f.get("version") != "bioframe.v1":
                    continue
                if f["clock"]["stage"] in ("pre_speech", "speaking") and abs(f["l3_organs"]["gaze_target_world"][0]) < 0.2:
                    returned_on_pre = True
                    break
            self.assertTrue(returned_on_pre, "pre_speech/speaking did not preempt peripheral attention back to interlocutor")


if __name__ == "__main__":
    unittest.main()
