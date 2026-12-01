"""Tier 4 Python E2E Real-World Application Scenarios (4 scenarios: T4_SC_01, T4_SC_02, T4_SC_04, T4_SC_06)."""
from __future__ import annotations

import itertools
import json
import math
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.e2e.e2e_common import (
    EVIDENCE_DIR,
    ROOT,
    SCHEMAS_DIR,
    TOOLS_DIR,
    TRAINING_DIR,
    UE5_DIR,
    e2e_test,
    get_udp_host,
    get_udp_port,
    http_get,
    load_neutral_pose,
    open_ws_or_pending,
    require_http_json,
    require_module,
    require_path,
    validate_bioframe_v1,
    validate_json_schema_lite,
    verify_gltf_to_ue5_transform,
)


class Tier4ScenariosTests(unittest.TestCase):
    @e2e_test("T4_SC_01", 4, "F2,F3,F4", "Full Mandarin Turn-Taking Performance (3-Stage Physiological Loop)")
    def test_T4_SC_01_full_mandarin_turn_taking_performance(self):
        require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 schema")
        require_module("runtime.ocular_physiology", "Python OcularPhysiology")
        meta = http_get("/api/meta", timeout=5.0).json()

        results_by_tone: dict[str, dict] = {}
        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        udp_sock.setblocking(False)
        try:
            udp_sock.bind((get_udp_host(), get_udp_port()))
            for tone, history in (
                ("warm", "等候很久的亲人终于平安到家，安心温暖。"),
                ("tense", "刚发生了争执还没有和解，两个人又在门口见面，表面平静内心紧绷。"),
            ):
                turn_udp_seqs: list[int] = []
                with open_ws_or_pending("/api/bioframe?fps=60", f"WS /api/bioframe {tone}") as ws:
                    f_init = json.loads(ws.recv(timeout=3.0))
                    settle_deadline = time.perf_counter() + 10.0
                    while f_init.get("clock", {}).get("stage") != "listening" and time.perf_counter() < settle_deadline:
                        f_init = json.loads(ws.recv(timeout=3.0))
                    self.assertEqual(f_init["clock"]["stage"], "listening")
                    # Flush any prior buffered UDP datagrams once settled in listening
                    for _ in range(256):
                        try:
                            udp_sock.recvfrom(16384)
                        except (BlockingIOError, TimeoutError):
                            break
                    ws.send(
                        json.dumps(
                            {
                                "type": "perform",
                                "text": "你回来了。",
                                "history": history,
                                "model": meta["default"],
                                "seed": 23,
                            }
                        )
                    )
                    stages = []
                    restraints = []
                    deadline = time.perf_counter() + 25.0
                    while time.perf_counter() < deadline:
                        f = json.loads(ws.recv(timeout=5.0))
                        if f.get("version") != "bioframe.v1":
                            continue
                        self.assertEqual(validate_bioframe_v1(f), [])
                        st = f["clock"]["stage"]
                        if not stages or stages[-1] != st:
                            stages.append(st)
                        if st == "speaking":
                            restraints.append(float(f["l0_affect"]["restraint"]))
                            clk = f["clock"]
                            if clk["sample_rate"] > 0:
                                drift = abs(clk["sample_index"] / float(clk["sample_rate"]) - clk["audio_time_s"])
                                self.assertLess(drift, 0.0333)
                        elif st == "listening" and "post_speech" in stages:
                            break
                        for _ in range(256):
                            try:
                                dgram, _ = udp_sock.recvfrom(16384)
                            except (BlockingIOError, TimeoutError):
                                break
                            self.assertLessEqual(len(dgram), 8192, f"UDP datagram {len(dgram)} B > 8192 B")
                            uf = json.loads(dgram.decode("utf8"))
                            self.assertEqual(validate_bioframe_v1(uf), [])
                            turn_udp_seqs.append(int(uf["seq"]))
                    for req_st in ("pre_speech", "speaking", "post_speech"):
                        self.assertIn(req_st, stages, f"{tone} missing {req_st} in {stages}")
                    self.assertGreaterEqual(len(turn_udp_seqs), 10, f"{tone} received too few UDP frames")
                    for a, b in itertools.pairwise(turn_udp_seqs):
                        self.assertEqual(b, a + 1, f"{tone} UDP seq gap: {a} -> {b}")
                    results_by_tone[tone] = {"mean_restraint": float(np.mean(restraints))}
            self.assertGreater(
                results_by_tone["tense"]["mean_restraint"],
                results_by_tone["warm"]["mean_restraint"],
                f"Expected tense restraint > warm restraint: {results_by_tone}",
            )
        finally:
            udp_sock.close()

    @e2e_test("T4_SC_02", 4, "F2,F3,F5,F7", "Multi-Client Sync (WS Stream + Headless UE5 UDP Consumer)")
    def test_T4_SC_02_multi_client_ws_and_headless_ue5_udp_sync(self):
        schema_path = require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 schema")
        schema = json.loads(schema_path.read_text(encoding="utf8"))
        bone_map_path = require_path(
            UE5_DIR / "Plugins" / "BioFrameLiveLink" / "Config" / "BioFrameBoneMap.json",
            "BioFrameBoneMap.json",
        )
        bone_map = json.loads(bone_map_path.read_text(encoding="utf8"))
        mapping = bone_map.get("joints", bone_map.get("bone_map", bone_map))
        neutral = load_neutral_pose()
        meta = http_get("/api/meta", timeout=5.0).json()

        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            udp_sock.bind((get_udp_host(), get_udp_port()))
            udp_sock.setblocking(False)
            # Flush stale queued datagrams before starting /api/perform
            for _ in range(256):
                try:
                    udp_sock.recvfrom(16384)
                except BlockingIOError:
                    break
            ws_seqs = set()
            udp_frames = []

            def _drain_udp() -> None:
                for _ in range(256):
                    try:
                        dgram, _ = udp_sock.recvfrom(16384)
                    except BlockingIOError:
                        break
                    self.assertLessEqual(len(dgram), 8192)
                    uf = json.loads(dgram.decode("utf8"))
                    self.assertEqual(validate_bioframe_v1(uf), [])
                    udp_frames.append(uf)

            with open_ws_or_pending("/api/bioframe?fps=60", "WS /api/bioframe multi-client") as ws:
                ws.send(json.dumps({"type": "perform", "text": "你慢慢说，我在听。", "history": "", "model": meta["default"], "seed": 71}))
                saw_speaking = False
                deadline = time.perf_counter() + 25.0
                while time.perf_counter() < deadline:
                    f = json.loads(ws.recv(timeout=5.0))
                    if f.get("version") == "bioframe.v1":
                        self.assertEqual(validate_json_schema_lite(f, schema), [])
                        ws_seqs.add(f["seq"])
                        if f["clock"]["stage"] == "speaking":
                            saw_speaking = True
                        elif f["clock"]["stage"] == "listening" and saw_speaking:
                            break
                    _drain_udp()
                time.sleep(0.02)
                _drain_udp()
            self.assertTrue(saw_speaking, "WS stream did not enter speaking stage")
            self.assertGreater(len(udp_frames), 10)
            udp_seqs = {f["seq"] for f in udp_frames}
            self.assertGreater(len(ws_seqs & udp_seqs), 0, "WS and UDP sequence ranges did not overlap")
            self.assertTrue(
                any(f["clock"]["stage"] == "speaking" for f in udp_frames),
                "UDP consumer did not capture any speaking-stage BioFrame",
            )
            # Verify UE5 bone map + neutral delta + coordinate transform on sampled UDP frames
            for uf in udp_frames[:: max(1, len(udp_frames) // 5)]:
                for j, q in uf["l1_body"].items():
                    self.assertIn(j, mapping)
                    q_delta = (Rotation.from_quat(q) * Rotation.from_quat(neutral[j]).inv()).as_quat()
                    res = verify_gltf_to_ue5_transform(uf["l3_organs"]["gaze_target_world"], q_delta, tol=1e-5)
                    self.assertTrue(res["ok"])
        finally:
            udp_sock.close()

    @e2e_test("T4_SC_04", 4, "F2,F3,F4,F12", "Room Spatial Attention & Mid-Fixation Interruption Dialogue")
    def test_T4_SC_04_room_spatial_attention_and_interruption_dialogue(self):
        meta = http_get("/api/meta", timeout=5.0).json()
        with open_ws_or_pending("/api/bioframe?fps=60", "WS /api/bioframe attention scenario") as ws:
            f0 = json.loads(ws.recv(timeout=3.0))
            self.assertEqual(f0["clock"]["stage"], "listening")
            r = require_http_json(
                "/api/attention",
                "POST",
                payload={"target": [0.65, 1.15, 0.85], "space": "world", "salience": 0.9, "duration_s": 3.0, "label": "desk_cup"},
                desc="Spatial attention POST",
            )
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["accepted"])

            # Observe eye + head shifting toward [0.65, 1.15, 0.85]
            q0 = Rotation.from_quat(f0["l1_body"]["Head"])
            saw_fixation = False
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 1.0:
                f = json.loads(ws.recv(timeout=2.0))
                if f.get("version") != "bioframe.v1":
                    continue
                head_ang = math.degrees((Rotation.from_quat(f["l1_body"]["Head"]) * q0.inv()).magnitude())
                if f["l3_organs"]["gaze_target_world"][0] > 0.4 and head_ang > 5.0:
                    saw_fixation = True
                    break
            self.assertTrue(saw_fixation, "Character did not orient eyes/head to peripheral desk object")

            # Mid-fixation trigger speech -> must preempt back to interlocutor
            ws.send(json.dumps({"type": "perform", "text": "你回来了。", "history": "", "model": meta["default"], "seed": 23}))
            returned = False
            deadline = time.perf_counter() + 25.0
            while time.perf_counter() < deadline:
                f = json.loads(ws.recv(timeout=5.0))
                if f.get("version") != "bioframe.v1":
                    continue
                if f["clock"]["stage"] in ("pre_speech", "speaking") and abs(f["l3_organs"]["gaze_target_world"][0]) < 0.25:
                    returned = True
                if f["clock"]["stage"] == "listening" and returned:
                    break
            self.assertTrue(returned, "Mid-fixation speech did not return gaze to interlocutor")

    @e2e_test("T4_SC_06", 4, "F7,F8,F9,F11", "UE5 Flagship Artifact & Neural Dialogue Training Gate")
    def test_T4_SC_06_ue5_flagship_and_neural_dialogue_training_gate(self):
        ue5_checker = require_path(TOOLS_DIR / "check-ue5-project.py", "tools/check-ue5-project.py")
        hlsl_checker = require_path(TOOLS_DIR / "check-hlsl-ocular.py", "tools/check-hlsl-ocular.py")
        require_path(UE5_DIR / "Shaders" / "BioSkinSubstrate.ush", "BioSkinSubstrate.ush")
        require_path(UE5_DIR / "ControlRig" / "BioTongueMapping.json", "BioTongueMapping.json")
        train_script = require_path(TRAINING_DIR / "train_dialogue_control.py", "train_dialogue_control.py")
        eval_script = require_path(TRAINING_DIR / "eval_dialogue_control.py", "eval_dialogue_control.py")

        for checker in (ue5_checker, hlsl_checker):
            proc = subprocess.run([sys.executable, str(checker)], check=False, cwd=str(ROOT), capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, f"{checker.name} failed:\n{proc.stdout}\n{proc.stderr}")

        with tempfile.TemporaryDirectory() as tmp:
            p_train = subprocess.run(
                [sys.executable, str(train_script), "--smoke", "--steps", "3", "--out-dir", tmp],
                check=False,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(p_train.returncode, 0, f"train_dialogue_control smoke failed:\n{p_train.stdout}\n{p_train.stderr}")

        p_eval = subprocess.run(
            [sys.executable, str(eval_script)],
            check=False,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(p_eval.returncode, 0, f"eval_dialogue_control failed:\n{p_eval.stdout}\n{p_eval.stderr}")
        eval_json = EVIDENCE_DIR / "dialogue-control-eval.json"
        self.assertTrue(eval_json.is_file())
        rep = json.loads(eval_json.read_text(encoding="utf8"))
        self.assertIn("real_heldout", rep)
        self.assertIn("synthetic_h3", rep)
        rh = rep["real_heldout"]
        self.assertLess(rh["listening_jaw_open"], 0.03)
        self.assertLess(rh["pre_speech_lead_err_ms"], 50.0)
        self.assertLessEqual(rh["jaw_lag_ms"], 33.33)
        self.assertGreaterEqual(rh["bilabial_hit"], 0.90)
        self.assertLessEqual(rh["tongue_volume_drift"], 0.021)


if __name__ == "__main__":
    unittest.main()
