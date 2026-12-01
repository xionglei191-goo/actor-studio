"""Tier 3 Python E2E Pairwise Cross-Feature & Regression Tests (9 tests)."""
from __future__ import annotations

import ast
import json
import math
import socket
import subprocess
import sys
import time
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.e2e.e2e_common import (
    ROOT,
    SCHEMAS_DIR,
    TOOLS_DIR,
    TRAINING_DIR,
    UE5_DIR,
    e2e_test,
    get_udp_host,
    get_udp_port,
    http_get,
    is_dry_run,
    load_neutral_pose,
    load_rig_contract,
    open_ws_or_pending,
    require_http_json,
    require_module,
    require_path,
    validate_bioframe_v1,
    validate_json_schema_lite,
    verify_gltf_to_ue5_transform,
)


def _eye_angle_deg(d1: list[float], d2: list[float]) -> float:
    v1 = np.asarray(d1, dtype=np.float64)
    v2 = np.asarray(d2, dtype=np.float64)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_v = float(np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_v))


class Tier3PairwiseTests(unittest.TestCase):
    @e2e_test("T3_PW_01", 3, "F2xF3", "BioFrame v1 Schema over WS 60Hz and UDP :9765 During Speech")
    def test_T3_PW_01_f2_f3_ws_and_udp_schema_sync(self):
        schema_path = require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 schema")
        schema = json.loads(schema_path.read_text(encoding="utf8"))
        require_module("runtime.bioframe_stream", "BioFrame UDP broadcaster")

        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            udp_sock.bind((get_udp_host(), get_udp_port()))
            udp_sock.setblocking(False)
            ws_frames = []
            udp_frames = []

            def _drain_udp() -> None:
                for _ in range(256):
                    try:
                        dgram, _ = udp_sock.recvfrom(16384)
                    except BlockingIOError:
                        break
                    self.assertLessEqual(len(dgram), 8192)
                    f_udp = json.loads(dgram.decode("utf8"))
                    self.assertEqual(validate_bioframe_v1(f_udp), [])
                    self.assertEqual(validate_json_schema_lite(f_udp, schema), [])
                    udp_frames.append(f_udp)

            with open_ws_or_pending("/api/bioframe?fps=60", "WS /api/bioframe") as ws:
                meta = http_get("/api/meta", timeout=5.0).json()
                ws.send(
                    json.dumps(
                        {
                            "type": "perform",
                            "text": "你好，请坐。",
                            "history": "",
                            "model": meta["default"],
                            "seed": 23,
                        }
                    )
                )
                saw_speaking = False
                deadline = time.perf_counter() + 25.0
                while time.perf_counter() < deadline:
                    raw_ws = ws.recv(timeout=4.0)
                    f_ws = json.loads(raw_ws)
                    if f_ws.get("version") == "bioframe.v1":
                        self.assertEqual(validate_bioframe_v1(f_ws), [])
                        self.assertEqual(validate_json_schema_lite(f_ws, schema), [])
                        ws_frames.append(f_ws)
                        st = f_ws["clock"]["stage"]
                        if st == "speaking":
                            saw_speaking = True
                        elif st == "listening" and saw_speaking:
                            break
                    _drain_udp()
                time.sleep(0.02)
                _drain_udp()
            self.assertTrue(saw_speaking)
            self.assertGreater(len(ws_frames), 30)
            self.assertGreater(len(udp_frames), 15)
            self.assertTrue(
                any(f["clock"]["stage"] == "speaking" for f in udp_frames),
                "UDP stream did not capture any speaking-stage BioFrame",
            )
            ws_seqs = {f["seq"] for f in ws_frames}
            udp_seqs = {f["seq"] for f in udp_frames}
            self.assertTrue(bool(ws_seqs & udp_seqs), "WS and UDP seq ranges did not overlap")
        finally:
            udp_sock.close()

    @e2e_test("T3_PW_02", 3, "F3xF4", "Broadcaster 4-Stage Transitions Drive Ocular Aversion & Snap-Back")
    def test_T3_PW_02_f3_f4_stage_transitions_ocular_coupling(self):
        require_module("runtime.ocular_physiology", "Python OcularPhysiology")
        with open_ws_or_pending("/api/bioframe?fps=60", "WS /api/bioframe") as ws:
            # Wait for listening settled mutual gaze before starting utterance
            settled = False
            settle_deadline = time.perf_counter() + 6.0
            while time.perf_counter() < settle_deadline:
                f_init = json.loads(ws.recv(timeout=3.0))
                if (
                    f_init.get("version") == "bioframe.v1"
                    and f_init["clock"]["stage"] == "listening"
                    and abs(f_init["l3_organs"]["left_eye_dir"][0]) < 0.08
                    and abs(f_init["l3_organs"]["right_eye_dir"][0]) < 0.08
                ):
                    settled = True
                    break
            self.assertTrue(settled, "Listening mutual gaze did not settle (|eye_dir[0]| < 0.08) before perform")

            meta = http_get("/api/meta", timeout=5.0).json()
            ws.send(
                json.dumps(
                    {
                        "type": "perform",
                        "text": "没事，你先忙吧，不用管我。",
                        "history": "刚发生了争执，被冷落，心里委屈却故意克制装作没事。",
                        "model": meta["default"],
                        "seed": 23,
                    }
                )
            )
            by_stage: dict[str, list[dict]] = {"pre_speech": [], "speaking": [], "post_speech": []}
            listening_after: list[dict] = []
            deadline = time.perf_counter() + 25.0
            while time.perf_counter() < deadline:
                f = json.loads(ws.recv(timeout=5.0))
                if f.get("version") != "bioframe.v1":
                    continue
                st = f["clock"]["stage"]
                if st in by_stage:
                    by_stage[st].append(f)
                elif st == "listening" and by_stage["post_speech"]:
                    listening_after.append(f)
                    break
            self.assertGreater(len(by_stage["pre_speech"]), 0)
            self.assertGreater(len(by_stage["speaking"]), 0)
            self.assertGreater(len(by_stage["post_speech"]), 0)
            self.assertGreater(len(listening_after), 0)

            active_frames = by_stage["pre_speech"] + by_stage["speaking"] + by_stage["post_speech"]
            uids = {f["clock"]["utterance_id"] for f in active_frames}
            self.assertEqual(len(uids), 1, f"Inconsistent utterance_id across active stages: {uids}")
            uid = next(iter(uids))
            self.assertIsInstance(uid, str)
            self.assertTrue(bool(uid))
            self.assertIsNone(listening_after[0]["clock"]["utterance_id"])

            # High restraint speaking should exhibit valid ocular dirs, pupil range, aversion, and snap-back
            for f in active_frames + listening_after:
                for key in ("left_eye_dir", "right_eye_dir"):
                    vec = f["l3_organs"][key]
                    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
                    self.assertLessEqual(abs(norm - 1.0), 1e-3, f"{key} not unit length: {vec}")

            for f in by_stage["speaking"]:
                self.assertGreaterEqual(f["l0_affect"]["restraint"], 0.42)
                self.assertGreaterEqual(f["l3_organs"]["pupil_mm"], 1.8)
                self.assertLessEqual(f["l3_organs"]["pupil_mm"], 8.5)

            pre_baseline_l = np.mean([f["l3_organs"]["left_eye_dir"] for f in by_stage["pre_speech"]], axis=0).tolist()
            pre_baseline_r = np.mean([f["l3_organs"]["right_eye_dir"] for f in by_stage["pre_speech"]], axis=0).tolist()
            speak_angles_l = [_eye_angle_deg(f["l3_organs"]["left_eye_dir"], pre_baseline_l) for f in by_stage["speaking"]]
            speak_angles_r = [_eye_angle_deg(f["l3_organs"]["right_eye_dir"], pre_baseline_r) for f in by_stage["speaking"]]
            max_speak_ang_l = max(speak_angles_l)
            max_speak_ang_r = max(speak_angles_r)
            self.assertGreater(max_speak_ang_l, 5.0, f"Expected restrained speaking gaze aversion >5 deg (L), got {max_speak_ang_l:.2f}")
            self.assertGreater(max_speak_ang_r, 5.0, f"Expected restrained speaking gaze aversion >5 deg (R), got {max_speak_ang_r:.2f}")

            end_post_ang_l = _eye_angle_deg(by_stage["post_speech"][-1]["l3_organs"]["left_eye_dir"], pre_baseline_l)
            end_post_ang_r = _eye_angle_deg(by_stage["post_speech"][-1]["l3_organs"]["right_eye_dir"], pre_baseline_r)
            self.assertLess(
                end_post_ang_l,
                max_speak_ang_l,
                f"Expected post_speech snap-back toward mutual gaze (L): {end_post_ang_l:.2f} vs peak {max_speak_ang_l:.2f}",
            )
            self.assertLess(
                end_post_ang_r,
                max_speak_ang_r,
                f"Expected post_speech snap-back toward mutual gaze (R): {end_post_ang_r:.2f} vs peak {max_speak_ang_r:.2f}",
            )

    @e2e_test("T3_PW_05", 3, "F2xF7", "Live BioFrame Stream Consumed by FBioFrameCoordConvert + BoneMap")
    def test_T3_PW_05_f2_f7_live_frame_to_ue5_retarget(self):
        bone_map_path = require_path(
            UE5_DIR / "Plugins" / "BioFrameLiveLink" / "Config" / "BioFrameBoneMap.json",
            "BioFrameBoneMap.json",
        )
        bone_map = json.loads(bone_map_path.read_text(encoding="utf8"))
        mapping = bone_map.get("joints", bone_map.get("bone_map", bone_map))
        neutral = load_neutral_pose()
        with open_ws_or_pending("/api/bioframe", "WS /api/bioframe") as ws:
            frame = json.loads(ws.recv(timeout=3.0))
            self.assertEqual(validate_bioframe_v1(frame), [])
            for j, q in frame["l1_body"].items():
                self.assertIn(j, mapping)
                r_cur = Rotation.from_quat(q)
                r_neu = Rotation.from_quat(neutral[j])
                q_delta = (r_cur * r_neu.inv()).as_quat()
                res = verify_gltf_to_ue5_transform(frame["l3_organs"]["gaze_target_world"], q_delta, tol=1e-5)
                self.assertTrue(res["ok"], f"UE5 retarget transform failed for {j}: {res}")

            # Exercise active speaking non-identity l1_body quaternions
            meta = http_get("/api/meta", timeout=5.0).json()
            ws.send(
                json.dumps(
                    {
                        "type": "perform",
                        "text": "你好，今天真是太高兴见到你了！",
                        "history": "老友重逢，心情激动。",
                        "model": meta["default"],
                        "seed": 23,
                    }
                )
            )
            active_frame = None
            max_delta_deg = 0.0
            deadline = time.perf_counter() + 20.0
            while time.perf_counter() < deadline:
                f = json.loads(ws.recv(timeout=4.0))
                if f.get("version") != "bioframe.v1":
                    continue
                if f["clock"]["stage"] == "speaking":
                    cur_max = max(
                        (Rotation.from_quat(f["l1_body"][j]) * Rotation.from_quat(neutral[j]).inv()).magnitude()
                        * 180.0
                        / math.pi
                        for j in f["l1_body"]
                    )
                    if cur_max > max_delta_deg:
                        max_delta_deg = cur_max
                        active_frame = f
                    if cur_max > 0.5:
                        break
            self.assertIsNotNone(active_frame, "Did not observe speaking-stage BioFrame for UE5 retargeting")
            self.assertGreater(max_delta_deg, 0.5, f"Expected non-identity active l1_body delta > 0.5 deg, got {max_delta_deg:.3f}")
            for j, q in active_frame["l1_body"].items():
                self.assertIn(j, mapping)
                r_cur = Rotation.from_quat(q)
                r_neu = Rotation.from_quat(neutral[j])
                q_delta = (r_cur * r_neu.inv()).as_quat()
                res = verify_gltf_to_ue5_transform(active_frame["l3_organs"]["gaze_target_world"], q_delta, tol=1e-5)
                self.assertTrue(res["ok"], f"UE5 retarget transform failed on active speaking frame for {j}: {res}")

    @e2e_test("T3_PW_06", 3, "F4xF9", "OcularPhysiology Outputs Drive BioOcularEye.ush Parameters")
    def test_T3_PW_06_f4_f9_physiology_to_hlsl_ocular(self):
        phys_mod = require_module("runtime.ocular_physiology", "Python OcularPhysiology")
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        setup_scene_mod = require_module("ue5.ActorStudioUE.scripts.setup_scene", "setup_scene")
        src = eye_ush.read_text(encoding="utf8")
        for sym in ("PupilRadiusMm", "TearFilm", "MeniscusWetness", "ComputeBioPupilRadiusMm"):
            self.assertIn(sym, src)
        cls = getattr(phys_mod, "OcularPhysiology", None) or getattr(phys_mod, "create_physiology", None)
        p = cls(seed=7361)
        st = p.step(0.5, {"luminance": 120.0, "arousal": 0.6, "target": [0, 0, 920]})
        pupil_mm = float(st["pupilDiameter"] if isinstance(st, dict) else st.pupilDiameter)
        pupil_rad = pupil_mm * 0.5
        self.assertGreater(5.82 - pupil_rad, 1.5)
        tear_film = float(st["tearFilm"] if isinstance(st, dict) else st.tearFilm)
        meniscus = float(st["meniscusWetness"] if isinstance(st, dict) else st.meniscusWetness)
        self.assertTrue(math.isfinite(tear_film) and 0.0 <= tear_film <= 1.0)
        self.assertTrue(math.isfinite(meniscus) and 0.0 <= meniscus <= 1.0)
        mpc_oc = setup_scene_mod.MPC_OCULAR_DEFAULTS
        for key in ("PupilRadiusMm", "TearFilm", "MeniscusWetness"):
            self.assertIn(key, mpc_oc)
            self.assertIn(key, src)
        self.assertGreaterEqual(mpc_oc["PupilRadiusMm"], 0.9)
        self.assertLessEqual(mpc_oc["PupilRadiusMm"], 4.25)
        self.assertTrue(0.0 <= mpc_oc["TearFilm"] <= 1.0)
        self.assertTrue(0.0 <= mpc_oc["MeniscusWetness"] <= 1.0)

    @e2e_test("T3_PW_07", 3, "F8xF9", "Shared MPC Affect & Ocular Consistency Across Skin & Eye Shaders")
    def test_T3_PW_07_f8_f9_shared_mpc_affect_and_ocular_consistency(self):
        skin_ush = require_path(UE5_DIR / "Shaders" / "BioSkinSubstrate.ush", "BioSkinSubstrate.ush")
        eye_ush = require_path(UE5_DIR / "Shaders" / "BioOcularEye.ush", "BioOcularEye.ush")
        setup_scene_mod = require_module("ue5.ActorStudioUE.scripts.setup_scene", "setup_scene")
        build_ocular_mod = require_module("ue5.ActorStudioUE.scripts.build_ocular_material", "build_ocular_material")
        skin_src = skin_ush.read_text(encoding="utf8")
        eye_src = eye_ush.read_text(encoding="utf8")
        self.assertIn("Vasodilation", skin_src)
        self.assertIn("Sweat", skin_src)
        self.assertIn("TearFilm", eye_src)
        self.assertIn("PupilRadiusMm", eye_src)

        self.assertEqual(setup_scene_mod.MPC_AFFECT_DEFAULTS, build_ocular_mod.MPC_AFFECT_SCALARS)
        self.assertEqual(setup_scene_mod.MPC_OCULAR_DEFAULTS, build_ocular_mod.MPC_OCULAR_SCALARS)

        wrinkle_map = {
            "WrinkleBrowDown": "browDown",
            "WrinkleBrowInnerUp": "browInnerUp",
            "WrinkleCheekSquint": "cheekSquint",
            "WrinkleNoseSneer": "noseSneer",
            "WrinkleMouthSmile": "mouthSmile",
        }
        for key in setup_scene_mod.MPC_AFFECT_DEFAULTS:
            if key in ("Vasodilation", "Sweat"):
                self.assertIn(key, skin_src)
            elif key in wrinkle_map:
                self.assertIn(wrinkle_map[key], skin_src)
        for key in setup_scene_mod.MPC_OCULAR_DEFAULTS:
            self.assertIn(key, eye_src, f"MPC_OCULAR key {key!r} missing from BioOcularEye.ush")

    @e2e_test("T3_PW_08", 3, "F7xF8", "Combined MetaHuman Body Retargeting + 4-DOF Tongue + Bilabial Seal")
    def test_T3_PW_08_f7_f8_body_retarget_and_tongue_bilabial(self):
        bone_map_path = require_path(
            UE5_DIR / "Plugins" / "BioFrameLiveLink" / "Config" / "BioFrameBoneMap.json",
            "BioFrameBoneMap.json",
        )
        tongue_map_path = require_path(UE5_DIR / "ControlRig" / "BioTongueMapping.json", "BioTongueMapping.json")
        tongue_rig_mod = require_module("ue5.ActorStudioUE.scripts.setup_tongue_rig", "setup_tongue_rig")
        bone_map = json.loads(bone_map_path.read_text(encoding="utf8"))
        mapping = bone_map.get("joints", bone_map.get("bone_map", bone_map))
        rig = load_rig_contract()
        self.assertEqual(len(set(mapping.keys()) & set(rig["canonical_joints"])), 42)
        tongue_txt = tongue_map_path.read_text(encoding="utf8")
        for key in ("tongueDrop", "tongueTipUp", "tongueBladeArch", "tongueBackRetract", "bilabial_seal"):
            self.assertIn(key, tongue_txt)

        hydro = tongue_rig_mod.evaluate_tongue_and_bilabial(
            {"tongueDrop": 0.95, "tongueTipUp": 0.85, "tongueBladeArch": 0.80, "tongueBackRetract": 0.70},
            bilabial_seal=0.1,
            jaw_open=0.35,
            mouth_close=0.0,
        )
        t_out = hydro["tongue"]
        self.assertLessEqual(t_out["tongueDrop"], 1.05 - 0.72 * max(t_out["tongueTipUp"], t_out["tongueBladeArch"]) + 1e-6)
        self.assertLessEqual(t_out["tongueBladeArch"] + t_out["tongueBackRetract"], 1.15 + 1e-6)

        seal = tongue_rig_mod.evaluate_tongue_and_bilabial(
            {"tongueDrop": 0.1, "tongueTipUp": 0.0, "tongueBladeArch": 0.0, "tongueBackRetract": 0.0},
            bilabial_seal=0.85,
            jaw_open=0.45,
            mouth_close=0.0,
        )
        self.assertLessEqual(seal["jawOpen"], 0.15 + 1e-6)
        self.assertGreaterEqual(seal["mouthClose"], seal["jawOpen"] * 0.94)
        self.assertEqual(seal["controls"]["CTRL_C_mouth_lipsTogetherU"], 1.0)
        self.assertEqual(seal["controls"]["CTRL_C_mouth_lipsTogetherD"], 1.0)

    @e2e_test("T3_PW_11", 3, "F4xF12", "Spatial Attention 35 deg Target Interrupted by pre_speech")
    def test_T3_PW_11_f4_f12_attention_and_pre_speech_preemption(self):
        require_module("runtime.ocular_physiology", "Python OcularPhysiology")
        neutral = load_neutral_pose()
        neutral_head_inv = Rotation.from_quat(neutral["Head"]).inv()

        def _head_yaw_deg(frame_obj: dict) -> float:
            q_head = Rotation.from_quat(frame_obj["l1_body"]["Head"])
            return float((neutral_head_inv * q_head).as_euler("yxz", degrees=True)[0])

        r = require_http_json(
            "/api/attention",
            "POST",
            payload={"target": [0.60, 1.55, 0.85], "space": "world", "salience": 0.9, "duration_s": 4.0, "label": "window"},
            desc="Spatial attention POST",
        )
        self.assertEqual(r.status_code, 200)
        with open_ws_or_pending("/api/bioframe?fps=60", "WS /api/bioframe") as ws:
            att_frames: list[dict] = []
            t_att_end = time.perf_counter() + 0.65
            while time.perf_counter() < t_att_end:
                f_a = json.loads(ws.recv(timeout=2.0))
                if f_a.get("version") == "bioframe.v1":
                    att_frames.append(f_a)
            self.assertGreater(len(att_frames), 5)
            max_gaze_x = max(f["l3_organs"]["gaze_target_world"][0] for f in att_frames)
            max_eye_x = max(f["l3_organs"]["left_eye_dir"][0] for f in att_frames)
            max_head_yaw = max(_head_yaw_deg(f) for f in att_frames)
            self.assertGreater(max_gaze_x, 0.25)
            self.assertGreater(max_eye_x, 0.15, f"Expected left_eye_dir[0] deflection > 0.15 toward +X, got {max_eye_x:.4f}")
            self.assertGreater(max_head_yaw, 5.0, f"Expected Head yaw > 5 deg toward +X, got {max_head_yaw:.2f}")

            meta = http_get("/api/meta", timeout=5.0).json()
            ws.send(json.dumps({"type": "perform", "text": "你好。", "history": "", "model": meta["default"], "seed": 23}))
            preempted = False
            returned_eye_and_head = False
            deadline = time.perf_counter() + 20.0
            while time.perf_counter() < deadline:
                f = json.loads(ws.recv(timeout=5.0))
                if f.get("version") != "bioframe.v1":
                    continue
                if f["clock"]["stage"] in ("pre_speech", "speaking", "post_speech"):
                    if abs(f["l3_organs"]["gaze_target_world"][0]) < 0.2:
                        preempted = True
                    if abs(f["l3_organs"]["left_eye_dir"][0]) < 0.15 and abs(_head_yaw_deg(f)) < max_head_yaw * 0.6:
                        returned_eye_and_head = True
                    if preempted and returned_eye_and_head:
                        break
            self.assertTrue(preempted, "Attention was not preempted back to interlocutor on speech")
            self.assertTrue(returned_eye_and_head, "Eye direction and Head yaw did not return toward +Z after preemption")

    @e2e_test("T3_PW_12", 3, "F2xF11", "Dialogue Control Output Serialized into Valid BioFrame v1")
    def test_T3_PW_12_f2_f11_dialogue_model_to_bioframe(self):
        schema_path = require_path(SCHEMAS_DIR / "bioframe_v1.schema.json", "BioFrame v1 schema")
        schema = json.loads(schema_path.read_text(encoding="utf8"))
        eval_path = require_path(TRAINING_DIR / "eval_dialogue_control.py", "eval_dialogue_control.py")
        ast.parse(eval_path.read_text(encoding="utf8"), filename=str(eval_path))
        ckpt_path = require_path(ROOT / "assets" / "models" / "H-dialogue-w128-s23.pt", "H-dialogue-w128-s23.pt")

        import torch
        from runtime.articulation import JawRefiner
        from runtime.bioframe import BioFrame, BioFrameClock, JOINT_NAMES, motion_frame_to_l1_l2
        from runtime.bioframe_stream import build_bioframes_for_chunk
        from runtime.features import offline
        from runtime.rig import FACE
        from training.datasets_dialogue import STAGE_TO_ID
        from training.train_dialogue_control import load_dialogue_checkpoint

        model = load_dialogue_checkpoint(ckpt_path, device="cpu").eval()
        sr = 24000
        t_s = np.arange(sr, dtype=np.float32) / sr
        pcm_listen = np.zeros(sr, dtype=np.float32)
        pcm_speak = 0.25 * np.sin(2.0 * np.pi * 180.0 * t_s) + 0.1 * np.sin(2.0 * np.pi * 640.0 * t_s)
        feats_listen = offline(pcm_listen, sr)
        feats_speak = offline(pcm_speak, sr)
        emb = np.zeros(512, dtype=np.float32)
        emb[0] = 1.0

        def _predict_stage(feats: np.ndarray, stage_name: str) -> np.ndarray:
            stg_ids = np.full(len(feats), STAGE_TO_ID[stage_name], dtype=np.int64)
            with torch.inference_mode():
                pred, _ = model.forward_with_stage(
                    torch.from_numpy(feats[None].astype(np.float32)),
                    torch.from_numpy(emb[None].astype(np.float32)),
                    torch.zeros(1, 12, dtype=torch.float32),
                    torch.zeros(2, 1, model.width, dtype=torch.float32),
                    torch.from_numpy(stg_ids[None]),
                )
            return pred[0].numpy().astype(np.float32)

        pred_listen = _predict_stage(feats_listen, "listening")
        pred_speak = _predict_stage(feats_speak, "speaking")
        jaw_idx = FACE.index("jawOpen")

        listen_jaws = []
        for idx in range(len(pred_listen)):
            l2_l, l1_l = motion_frame_to_l1_l2(pred_listen[idx])
            bf_l = BioFrame(
                seq=idx,
                timestamp_ms=float(idx * 1000.0 / 30.0),
                clock=BioFrameClock(sample_index=0, sample_rate=sr, audio_time_s=float(idx / 30.0), stage="listening", utterance_id=None),
                l1_body=l1_l,
                l2_face=l2_l,
            ).to_dict()
            self.assertEqual(validate_bioframe_v1(bf_l), [])
            self.assertEqual(validate_json_schema_lite(bf_l, schema), [])
            listen_jaws.append(bf_l["l2_face"][jaw_idx])
        self.assertLess(max(listen_jaws), 0.03, f"Expected quiet listening jawOpen < 0.03, got {max(listen_jaws):.4f}")

        speak_219 = np.zeros((len(pred_speak), 219), dtype=np.float32)
        for idx in range(len(pred_speak)):
            l2_s, l1_s = motion_frame_to_l1_l2(pred_speak[idx])
            speak_219[idx, :51] = l2_s
            speak_219[idx, 51:] = np.array([l1_s[j] for j in JOINT_NAMES], dtype=np.float32).reshape(-1)
        refiner = JawRefiner("你好，请坐。", valence=0.1, arousal=0.35)
        refined_speak, tongue4 = refiner.push_with_tongue(feats_speak, speak_219, final=True)
        speak_bfs = build_bioframes_for_chunk(
            refined_speak,
            tongue4,
            refiner.last_bilabial,
            plan={"arousal": 0.35, "valence": 0.1, "restraint": 0.15, "discourse_cues": {}},
            sample_start=0,
            pcm_samples=len(pcm_speak),
            sample_rate=sr,
            frame_start=0,
            utterance_id="utt_t3pw12",
            start_seq=len(pred_listen),
        )
        self.assertGreater(len(speak_bfs), 10)
        for bf_s in speak_bfs:
            self.assertEqual(validate_bioframe_v1(bf_s), [])
            self.assertEqual(validate_json_schema_lite(bf_s, schema), [])
        max_speak_jaw = max(bf["l2_face"][jaw_idx] for bf in speak_bfs)
        max_speak_tongue = max(max(bf["l3_organs"]["tongue"].values()) for bf in speak_bfs)
        self.assertGreater(max_speak_jaw, 0.10, f"Expected active speaking jawOpen > 0.10, got {max_speak_jaw:.4f}")
        self.assertGreater(max_speak_tongue, 0.25, f"Expected active speaking tongue articulation > 0.25, got {max_speak_tongue:.4f}")

        # Also verify live BioFrame stream produces valid listening frames
        with open_ws_or_pending("/api/bioframe", "WS /api/bioframe") as ws:
            f_listen = json.loads(ws.recv(timeout=3.0))
            self.assertEqual(validate_bioframe_v1(f_listen), [])
            self.assertEqual(validate_json_schema_lite(f_listen, schema), [])
            if f_listen["clock"]["stage"] == "listening":
                self.assertLess(f_listen["l2_face"][24], 0.05)  # jawOpen quiet in listening

    @e2e_test("T3_REG_04", 3, "REG", "Existing Regression Wrapper: tools/check-stream.py")
    def test_T3_REG_04_existing_check_stream_regression(self):
        script = TOOLS_DIR / "check-stream.py"
        self.assertTrue(script.is_file(), "Missing tools/check-stream.py")
        ast.parse(script.read_text(encoding="utf8"), filename=str(script))
        if is_dry_run():
            # Non-destructive check in dry-run without triggering heavy TTS
            r = http_get("/api/meta", timeout=5.0)
            self.assertEqual(r.status_code, 200)
            mj = r.json()
            self.assertEqual(mj["application"], "actor-studio")
            self.assertEqual(len(mj["face"]), 51)
            self.assertEqual(len(mj["joints"]), 42)
            return
        proc = subprocess.run(
            [sys.executable, str(script)],
            check=False,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, f"tools/check-stream.py failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
