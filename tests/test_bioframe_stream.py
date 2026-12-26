"""Integration tests for BioFrameBroadcaster, WS /api/bioframe, UDP broadcast, and backward-compatible /api/perform.

CRITICAL VRAM RULE: All tests patch runtime.serve.warm, configured_voice, and Semantics with lightweight CPU stubs
so zero Qwen3-TTS / HuggingFace GPU weights are loaded onto RTX 4070.
"""
from __future__ import annotations

import asyncio
import base64
import gc
import json
import math
import os
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation

from runtime import serve
from runtime.action_director import ActionPlan
from runtime.bioframe import JOINT_NAMES, validate_bioframe
from runtime.bioframe_stream import _NEUTRAL_FRAME_219, AudioPlayoutClock, BioFrameBroadcaster
from runtime.semantics import DIM


class _StubSemantics:
    def encode(self, text: str, history: str = "") -> np.ndarray:
        seed = abs(hash((text, history))) % (2**31)
        vec = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-6)


class _StubVoice:
    def stream(self, text: str, context: str = "", seed: int = 17, instruct_override=None):
        rate = 24000
        chunk_samples = 4800  # 0.20 s per chunk x 4 = 0.80 s speech
        t_base = np.arange(chunk_samples, dtype=np.float32) / float(rate)
        for idx in range(4):
            freq = 180.0 + 30.0 * idx
            pcm = (0.20 * np.sin(2.0 * math.pi * freq * t_base)).astype(np.float32)
            yield pcm, rate


class _StubVoiceInterruptible:
    def stream(self, text: str, context: str = "", seed: int = 17, instruct_override=None):
        rate = 24000
        chunk_samples = 4800
        t_base = np.arange(chunk_samples, dtype=np.float32) / float(rate)
        for idx in range(12):
            time.sleep(0.08)
            pcm = (0.18 * np.sin(2.0 * math.pi * (160.0 + 15.0 * idx) * t_base)).astype(np.float32)
            yield pcm, rate


class TestBioFrameStream(unittest.TestCase):
    def test_single_syllable_motion_is_independent_of_voice_packet_size(self) -> None:
        samples = np.arange(15360, dtype=np.float32)
        pcm = (.18 * np.sin(samples * 2 * np.pi * 180 / 24000) * np.hanning(len(samples))).astype("f")
        request = {"text": "边。", "history": "", "model": serve._default_model_name(serve.models()), "seed": 23}
        expected_features = serve.AudioFrames(24000).push(pcm)
        apply_posture = serve.SpeakingPosture.apply_track

        def performance(packet_size):
            class Recorded:
                def stream(self, *args, **kwargs):
                    for start in range(0, len(pcm), packet_size):
                        yield pcm[start:start+packet_size], 24000

            packets, feature_blocks = [], []

            def capture_features(posture, motion, audio, restraint, *, arousal):
                self.assertEqual(len(audio), len(motion))
                feature_blocks.append(audio.copy())
                return apply_posture(posture, motion, audio, restraint, arousal=arousal)

            with (
                patch.object(serve, "voice", Recorded()),
                patch.object(serve, "encoder", _StubSemantics()),
                patch.object(serve.SpeakingPosture, "apply_track", capture_features),
            ):
                serve.perform(request, threading.Event(), packets.append, broadcaster=BioFrameBroadcaster(udp_enabled=False))
            self.assertEqual(packets[-1]["type"], "end")
            np.testing.assert_array_equal(np.concatenate(feature_blocks), expected_features)
            return {key: b"".join(base64.b64decode(p[key]) for p in packets if p.get(key))
                    for key in ("pcm", "motion", "tongue", "face60", "tongue60")}

        old = performance(7680)
        self.assertTrue(old["motion"] and old["tongue"])
        self.assertEqual(performance(1920), old)

    def setUp(self) -> None:
        self._orig_encoder = serve.encoder
        self._orig_voice = serve.voice
        self._orig_director = serve.director
        self._orig_warm_state = dict(serve.warm_state)
        serve.encoder = None
        serve.voice = None
        serve.director = None
        serve.warm_state.clear()
        serve.warm_state["state"] = "ready"

    def tearDown(self) -> None:
        serve.bioframe_broadcaster.interrupt()
        serve.bioframe_broadcaster.set_fps(60)
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=9765, enabled=True)
        serve.encoder = self._orig_encoder
        serve.voice = self._orig_voice
        serve.director = self._orig_director
        serve.warm_state.clear()
        serve.warm_state.update(self._orig_warm_state)

    def test_continuous_listening_ws_and_ephemeral_udp(self) -> None:
        udp_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp_rx.bind(("127.0.0.1", 0))
        udp_rx.settimeout(2.0)
        _, udp_port = udp_rx.getsockname()

        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=udp_port, enabled=True)
        try:
            with (
                patch.object(serve, "warm", lambda: None),
                patch.object(serve, "Semantics", _StubSemantics),
                patch.object(serve, "configured_voice", _StubVoice),
                TestClient(serve.app) as client,
            ):
                ws_frames = []
                with client.websocket_connect("/api/bioframe?fps=60") as ws:
                    for _ in range(18):
                        msg = json.loads(ws.receive_text())
                        self.assertTrue(validate_bioframe(msg))
                        ws_frames.append(msg)

                seqs = [f["seq"] for f in ws_frames]
                self.assertEqual(seqs, list(range(seqs[0], seqs[0] + len(seqs))))
                for f in ws_frames:
                    self.assertEqual(f["clock"]["stage"], "listening")
                    self.assertIsNone(f["clock"]["utterance_id"])
                    self.assertEqual(len(f["l1_body"]), 42)
                    self.assertEqual(len(f["l2_face"]), 51)

                # Verify UDP datagrams arrived within <= 8192 bytes
                udp_packets = []
                while len(udp_packets) < 5:
                    data, _ = udp_rx.recvfrom(16384)
                    self.assertLessEqual(len(data), 8192)
                    parsed = json.loads(data.decode("utf-8"))
                    self.assertTrue(validate_bioframe(parsed))
                    udp_packets.append(parsed)
                self.assertGreater(udp_packets[-1]["seq"], udp_packets[0]["seq"])
        finally:
            udp_rx.close()

    def test_direct_perform_waits_for_a_motion_reserve_but_releases_short_lines(self) -> None:
        for fps in (30, 60):
            for complete in (False, True):
                with self.subTest(fps=fps, complete=complete):
                    bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
                    first = threading.Event()
                    def push(start, n):
                        bc.push_speech_chunk("direct", np.tile(_NEUTRAL_FRAME_219, (n, 1)),
                                             np.zeros((n, 4)), None, sample_start=start*24000//fps,
                                             pcm_samples=n*24000//fps, sample_rate=24000, fps_in=fps)

                    def begin(request, cancelled, publish):
                        bc.start_utterance("direct", {"arousal": .3, "valence": .1, "restraint": .2})
                        push(0, 4)
                        first.set()

                    bc.launch_perform(begin, {})
                    self.assertTrue(first.wait(2))
                    for _ in range(24):
                        f = bc.step_frame(1. / 60.)
                        self.assertEqual(f.clock.stage, "pre_speech")
                        self.assertEqual(f.clock.sample_index, 0)
                    if complete:
                        bc.finish_utterance("direct")
                    else:
                        push(4, fps // 5 - 4)
                    frames = [bc.step_frame(1. / 60.) for _ in range(3)]
                    self.assertEqual([f.clock.stage for f in frames], ["pre_speech", "speaking", "speaking"])
                    self.assertEqual([f.clock.sample_index for f in frames], [0, 0, 400])

    def test_perform_4stage_lifecycle_audio_sync_and_commands(self) -> None:
        udp_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp_rx.bind(("127.0.0.1", 0))
        _, udp_port = udp_rx.getsockname()
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=udp_port, enabled=True)
        try:
            with (
                patch.object(serve, "warm", lambda: None),
                patch.object(serve, "Semantics", _StubSemantics),
                patch.object(serve, "configured_voice", _StubVoice),
                TestClient(serve.app) as client,
            ):
                default_model = client.get("/api/meta").json()["default"]
                with client.websocket_connect("/api/bioframe?fps=60") as ws:
                    # Test attention & config commands while listening
                    ws.send_json({"type": "attention", "target": [0.35, 1.50, 0.90], "space": "world", "duration_s": 5.0})
                    ws.send_json({"type": "config", "fps": 60, "luminance": 80.0})
                    for _ in range(5):
                        f = json.loads(ws.receive_text())
                        self.assertTrue(validate_bioframe(f))

                    # Trigger 4-stage utterance
                    ws.send_json(
                        {
                            "type": "perform",
                            "text": "没事，你先忙吧。",
                            "history": "刚才发生争执，心里有点委屈。",
                            "model": default_model,
                            "seed": 23,
                        }
                    )

                    stages_seen: list[str] = []
                    speaking_frames: list[dict] = []
                    returned_to_listening = False
                    deadline = time.monotonic() + 12.0
                    while time.monotonic() < deadline:
                        msg = json.loads(ws.receive_text())
                        self.assertTrue(validate_bioframe(msg))
                        st = msg["clock"]["stage"]
                        if not stages_seen or stages_seen[-1] != st:
                            stages_seen.append(st)
                        if st == "speaking":
                            speaking_frames.append(msg)
                        if "post_speech" in stages_seen and st == "listening":
                            returned_to_listening = True
                            break

                    self.assertIn("pre_speech", stages_seen)
                    self.assertIn("speaking", stages_seen)
                    self.assertIn("post_speech", stages_seen)
                    self.assertTrue(returned_to_listening)
                    self.assertLess(stages_seen.index("pre_speech"), stages_seen.index("speaking"))
                    self.assertLess(stages_seen.index("speaking"), stages_seen.index("post_speech"))

                    # Audio sample sync check across speaking phase
                    self.assertGreater(len(speaking_frames), 10)
                    samples = [f["clock"]["sample_index"] for f in speaking_frames]
                    self.assertEqual(samples, sorted(samples))
                    self.assertGreater(samples[-1], samples[0])
                    t0 = speaking_frames[0]["timestamp_ms"] / 1000.0
                    a0 = speaking_frames[0]["clock"]["audio_time_s"]
                    for sf in speaking_frames:
                        rel_frame_t = sf["timestamp_ms"] / 1000.0 - t0
                        rel_audio_t = sf["clock"]["audio_time_s"] - a0
                        self.assertLess(abs(rel_audio_t - rel_frame_t), 0.0333)
        finally:
            udp_rx.close()

    def test_stop_command_interrupts_speaking_to_listening(self) -> None:
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoiceInterruptible),
            TestClient(serve.app) as client,
        ):
            default_model = client.get("/api/meta").json()["default"]
            with client.websocket_connect("/api/bioframe?fps=60") as ws:
                ws.send_json(
                    {
                        "type": "perform",
                        "text": "你慢慢说，我在听，不用着急。",
                        "history": "平时轻松交流。",
                        "model": default_model,
                        "seed": 17,
                    }
                )
                saw_speaking = False
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    f = json.loads(ws.receive_text())
                    if f["clock"]["stage"] == "speaking":
                        saw_speaking = True
                        break
                self.assertTrue(saw_speaking)
                ws.send_json({"type": "stop"})
                back_to_listening = False
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    f = json.loads(ws.receive_text())
                    if f["clock"]["stage"] == "listening" and f["clock"]["utterance_id"] is None:
                        back_to_listening = True
                        break
                self.assertTrue(back_to_listening)

    def test_legacy_http_and_perform_backward_compat(self) -> None:
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
            TestClient(serve.app) as client,
        ):
            meta_resp = client.get("/api/meta")
            self.assertEqual(meta_resp.status_code, 200)
            meta = meta_resp.json()
            self.assertEqual(meta["fps"], 30)
            self.assertEqual(len(meta["face"]), 51)
            self.assertEqual(len(meta["joints"]), 42)

            voice_resp = client.get("/api/voice")
            self.assertEqual(voice_resp.status_code, 200)
            self.assertEqual(voice_resp.json()["state"], "ready")

            direct_resp = client.get("/api/direct", params={"text": "你回来啦。", "history": "日常沟通。"})
            self.assertEqual(direct_resp.status_code, 200)
            self.assertIn("arousal", direct_resp.json())

            # Standard /api/perform contract (tools/check-stream.py parity)
            with client.websocket_connect("/api/perform") as ws:
                ws.send_json(
                    {
                        "text": "今天终于见到你了。",
                        "history": "久别重逢。",
                        "model": meta["default"],
                        "seed": 23,
                    }
                )
                packets = []
                while True:
                    pkt = ws.receive_json()
                    packets.append(pkt)
                    if pkt["type"] in ("end", "error"):
                        break
                self.assertEqual(packets[0], {"type": "start", "fps": 30})
                self.assertEqual(packets[1]["type"], "plan")
                chunks = [p for p in packets if p["type"] == "chunk"]
                self.assertGreater(len(chunks), 0)
                self.assertEqual(packets[-1]["type"], "end")
                tracks = np.concatenate(
                    [np.frombuffer(base64.b64decode(c["motion"]), dtype="<f4").reshape(-1, 219) for c in chunks]
                )
                tongues = np.concatenate(
                    [np.frombuffer(base64.b64decode(c["tongue"]), dtype="<f4").reshape(-1, 4) for c in chunks]
                )
                audio_samples = sum(len(base64.b64decode(c["pcm"])) // 2 for c in chunks)
                self.assertEqual(len(tracks), len(tongues))
                if meta["default"] in meta["v9_native_models"]:
                    pairs = np.concatenate([np.frombuffer(base64.b64decode(c["tongue60"]), dtype="<f4").reshape(-1, 2, 4)
                                            for c in chunks if c["count"]])
                    np.testing.assert_allclose(pairs.mean(axis=1), tongues, atol=1.e-7)
                self.assertTrue(np.isfinite(tracks).all())
                self.assertLess(abs(len(tracks) / 30.0 - audio_samples / 24000.0), 0.034)
                self.assertNotIn("bioframe", chunks[0])

            # Opt-in include_bioframe: true on /api/perform
            with client.websocket_connect("/api/perform") as ws:
                ws.send_json(
                    {
                        "text": "今天终于见到你了。",
                        "history": "久别重逢。",
                        "model": meta["default"],
                        "seed": 23,
                        "include_bioframe": True,
                    }
                )
                chunks_bf = []
                while True:
                    pkt = ws.receive_json()
                    if pkt["type"] == "chunk":
                        chunks_bf.append(pkt)
                    if pkt["type"] in ("end", "error"):
                        break
                self.assertGreater(len(chunks_bf), 0)
                total_bf = sum(len(c.get("bioframe", [])) for c in chunks_bf)
                total_cnt = sum(c["count"] for c in chunks_bf)
                self.assertEqual(total_bf, total_cnt)
                for c in chunks_bf:
                    for bf in c.get("bioframe", []):
                        self.assertTrue(validate_bioframe(bf))
                        self.assertEqual(bf["clock"]["stage"], "speaking")

    def test_listening_attention_head_yaw_and_fps_invariant_breathing(self) -> None:
        bc_attn = BioFrameBroadcaster(fps=60, udp_enabled=False)
        res = bc_attn.set_attention([0.6, 1.407577, 1.04512], space="world", duration_s=10.0)
        last_frame = None
        for _ in range(180):
            last_frame = bc_attn.step_frame(1.0 / 60.0)
        assert last_frame is not None
        neutral_head = _NEUTRAL_FRAME_219[51:55]
        delta_euler_deg = (
            Rotation.from_quat(neutral_head).inv() * Rotation.from_quat(last_frame.l1_body["Head"])
        ).as_euler("yxz", degrees=True)
        self.assertLess(abs(float(delta_euler_deg[0]) - res["head_yaw_deg"]), 0.25)
        self.assertGreater(last_frame.l3_organs.gaze_target_mm[2], 0.0)

        spine2_idx = JOINT_NAMES.index("Spine2")
        neutral_spine2 = _NEUTRAL_FRAME_219[51 + spine2_idx * 4 : 51 + (spine2_idx + 1) * 4]
        neutral_spine2_rot = Rotation.from_quat(neutral_spine2)

        def _max_spine2_deg(fps: int) -> float:
            bc = BioFrameBroadcaster(fps=fps, udp_enabled=False)
            steps = fps * 5
            peak_deg = 0.0
            for _ in range(steps):
                f = bc.step_frame(1.0 / float(fps))
                angle_deg = float((neutral_spine2_rot.inv() * Rotation.from_quat(f.l1_body["Spine2"])).magnitude()) * 180.0 / math.pi
                peak_deg = max(peak_deg, angle_deg)
            return peak_deg

        max_60 = _max_spine2_deg(60)
        max_30 = _max_spine2_deg(30)
        self.assertLess(max_60, 0.5)
        self.assertLess(max_30, 0.5)
        self.assertLess(abs(max_60 - max_30), 0.01)

    def test_launch_perform_and_interrupt_concurrency_race(self) -> None:
        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        model = serve.meta()["default"]

        def launch(text, utterance_id, seed, on_packet=None):
            done = threading.Event()
            request = {"text": text, "history": "", "model": model, "seed": seed, "utterance_id": utterance_id}
            packet_types = []

            def worker(req, cancelled, publish):
                def observe(packet):
                    packet_types.append(packet["type"])
                    if on_packet is not None:
                        on_packet(packet)
                    publish(packet)

                try:
                    serve.perform(req, cancelled, observe, broadcaster=bc)
                finally:
                    done.set()

            bc.launch_perform(worker, request)
            return done, packet_types

        def check_replacement(worker, expected_id):
            done, packets = worker
            self.assertTrue(done.wait(5.0), f"{expected_id} worker did not finish after handoff")
            self.assertEqual(packets[-1:], ["end"])
            # The local broadcaster has no background clock. Advance five seconds of
            # playback explicitly, independently of model loading or scheduler speed.
            stages = []
            for _ in range(5 * 60):
                clock = bc.step_frame(1.0 / 60.0).clock
                if not stages or clock.stage != stages[-1]:
                    stages.append(clock.stage)
                if clock.stage == "listening":
                    self.assertIsNone(clock.utterance_id)
                    break
                self.assertEqual(clock.utterance_id, expected_id)
            self.assertEqual(stages, ["pre_speech", "speaking", "post_speech", "listening"])

        # Replace an utterance while its first playable packet is still being published.
        first_chunk, release_first = threading.Event(), threading.Event()

        def hold_first_chunk(packet):
            if packet["type"] == "chunk" and packet["count"] and not first_chunk.is_set():
                first_chunk.set()
                release_first.wait()

        with patch.object(serve, "Semantics", _StubSemantics), patch.object(serve, "configured_voice", _StubVoice):
            old, first_packets = launch("第一句话正在说话。", "race_utt1", 11, hold_first_chunk)
            try:
                self.assertTrue(first_chunk.wait(15.0), "first utterance did not produce playable motion")
                for _ in range(60):
                    clock = bc.step_frame(1.0 / 60.0).clock
                    if clock.stage == "speaking":
                        break
                self.assertEqual((clock.utterance_id, clock.stage), ("race_utt1", "speaking"))
                new = launch("第二句话立刻接管。", "race_utt2", 12)
            finally:
                release_first.set()
            check_replacement(new, "race_utt2")
            self.assertTrue(old.wait(1.0), "superseded worker did not exit")
            self.assertNotIn("end", first_packets)
            self.assertNotIn("error", first_packets)

        # Stop during encoding, before the cancelled utterance can claim the broadcaster.
        class SlowSemantics(_StubSemantics):
            def __init__(self):
                self.entered = threading.Event()
                self.release = threading.Event()

            def encode(self, text, history=""):
                if "slow_encode" in text:
                    self.entered.set()
                    self.release.wait()
                return super().encode(text, history)

        slow = SlowSemantics()
        with (
            patch.object(serve, "encoder", slow),
            patch.object(serve, "director", None),
            patch.object(serve, "voice", _StubVoice()),
        ):
            old, cancelled_packets = launch("slow_encode 第一句", "enc_utt1", 13)
            try:
                self.assertTrue(slow.entered.wait(2.0), "first utterance did not reach the encoder")
                bc.interrupt()
                new = launch("第二句正常完成", "enc_utt2", 14)
            finally:
                slow.release.set()
            check_replacement(new, "enc_utt2")
            self.assertTrue(old.wait(1.0), "cancelled encoder did not exit")
            self.assertEqual(cancelled_packets, [])

    def test_ws_bioframe_malformed_json_keeps_socket_alive(self) -> None:
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
            TestClient(serve.app) as client,
        ):
            default_model = client.get("/api/meta").json()["default"]
            with client.websocket_connect("/api/bioframe?fps=60") as ws:
                first = json.loads(ws.receive_text())
                self.assertTrue(validate_bioframe(first))

                ws.send_text("{bad json!!")
                got_error = False
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    msg = json.loads(ws.receive_text())
                    if msg.get("type") == "error":
                        got_error = True
                        break
                self.assertTrue(got_error)

                ws.send_text("123")
                got_non_dict_error = False
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    msg = json.loads(ws.receive_text())
                    if msg.get("type") == "error":
                        got_non_dict_error = True
                        break
                self.assertTrue(got_non_dict_error)

                ws.send_json({"type": "config", "fps": 45})
                ws.send_json(
                    {
                        "type": "perform",
                        "text": "继续正常播报。",
                        "history": "",
                        "model": default_model,
                        "seed": 19,
                    }
                )
                saw_speaking = False
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    msg = json.loads(ws.receive_text())
                    if msg.get("type") == "error":
                        self.fail(f"Unexpected error after valid config/perform: {msg}")
                    if msg.get("clock", {}).get("stage") == "speaking":
                        saw_speaking = True
                        break
                self.assertTrue(saw_speaking)
                with serve.bioframe_broadcaster._lock:
                    fps_now = serve.bioframe_broadcaster.fps
                self.assertEqual(fps_now, 45)
                ws.send_json({"type": "stop"})

    def test_set_attention_validation_empty_env_port_and_transition_clock(self) -> None:
        with patch.dict(os.environ, {"ACTOR_BIOFRAME_UDP_PORT": "", "ACTOR_BIOFRAME_UDP_HOST": ""}):
            bc_env = BioFrameBroadcaster(udp_enabled=False)
            self.assertEqual(bc_env.udp_port, 9765)
            self.assertEqual(bc_env.udp_host, "127.0.0.1")

        for bad_target in ("123", b"123", {"x": 0.0, "y": 1.0, "z": 1.0}, [True, False, 1.0]):
            with self.assertRaises((TypeError, ValueError)):
                bc_env.set_attention(bad_target)  # type: ignore[arg-type]

        # Verify pre_speech -> speaking does not emit two consecutive speaking frames with sample_index=0
        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        bc.start_utterance("trans_utt", {"arousal": 0.3, "valence": 0.1, "restraint": 0.2}, sample_rate=24000)
        dummy_track = np.zeros((10, 51 + 42 * 4), dtype=np.float32)
        dummy_track[:, 51 + 3 :: 4] = 1.0
        dummy_tongue = np.zeros((10, 4), dtype=np.float32)
        bc.push_speech_chunk(
            "trans_utt", dummy_track, dummy_tongue, np.zeros(10), sample_start=0, pcm_samples=8000, sample_rate=24000
        )
        bc.finish_utterance("trans_utt")

        speaking_samples = []
        for _ in range(30):
            f = bc.step_frame(1.0 / 60.0)
            if f.clock.stage == "speaking":
                speaking_samples.append(f.clock.sample_index)
                if len(speaking_samples) >= 3:
                    break
        self.assertEqual(speaking_samples[0], 0)
        self.assertGreater(speaking_samples[1], 0)
        self.assertGreater(speaking_samples[2], speaking_samples[1])

    def test_oversized_utterance_id_rejected_and_run_loop_survives_frame_error(self) -> None:
        bc_unit = BioFrameBroadcaster(fps=60, udp_enabled=False)
        plan = ActionPlan(objective="t", arousal=0.3, valence=0.1, restraint=0.2, tts_instruct="", archetype="warm")
        capped = bc_unit.start_utterance("u" * 9000, plan)
        self.assertEqual(len(capped), 128)
        frame = bc_unit.step_frame(1.0 / 60.0)
        self.assertLessEqual(len(frame.to_json_bytes()), 8192)

        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
            TestClient(serve.app) as client,
        ):
            default_model = client.get("/api/meta").json()["default"]
            with client.websocket_connect("/api/bioframe?fps=60") as ws:
                first = json.loads(ws.receive_text())
                self.assertTrue(validate_bioframe(first))

                for bad_uid in ("u" * 9000, 12345, "   "):
                    ws.send_json(
                        {
                            "type": "perform",
                            "text": "测试",
                            "model": default_model,
                            "seed": 1,
                            "utterance_id": bad_uid,
                        }
                    )
                    err_msg = None
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        msg = json.loads(ws.receive_text())
                        if msg.get("type") == "error":
                            err_msg = msg
                            break
                    self.assertIsNotNone(err_msg)
                    self.assertEqual(err_msg["message"], "invalid utterance_id")

                with serve.bioframe_broadcaster._lock:
                    task_now = serve.bioframe_broadcaster._task
                self.assertIsNotNone(task_now)
                self.assertFalse(task_now.done())

            # Inject a transient step_frame error to confirm _run_loop survives per-frame errors
            orig_step = serve.bioframe_broadcaster.step_frame
            calls = {"n": 0}
            recovered = threading.Event()

            def _flaky_step(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("transient serialization fault")
                result = orig_step(*args, **kwargs)
                recovered.set()
                return result

            with serve.bioframe_broadcaster._lock:
                err_before = serve.bioframe_broadcaster._frame_error_count
            with (
                self.assertLogs("runtime.bioframe_stream", level="ERROR") as logs,
                patch.object(serve.bioframe_broadcaster, "step_frame", side_effect=_flaky_step),
            ):
                self.assertTrue(recovered.wait(3.), "No successful frame after a transient failure")
            self.assertGreaterEqual(len(logs.output), 1)
            with serve.bioframe_broadcaster._lock:
                err_after = serve.bioframe_broadcaster._frame_error_count
                task_after = serve.bioframe_broadcaster._task
            self.assertGreaterEqual(err_after, err_before + 1)
            self.assertFalse(task_after.done())

    def test_unhashable_model_and_bad_perform_types_keep_ws_alive(self) -> None:
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
            TestClient(serve.app) as client,
        ):
            default_model = client.get("/api/meta").json()["default"]
            with client.websocket_connect("/api/bioframe?fps=60") as ws:
                self.assertTrue(validate_bioframe(json.loads(ws.receive_text())))

                for bad_payload in (
                    {"type": "perform", "text": "hello", "model": ["bad"], "seed": 1},
                    {"type": "perform", "text": "hello", "model": {"k": 1}, "seed": 1},
                    {"type": "perform", "text": "hello", "model": [], "seed": 1},
                    {"type": "perform", "text": ["not str"], "model": default_model, "seed": 1},
                    {"type": "perform", "text": "hello", "history": ["bad"], "model": default_model, "seed": 1},
                    {"type": "perform", "text": "hello", "model": default_model, "seed": True},
                ):
                    ws.send_json(bad_payload)
                    err = None
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        msg = json.loads(ws.receive_text())
                        if msg.get("type") == "error":
                            err = msg
                            break
                    self.assertIsNotNone(err, f"Expected error for payload {bad_payload}")

                ws.send_json({"type": "config", "fps": 52})
                ws.send_json(
                    {
                        "type": "perform",
                        "text": "恢复正常执行。",
                        "history": "",
                        "model": default_model,
                        "seed": 7,
                    }
                )
                saw_speaking = False
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    msg = json.loads(ws.receive_text())
                    if msg.get("type") == "error":
                        self.fail(f"Unexpected error after valid config/perform: {msg}")
                    if msg.get("clock", {}).get("stage") == "speaking":
                        saw_speaking = True
                        break
                self.assertTrue(saw_speaking)
                with serve.bioframe_broadcaster._lock:
                    fps_now = serve.bioframe_broadcaster.fps
                self.assertEqual(fps_now, 52)
                ws.send_json({"type": "stop"})

            # Also verify /api/perform handles unhashable model and non-dict JSON cleanly
            for bad_perform in (
                {"text": "hello", "model": ["bad"], "seed": 1},
                ["not", "a", "dict"],
                {"text": "hello", "model": default_model, "seed": 1, "utterance_id": "u" * 200},
            ):
                with client.websocket_connect("/api/perform") as ws_perf:
                    ws_perf.send_json(bad_perform)
                    resp = ws_perf.receive_json()
                    self.assertEqual(resp["type"], "error")

    def test_post_speech_to_listening_head_yaw_no_snap_after_attention_expiry(self) -> None:
        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        t = time.perf_counter()
        bc.set_attention([0.6, 1.407577, 1.04512], space="world", duration_s=2.2)
        for _ in range(120):
            t += 1.0 / 60.0
            bc.step_frame(1.0 / 60.0, timestamp_now=t)

        plan = ActionPlan(objective="t", arousal=0.4, valence=0.2, restraint=0.1, tts_instruct="", archetype="warm")
        u = bc.start_utterance("u_snap", plan, pre_duration_s=0.3, post_duration_s=0.6)
        bc.push_speech_chunk(
            u,
            np.tile(_NEUTRAL_FRAME_219, (18, 1)),
            np.zeros((18, 4), dtype=np.float32),
            np.zeros(18, dtype=np.float32),
            sample_start=0,
            pcm_samples=14400,
            sample_rate=24000,
        )
        bc.finish_utterance(u)

        neutral_head = Rotation.from_quat(_NEUTRAL_FRAME_219[51:55])
        prev_stage = None
        prev_yaw = None
        boundary_jump_deg = None
        for _ in range(120):
            t += 1.0 / 60.0
            f = bc.step_frame(1.0 / 60.0, timestamp_now=t).to_dict()
            yaw = float((Rotation.from_quat(f["l1_body"]["Head"]) * neutral_head.inv()).as_euler("yxz", degrees=True)[0])
            stage = f["clock"]["stage"]
            if prev_stage == "post_speech" and stage == "listening":
                boundary_jump_deg = abs(yaw - prev_yaw)
            prev_stage = stage
            prev_yaw = yaw

        self.assertIsNotNone(boundary_jump_deg)
        self.assertLessEqual(boundary_jump_deg, 1.0)

        # Also confirm interrupt() mid-speech clears stale head offsets
        bc.set_attention([0.6, 1.407577, 1.04512], space="world", duration_s=10.0)
        for _ in range(60):
            t += 1.0 / 60.0
            bc.step_frame(1.0 / 60.0, timestamp_now=t)
        u2 = bc.start_utterance("u_int", plan, pre_duration_s=0.3, post_duration_s=0.6)
        bc.push_speech_chunk(
            u2,
            np.tile(_NEUTRAL_FRAME_219, (18, 1)),
            np.zeros((18, 4), dtype=np.float32),
            np.zeros(18, dtype=np.float32),
            sample_start=0,
            pcm_samples=14400,
            sample_rate=24000,
        )
        for _ in range(30):
            t += 1.0 / 60.0
            bc.step_frame(1.0 / 60.0, timestamp_now=t)
        bc.interrupt()
        self.assertEqual(bc._head_yaw_offset, 0.0)
        self.assertEqual(bc._head_pitch_offset, 0.0)

    def test_set_config_rejects_non_finite_and_booleans(self) -> None:
        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        for bad_kwargs in (
            {"blink_override": float("nan")},
            {"pupil_override": float("inf")},
            {"pupil_override": float("-inf")},
            {"luminance": float("nan")},
            {"luminance": float("inf")},
            {"fps": 45, "blink_override": float("nan")},
            {"fps": True},
            {"blink_override": False},
        ):
            with self.assertRaises(ValueError):
                bc.set_config(**bad_kwargs)
        self.assertEqual(bc.fps, 60)
        self.assertIsNone(bc.ocular.blink_override)
        self.assertIsNone(bc.ocular.pupil_override)

        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
            TestClient(serve.app) as client,
            client.websocket_connect("/api/bioframe?fps=60") as ws,
        ):
            self.assertTrue(validate_bioframe(json.loads(ws.receive_text())))
            ws.send_text('{"type":"config","blink_override":NaN}')
            err = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = json.loads(ws.receive_text())
                if msg.get("type") == "error":
                    err = msg
                    break
            self.assertIsNotNone(err)
            with serve.bioframe_broadcaster._lock:
                self.assertIsNone(serve.bioframe_broadcaster.ocular.blink_override)
            ws.send_json({"type": "config", "fps": 48})
            deadline = time.monotonic() + 2.0
            fps_now = None
            while time.monotonic() < deadline:
                with serve.bioframe_broadcaster._lock:
                    fps_now = serve.bioframe_broadcaster.fps
                if fps_now == 48:
                    break
                time.sleep(0.01)
            self.assertEqual(fps_now, 48)

    def test_ws_attention_type_validation_and_perform_malformed_frames(self) -> None:
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
            TestClient(serve.app) as client,
        ):
            with client.websocket_connect("/api/bioframe?fps=60") as ws:
                self.assertTrue(validate_bioframe(json.loads(ws.receive_text())))

                # Establish known baseline attention state
                ws.send_json(
                    {
                        "type": "attention",
                        "target": [0.15, 1.4, 1.0],
                        "space": "world",
                        "salience": 0.65,
                        "duration_s": 5.0,
                        "label": "baseline",
                    }
                )
                deadline = time.monotonic() + 2.0
                attn_label = None
                baseline_salience = None
                baseline_expires_at = None
                while time.monotonic() < deadline:
                    with serve.bioframe_broadcaster._lock:
                        attn_label = serve.bioframe_broadcaster._attention_label
                        baseline_salience = serve.bioframe_broadcaster._attention_salience
                        baseline_expires_at = serve.bioframe_broadcaster._attention_expires_at
                    if attn_label == "baseline":
                        break
                    time.sleep(0.01)
                self.assertEqual(attn_label, "baseline")
                self.assertAlmostEqual(baseline_salience, 0.65, places=6)
                self.assertIsNotNone(baseline_expires_at)

                bad_attentions = (
                    {"type": "attention", "target": [0.2, 1.4, 1.0], "salience": True},
                    {"type": "attention", "target": [0.2, 1.4, 1.0], "salience": False},
                    {"type": "attention", "target": [0.2, 1.4, 1.0], "salience": "0.5"},
                    {"type": "attention", "target": [0.2, 1.4, 1.0], "duration_s": True},
                    {"type": "attention", "target": [0.2, 1.4, 1.0], "duration_s": False},
                    {"type": "attention", "target": [0.2, 1.4, 1.0], "duration_s": "2.0"},
                    {"type": "attention", "target": [0.2, 1.4, 1.0], "space": 123},
                    {"type": "attention", "target": [0.2, 1.4, 1.0], "label": True},
                )
                for payload in bad_attentions:
                    ws.send_json(payload)
                    err = None
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        msg = json.loads(ws.receive_text())
                        if msg.get("type") == "error":
                            err = msg
                            break
                    self.assertIsNotNone(err, f"Expected error for attention payload {payload}")
                    with serve.bioframe_broadcaster._lock:
                        cur_salience = serve.bioframe_broadcaster._attention_salience
                        cur_expires_at = serve.bioframe_broadcaster._attention_expires_at
                    self.assertEqual(cur_salience, baseline_salience)
                    self.assertEqual(cur_expires_at, baseline_expires_at)

                # space=None / label=None should still use defaults when target and numbers are valid
                ws.send_json(
                    {
                        "type": "attention",
                        "target": [0.25, 1.4, 1.0],
                        "space": None,
                        "label": None,
                        "salience": 0.75,
                        "duration_s": 3.0,
                    }
                )
                deadline = time.monotonic() + 2.0
                cur_salience = None
                cur_label = None
                while time.monotonic() < deadline:
                    with serve.bioframe_broadcaster._lock:
                        cur_salience = serve.bioframe_broadcaster._attention_salience
                        cur_label = serve.bioframe_broadcaster._attention_label
                    if abs(cur_salience - 0.75) < 1e-6:
                        break
                    time.sleep(0.01)
                self.assertAlmostEqual(cur_salience, 0.75, places=6)
                self.assertEqual(cur_label, "target")

            # WS /api/perform malformed text JSON and binary frames return {"type": "error", "message": "invalid json"}
            with client.websocket_connect("/api/perform") as ws_perf:
                ws_perf.send_text("{bad json")
                self.assertEqual(ws_perf.receive_json(), {"type": "error", "message": "invalid json"})

            with client.websocket_connect("/api/perform") as ws_perf:
                ws_perf.send_bytes(b"\xff\xfe")
                self.assertEqual(ws_perf.receive_json(), {"type": "error", "message": "invalid json"})

    def test_ws_disconnect_interrupts_orphaned_perform_only_if_owner(self) -> None:
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoiceInterruptible),
            TestClient(serve.app) as client,
        ):
            default_model = client.get("/api/meta").json()["default"]
            with client.websocket_connect("/api/bioframe?fps=60") as ws_a:
                ws_a.send_json(
                    {
                        "type": "perform",
                        "text": "你慢慢说，我在听，不用着急。",
                        "history": "",
                        "model": default_model,
                        "seed": 17,
                    }
                )
                saw_active = False
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    f = json.loads(ws_a.receive_text())
                    if f["clock"]["stage"] in ("pre_speech", "speaking"):
                        saw_active = True
                        break
                self.assertTrue(saw_active)

            # Disconnecting ws_a must return broadcaster to listening for subsequent client
            with client.websocket_connect("/api/bioframe?fps=60") as ws_b:
                deadline = time.monotonic() + 2.0
                got_listening = False
                while time.monotonic() < deadline:
                    f = json.loads(ws_b.receive_text())
                    if f["clock"]["stage"] == "listening" and f["clock"]["utterance_id"] is None:
                        got_listening = True
                        break
                self.assertTrue(got_listening)

    def test_ws_supersede_before_l2_owns_survives_l1_disconnect(self) -> None:
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        l1_can_exit = threading.Event()
        l1_holds_voice = threading.Event()
        calls: list[str] = []

        class _SupersedeHoldVoice:
            def stream(self, text: str, context: str = "", seed: int = 17, instruct_override=None):
                rate = 24000
                t_base = np.arange(4800, dtype=np.float32) / float(rate)
                pcm = (0.18 * np.sin(2.0 * math.pi * 180.0 * t_base)).astype(np.float32)
                if "第一句" in text:
                    calls.append("L1")
                    yield pcm, rate
                    l1_holds_voice.set()
                    l1_can_exit.wait(timeout=4.0)
                    yield pcm, rate
                else:
                    calls.append("L2")
                    for _ in range(3):
                        yield pcm, rate

        try:
            with (
                patch.object(serve, "warm", lambda: None),
                patch.object(serve, "Semantics", _StubSemantics),
                patch.object(serve, "configured_voice", _SupersedeHoldVoice),
                TestClient(serve.app) as client,
            ):
                default_model = client.get("/api/meta").json()["default"]
                with client.websocket_connect("/api/bioframe?fps=60") as ws_b:
                    with client.websocket_connect("/api/bioframe?fps=60") as ws_a:
                        ws_a.send_json(
                            {
                                "type": "perform",
                                "text": "第一句，请先保持阻塞。",
                                "history": "",
                                "model": default_model,
                                "seed": 17,
                                "utterance_id": "utt_l1_hold",
                            }
                        )
                        saw_l1 = False
                        deadline = time.monotonic() + 8.0
                        while time.monotonic() < deadline:
                            f = json.loads(ws_a.receive_text())
                            if f["clock"]["utterance_id"] == "utt_l1_hold" and f["clock"]["stage"] in ("pre_speech", "speaking"):
                                saw_l1 = True
                                break
                        self.assertTrue(saw_l1)

                        # Pre-speech can be published before the voice generator starts.
                        # Synchronize at the actual lock hold before superseding the launch.
                        self.assertTrue(l1_holds_voice.wait(8.), "L1 never entered voice synthesis")
                        ws_b.send_json(
                            {
                                "type": "perform",
                                "text": "第二句，接管播放。",
                                "history": "",
                                "model": default_model,
                                "seed": 19,
                                "utterance_id": "utt_l2_supersede",
                            }
                        )
                        deadline = time.monotonic() + 2.0
                        launches_n = 0
                        while time.monotonic() < deadline:
                            with serve.bioframe_broadcaster._lock:
                                launches_n = len(serve.bioframe_broadcaster._launch_events)
                            if launches_n >= 2:
                                break
                            time.sleep(0.01)
                        self.assertGreaterEqual(launches_n, 2)
                        self.assertNotIn("L2", calls)

                    # ws_a just disconnected (interrupt_launch(L1)); release L1 from voice_lock now
                    l1_can_exit.set()

                    saw_l2_active = False
                    saw_l2_done = False
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        f = json.loads(ws_b.receive_text())
                        if f["clock"]["utterance_id"] == "utt_l2_supersede" and f["clock"]["stage"] in ("pre_speech", "speaking", "post_speech"):
                            saw_l2_active = True
                        elif saw_l2_active and f["clock"]["stage"] == "listening" and f["clock"]["utterance_id"] is None:
                            saw_l2_done = True
                            break
                    self.assertTrue(saw_l2_active, f"L2 did not start after L1 disconnect; calls={calls}")
                    self.assertTrue(saw_l2_done, "L2 did not complete cleanly to listening")
                    self.assertEqual(calls, ["L1", "L2"])
        finally:
            l1_can_exit.set()

    def test_unattached_set_attention_rejects_huge_int_with_value_error(self) -> None:
        bc = BioFrameBroadcaster(udp_enabled=False)
        for bad in ([10**400, 0.0, 1.0], [-10**500, 0.0, 1.0], [0.0, 10**400, 1.0]):
            with self.assertRaises(ValueError):
                bc.set_attention(bad)

    def test_audio_playout_arms_holds_and_stops_at_buffered_sample(self) -> None:
        clock = AudioPlayoutClock()
        cursor = dict(rate=24000, sample=0, buffered=2400, lead_ms=-200, moving=True)
        self.assertIsNone(clock.position(1.))
        clock.update(cursor, now=1.)
        self.assertAlmostEqual(clock.position(1.05), -.15)
        self.assertLess(clock.position(5.), 0.)  # Suspended tab cannot run ahead indefinitely.
        clock.update(dict(cursor, sample=1200, lead_ms=90), now=5.)
        self.assertAlmostEqual(clock.position(5.05), .1)
        clock.update(dict(cursor, sample=2400, moving=False), now=5.1)
        self.assertAlmostEqual(clock.position(9.), .1)
        for invalid in (dict(sample=2000), dict(buffered=2100), dict(rate=48000), dict(lead_ms=float("nan"))):
            with self.assertRaises(ValueError):
                clock.update(dict(cursor, **invalid))
        clock.update(dict(cursor, sample=2400, moving=False, finished=True), now=10.)
        self.assertTrue(clock.finished)
        delayed = AudioPlayoutClock()
        delayed.update(dict(cursor, lead_ms=0, sent_ms=2000), now=50.)
        delayed.update(dict(cursor, sample=768, lead_ms=0, buffered=24000, sent_ms=2032), now=50.09)
        self.assertAlmostEqual(delayed.position(50.09), .09, places=6)

    def test_shared_gpu_correction_follows_the_actual_producer_and_cannot_rewind(self) -> None:
        clock = AudioPlayoutClock()
        cursor = dict(rate=24000, sample=0, buffered=96000, lead_ms=220, moving=True, synthesis_lead_ms=120)
        for margin in (130, -1, False, float("nan")):
            with self.assertRaises(ValueError):
                clock.update(dict(cursor, synthesis_lead_ms=margin), now=1.)
        clock.update(cursor, now=1.)
        self.assertAlmostEqual(clock.position(1.), .22)
        clock = AudioPlayoutClock()
        clock.synthesizing.set()
        clock.update(cursor, now=1.)
        self.assertFalse(clock.started)
        self.assertAlmostEqual(clock.position(1.), .34)
        clock.synthesizing.clear()
        for i in range(1, 12):
            now = 1.+.032*i
            clock.update(dict(cursor, sample=i*768), now=now)
            self.assertAlmostEqual(clock.position(now), .22+.032*i+max(0., .12-.016*i))
        clock.update(dict(cursor, sample=9600, moving=False), now=1.4)
        self.assertAlmostEqual(clock.position(1.6), .4)

    def test_stage_already_under_load_recovers_without_stacking_gpu_cost(self) -> None:
        clock = AudioPlayoutClock()
        cursor = dict(rate=24000, buffered=96000, lead_ms=220, moving=True, sample=0,
                      stage_lead_ms=45, synthesis_lead_ms=120)
        for value in (51, -1, False, float("nan")):
            with self.assertRaises(ValueError):
                clock.update(dict(cursor, stage_lead_ms=value), now=1.)
        clock.synthesizing.set()
        clock.update(cursor, now=1.)
        self.assertAlmostEqual(clock.position(1.), .34)
        clock.synthesizing.clear()
        for i in range(1, 12):
            now = 1. + .032*i
            clock.update(dict(cursor, sample=768*i), now=now)
            self.assertAlmostEqual(clock.position(now), .22+.032*i+max(.045, .12-.016*i))
        clock.update(dict(cursor, sample=9600, moving=False), now=1.4)
        self.assertAlmostEqual(clock.position(1.6), .4)

    def test_perform_waits_for_browser_playout_and_disconnect_only_releases_owner(self) -> None:
        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        serve.attach_to_broadcaster(bc)
        with (
            patch.object(serve, "bioframe_broadcaster", bc),
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
            TestClient(serve.app) as client,
        ):
            request = dict(text="妈妈把杯子放好。", model=client.get("/api/meta").json()["default"],
                           seed=23, playback_clock="browser-audio")
            def synthesize(ws, identifier):
                ws.send_json(dict(request, utterance_id=identifier))
                while True:
                    message = ws.receive_json()
                    self.assertNotEqual(message["type"], "error", message)
                    if message["type"] == "end":
                        return message["samples"]

            with client.websocket_connect("/api/perform") as first:
                synthesize(first, "old-audio")
                self.assertEqual(bc._stage, "pre_speech")
                old_clock = bc._audio_playout
                with client.websocket_connect("/api/perform") as second:
                    samples = synthesize(second, "new-audio")
                    bc.disconnect_playout(old_clock)
                    self.assertEqual(bc._utterance_id, "new-audio")
                    self.assertEqual(bc._stage, "pre_speech")
                    cursor = dict(type="playout", sample=4800, buffered=samples, rate=24000,
                                  lead_ms=0, moving=False)
                    second.send_json(cursor)
                    with client.websocket_connect("/api/bioframe?fps=60") as frames:
                        for _ in range(24):
                            frame = frames.receive_json()
                            if frame.get("clock", {}).get("stage") == "speaking":
                                self.assertAlmostEqual(frame["clock"]["audio_time_s"], .2, places=4)
                                break
                        else:
                            self.fail("Playback clock never entered speaking")
                    second.send_json(dict(cursor, sample=samples, finished=True))
                    self.assertEqual(second.receive()["type"], "websocket.close")
                with client.websocket_connect("/api/perform") as cancelled:
                    synthesize(cancelled, "cancel-after-generation")
                self.assertEqual(bc._stage, "listening")

    def test_step_frame_boundary_overshoot_and_mid_speech_stall_audio_sync(self) -> None:
        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        plan = ActionPlan(objective="sync", arousal=0.35, valence=0.1, restraint=0.2, tts_instruct="", archetype="warm")
        utt = bc.start_utterance("utt_boundary", plan, pre_duration_s=0.10, post_duration_s=0.60, sample_rate=24000)

        # 12 keyframes at 30 Hz = 0.40s exact utterance duration (end_time_s = 12/30 = 0.40s)
        n_kf = 12
        track = np.tile(_NEUTRAL_FRAME_219, (n_kf, 1))
        tongue = np.zeros((n_kf, 4), dtype=np.float32)
        bilabial = np.zeros(n_kf, dtype=np.float32)
        bc.push_speech_chunk(
            utt,
            track,
            tongue,
            bilabial,
            sample_start=0,
            pcm_samples=n_kf * 800,
            sample_rate=24000,
        )
        bc.finish_utterance(utt)

        t = 100.0
        frames: list[dict] = []
        # Step through pre_speech until speaking begins
        for _ in range(20):
            t += 1.0 / 60.0
            f = bc.step_frame(1.0 / 60.0, timestamp_now=t).to_dict()
            frames.append(f)
            if f["clock"]["stage"] == "speaking":
                break
        self.assertEqual(frames[-1]["clock"]["stage"], "speaking")

        # Advance 2 ticks normally (~0.0333s), then inject a 0.30s mid-speech stall (> 0.25s ODE clamp)
        for dt in (1.0 / 60.0, 1.0 / 60.0, 0.30):
            t += dt
            frames.append(bc.step_frame(dt, timestamp_now=t).to_dict())

        # Advance cleanly up to 0.395s (just before end_time_s = 0.40s)
        while bc._speech_clock_s < 0.390:
            dt = 0.015
            t += dt
            frames.append(bc.step_frame(dt, timestamp_now=t).to_dict())
        dt_edge = 0.395 - bc._speech_clock_s
        self.assertGreater(dt_edge, 1e-3)
        t += dt_edge
        frames.append(bc.step_frame(dt_edge, timestamp_now=t).to_dict())
        self.assertEqual(frames[-1]["clock"]["stage"], "speaking")

        # Inject a 0.056s Windows timer-tick overshoot right across end_time_s = 0.40s:
        # must transition immediately to post_speech on this frame (NOT emit a stale speaking frame)
        t += 0.056
        boundary_frame = bc.step_frame(0.056, timestamp_now=t).to_dict()
        frames.append(boundary_frame)
        self.assertEqual(boundary_frame["clock"]["stage"], "post_speech")

        # Continue through post_speech to listening
        post_frames = [boundary_frame]
        for _ in range(60):
            t += 1.0 / 60.0
            f = bc.step_frame(1.0 / 60.0, timestamp_now=t).to_dict()
            frames.append(f)
            if f["clock"]["stage"] == "post_speech":
                post_frames.append(f)
            elif f["clock"]["stage"] == "listening":
                break

        speaking_frames = [f for f in frames if f["clock"]["stage"] == "speaking"]
        self.assertGreaterEqual(len(speaking_frames), 5)
        t0 = speaking_frames[0]["timestamp_ms"] / 1000.0
        a0 = speaking_frames[0]["clock"]["audio_time_s"]
        for sf in speaking_frames:
            rel_frame_t = sf["timestamp_ms"] / 1000.0 - t0
            rel_audio_t = sf["clock"]["audio_time_s"] - a0
            self.assertLess(abs(rel_audio_t - rel_frame_t), 0.0333)
            self.assertLess(abs(rel_audio_t - rel_frame_t), 0.001)

        post_dur_s = (post_frames[-1]["timestamp_ms"] - post_frames[0]["timestamp_ms"]) / 1000.0
        self.assertGreaterEqual(post_dur_s, 0.45)
        self.assertLessEqual(post_dur_s, 0.85)

    def test_ws_bioframe_cancelled_during_gather_unregisters_and_interrupts(self) -> None:
        from starlette.websockets import WebSocketState

        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        voice_release = threading.Event()
        default_model = serve.meta()["default"]

        class _HoldVoice:
            def stream(self, text: str, context: str = "", seed: int = 17, instruct_override=None):
                rate = 24000
                t_base = np.arange(4800, dtype=np.float32) / float(rate)
                pcm = (0.18 * np.sin(2.0 * math.pi * 180.0 * t_base)).astype(np.float32)
                yield pcm, rate
                voice_release.wait(timeout=4.0)

        class _CancelDuringGatherWS:
            def __init__(self) -> None:
                self.headers: dict[str, str] = {}
                self.query_params: dict[str, str] = {}
                self.client_state = WebSocketState.CONNECTED
                self.recv_cancelling = asyncio.Event()
                self.allow_recv_exit = asyncio.Event()
                self._calls = 0

            async def accept(self) -> None:
                return None

            async def receive(self) -> dict:
                self._calls += 1
                if self._calls == 1:
                    return {
                        "type": "websocket.receive",
                        "text": json.dumps(
                            {
                                "type": "perform",
                                "text": "测试取消清理。",
                                "history": "",
                                "model": default_model,
                                "seed": 17,
                                "utterance_id": "utt_cancel_gather",
                            }
                        ),
                    }
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    self.recv_cancelling.set()
                    await self.allow_recv_exit.wait()
                    raise

            async def send_text(self, text: str) -> None:
                return None

            async def send_json(self, data: dict) -> None:
                return None

            async def close(self, code: int = 1000) -> None:
                self.client_state = WebSocketState.DISCONNECTED

        async def _run() -> None:
            fake_ws = _CancelDuringGatherWS()
            interrupt_launch_calls: list[int] = []
            orig_interrupt_launch = bc.interrupt_launch

            def _tracked_interrupt_launch(launch_id: int) -> None:
                interrupt_launch_calls.append(launch_id)
                orig_interrupt_launch(launch_id)

            sock_task = asyncio.create_task(serve.bioframe_socket(fake_ws))  # type: ignore[arg-type]
            try:
                deadline = time.monotonic() + 6.0
                owner_launch_id = None
                clients_len = 0
                while time.monotonic() < deadline:
                    with bc._lock:
                        owner_launch_id = bc._owner_launch_id
                        clients_len = len(bc._clients)
                    if owner_launch_id is not None and clients_len == 1:
                        break
                    await asyncio.sleep(0.01)
                self.assertIsNotNone(owner_launch_id)
                self.assertEqual(clients_len, 1)
                expected_launch_id = owner_launch_id
                assert expected_launch_id is not None

                bc.interrupt_launch = _tracked_interrupt_launch  # type: ignore[method-assign]
                sock_task.cancel()
                await asyncio.wait_for(fake_ws.recv_cancelling.wait(), timeout=2.0)
                await asyncio.sleep(0)

                # Second cancellation hits `await asyncio.gather(send_task, recv_task, ...)` directly
                sock_task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await sock_task

                with bc._lock:
                    clients_after = len(bc._clients)
                    stage_after = bc._stage
                    utt_after = bc._utterance_id
                    owner_after = bc._owner_launch_id
                self.assertEqual(clients_after, 0)
                self.assertEqual(interrupt_launch_calls, [expected_launch_id])
                self.assertEqual(stage_after, "listening")
                self.assertIsNone(utt_after)
                self.assertIsNone(owner_after)
            finally:
                fake_ws.allow_recv_exit.set()
                voice_release.set()
                if not sock_task.done():
                    sock_task.cancel()
                    try:
                        await sock_task
                    except asyncio.CancelledError:
                        pass
                t_worker = bc._perform_thread
                if t_worker is not None and t_worker.is_alive():
                    t_worker.join(timeout=2.0)

        with (
            patch.object(serve, "bioframe_broadcaster", bc),
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _HoldVoice),
        ):
            asyncio.run(_run())

    def test_ws_bioframe_rapid_burst_disconnect_zero_client_leak(self) -> None:
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
            TestClient(serve.app) as client,
        ):
            default_model = client.get("/api/meta").json()["default"]
            for idx in range(25):
                with client.websocket_connect("/api/bioframe?fps=60") as ws:
                    ws.send_json(
                        {
                            "type": "perform",
                            "text": f"快速断开循环 {idx}。",
                            "history": "",
                            "model": default_model,
                            "seed": 17 + idx,
                        }
                    )

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with serve.bioframe_broadcaster._lock:
                    t_worker = serve.bioframe_broadcaster._perform_thread
                    clients_n = len(serve.bioframe_broadcaster._clients)
                    owner = serve.bioframe_broadcaster._owner_launch_id
                    launches_n = len(serve.bioframe_broadcaster._launch_events)
                    stage = serve.bioframe_broadcaster._stage
                if (
                    clients_n == 0
                    and owner is None
                    and launches_n == 0
                    and stage == "listening"
                    and (t_worker is None or not t_worker.is_alive())
                ):
                    break
                time.sleep(0.02)

            with serve.bioframe_broadcaster._lock:
                clients_n = len(serve.bioframe_broadcaster._clients)
                owner = serve.bioframe_broadcaster._owner_launch_id
                stage = serve.bioframe_broadcaster._stage
                launches_n = len(serve.bioframe_broadcaster._launch_events)
            self.assertEqual(clients_n, 0)
            self.assertIsNone(owner)
            self.assertEqual(stage, "listening")
            self.assertEqual(launches_n, 0)

    def test_ws_bioframe_fps_query_isolated_per_client(self) -> None:
        serve.bioframe_broadcaster.configure_udp(host="127.0.0.1", port=0, enabled=False)
        serve.bioframe_broadcaster.set_fps(60)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
            TestClient(serve.app) as client,
        ):
            for bad_q in ("0", "-30", "30", "240", "abc", "9" * 5000):
                with client.websocket_connect(f"/api/bioframe?fps={bad_q}") as ws:
                    frame = json.loads(ws.receive_text())
                    self.assertTrue(validate_bioframe(frame))
                self.assertEqual(serve.bioframe_broadcaster.fps, 60)

            # Independent 60 Hz client must stay unaffected while a ?fps=0 (clamped 30 Hz) client is connected
            with (
                client.websocket_connect("/api/bioframe") as ws_full,
                client.websocket_connect("/api/bioframe?fps=0") as ws_decimated,
            ):
                self.assertEqual(serve.bioframe_broadcaster.fps, 60)
                full_seqs: list[int] = []
                dec_seqs: list[int] = []
                # Drain initial frames and collect over 0.6s
                t_end = time.monotonic() + 0.60
                while time.monotonic() < t_end:
                    full_seqs.append(json.loads(ws_full.receive_text())["seq"])
                    if len(full_seqs) % 2 == 1:
                        dec_seqs.append(json.loads(ws_decimated.receive_text())["seq"])

                # Drain any queued decimated frames cleanly by reading a few more pairs
                self.assertEqual(serve.bioframe_broadcaster.fps, 60)
                self.assertGreaterEqual(len(full_seqs), 24)
                for i in range(1, len(full_seqs)):
                    self.assertEqual(full_seqs[i], full_seqs[i - 1] + 1)
                self.assertGreaterEqual(len(dec_seqs), 10)
                for i in range(1, len(dec_seqs)):
                    self.assertEqual(dec_seqs[i] - dec_seqs[i - 1], 2)

    def test_tier5_step_frame_nonfinite_dt_preserves_state_and_bounds_huge_dt(self) -> None:
        from runtime.attention import attach_to_broadcaster

        for attached in (False, True):
            bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
            if attached:
                attach_to_broadcaster(bc)
            t_base = time.perf_counter()
            bc.step_frame(1.0 / 60.0, timestamp_now=t_base + 0.01)
            plan = ActionPlan(objective="t", arousal=0.4, valence=0.1, restraint=0.2, tts_instruct="", archetype="warm")
            bc.start_utterance("utt_dt_guard", plan, pre_duration_s=0.3, post_duration_s=0.6)
            bc.step_frame(1.0 / 60.0, timestamp_now=t_base + 0.03)

            phase_before = bc._breath_phase
            sweat_before = bc._sweat
            seq_before = bc._seq
            pre_before = bc._pre_elapsed_s

            for bad_dt in (float("nan"), float("inf"), float("-inf"), -0.05, True):
                with self.assertRaises((ValueError, TypeError)):
                    bc.step_frame(bad_dt, timestamp_now=t_base + 0.05)  # type: ignore[arg-type]
                self.assertEqual(bc._breath_phase, phase_before)
                self.assertEqual(bc._sweat, sweat_before)
                self.assertEqual(bc._seq, seq_before)
                self.assertEqual(bc._pre_elapsed_s, pre_before)
                self.assertTrue(math.isfinite(bc._breath_phase))
                self.assertTrue(math.isfinite(bc._sweat))

            # Huge finite dt must remain bounded and produce a valid BioFrame without OverflowError
            f_big = bc.step_frame(1e6, timestamp_now=t_base + 0.50)
            self.assertTrue(validate_bioframe(f_big))

    def test_tier5_ws_compound_fault_cancel_no_unretrieved_exception(self) -> None:
        from starlette.websockets import WebSocketState

        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        loop_errors: list[dict] = []

        class _CompoundFaultWS:
            def __init__(self) -> None:
                self.headers: dict[str, str] = {}
                self.query_params: dict[str, str] = {}
                self.client_state = WebSocketState.CONNECTED
                self.recv_cancelling = asyncio.Event()
                self.allow_recv_exit = asyncio.Event()

            async def accept(self) -> None:
                return None

            async def receive(self) -> dict:
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    self.recv_cancelling.set()
                    await self.allow_recv_exit.wait()
                    raise

            async def send_text(self, _text: str) -> None:
                raise RuntimeError("injected send_task fault")

            async def send_json(self, _data: dict) -> None:
                return None

            async def close(self, _code: int = 1000) -> None:
                self.client_state = WebSocketState.DISCONNECTED

        async def _run_bioframe_compound() -> None:
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda _lp, ctx: loop_errors.append(ctx))
            fake_ws = _CompoundFaultWS()
            sock_task = asyncio.create_task(serve.bioframe_socket(fake_ws))  # type: ignore[arg-type]
            # Wait for queue registration then push a frame so send_task faults while recv_task is pending
            for _ in range(100):
                with bc._lock:
                    qs = list(bc._clients)
                if qs:
                    qs[0].put_nowait("{}")
                    break
                await asyncio.sleep(0.01)
            await asyncio.wait_for(fake_ws.recv_cancelling.wait(), timeout=2.0)
            await asyncio.sleep(0)
            # Outer cancel interrupts `await asyncio.wait(pending_cleanup)`
            sock_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await sock_task
            fake_ws.allow_recv_exit.set()
            await asyncio.sleep(0.02)
            del sock_task
            gc.collect()
            await asyncio.sleep(0)

        class _FaultReceiverPerformWS:
            def __init__(self, *, hold_close: bool = False) -> None:
                self.headers: dict[str, str] = {}
                self.client_state = WebSocketState.CONNECTED
                self.sent: list[dict] = []
                self.recv_entered = asyncio.Event()
                self.allow_recv_fault = asyncio.Event()
                self._hold_close = hold_close

            async def accept(self) -> None:
                return None

            async def receive_json(self) -> dict:
                return {"text": "你好。", "history": "", "model": serve.meta()["default"], "seed": 23}

            async def receive(self) -> dict:
                self.recv_entered.set()
                await self.allow_recv_fault.wait()
                raise RuntimeError("injected /api/perform receiver fault")

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def close(self, _code: int = 1000) -> None:
                if self._hold_close:
                    await asyncio.sleep(0)
                self.client_state = WebSocketState.DISCONNECTED

        async def _run_perform_fault() -> None:
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda _lp, ctx: loop_errors.append(ctx))
            fake_ws = _FaultReceiverPerformWS()
            sock_task = asyncio.create_task(serve.socket(fake_ws))  # type: ignore[arg-type]
            await asyncio.wait_for(fake_ws.recv_entered.wait(), timeout=3.0)
            fake_ws.allow_recv_fault.set()
            await asyncio.wait_for(sock_task, timeout=5.0)
            del sock_task
            gc.collect()
            await asyncio.sleep(0)

        with (
            patch.object(serve, "bioframe_broadcaster", bc),
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _StubSemantics),
            patch.object(serve, "configured_voice", _StubVoice),
        ):
            asyncio.run(_run_bioframe_compound())
            asyncio.run(_run_perform_fault())

        self.assertEqual(
            loop_errors,
            [],
            f"Unretrieved task exceptions detected: {[e.get('message') for e in loop_errors]}",
        )


if __name__ == "__main__":
    unittest.main()
