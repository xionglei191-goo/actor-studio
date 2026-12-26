"""Release catalogue, shared soft-tissue projection and live V10 BioFrame output."""
from __future__ import annotations

import base64
import threading
import unittest
from unittest.mock import patch

import numpy as np

from physics.muscle_atlas import MUSCLE_INDEX
from runtime import serve
from runtime.bioframe import validate_bioframe
from runtime.bioframe_stream import BioFrameBroadcaster
from runtime.rig import FACE
from runtime.v9_performance import (
    AFFECT_DIM,
    PLUTCHIK_PRESETS,
    V10_MODEL_NAME,
    V9_STATE_DIM,
    affect_vector_from_plan,
    get_v10_engine,
)


def _closable_voice_stream(seed: int = 23):
    sr = 24000
    rng = np.random.default_rng(seed)
    t = np.arange(sr // 4, dtype=np.float32) / sr

    def _gen():
        for idx in range(3):
            yield (
                0.20 * np.sin(2.0 * np.pi * (190.0 + 35.0 * idx) * t) + 0.015 * rng.standard_normal(len(t))
            ).astype(np.float32), sr

    return _gen()


class _FakeVoiceObj:
    def stream(self, text: str, history: str = "", seed: int = 23, instruct_override: str | None = None):
        return _closable_voice_stream(seed)


class TestReleasedPerformance(unittest.TestCase):
    def test_calibrated_projection_preserves_unilateral_controls_and_neutral(self):
        engine = get_v10_engine()
        tmj = np.zeros((5, 3), np.float32)
        muscles = np.zeros((5, 43), np.float32)
        velocity = np.zeros_like(muscles)
        calibrated = {FACE.index(channel + side) for channel in ("mouthSmile", "cheekSquint")
                      for side in ("Left", "Right")}
        untouched = [i for i in range(len(FACE)) if i not in calibrated]
        for muscle, control in (("zygomaticus_major", "mouthSmile"), ("zygomaticus_minor", "mouthSmile"),
                                ("levator_anguli_oris", "mouthSmile"), ("orbicularis_oculi_orbital", "cheekSquint")):
            for side, other in (("Left", "Right"), ("Right", "Left")):
                with self.subTest(muscle=muscle, side=side):
                    muscles.fill(0)
                    muscles[:, MUSCLE_INDEX[muscle + "_" + side[0]]] = np.linspace(0, 1, len(muscles))
                    raw = engine._project_uncalibrated(muscles, tmj, velocity, tmj)
                    actual = engine.project_to_arkit51(muscles, tmj, velocity, tmj)
                    index = FACE.index(control + side)
                    np.testing.assert_allclose(actual[0], 0.0, atol=1e-6)
                    np.testing.assert_array_equal(raw[:, untouched], actual[:, untouched])
                    self.assertTrue(np.all(np.diff(actual[:, index]) >= -1e-6))
                    self.assertGreaterEqual(actual[-1, index] + 1e-6, raw[-1, index])
                    self.assertGreater(actual[-1, index], actual[-1, FACE.index(control + other)])

    def test_registry_and_meta_select_the_combined_model(self):
        meta = serve.meta()
        self.assertEqual(meta["models"], [serve.BODY_MODEL, V10_MODEL_NAME])
        self.assertEqual(meta["default"], V10_MODEL_NAME)
        self.assertEqual(meta["v9_native_models"], [V10_MODEL_NAME])
        self.assertFalse(serve.models()[serve.BODY_MODEL].get("v9_native", False))

    def test_affect_vector_resolution_and_validation(self):
        for name in PLUTCHIK_PRESETS:
            vec = affect_vector_from_plan(None, affect_preset=name)
            self.assertEqual(vec.shape, (AFFECT_DIM,))
            self.assertTrue(np.all(np.isfinite(vec)))
            self.assertTrue(np.all((vec >= 0.0) & (vec <= 1.0)))

        # Stanislavski archetypes map into distinct Plutchik axes
        v_joy = affect_vector_from_plan({"archetype": "joyful_surprise", "valence": 0.85, "arousal": 0.75, "restraint": 0.05})
        v_hurt = affect_vector_from_plan({"archetype": "concealed_hurt", "valence": -0.65, "arousal": 0.45, "restraint": 0.90})
        self.assertGreater(v_joy[0], 0.5)
        self.assertGreater(v_joy[3], 0.4)
        self.assertGreater(v_hurt[4], 0.4)
        self.assertGreater(v_hurt[13], 0.5)

        # Explicit dict & array overrides
        v_map = affect_vector_from_plan(None, affect={"disgust": 0.8, "anger": 0.7})
        self.assertAlmostEqual(float(v_map[5]), 0.8, places=5)
        self.assertAlmostEqual(float(v_map[6]), 0.7, places=5)

        with self.assertRaises(ValueError):
            affect_vector_from_plan(None, affect_preset="nonexistent_emotion")
        with self.assertRaises(ValueError):
            affect_vector_from_plan(None, affect=[0.1, 0.2])

        self.assertIsNone(serve._validate_affect_params({"affect_preset": "contempt"}))
        self.assertIsNotNone(serve._validate_affect_params({"affect_preset": "bogus_preset"}))
        self.assertIsNotNone(serve._validate_affect_params({"affect": [float("nan")] * 14}))

    def test_streaming_engine_causal_lookback_and_plutchik_differentiation(self):
        eng = get_v10_engine()
        rng = np.random.default_rng(7)
        audio = (0.3 * rng.standard_normal((24, 67))).astype(np.float32)

        def run_chunks(preset: str):
            aff = affect_vector_from_plan(None, affect_preset=preset)
            st = eng.create_streamer(aff, lookback=32, fps=60.0)
            out1 = st.push(audio[:8])
            out2 = st.push(audio[8:16])
            out3 = st.push(audio[16:24])
            return {
                k: np.concatenate([out1[k], out2[k], out3[k]], axis=0)
                for k in ("v9_muscles", "face_51", "tongue_4", "head_6d")
            }

        neu = run_chunks("live")
        disg = run_chunks("disgust")
        ct = run_chunks("contempt")

        self.assertEqual(neu["v9_muscles"].shape, (24, V9_STATE_DIM))
        self.assertEqual(neu["face_51"].shape, (24, len(FACE)))
        self.assertEqual(neu["tongue_4"].shape, (24, 4))
        self.assertTrue(np.all(np.isfinite(neu["v9_muscles"])))
        self.assertTrue(np.all(np.isfinite(neu["face_51"])))

        # Eyelid Authority Rule: eyeBlinkLeft/Right stay strictly 0 in l2_face
        b_l, b_r = FACE.index("eyeBlinkLeft"), FACE.index("eyeBlinkRight")
        self.assertEqual(float(np.abs(neu["face_51"][:, b_l]).max()), 0.0)
        self.assertEqual(float(np.abs(neu["face_51"][:, b_r]).max()), 0.0)

        # Disgust activates noseSneer strongly over neutral in projected ARKit-51
        sn_l = FACE.index("noseSneerLeft")
        self.assertGreater(float(disg["face_51"][:, sn_l].mean() - neu["face_51"][:, sn_l].mean()), 0.15)

        # Compound Contempt preserves unilateral left > right smirk asymmetry in BOTH native 43-muscle & ARKit-51!
        m_ct = ct["v9_muscles"].mean(axis=0)
        asym_native = (m_ct[MUSCLE_INDEX["buccinator_L"]] - m_ct[MUSCLE_INDEX["buccinator_R"]]) + (
            m_ct[MUSCLE_INDEX["zygomaticus_major_L"]] - m_ct[MUSCLE_INDEX["zygomaticus_major_R"]]
        )
        self.assertGreater(float(asym_native), 0.35)
        sm_l, sm_r = FACE.index("mouthSmileLeft"), FACE.index("mouthSmileRight")
        dm_l, dm_r = FACE.index("mouthDimpleLeft"), FACE.index("mouthDimpleRight")
        asym_arkit = float(
            (ct["face_51"][:, sm_l] - ct["face_51"][:, sm_r]).mean()
            + (ct["face_51"][:, dm_l] - ct["face_51"][:, dm_r]).mean()
        )
        self.assertGreater(asym_arkit, 0.15)

    def test_reply_voice_and_end_packet_follow_actual_direction(self):
        voice = _FakeVoiceObj()
        note = '放慢一点，声音压低。'
        for history, direction, expected in [('航班取消了。', None, 'loss'),
                                             ('航班恢复了。', None, 'relief'),
                                             ('航班恢复了。', note, None)]:
            req = dict(text='嗯，我知道了。', history=history, model=V10_MODEL_NAME, seed=23,
                       expression_profile='coordinated', dialogue_profile='generic',
                       performance_session='paired', delivery_note=direction)
            packets = []
            with patch.object(serve, 'voice', voice), patch.object(voice, 'stream', wraps=voice.stream) as stream:
                serve.perform(req, threading.Event(), packets.append, broadcaster=BioFrameBroadcaster(udp_enabled=False))
            self.assertEqual(packets[-1]['type'], 'end', str(packets[-1])[:200])
            plan = packets[0]['plan']
            self.assertEqual(packets[-1]['plan'], plan)
            self.assertEqual(stream.call_args.kwargs['instruct_override'], plan['tts_instruct'])
            if expected:
                self.assertEqual(plan['reply_source'], 'dialogue')
                self.assertEqual(plan['archetype'], expected)
                self.assertIn(plan['objective'], plan['tts_instruct'])
            else:
                self.assertNotIn('reply_source', plan)
                self.assertEqual(plan['tts_instruct'], note)

    def test_serve_perform_v10_emits_muscles_and_bioframe_v1(self):
        packets: list[dict] = []
        bc = BioFrameBroadcaster(udp_enabled=False)
        cancelled = threading.Event()
        req = {
            "text": "你回来了，今天过得怎么样？",
            "history": "老朋友来访。",
            "model": V10_MODEL_NAME,
            "seed": 23,
            "include_bioframe": True,
            "affect_preset": "contempt",
            "utterance_id": "test-release-utt-1",
        }

        with patch.object(serve, "voice", _FakeVoiceObj()):
            serve.perform(req, cancelled, packets.append, broadcaster=bc)

        types = [p["type"] for p in packets]
        self.assertNotIn("error", types, f"Unexpected error packet: {packets}")
        self.assertEqual(types[0], "plan")
        self.assertEqual(types[-1], "end")
        self.assertEqual(packets[0]["model"], V10_MODEL_NAME)
        self.assertEqual(len(packets[0]["v9_affect"]), AFFECT_DIM)

        total_frames = 0
        total_v9_frames = 0
        total_bfs = 0
        for pkt in packets:
            if pkt["type"] != "chunk":
                continue
            cnt = pkt["count"]
            total_frames += cnt
            if cnt > 0:
                self.assertIn("v9_muscles", pkt)
                v9_arr = np.frombuffer(base64.b64decode(pkt["v9_muscles"]), dtype="<f4")
                self.assertEqual(len(v9_arr), cnt * V9_STATE_DIM)
                self.assertTrue(np.all(np.isfinite(v9_arr)))
                total_v9_frames += cnt

                self.assertIn("bioframe", pkt)
                self.assertEqual(len(pkt["bioframe"]), cnt)
                for bf in pkt["bioframe"]:
                    validate_bioframe(bf)
                    total_bfs += 1

        self.assertGreater(total_frames, 10)
        self.assertEqual(total_v9_frames, total_frames)
        self.assertEqual(total_bfs, total_frames)
        self.assertEqual(packets[-1]["frames"], total_frames)


if __name__ == "__main__":
    unittest.main()
