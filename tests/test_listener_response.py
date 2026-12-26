"""Regressions for the optional pause and single microphone paths."""

import unittest
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from runtime.bioframe import BioFrame
from runtime.bioframe_stream import BioFrameBroadcaster
from runtime.listener_response import MonoMotion, SpeechSegments, appraisal
from runtime.reaction_api import router_for
from runtime.reaction_live import LiveListener
from runtime.reaction_spec import BODY_LIMIT, DEFAULT_INTENT
from runtime.rig import FACE
from runtime.turn_continuity import TurnContinuity


def packet(ms, stage):
    frame = BioFrame(timestamp_ms=ms)
    frame.clock.stage = stage
    return frame


class PauseTests(unittest.TestCase):
    def setUp(self):
        self.turn = TurnContinuity("one")
        speech = packet(0, "speaking")
        speech.l2_face = [0.45] * len(FACE)
        self.turn.commit(self.turn.compose(speech, "a"))

    def test_hold_expires_and_keeps_articulation_free(self):
        amounts = []
        for age in (600, 2000, 4000, 5000):
            blank = packet(age, "listening")
            result = self.turn.compose(blank, "a")
            self.assertEqual(blank.l2_face, [0.0] * len(FACE))
            for action in (
                "jawOpen",
                "mouthClose",
                "mouthPucker",
                "eyeBlinkRight",
                "eyeWideLeft",
            ):
                self.assertEqual(result.l2_face[FACE.index(action)], 0.0)
            self.assertEqual(result.l3_organs, blank.l3_organs)
            amounts.append(result.l2_face[FACE.index("browInnerUp")])
        self.assertEqual(amounts[-1], 0.0)
        self.assertTrue(np.all(np.diff(amounts) < 0))

    def test_contact_and_ongoing_motion_win(self):
        f = packet(800, "post_speech")
        f.l3_organs.bilabial_seal = 1.0
        f.l2_face[FACE.index("cheekSquintLeft")] = 0.72
        result = self.turn.compose(f, "a")
        self.assertEqual(result.l2_face[FACE.index("mouthSmileRight")], 0.0)
        self.assertEqual(result.l2_face[FACE.index("cheekSquintLeft")], 0.72)

    def test_replacement_clears_floor_even_before_publication(self):
        f = packet(900, "listening")
        self.assertEqual(self.turn.compose(f, "b").l2_face, f.l2_face)
        self.assertIsNone(self.turn._speech_mean)


class SingleMicrophoneTests(unittest.TestCase):
    def test_a_pending_response_can_settle_without_restarting_a_gesture(self):
        cue = appraisal("我最近有点迷茫。", contextual=True)

        def run(waiting):
            listener = LiveListener("small-timing", 23, DEFAULT_INTENT, "cue", dialogue=True)
            listener.confirm_recognized(cue)
            frames = listener.push(np.zeros(32000, "f"), awaiting_reply=waiting)
            at_two = listener._expression.copy()
            tail = listener.push(np.zeros(48000, "f"), awaiting_reply=waiting)
            return frames + tail, at_two

        plain, plain_at_two = run(False)
        held, held_at_two = run(True)
        a, b = (np.asarray([f.l2_face for f in stream]) for stream in (plain, held))
        self.assertGreater(held_at_two.max(), plain_at_two.max())
        np.testing.assert_array_equal(a[:69], b[:69])
        for name in ("mouthFrownLeft", "browInnerUp"):
            self.assertGreater(b[119, FACE.index(name)] - a[119, FACE.index(name)], .01)
        for name in ("eyeWideLeft", "eyeBlinkRight", "jawOpen", "mouthPucker", "mouthClose"):
            np.testing.assert_array_equal(a[:, FACE.index(name)], b[:, FACE.index(name)])
        np.testing.assert_allclose(a[-1], b[-1], atol=.0001)
        for x, y in zip(plain, held):
            self.assertEqual(x.l1_body, y.l1_body)
            self.assertEqual(x.l3_organs, y.l3_organs)

    def test_a_fresh_turn_cancels_the_extended_release(self):
        listener = LiveListener("small-timing", 23, DEFAULT_INTENT, "cue", dialogue=True)
        listener.confirm_recognized(appraisal("我有点迷茫。", contextual=True))
        listener.push(np.zeros(24000, "f"), awaiting_reply=True)
        old = listener._expression.max()
        listener.push(np.zeros(8000, "f"), awaiting_reply=False)
        self.assertLess(listener._expression.max(), .16 * old)
        listener.confirm_recognized(appraisal("我已经好多了。", contextual=True))
        frames = listener.push(np.zeros(16000, "f"), awaiting_reply=True)
        self.assertLess(frames[-1].l2_face[FACE.index("mouthFrownLeft")], .005)

    def test_silence_and_non_speech(self):
        for wave in (
            np.zeros(64000, "f"),
            np.random.default_rng(11).normal(0, 0.02, 64000).astype("f"),
        ):
            listener = LiveListener(
                "small-timing", 23, DEFAULT_INTENT, "audio", responsive=True
            )
            listener.push(wave)
            self.assertEqual(listener.motion.count, 0)
        old = LiveListener("small-timing", 23, DEFAULT_INTENT, "original")
        self.assertIsNone(old.motion)

    def test_sound_alone_and_stale_cue_cannot_move_the_body(self):
        lib = MonoMotion(41)
        voice = np.ones(67)
        for i in range(300):
            lib.observe(voice, True, 2 * i)
        self.assertEqual(lib.count, 0)
        lib.observe(voice, True, 600, confirmed=True)
        self.assertEqual(lib.count, 1)
        for i in range(301, 320):
            lib.observe(voice, True, 2 * i, confirmed=True)
        self.assertEqual(lib.count, 1)
        for i in range(320, 490):
            lib.observe(voice, False, 2 * i)
        lib.observe(voice, False, 980, confirmed=True)
        self.assertEqual(lib.count, 1)

    def test_levels_and_return(self):
        lib = MonoMotion(41)
        clips = lib.motions * BODY_LIMIT
        self.assertGreater(len(clips), 1)
        self.assertTrue(np.isfinite(clips).all())
        self.assertLess(np.max(abs(clips[:, [0, -1]])), 1e-7)
        self.assertLessEqual(
            np.degrees(
                np.linalg.norm(clips[:, :, :3] + clips[:, :, 3:6], axis=-1)
            ).max(),
            2.401,
        )
        self.assertLessEqual(np.degrees(abs(clips[:, :, 6:])).max(), 0.861)
        lib.begin, lib.selected = 2, 0
        b = np.zeros(21)
        self.assertTrue(np.allclose(lib.mix(3, b), lib.mix(4, b) / 2))
        self.assertTrue(np.array_equal(lib.mix(72, b), b))

    def test_commits_independent_of_chunking(self):
        x = np.repeat(
            np.array([0, 0.1, 0, 0.2, 0], "f"), [251, 12593, 8121, 9600, 4967]
        )

        def chunks(size):
            s = SpeechSegments()
            return [
                (t, pcm.tobytes())
                for k in range(0, len(x), size)
                for t, pcm in s.push(x[k : k + size])
            ]

        self.assertEqual(len(chunks(320)), 2)
        self.assertEqual(chunks(123), chunks(1600))
        self.assertEqual(chunks(len(x)), chunks(320))

    def test_no_unheard_suffix_or_indefinite_memory(self):
        s = SpeechSegments()
        self.assertEqual(list(s.push(np.ones(16000, "f"))), [])
        self.assertEqual(list(s.push(np.zeros(12 * 320, "f"))), [])
        self.assertEqual(next(s.push(np.zeros(320, "f")))[0], 16000 + 13 * 320)
        emitted = list(s.push(np.ones(240000, "f")))
        self.assertTrue(all(len(x) <= 80000 for _, x in emitted))
        self.assertEqual(len(emitted), 3)

    def test_cautious_semantics(self):
        for neutral in (
            "如果我很开心",
            "我不开心",
            "听说她生气了",
            "我没有找到",
            "窗外有一棵树",
        ):
            self.assertIsNone(appraisal(neutral))
        for text, label in (
            ("我松了口气", "欣慰"),
            ("稍等一下", "留意"),
            ("真让人难过", "关切"),
            ("现在可以吗", "询问"),
        ):
            event = appraisal(text)
            self.assertEqual(event[0], label)
            self.assertEqual(event[-1].shape, (14,))


class LocalSpeechTests(unittest.TestCase):
    def setUp(self):
        self.bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        self.app = FastAPI()
        self.app.include_router(router_for(self.bc))

    def test_opt_in_loading_and_cross_origin_rejection(self):
        path = "/api/reactions/listen/prepare"
        with (
            patch("runtime.reaction_api.prepare_decoder") as load,
            TestClient(self.app) as client,
        ):
            client.get("/api/reactions")
            self.assertEqual(
                client.post(
                    path, headers={"Origin": "http://unrelated.test"}
                ).status_code,
                403,
            )
            load.assert_not_called()
            self.assertEqual(client.post(path).json(), {"ready": True})
            load.assert_called_once()
            load.side_effect = FileNotFoundError("decoder")
            self.assertEqual(client.post(path).status_code, 503)

    def test_response_timestamp_and_no_transcript_in_ack(self):
        path = "/api/reactions/listen?responsive=true&performance_session=local"
        with (
            patch("runtime.reaction_api.prepare_decoder"),
            patch("runtime.reaction_api.recognize", return_value="我很开心。"),
            TestClient(self.app) as client,
            client.websocket_connect(path) as ws,
        ):
            self.assertEqual(ws.receive_json()["rate"], 16000)
            pcm = np.r_[np.full(6400, 1800), np.zeros(12800)].astype("<i2")
            for block in pcm.reshape(-1, 800):
                ws.send_bytes(block.tobytes())
            ws.send_json({"type": "partner_cue", "arousal": 0.3, "valence": 0.2})
            response = ws.receive_json()
            self.assertEqual(response["label"], "欣慰")
            self.assertNotIn("text", response)
            self.assertEqual(response["source"], "local_asr")
            self.assertGreaterEqual(
                response["received_sample"], response["segment_end"]
            )
            self.assertGreaterEqual(
                response["first_hop"] * 16000, 30 * response["received_sample"]
            )
            self.assertEqual(ws.receive_json()["type"], "cue_queued")

    def test_manual_direction_overrides_the_same_segment(self):
        path = "/api/reactions/listen?responsive=true&performance_session=local"
        with (
            patch("runtime.reaction_api.prepare_decoder"),
            patch("runtime.reaction_api.recognize") as rec,
            TestClient(self.app) as client,
            client.websocket_connect(path) as ws,
        ):
            ws.receive_json()
            cue = {
                "type": "partner_cue",
                "arousal": 0.3,
                "valence": 0.2,
                "duration_ms": 2400,
            }
            ws.send_json(cue)
            self.assertEqual(ws.receive_json()["type"], "cue_queued")
            pcm = np.r_[np.full(6400, 1800), np.zeros(12800)].astype("<i2")
            for block in pcm.reshape(-1, 800):
                ws.send_bytes(block.tobytes())
            ws.send_json(cue)
            self.assertEqual(ws.receive_json()["type"], "cue_queued")
            rec.assert_not_called()
