"""Visible turn changes are driven by publications, not by the queue head or the generator."""

import unittest
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation

from runtime.bioframe import BioFrame, validate_bioframe
from runtime.bioframe_stream import AudioPlayoutClock, BioFrameBroadcaster
from runtime.expressive_motion import limit_corners, sample_smile
from runtime.reaction_api import router_for, timing_available
from runtime.reaction_live import LiveListener
from runtime.reaction_spec import DEFAULT_INTENT
from runtime.rig import FACE
from runtime.turn_continuity import TurnContinuity, valid_session

WIDE = FACE.index("eyeWideLeft")
JAW = FACE.index("jawOpen")
SMILE = FACE.index("mouthSmileLeft")
PLAN = {"arousal": 0.2, "valence": 0.1, "restraint": 0.15, "affect": [0.0] * 14}
DT = 1 / 60


def pose(wide, seq=0, yaw=0.12):
    f = BioFrame(seq=seq, timestamp_ms=seq * DT * 1000)
    f.l2_face[WIDE] = wide
    f.l2_face[JAW] = 0.68
    f.l2_face[SMILE] = 0.42
    f.l3_organs.tongue.tongueDrop = 0.7
    f.l1_body["Head"] = Rotation.from_rotvec([0, yaw, 0]).as_quat().tolist()
    return f


def ticker():
    return BioFrameBroadcaster(fps=60, udp_enabled=False)


class TestTurnContinuity(unittest.TestCase):
    def test_scope(self):
        for key in (None, "a", "d-4A", "a" * 64):
            self.assertTrue(valid_session(key))
        for key in ([], 234, True, "", "-a", "b\n", "两句", "a/b", "a" * 65):
            self.assertFalse(valid_session(key))

    def test_actual_publication_and_both_exits(self):
        for reply in (True, False):
            for natural in (True, False):
                bc = ticker()
                bc.start_recording(
                    "r", [pose(0.51), pose(0.51, 1)], performance_session="one"
                )
                t = bc._recording[2] + 0.0001
                prev = bc.emit_tick(DT, t)
                end = bc.emit_tick(DT, t + DT)
                self.assertEqual(bc._turns.last.ms, end.timestamp_ms)
                if not natural or reply:
                    bc.stop_recording("r")
                if reply:
                    bc.start_utterance(
                        "start",
                        PLAN,
                        audio_playout=AudioPlayoutClock(),
                        performance_session="one",
                    )
                frames = [bc.emit_tick(DT, t + i * DT) for i in range(2, 33)]
                self.assertEqual(
                    frames[0].clock.stage, "pre_speech" if reply else "listening"
                )
                self.assertLess(abs(frames[0].l2_face[WIDE] - 0.51), 0.02)
                self.assertLess(
                    max(abs(np.diff([f.l2_face[WIDE] for f in [end, *frames]]))), 0.06
                )
                self.assertLess(frames[-1].l2_face[WIDE], 0.1)
                self.assertLess(frames[0].l2_face[JAW], 0.12)
                self.assertEqual(frames[0].l3_organs.tongue.tongueDrop, 0.0)
                self.assertEqual(prev.seq + 32, frames[-1].seq)
                self.assertIsNone(bc._turns.origin)
                validate_bioframe(frames[0].to_dict())

    def test_unseen_tail_does_not_seed_a_turn(self):
        def switch(tail):
            bc = ticker()
            bc.start_recording(
                "old",
                [pose(0.48), pose(0.5, 1), pose(tail, 2, tail)],
                performance_session="book",
            )
            start = bc._recording[2] + 0.0001
            for i in range(2):
                bc.emit_tick(DT, start + i * DT)
            bc.start_utterance("new", PLAN, performance_session="book")
            bc.interrupt("old")
            self.assertEqual(bc._utterance_id, "new")
            return [bc.emit_tick(DT, start + i * DT) for i in range(2, 18)]

        for a, b in zip(switch(0.0), switch(0.99), strict=True):
            np.testing.assert_allclose(a.l2_face, b.l2_face, atol=1e-6)
            np.testing.assert_allclose(a.l1_body["Head"], b.l1_body["Head"], atol=1e-6)

    def test_two_cancellations_and_late_input(self):
        bc = ticker()
        bc.open_listener("mic1", performance_session="one")
        t = bc._recording[2]
        with patch("runtime.bioframe_stream.time.perf_counter", return_value=t):
            bc.append_listener("mic1", [pose(0.51, i) for i in range(8)])
        self.assertIsNone(bc._turns.last)
        last = bc.emit_tick(DT, t + 3 * DT)
        self.assertGreater(last.l2_face[WIDE], 0.45)
        for i in range(2):
            uid = "voice" + str(i)
            bc.start_utterance(uid, PLAN, performance_session="one")
            bc.interrupt(uid)
            self.assertFalse(bc.append_listener("mic1", [pose(1.0)]))
            frame = bc.emit_tick(DT, t + (4 + i) * DT)
            self.assertLess(abs(frame.l2_face[WIDE] - last.l2_face[WIDE]), 0.05)
            self.assertEqual(frame.clock.stage, "listening")
            self.assertGreater(frame.seq, last.seq)
            last = frame
        bc.open_listener("mic2", performance_session="two")
        self.assertIsNone(bc._turns.last)
        bc.stop_recording("mic1")
        self.assertEqual(bc._recording[0], "mic2")
        self.assertLess(bc.emit_tick(DT, t + 6 * DT).l2_face[WIDE], 0.1)
        bc.start_utterance("legacy", PLAN)
        self.assertIsNone(bc._turns)

    def test_publication_failure_does_not_advance_history(self):
        bc = ticker()
        bc.start_recording("r", [pose(0.54)], performance_session="one")
        with (
            patch.object(bc, "publish_frame", side_effect=ValueError("bad frame")),
            self.assertRaises(ValueError),
        ):
            bc.emit_tick(DT, bc._recording[2])
        self.assertIsNone(bc._turns.last)

    def test_contact_and_quaternion_sign(self):
        t = TurnContinuity("single")
        a, b = pose(0.5), pose(0.5, 1)
        b.l1_body["Head"] = [-x for x in b.l1_body["Head"]]
        for f in (a, b):
            t.commit(t.compose(f, "old"))
        target = pose(0.0, 2, yaw=0.0)
        target.l3_organs.bilabial_seal = 1.0
        target.l2_face[SMILE] = 0.0
        result = t.compose(target, "new")
        self.assertEqual(result.l2_face[SMILE], 0.0)
        self.assertEqual(result.l2_face[JAW], target.l2_face[JAW])
        self.assertIs(result.l3_organs, target.l3_organs)
        self.assertAlmostEqual(
            Rotation.from_quat(result.l1_body["Head"]).magnitude(), 0.12, delta=0.002
        )


@unittest.skipUnless(timing_available(), "Optional listener model not installed")
class TestConfirmedCue(unittest.TestCase):
    def test_confirmation_never_rewrites_pending_audio_and_expires(self):
        live = LiveListener("small-timing", 41, DEFAULT_INTENT, "one")
        live.push(np.zeros(640, "f"))
        ack = live.confirm_partner(0.62, -0.8, 100)
        self.assertEqual(
            (ack["received_sample"], ack["first_hop"], ack["end_hop_exclusive"]),
            (640, 2, 5),
        )
        live.push(np.zeros(640, "f"))
        np.testing.assert_allclose(live.ctrl.appraisal.partner, DEFAULT_INTENT)
        live.push(np.zeros(640, "f"))
        np.testing.assert_allclose(live.ctrl.appraisal.partner[:2], [0.62, -0.8])
        live.push(np.zeros(1600, "f"))
        np.testing.assert_allclose(live.ctrl.appraisal.partner, DEFAULT_INTENT)

    def test_explicit_response_has_its_own_direction_and_leaves_speech_organs_alone(
        self,
    ):
        from runtime.phrase_intent import primary

        frames = []
        for index in (0, 4, None):
            live = LiveListener("small-timing", 41, DEFAULT_INTENT, "one")
            target = None if index is None else primary(index, 0.57).tolist()
            live.confirm_partner(0.65, 0.8, 500, target)
            frames.append(live.push(np.zeros(32000, "f")))
        warm, sad, passive = frames
        self.assertEqual(warm[0].l2_face, sad[0].l2_face)
        self.assertGreater(warm[27].l2_face[SMILE] - sad[27].l2_face[SMILE], 0.05)
        self.assertGreater(sad[27].l2_face[FACE.index("browInnerUp")], 0.05)
        self.assertLess(
            abs(warm[-1].l2_face[SMILE] - passive[-1].l2_face[SMILE]), 0.001
        )
        for a, b in zip(warm, sad, strict=True):
            self.assertEqual(a.l2_face[JAW], b.l2_face[JAW])
            self.assertEqual(a.l3_organs, b.l3_organs)
            self.assertEqual(a.l1_body, b.l1_body)

    def test_cue_scope_ack_and_rejection(self):
        bc = ticker()
        app = FastAPI()
        app.include_router(router_for(bc))
        data = {"type": "partner_cue", "arousal": 0.2, "valence": 0.56}
        path = "/api/reactions/listen"
        with TestClient(app) as client:
            with client.websocket_connect(path) as old:
                old.receive_json()
                old.send_json(data)
                self.assertEqual(old.receive()["code"], 1003)
            with client.websocket_connect(path + "?performance_session=test") as scoped:
                token = scoped.receive_json()["id"]
                scoped.send_bytes(bytes(640))
                scoped.send_json(data)
                ack = scoped.receive_json()
                self.assertEqual(ack["id"], token)
                self.assertEqual(ack["received_sample"], 320)
                self.assertEqual(ack["first_hop"], 1)
                scoped.send_json(dict(data, valence=1.5))
                self.assertEqual(scoped.receive()["code"], 1003)
            self.assertFalse(bc.append_listener(token, []))


class TestSmile(unittest.TestCase):
    @staticmethod
    def phon(n):
        return {
            k + "_stiffness": np.zeros(n)
            for k in ("bilabial", "labiodental", "rounding")
        }

    def test_veto_is_one_sided_and_original_opt_out(self):
        for mode in ("rounding", "bilabial", "labiodental"):
            phon = self.phon(2)
            phon[mode + "_stiffness"][:] = 1
            f = np.zeros((2, 51))
            f[:, SMILE] = [0.82, 0.02]
            old = f.copy()
            limit_corners(old, np.zeros(2), phon, np.full(2, 0.32), 1)
            limit_corners(f, np.zeros(2), phon, np.full(2, 0.32), 1, coordinated=True)
            self.assertEqual(old[0, SMILE], 0.82)
            self.assertAlmostEqual(f[0, SMILE], 0.374)
            self.assertEqual(f[1, SMILE], 0.02)

    def test_native_pairs_independent_of_chunking(self):
        base = np.random.default_rng(42).uniform(0, 0.4, (12, 51))
        seal = np.array([0.0, 0.0, 0.8, 0.0, 0.0, 0.0])
        base[2:4, SMILE] = 0.45
        base[4:6, SMILE] = 0.04
        a, b = base.copy(), base.copy()
        sample_smile(a, seal, self.phon(6), None)
        previous = None
        for i in range(6):
            previous = sample_smile(
                b[2 * i : 2 * i + 2], seal[i : i + 1], self.phon(1), previous
            )
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(a[4, SMILE], 0.04)
        unchanged = [
            i
            for i, name in enumerate(FACE)
            if not name.startswith(("eyeSquint", "cheekSquint", "mouthSmile"))
        ]
        np.testing.assert_array_equal(a[:, unchanged], base[:, unchanged])
