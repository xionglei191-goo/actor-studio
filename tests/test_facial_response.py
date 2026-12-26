"""Regression tests for the two output clocks, soft tissue and turn history."""

import unittest

import numpy as np

from runtime.bioframe import BioFrame
from runtime.facial_response import PREVIEW, FacialStream, Response, response_profiles
from runtime.rig import FACE
from runtime.turn_continuity import TurnContinuity
from training.fit_facial_response import fit

SMILE = FACE.index("mouthSmileLeft")
CHEEK = FACE.index("cheekSquintLeft")
LID = FACE.index("eyeSquintLeft")
BROW = FACE.index("browInnerUp")
BLINK = FACE.index("eyeBlinkLeft")


class MuscleTests(unittest.TestCase):
    def test_release_can_begin_in_previous_packet_at_either_rate(self):
        stream = FacialStream("generic", True)
        n = 26
        f = np.zeros((n, len(FACE)), "f")
        f[:12, [SMILE, SMILE + 1]] = 1.0
        f[14:, [SMILE, SMILE + 1]] = 0.22
        data = {
            "motion": f.copy(),
            "native": np.repeat(f[:, None], 2, axis=1),
            "affect": np.ones((n, 14)),
            "seal": np.arange(n),
            "breaths": list(range(n)),
            "attention": None,
        }
        first = stream.push({k: None if v is None else v[:12] for k, v in data.items()})
        self.assertEqual(len(first["motion"]), 12 - PREVIEW)
        second = stream.push({k: None if v is None else v[12:] for k, v in data.items()})
        third = stream.push({}, final=True)
        packets = [first, second, third]
        self.assertFalse(stream.tail)
        self.assertFalse(stream.push({}, final=True))
        for k in ("seal", "breaths"):
            np.testing.assert_array_equal(np.concatenate([p[k] for p in packets]), np.arange(n))
        for k, rate in (("motion", 1), ("native", 2)):
            out = np.concatenate([p[k] for p in packets]).reshape(-1, len(FACE))
            pull = out[:, SMILE]
            self.assertTrue(np.all(pull[12 * rate : 14 * rate] == 0))
            self.assertLess(pull[12 * rate - 1], pull[11 * rate - 1])
            self.assertGreater(out[12 * rate, CHEEK], 0.0)
            self.assertGreater(out[12 * rate, LID], 0.0)
            self.assertLessEqual(-np.diff(pull).min(), 4.2 / (30 * rate) + 1e-6)
            self.assertLessEqual(np.diff(pull).max(), 2.8 / (30 * rate) + 1e-6)
            self.assertLessEqual(pull.max(), 0.420001)

    def test_chunk_invariance_and_exact_protection(self):
        n = 40
        rng = np.random.default_rng(72)
        a = rng.random((n, 14), dtype=np.float32)
        motion = rng.random((n, 219), dtype=np.float32)
        native = rng.random((n, 2, len(FACE)), dtype=np.float32)

        def run(sizes):
            stream = FacialStream("beat-01", True)
            out = []
            pos = 0
            for length in sizes:
                sl = slice(pos, pos + length)
                p = stream.push(
                    {"affect": a[sl], "motion": motion[sl].copy(), "native": native[sl].copy()}
                )
                if p:
                    out.append(p)
                pos += length
            out.append(stream.push({}, True))
            return [np.concatenate([p[k] for p in out]) for k in ("motion", "native")]

        full = run([n])
        for sizes in ([1] * n, [9, 1, 3, 2, 12, 13]):
            for expected, observed in zip(full, run(sizes), strict=True):
                np.testing.assert_array_equal(expected, observed)
        for raw, processed in zip((motion, native), full, strict=True):
            fixed = [
                i
                for i in range(raw.shape[-1])
                if i not in (SMILE, SMILE + 1, CHEEK, CHEEK + 1, LID, LID + 1)
            ]
            np.testing.assert_array_equal(raw[..., fixed], processed[..., fixed])
            blink = raw[..., BLINK] >= 0.5
            np.testing.assert_array_equal(raw[..., LID][blink], processed[..., LID][blink])
            self.assertTrue((processed >= 0).all() and (processed <= 1).all())

    def test_nearly_seated_jaw_releases_the_pull_but_not_the_cheek(self):
        f = np.zeros((80, 51))
        f[:, [SMILE, SMILE + 1]] = 0.52
        jaw = FACE.index("jawOpen")
        f[:, jaw] = 0.10
        f[25:50, jaw] = 0.005
        original = f[:, jaw].copy()
        Response("generic", 2).apply(f, np.ones(40), 40)
        self.assertLess(f[27, SMILE], 0.24)
        self.assertGreater(f[67, SMILE], 0.35)
        self.assertLess(np.abs(np.diff(f[:, SMILE])).max(), 0.070001)
        np.testing.assert_array_equal(original, f[:, jaw])
        np.testing.assert_allclose(f[:, CHEEK], f[0, CHEEK])

    def test_personal_timing_and_stillness(self):
        output = []
        for key in response_profiles():
            f = np.zeros((140, 51))
            f[15:55, SMILE] = 0.31
            f[15:55, FACE.index("jawOpen")] = 0.10
            Response(key, 1).apply(f, np.full(140, 0.8), 140)
            self.assertEqual(f[:15].max(), 0.0)
            self.assertLess(f[-1].max(), 1.0e-7)
            output.append(f)
        self.assertGreater(np.ptp(np.array(output)[:, 45, CHEEK]), 0.01)
        self.assertGreater(np.ptp(np.array(output)[:, 18, SMILE]), 0.001)

    def test_validation_and_profile_lookup(self):
        from runtime.serve import _validate_affect_params, meta

        info = meta()
        self.assertTrue(info["face_dynamics"])
        self.assertEqual(info["response_profiles"], list(response_profiles()))
        for key in response_profiles():
            self.assertIsNone(_validate_affect_params({"response_profile": key}))
        for fake in (None, [], "../a", "unseen"):
            self.assertEqual(
                _validate_affect_params({"response_profile": fake}), "invalid response_profile"
            )
        self.assertEqual(_validate_affect_params({"face_dynamics": 1}), "invalid face_dynamics")
        self.assertIsNone(_validate_affect_params({"face_dynamics": False}))

    def test_whole_take_holdout_never_changes_the_fit(self):
        rows = [
            (k, str(i), np.array([0.18, 0.23, 0.20, 0.12, 0.01, 0.24]) + offset)
            for k, offset in (("p", 0.0), ("q", 0.07))
            for i in range(6)
        ]
        profiles, metrics = fit(rows)
        self.assertEqual([metrics[k] for k in ("fit", "development", "test")], [8, 2, 2])
        self.assertLess(metrics["scaled_mae"][1], metrics["scaled_mae"][0])
        for _, key, values in rows:
            if key == "5":
                values[:] = 0.45
        later, other = fit(rows)
        self.assertEqual(profiles, later)
        self.assertNotEqual(other["scaled_mae"], metrics["scaled_mae"])


def cue(ms, stage="speaking", level=0.0, mood=0.65):
    frame = BioFrame(timestamp_ms=ms)
    frame.clock.stage = stage
    frame.l0_affect.valence = mood
    for slot in (SMILE, BROW, CHEEK):
        frame.l2_face[slot] = level
    return frame


class CarryTests(unittest.TestCase):
    def setUp(self):
        self.turn = TurnContinuity("conversation")
        for ms in range(0, 401, 20):
            self.emit(cue(ms, level=0.23), "first")

    def emit(self, frame, source):
        out = self.turn.compose(frame, source)
        self.turn.commit(out, observed=frame)
        return out

    def test_carry_expires_by_muscle_and_session(self):
        still = cue(1220, "listening")
        out = self.emit(still, "listener")
        self.assertGreater(out.l2_face[CHEEK], out.l2_face[BROW])
        self.assertGreater(out.l2_face[BROW], out.l2_face[SMILE])
        self.assertGreater(out.l2_face[SMILE], 0.01)
        self.assertEqual(still.l2_face[SMILE], 0.0)
        self.assertEqual(TurnContinuity("other").compose(still, "listener").l2_face, still.l2_face)
        self.assertEqual(self.emit(cue(5410, "listening"), "listener").l2_face, still.l2_face)

    def test_contact_and_mood_take_priority(self):
        for slot in ("mouthRollLower", "mouthPucker", "mouthPressLeft"):
            f = cue(940, "pre_speech")
            f.l2_face[FACE.index(slot)] = 0.8
            self.assertEqual(self.turn.compose(f, "second").l2_face[SMILE], 0.0)
        f = cue(960)
        f.l3_organs.bilabial_seal = 0.99
        out = self.emit(f, "second")
        self.assertGreater(out.l2_face[CHEEK], 0.0)
        self.assertEqual(out.l2_face[SMILE], 0.0)
        self.assertEqual(out.l3_organs, f.l3_organs)
        sad = cue(980, mood=-0.75)
        self.assertEqual(self.emit(sad, "second").l2_face, sad.l2_face)
        self.assertEqual(self.emit(cue(1000), "second").l2_face, sad.l2_face)

    def test_unpublished_tail_and_residue_do_not_reinforce_future_turns(self):
        self.turn.compose(cue(420, level=1.0), "first")
        for ms in range(1020, 1461, 20):
            out = self.emit(cue(ms), "second")
            self.assertGreater(out.l2_face[CHEEK], 0.0)
            self.assertLess(out.l2_face[CHEEK], 0.15)
        self.assertEqual(self.emit(cue(2050), "third").l2_face[CHEEK], 0.0)

    def test_a_gap_is_not_evidence_of_a_sustained_pose(self):
        turn = TurnContinuity("interrupted")
        for ms in (0, 450):
            turn.commit(turn.compose(cue(ms, level=0.22), "first"))
        self.assertEqual(turn.compose(cue(910), "second").l2_face[CHEEK], 0.0)
