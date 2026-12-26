"""Speech timing, local lip deformation and tongue clearance at packet boundaries."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from runtime.features import AUDIO_DIM
from runtime.oral_detail import OralDetail
from runtime.phonetics import CENTER_POS, OFFSETS, PhoneticCoarticulator
from runtime.speech_alignment import SpeechAlignment


class ContactClockTests(unittest.TestCase):
    def test_unpunctuated_held_vowel_keeps_the_following_stop_out(self):
        # Acoustic features from the local synthetic story, 6 history frames,
        # 29 active/transition frames and 4 lookahead frames. No inserted pause.
        with np.load(Path(__file__).with_name("fixtures") / "held-vowel.npz") as f:
            audio = f["audio"]
        windows = audio[np.arange(6, 35)[:, None] + OFFSETS]
        for sizes in ([10, 10, 9], [10, 3, 3, 2, 11], [1] * 29):
            driver = PhoneticCoarticulator("刚才我把票根拍了张照片")
            clock = driver.timing = SpeechAlignment(driver.syllables, None)
            start, indices, seal = 0, [], []
            for n in sizes:
                if start == 10:
                    clock.anchors = {0: 4.25, 1: 9.65}
                    clock.indices, clock.centers = [0, 1], [4.25, 9.65]
                part = driver.step_windows(windows[start : start + n].reshape(n, -1))
                indices.extend(driver.last_syllable_indices)
                seal.extend(part["bilabial_stiffness"])
                start += n
            np.testing.assert_array_equal(indices[12:28], 1)
            self.assertLess(max(seal[12:28]), 0.2)
            self.assertEqual(indices[28], -1)
            self.assertIsNone(driver._frication_tail)

    def test_isolated_sentence_keeps_the_velar_release_out_of_the_next_stop(self):
        # Starting directly at this sentence changes recognition packet boundaries.
        with np.load(Path(__file__).with_name("fixtures") / "held-vowel.npz") as f:
            audio = f["phrase"]
        windows = audio[(np.arange(92)[:, None] + OFFSETS).clip(0, len(audio) - 1)]
        driver = PhoneticCoarticulator(
            "刚才我把票根拍了张照片，发给她了。等一下，她好像回我了。"
        )
        clock = driver.timing = SpeechAlignment(driver.syllables, None)
        observations = {
            24: [0.775, 0.955],
            44: [0.775, 1.015],
            63: [0.775, 1.015, 2.095, 2.335],
            82: [0.775, 1.015, 2.155, 2.395, 2.635, 2.815, 2.995],
        }
        start, seal = 0, []
        for end in [5, 15, 24, 34, 44, 53, 63, 72, 82, 92]:
            if start in observations:
                clock.centers = [t * 30 for t in observations[start]]
                clock.anchors = dict(enumerate(clock.centers))
                clock.indices = sorted(clock.anchors)
            result = driver.step_windows(windows[start:end].reshape(end - start, -1))
            seal.extend(result["bilabial_stiffness"])
            start = end
        self.assertLess(max(seal[38:44]), 0.2)  # 才
        self.assertLess(max(seal[64:69]), 0.35)  # 我
        self.assertGreater(max(seal[69:73]), 0.7)  # 把
        self.assertGreater(max(seal[75:78]), 0.7)  # 票
        self.assertLess(max(seal[82:89]), 0.3)  # 根
        self.assertGreater(max(seal[89:92]), 0.7)  # 拍

    def test_observed_next_syllable_and_boundary_release_the_vowel(self):
        driver = PhoneticCoarticulator("下班")
        clock = driver.timing = SpeechAlignment(driver.syllables, None)
        clock.anchors = {0: 3.0}
        x = np.zeros((len(OFFSETS), AUDIO_DIM), dtype="f")
        x[:, :64] = np.linspace(-1, 1, 64)
        x[:, 64] = 0.6
        x[CENTER_POS:, 66] = 0.91
        for condition in ("observation", "flux", "timeout"):
            driver._hold_vowel(x, 5, 0, 0.0)
            self.assertEqual(driver._frication_tail, (0, 5))
            if condition == "observation":
                clock.anchors[1] = 12.0
            driver._hold_vowel(
                x, 27 if condition == "timeout" else 8, 0, float(condition == "flux")
            )
            self.assertIsNone(driver._frication_tail)
            clock.anchors.pop(1, None)

    def test_two_plosives_cannot_share_one_dip(self):
        driver = PhoneticCoarticulator("把票")
        driver.phase = 0.7
        driver.stop_anchor = (0, 8)
        x = np.zeros((len(OFFSETS), AUDIO_DIM), dtype="f")
        x[:, 64] = 0.5
        x[CENTER_POS, 64] = -0.4
        self.assertEqual(driver._stop_contact(x, 8, 0), 1.0)
        self.assertEqual(driver._stop_contact(x, 9, 0), 0.84)
        self.assertEqual(driver.stop_anchor, (0, 8))
        self.assertEqual(driver._stop_contact(x, 14, 0), 1.0)
        self.assertEqual(driver.stop_anchor, (1, 14))


class OralDetailTests(unittest.TestCase):
    def setUp(self):
        self.n = 26
        self.windows = (
            np.random.default_rng(127)
            .normal(size=(self.n, len(OFFSETS), AUDIO_DIM))
            .astype("f")
        )
        self.face = np.zeros((self.n, 51), dtype="f")
        self.face[:, [24, 33, 34, 39, 41]] = [0.42, 0.21, 0.17, 0.08, 0.08]
        self.tongue = np.tile(
            np.array([0.03, 0.07, 0.14, 0.22], dtype="f"), (self.n, 1)
        )
        self.phon = {
            "speech_gate": np.ones(self.n, "f"),
            "bilabial_stiffness": np.zeros(self.n, "f"),
            "labiodental_stiffness": np.zeros(self.n, "f"),
            "rounding_stiffness": np.zeros(self.n, "f"),
        }
        self.apical = np.zeros(self.n, "f")
        self.height = np.full(self.n, -3.2, "f")

    def drive(self, sizes):
        detail = OralDetail()
        face, tongue = self.face.copy(), self.tongue.copy()
        lateral = np.zeros(self.n, "f")
        start = 0
        for n in sizes:
            s = slice(start, start + n)
            detail.apply(
                face[s],
                self.windows[s].reshape(n, -1),
                {k: v[s] for k, v in self.phon.items()},
                tongue[s],
                self.apical[s],
                lateral[s],
                self.height[s] if self.height is not None else None,
            )
            start += n
        return face, tongue, lateral

    def test_same_acoustics_are_packet_invariant_and_do_not_move_the_jaw(self):
        whole = self.drive([self.n])
        for a, b in zip(whole, self.drive([2, 8, 1, 5, 10]), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-6)
        face, tongue, lateral = whole
        self.assertGreater(np.ptp(face[:, 33]), 0.01)
        np.testing.assert_allclose(face[:, 33] - face[:, 34], 0.04, atol=1e-6)
        untouched = sorted(set(range(51)) - {33, 34, 39, 41})
        np.testing.assert_array_equal(face[:, untouched], self.face[:, untouched])
        self.assertGreater(tongue[:, 2].max(), self.tongue[:, 2].max())
        self.assertTrue(np.all(tongue[:, 3] <= self.tongue[:, 3]))
        self.assertGreater(lateral.max(), 0)
        self.assertTrue(np.all((face >= 0) & (face <= 1)))

    def test_contact_overrides_residual_state_and_absent_audio_is_inert(self):
        self.phon["bilabial_stiffness"][3:6] = 1
        self.phon["labiodental_stiffness"][6:9] = 1
        self.phon["speech_gate"][9:12] = 0
        self.windows[12:16] = 0
        self.phon["rounding_stiffness"][16:21] = 1
        self.apical[21:] = 1
        face, tongue, lateral = self.drive([3, 23])
        np.testing.assert_array_equal(face[3:21], self.face[3:21])
        for s in [slice(3, 16), slice(21, None)]:
            np.testing.assert_array_equal(tongue[s], self.tongue[s])
            np.testing.assert_array_equal(lateral[s], 0)
        self.height = None
        np.testing.assert_array_equal(self.drive([self.n])[1], self.tongue)

    def test_forward_motion_yields_to_seals_and_rounded_vowels(self):
        from runtime.articulation import JawRefiner

        driver = JawRefiner("刚才")
        driver.oral_detail = OralDetail()
        driver.projection_targets = np.zeros((self.n, 4))
        driver.oral_detail.lower_forward = np.full(self.n, 0.09)
        seal = np.zeros(self.n)
        seal[0] = 1.0
        driver.projection_targets[1, 2] = 0.7
        base = np.zeros((self.n, 2), "f")
        limit = driver.lip_projection.model["max_control"]
        base[2, 1] = limit - 0.01
        with patch.object(driver.lip_projection, "corrections", return_value=base):
            out = driver.lip_offsets(self.face, seal)
        np.testing.assert_array_equal(out[:, 0], 0)
        np.testing.assert_array_equal(out[:2, 1], 0)
        self.assertAlmostEqual(out[2, 1], float(limit))
        np.testing.assert_allclose(out[3:, 1], 0.09)

    def test_missing_lower_model_does_not_break_classic_mode(self):
        from runtime import serve

        with patch.object(serve, "LOWER_PROFILE", Path("missing-calibration.npz")):
            self.assertIsNone(serve._validate_affect_params({}))
            self.assertEqual(
                serve._validate_affect_params({"expression_profile": "continuous"}),
                "invalid expression_profile",
            )
