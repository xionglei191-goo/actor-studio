"""Lip-to-incisor timing and release on the streaming audio clock."""

import unittest
from pathlib import Path

import numpy as np

from runtime.articulation import JawRefiner
from runtime.labiodental import LabiodentalRelease, labiodental_cues
from runtime.phonetics import CENTER_POS, OFFSETS, PhoneticCoarticulator
from runtime.rig import FACE
from runtime.speech_alignment import SpeechAlignment


def windows(key):
    # Mel, energy and pitch features of two synthetic utterance excerpts.
    with np.load(
        Path(__file__).with_name("fixtures") / "labiodental-transitions.npz"
    ) as src:
        audio = src[key]
    centers = np.arange(CENTER_POS, len(audio) - OFFSETS[-1])
    return audio[centers[:, None] + OFFSETS]


def observe(clock, anchors):
    clock.anchors = anchors
    clock.indices = sorted(anchors)
    clock.centers = [anchors[index] for index in clock.indices]


class LabiodentalTests(unittest.TestCase):
    def test_early_prediction_does_not_double_the_contact(self):
        # Recognition arrives after the first nine frames of 口才发现.
        x = windows("mid")
        before, after = x[:9], x[9:]
        support, cue = labiodental_cues(before, CENTER_POS, 0, (2,), {0: 0.25})
        self.assertFalse(support[6:8].any())
        self.assertFalse(cue.any())
        marks = {0: 0.25, 1: 10.45, 2: 15.85, 3: 19.45}
        _, cue = labiodental_cues(after, CENTER_POS, 9, (2,), marks)
        self.assertEqual(int(cue.argmax()) + 9, 14)
        self.assertGreater(cue.max(), 0.88)
        self.assertLess(cue[7:].max(), 0.05)

    def test_word_cursor_recovery_and_chunk_equivalence(self):
        x = windows("pause")

        def run(sizes):
            driver = PhoneticCoarticulator("照片，发给她了")
            clock = driver.timing = SpeechAlignment(driver.syllables, None)
            observe(clock, {1: -27.15, 2: 3.45})
            # The fast estimate has already reached the end of the clause.
            driver.syl_idx = 5
            rows = []
            for n in sizes:
                start = driver.frame_offset
                segment = driver.step_windows(x[start : start + n])
                rows.append(segment["labiodental_stiffness"])
                self.assertLess(segment["bilabial_stiffness"].max(), 0.35)
            return np.concatenate(rows)

        full = run([len(x)])
        np.testing.assert_array_equal(full, run([1] * len(x)))
        np.testing.assert_array_equal(full, run([4, 7, len(x) - 11]))
        self.assertGreater(full[5:10].min(), 0.55)
        self.assertGreater(np.ptp(full[5:10]), 0.015)
        self.assertLess(full[11:].max(), 0.08)

    def test_no_noise_trigger_without_a_matching_initial(self):
        x = windows("pause")
        for indices, anchors in [((), {0: 3.45}), ((0,), {}), ((0,), {0: 39})]:
            _, cue = labiodental_cues(x, CENTER_POS, 0, indices, anchors)
            self.assertFalse(cue.any())

    def test_unconfirmed_energy_dip_prepares_without_a_full_catch(self):
        x = windows("mid").copy()
        x[:, :, 64] = 0.9
        x[:, :, 66] = 0.84
        x[:, CENTER_POS, 64] = 0.43
        x[:, CENTER_POS, 32:64] = -0.45
        support, effort = labiodental_cues(x, CENTER_POS, 0, (2,), {0: 0.25})
        self.assertGreater(support.min(), 0.0)
        self.assertLess((0.88 * support).max(), 0.35)
        self.assertFalse(effort.any())

    def test_no_fake_friction_from_zero_mels(self):
        x = np.zeros_like(windows("mid"))
        support, cue = labiodental_cues(x, CENTER_POS, 0, (0,), {0: 9})
        self.assertTrue(np.all(support == 1.0))
        self.assertFalse(cue.any())

    def test_one_catch_per_anchor_even_across_chunks_and_adjacent_initials(self):
        clock = LabiodentalRelease()
        anchors = {0: 3.0, 1: 8.0}
        first = np.array([0.0, 0.65, 0.9, 0.1], "f")
        second = np.array([0.68, 0.0, 0.71, 0.84], "f")
        clock.apply(first, 0, (0, 1), anchors)
        clock.apply(second, 4, (0, 1), anchors)
        self.assertEqual(second[0], 0)
        self.assertGreater(second[2], 0.65)
        self.assertGreater(second[3], 0.8)

    def test_following_sibilant_cannot_restart_a_finished_initial(self):
        x = windows("mid")
        _, cue = labiodental_cues(x, CENTER_POS, 0, (0,), {0: 15.85})
        self.assertTrue(cue[14] > 0.8)
        self.assertFalse(cue[17:].any())

    def test_no_airflow_in_a_constant_vowel_or_silence(self):
        x = windows("mid")
        for row in (x[17, CENTER_POS], windows("pause")[0, CENTER_POS]):
            _, cue = labiodental_cues(
                np.broadcast_to(row, x.shape), CENTER_POS, 0, (0,), {0: 8.0}
            )
            self.assertFalse(cue.any())

    def test_upper_lip_and_tongue_are_free_at_lower_lip_contact(self):
        x = windows("mid")
        refiner = JawRefiner("口才发现")
        driver = refiner.coarticulator
        clock = driver.timing = SpeechAlignment(driver.syllables, None)
        observe(clock, {0: 0.25, 1: 10.45, 2: 15.85, 3: 19.45})
        phon = driver.step_windows(x)
        i = int(np.argmax(phon["labiodental_stiffness"]))
        self.assertEqual(i, 14)
        face = np.full((len(x), len(FACE)), 0.08, dtype="f")
        audio = x.reshape(len(x), -1)
        oral, tongue = refiner._refine_oral(audio, face[:, 22:], phon)
        face[:, 22:] = oral
        self.assertGreater(face[i, FACE.index("mouthRollLower")], 0.50)
        self.assertGreater(face[i, FACE.index("mouthShrugLower")], 0.36)
        self.assertLess(face[i, FACE.index("mouthRollUpper")], 0.08)
        self.assertLess(face[i, FACE.index("mouthClose")], 0.1)
        self.assertGreater(
            face[i + 3, FACE.index("jawOpen")], face[i, FACE.index("jawOpen")]
        )
        self.assertLess(refiner._last_s_bi[i], 0.3)
        self.assertLess(tongue[i, 0], 0.35)
