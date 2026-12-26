"""Pause recovery on the live, partially observed Mandarin clock."""

import unittest
from pathlib import Path

import numpy as np

from runtime.articulation import JawRefiner
from runtime.phonetics import CENTER_POS, OFFSETS, ORAL_INDEX, PhoneticCoarticulator
from runtime.speech_alignment import SpeechAlignment


def driver_for(text, marks, cursor):
    driver = PhoneticCoarticulator(text)
    clock = driver.timing = SpeechAlignment(driver.syllables, None)
    clock.anchors = marks
    clock.indices = sorted(marks)
    clock.centers = [marks[i] for i in clock.indices]
    driver.started = True
    driver.silence_run = 10
    driver.syl_idx = cursor
    return driver


def signal(length, level, voice):
    x = np.zeros((length, len(OFFSETS), 67), dtype="f")
    x[:, :, 64] = level
    x[:, :, 66] = voice
    return x


class SpeechRestartTests(unittest.TestCase):
    @staticmethod
    def _quiet_stop(text, blocks=(4,), *, center=2., voice=.8, phase=.16, paused=False):
        # A silent stop and the first voiced frame at the last lookahead tap.
        p = driver_for(text, {0: center} if center is not None else {}, 0)
        p.silence_run, p.in_pause, p.phase = (5 if paused else 0), paused, phase
        x = signal(4, -1.7, .1)
        for i, window in enumerate(x):
            window[CENTER_POS + 4 - i:, 64] = .92
            window[CENTER_POS + 4 - i:, 66] = voice
        pairs = []
        for n in blocks:
            start = p.frame_offset
            step = p.step_windows(x[start:start+n])
            pairs.extend(zip(p.last_syllable_indices, step['bilabial_stiffness']))
        return np.array(pairs)

    def test_quiet_bilabial_does_not_split_before_a_voiced_release(self):
        for text in ("包子", "跑步"):
            full = self._quiet_stop(text)
            # The first acoustic frame still counts as silence to the
            # expression, listener and body clocks.
            np.testing.assert_array_equal(full[:, 0], (-1, 0, 0, 0))
            self.assertGreater(full[:, 1].min(), .5)
            for cut in range(1, len(full)):
                np.testing.assert_array_equal(full, self._quiet_stop(text, (cut, 4-cut)))

    def test_extra_lookahead_cannot_start_speech_or_fill_a_real_pause(self):
        for text in ("发卡", "回去", "才好", "妈妈"):
            np.testing.assert_array_equal(self._quiet_stop(text)[0], (-1, 0))
        for override in (dict(center=None), dict(center=12), dict(phase=.8),
                         dict(voice=.1), dict(paused=True)):
            np.testing.assert_array_equal(self._quiet_stop("包子", **override)[0], (-1, 0))

    def test_confirmed_f_keeps_the_tongue_on_the_first_word_until_release(self):
        with np.load(Path(__file__).with_name("fixtures") / "labiodental-transitions.npz") as src:
            audio = src["pause"]
        centers = np.arange(CENTER_POS, len(audio) - OFFSETS[-1])
        x = audio[centers[:, None] + OFFSETS]

        def motion(sizes):
            p = driver_for("照片，发给她了", {1: -27.15, 2: 3.45}, 5)
            p.stop_anchor = (5, -2)
            rows = []
            for n in sizes:
                start = p.frame_offset
                h = p.step_windows(x[start : start + n])
                rows.append(np.column_stack((
                    p.last_syllable_indices, p.last_syllable_phases,
                    h["labiodental_stiffness"], h["bilabial_stiffness"],
                    h["tongue4"], h["oral_target"],
                )))
            self.assertIsNone(p.stop_anchor)
            return np.concatenate(rows)

        whole = motion([len(x)])
        np.testing.assert_array_equal(whole, motion([1] * len(x)))
        np.testing.assert_array_equal(whole, motion([7, 4, 3, len(x) - 14]))
        self.assertTrue((whole[6:15, 0] == 2).all())
        self.assertEqual(whole[15, 0], 3)
        self.assertLess(whole[6:11, 1].max(), .25)
        self.assertGreater(whole[12, 1], .55)
        self.assertGreater(whole[6:10, 2].min(), .55)
        self.assertLess(whole[11:, 2].max(), .08)
        self.assertLess(whole[:, 3].max(), .35)
        self.assertLess(whole[6:15, 4].max(), .25)

    def test_breath_retains_acoustic_motion_without_spelling_out_the_next_clause(self):
        p = driver_for("来了。倒是散场", {1: -15.}, 5)
        p.prev_tongue[0] = .4
        air = signal(12, -.23, .26)
        air[:, :, 64] += np.linspace(0., .22, len(air))[:, None]
        h = p.step_windows(air)
        self.assertTrue((p.last_syllable_indices == -1).all())
        self.assertGreater(np.ptp(h["speech_gate"]), .02)
        self.assertGreater(h["speech_gate"].min(), 0.)
        self.assertFalse(h["apical_window"].any())
        self.assertFalse(h["bilabial_stiffness"].any())
        self.assertLess(h["tongue4"][-1, 0], .02)
        p.step_windows(signal(2, .5, .83))
        self.assertEqual(p.last_syllable_indices[0], 2)
        self.assertFalse(p.in_pause)

    def test_breath_covers_lower_teeth_without_closing_the_jaw(self):
        p = driver_for("我的。哎，这件事", {1: -15.}, 3)
        air = signal(8, -.2, .28)
        h = p.step_windows(air)
        self.assertGreater(h["breath"].min(), .95)
        baseline = np.full_like(h["oral_target"], .12)

        def refine(track):
            driver = JawRefiner(p.text)
            result, _ = driver._refine_oral(air.reshape(len(air), -1), baseline, track)
            return result

        plain = refine({**h, "breath": np.zeros_like(h["breath"])})
        moved = refine(h)
        for name in ("mouthLowerDownLeft", "mouthLowerDownRight"):
            i = ORAL_INDEX[name]
            self.assertTrue((moved[:, i] < plain[:, i]).all())
        for name in ("jawOpen", "mouthShrugLower"):
            i = ORAL_INDEX[name]
            self.assertTrue((moved[:, i] > plain[:, i]).all())
        i = ORAL_INDEX["mouthClose"]
        np.testing.assert_array_equal(moved[:, i], plain[:, i])
        self.assertFalse(p.step_windows(signal(4, .6, .83))["breath"].any())

    def test_no_unbounded_wait_for_soft_voices(self):
        p = driver_for("来了。那天", {1: -14.}, 3)
        p.step_windows(signal(30, -.28, .29))
        self.assertTrue((p.last_syllable_indices >= 0).any())

    def test_voiced_and_hissing_restarts_do_not_wait_for_more_energy(self):
        for voice, hiss in [(.73, 0.), (.12, .45)]:
            p = driver_for("发现，伞上", {1: -15.}, 3)
            x = signal(1, -.4, voice)
            x[:, :, 48:64] = hiss
            p.step_windows(x)
            self.assertEqual(p.last_syllable_indices[0], 2)

    def test_unconfirmed_gap_does_not_rewind_the_text(self):
        p = driver_for("今天我们就出发", {1: -13.}, 4)
        self.assertIsNone(p.timing.restart_index(0, 10, 4, p.pause_after))
        p.step_windows(signal(1, .6, .8))
        self.assertEqual(p.last_syllable_indices[0], 4)
        for marks in [{}, {1: -80.}, {1: -14., 2: 45.}, {1: -12., 2: -9.}]:
            q = driver_for("今天，我们就出发", marks, 4)
            self.assertIsNone(q.timing.restart_index(0, 10, 4, q.pause_after))

    def test_no_extrapolated_m_during_a_sustained_final_vowel(self):
        p = driver_for("以后，门口", {1: 0.}, 1)
        p.in_pause, p.silence_run, p.phase = False, 0, .56
        h = p.step_windows(signal(13, .74, .87))
        self.assertTrue((p.last_syllable_indices == 1).all())
        self.assertLess(h["bilabial_stiffness"].max(), .3)
        # The same written comma may actually be read without a break.
        p.timing.anchors[2] = 16.
        p.timing.indices.append(2)
        p.timing.centers.append(16.)
        p.step_windows(signal(5, .74, .87))
        self.assertIn(2, p.last_syllable_indices)
