import threading
import unittest

import numpy as np

from runtime.features import offline
from runtime.phonetics import OFFSETS, PhoneticCoarticulator
from runtime.speech_alignment import articulation_packets, opening_air


def samples(rate=24000):
    rng = np.random.default_rng(17)
    air = rng.standard_normal(round(.192*rate)).astype("f")
    air[1:] = .008 * (air[1:] + air[:-1])
    air[0] = 0.
    t = np.arange(round(.41 * rate)) / rate
    voice = (.07 * np.sin(2*np.pi*214*t)).astype("f")
    return np.r_[np.zeros(round(.07*rate), "f"), air, np.zeros(round(.42*rate), "f"), voice]


def track(samples, size, text="白天", rate=24000):
    cancelled = threading.Event()
    clock = PhoneticCoarticulator(text)
    parts = ((samples[i:i+size], rate) for i in range(0, len(samples), size))
    packets = list(articulation_packets(parts, cancelled, clock))
    audio = np.concatenate([x[3] for x in packets])
    windows = audio[(np.arange(len(audio))[:, None] + OFFSETS).clip(0, len(audio)-1)]
    result = clock.step_windows(windows)
    return clock, packets, result


class TestOpeningAir(unittest.TestCase):
    def test_nonlexical_air_does_not_spend_the_first_syllable(self):
        for rate in (16000, 24000, 44100):
            data = samples(rate)
            for size in (997, round(.32*rate), len(data)):
                with self.subTest(rate=rate, size=size):
                    clock, packets, h = track(data, size, rate=rate)
                    np.testing.assert_array_equal(np.concatenate([p[0] for p in packets]), data)
                    np.testing.assert_array_equal(np.concatenate([p[3] for p in packets]), offline(data, rate))
                    self.assertEqual([p[2] for p in packets], [False, False, False, True])
                    self.assertIn(clock.initial_air_frames, range(8, 11))
                    self.assertTrue((clock.last_syllable_indices[:16] == -1).all())
                    self.assertFalse(h["bilabial_stiffness"][:16].any())
                    self.assertFalse(h["tongue4"][:16].any())
                    self.assertGreater(h["breath"][:10].max(), .5)
                    self.assertGreater(h["bilabial_stiffness"][17:22].max(), .65)
                    self.assertEqual(clock.last_syllable_indices[20], 0)

    def test_air_is_not_a_labiodental_or_a_tongue_contact(self):
        for text in ("发给他", "拿好", "跑一步", "美好", "师生", "乌云"):
            p, _, h = track(samples(), 546, text=text)
            for slot in ("bilabial_stiffness", "labiodental_stiffness", "apical_window",
                         "rounding_stiffness", "oral_target"):
                self.assertFalse(h[slot][:p.initial_air_frames].any(), (slot, text))
            self.assertEqual(p.last_syllable_indices[20], 0)

    def test_preserve_a_quiet_contiguous_attack_a_voiced_word_and_sibilance(self):
        x = offline(samples(), 24000)[:19]
        self.assertGreater(opening_air(x), 0)
        for i in range(4):
            z = x.copy()
            if i == 0:
                z[:, 64] = -.25
            elif i == 1:
                z[4:6, 66] = .74
            elif i == 2:
                z[2:6, 48:64] = .75
            else:
                z[6, 64] = .85
            self.assertEqual(opening_air(z), 0)
        self.assertEqual(opening_air(x, final=True), 0)

    def test_fast_path_and_short_packets(self):
        def source():
            yield samples()[-7680:], 24000
            self.fail("normal voiced PCM must be published before requesting another packet")

        clock = PhoneticCoarticulator("爸爸")
        it = articulation_packets(source(), threading.Event(), clock)
        self.assertEqual(len(next(it)[0]), 7680)
        for size in (5, 500, 7680, 8401, 14999):
            clip = samples()[:size]
            clock, packets, _ = track(clip, 317)
            self.assertEqual(clock.initial_air_frames, 0)
            np.testing.assert_array_equal(np.concatenate([p[0] for p in packets]), clip)

    def test_cancellation_suppresses_queued_audio(self):
        cancelled = threading.Event()
        def source():
            yield samples()[:7680], 24000
            cancelled.set()
            yield samples()[7680:15360], 24000

        clock = PhoneticCoarticulator("包好")
        self.assertEqual(list(articulation_packets(source(), cancelled, clock)), [])

    def test_split_window_processing_after_confirmation(self):
        clock, packets, baseline = track(samples(), 555)
        again = PhoneticCoarticulator("白天")
        again.initial_air_frames = clock.initial_air_frames
        x = np.concatenate([p[3] for p in packets])
        windows = x[(np.arange(len(x))[:, None] + OFFSETS).clip(0, len(x)-1)]
        pieces = [again.step_windows(part) for part in np.split(windows, (1, 4, 8, 9, 17, 21))]
        for key in baseline:
            np.testing.assert_array_equal(np.concatenate([row[key] for row in pieces]), baseline[key])
