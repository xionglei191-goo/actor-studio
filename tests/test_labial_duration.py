import unittest
from unittest.mock import patch

import numpy as np

from runtime.labial_duration import ContactDuration, ContactHistory
from runtime.labial_timing import LabialTiming, calibration


def coefficients():
    return dict(
        mean=np.zeros(111, "f"),
        scale=np.ones(111, "f"),
        w=np.zeros(111, "f"),
        bias=3.0,
        smean=np.zeros(115, "f"),
        sscale=np.ones(115, "f"),
        sw=np.zeros(115, "f"),
        sbias=3.0,
        onset=0.17,
        span=0.52,
        history=5,
        gain_limit=0.62,
        seed_threshold=0.67,
        power=2.1,
        carry_frames=3,
    )


class TestContactDuration(unittest.TestCase):
    def setUp(self):
        self.base = np.array([0.0, 0.3, 0.72, 0.98, 0.77, 0.2, 0.0, 0.0, 0.1, 0.1, 0.25, 0.2, 0.0], "f")
        rng = np.random.default_rng(11)
        self.inputs = (
            rng.normal(size=(len(self.base), 11, 67)).astype("f"),
            rng.normal(size=(len(self.base), 129)).astype("f"),
            np.ones_like(self.base),
            self.base,
            np.full_like(self.base, 0.55),
            np.ones_like(self.base),
        )

    def test_existing_contact_and_release_survive_packet_boundaries(self):
        model = coefficients()
        model["w"][:] = np.linspace(-0.02, 0.02, 111)
        model["sw"][:] = np.linspace(-0.02, 0.02, 115)
        full = ContactDuration(model).refine(*self.inputs)
        self.assertGreater(full[6], self.base[6])
        np.testing.assert_array_equal(full[:2], self.base[:2])
        np.testing.assert_array_equal(full[-3:], self.base[-3:])
        for cut in range(1, len(full)):
            controller = ContactDuration(model)
            blocks = [
                controller.refine(*(x[sl] for x in self.inputs))
                for sl in (slice(0, cut), slice(cut, cut), slice(cut, None))
            ]
            np.testing.assert_array_equal(np.concatenate(blocks), full)

    def test_loudness_only_uses_original_contact(self):
        result = ContactDuration(coefficients()).refine(*self.inputs[:-1], np.zeros_like(self.base))
        np.testing.assert_array_equal(result, self.base)

    def test_vowel_without_previous_bilabial_cannot_start_a_seal(self):
        base = np.full(30, 0.12, "f")
        windows = np.zeros((len(base), 11, 67), "f")
        context = np.zeros((len(base), 129), "f")
        result = ContactDuration(coefficients()).refine(
            windows, context, base * 0, base, base * 0 + 1, base * 0 + 1
        )
        np.testing.assert_array_equal(result, base)

    def test_new_utterance_starts_without_pressure_and_isolated_syllable_skips_fit(self):
        one = [dict(initial="b")]
        with patch("runtime.labial_timing.duration_calibration", return_value=coefficients()) as load:
            self.assertIsNone(LabialTiming(one, [0], calibration()).duration)
            load.assert_not_called()
            first = LabialTiming(one * 2, [0, 0], calibration()).duration
            first.refine(*(v[:4] for v in self.inputs))
            self.assertGreater(first.pressure, 0.65)
            second = LabialTiming(one * 2, [0, 0], calibration()).duration
            self.assertEqual(second.pressure, 0.0)

    def test_independent_gesture_resets_peak(self):
        h = ContactHistory()
        a = h.observe([0.95, 0.1, 0.70, 0.0, 0.0, 0.69])
        self.assertAlmostEqual(float(a[2, 2]), 0.95, places=5)
        self.assertAlmostEqual(float(a[-1, 2]), 0.69, places=5)
        self.assertEqual(a[-1, 0], 0.0)


if __name__ == "__main__":
    unittest.main()
