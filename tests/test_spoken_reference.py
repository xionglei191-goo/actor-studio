import unittest

import numpy as np

from tools.measure_audiovisual_offset import offset_curve, reference_delay
from tools.measure_spoken_lips import geometry_on_audio_clock
from tools.compare_spoken_reference import surface_metrics
from runtime.spoken_lip_dynamics import SurfaceMap


class SpokenReferenceTests(unittest.TestCase):
    def test_only_reference_picture_moves_and_flat_geometry_has_no_correlation(self):
        rng = np.random.default_rng(42)
        sound = np.zeros((120, 68))
        real = rng.uniform(.03, .20, (120, 9))
        digital = np.roll(real, 6, axis=0)
        digital[:, 3] = .5
        adjusted = surface_metrics(real, digital, sound, .2)
        self.assertEqual(adjusted['aperture_r'], 1.)
        self.assertEqual(adjusted['gap_mae'], 0.)
        self.assertIsNone(adjusted['width_r'])
        self.assertLess(surface_metrics(real, digital, sound, 0.)['aperture_r'], .5)

    def test_surface_context_is_contiguous_across_arbitrary_packets(self):
        rng = np.random.default_rng(71)
        outputs = 5
        params = dict(mean=np.zeros(152), scale=np.ones(152), bias=np.array(.13),
                      direct=rng.normal(0,.003,152).astype('f'), hidden=rng.normal(0,.06,(152,outputs)).astype('f'),
                      hidden_bias=np.zeros(outputs,'f'), output=rng.normal(0,.03,outputs).astype('f'))
        net = SurfaceMap(params)
        spectrum = rng.normal(size=(33,76)).astype('f')
        whole, _ = net.predict(spectrum, None)
        first, history = net.predict(spectrum[:3], None)
        second, history = net.predict(spectrum[3:19], history)
        third, _ = net.predict(spectrum[19:], history)
        np.testing.assert_array_equal(np.r_[first,second,third], whole)
        self.assertGreater(np.ptp(whole), .03)

    def test_picture_times_remain_in_seconds_at_25_and_30_hz(self):
        times = np.arange(25)/25.
        rows = np.column_stack((times, 2*times))
        samples = geometry_on_audio_clock(times, rows, 30, 25)
        np.testing.assert_allclose(samples[:29, 0], np.arange(29)/30., atol=1e-6)
        np.testing.assert_allclose(samples[-1], rows[-1], atol=1e-6)
        regular = np.arange(30)/30.
        np.testing.assert_array_equal(geometry_on_audio_clock(regular, samples, 30, 30), samples)

    def test_camera_dropout_and_occlusion_stay_missing(self):
        times = np.array([0., .04, .08, .40, .44, .48, .52])
        rows = np.array([[1.], [np.nan], [2.], [3.], [4.], [5.], [6.]])
        samples = geometry_on_audio_clock(times, rows, 16, 25)[:, 0]
        self.assertEqual(samples[0], 1.)
        self.assertTrue(np.isnan(samples[1]))
        self.assertTrue(np.isnan(samples[6]))
        self.assertEqual(samples[12], 3.)
        with self.assertRaises(ValueError):
            geometry_on_audio_clock(times, rows, 90, 25)

    def test_independent_clock_sign_and_ambiguous_halves(self):
        rng = np.random.default_rng(58)
        visual = rng.normal(size=(91, 70))
        audio = np.concatenate((rng.normal(size=(6, 70)), visual[:-6]))
        result = offset_curve(visual, audio)
        self.assertEqual(result['audio_minus_video_frames'], 6)
        self.assertEqual(reference_delay(result), .24)
        self.assertIsNone(reference_delay(dict(result, half_offsets=[0, 6])))
        self.assertEqual(reference_delay(dict(result, audio_minus_video_frames=1, half_offsets=[1, 0])), 0.)

