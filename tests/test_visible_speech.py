"""Locked speech contacts, per-utterance state and held-out evaluation targets."""
from pathlib import Path
import unittest

import numpy as np
from scipy.io import wavfile

from runtime.articulation import JawRefiner, NativeFaceAnchor
from runtime.features import offline
from runtime.phonetics import OFFSETS
from runtime.phrase_intent import NEUTRAL
from runtime.rig import FACE
from runtime.visible_speech import (LandmarkReadout, SpeechCoupling, predict_travel,
                                    portrait_aperture, portrait_exposure)
from training.fit_visible_speech import visible_landmarks


class VisibleSpeechTests(unittest.TestCase):
    def test_visible_target_is_invariant_to_screen_translation_scale_and_roll(self):
        sample = np.zeros((1, 478, 2))
        sample[0, [33, 133], 0] = -4.
        sample[0, [263, 362], 0] = 4.
        sample[0, [13, 14, 0], 1] = [2., 4., 1.]
        sample[0, [61, 291], 0] = [-3., 3.]
        sample[0, [61, 291], 1] = 3.
        y = visible_landmarks(sample)
        np.testing.assert_allclose(y, [[-.25, .5, -.375, .75, -.125]])
        rot = np.array([[.6, -.8], [.8, .6]])
        np.testing.assert_allclose(visible_landmarks(sample @ rot * 42. + [112, 208]), y)

    def test_visible_readout_rejects_invalid_data(self):
        model = Path(__file__).resolve().parents[1]/'assets/visible-speech.npz'
        with np.load(model, allow_pickle=False) as src:
            data = dict(src)
        for bad in (dict(version=2), dict(std=np.zeros(209)), dict(offset=np.full(5, np.nan)),
                    dict(channels=data['channels'][::-1]), dict(hidden=data['hidden'][:30])):
            with self.assertRaises(ValueError):
                LandmarkReadout({**data, **bad})

    def test_neutral_mouth_does_not_grow_a_smile(self):
        face = np.zeros((5, len(FACE)), dtype='f')
        face[:, 24] = .26
        face[:, 33:35] = .12
        face[:, 47:49] = [.13, .16]
        affect = np.tile(NEUTRAL, (len(face), 1))
        initial = face.copy()
        SpeechCoupling().apply(face, np.full((5, 5), .02, 'f'), affect, np.ones(5),
                               np.eye(5)[1], np.eye(5)[2])
        np.testing.assert_array_equal(face[1:3], initial[1:3])
        np.testing.assert_array_equal(face[:, 43:45], initial[:, 43:45])
        self.assertGreater(face[0, 47], initial[0, 47])
        np.testing.assert_allclose(face[:, 48]-face[:, 47], .03, atol=1.e-6)
        self.assertLessEqual(np.max((face-initial)[:, [33,42,47]].sum(1)), .381)

    def test_contact_and_eyelid_priority(self):
        n = 42
        face = np.full((n, len(FACE)), .07, dtype='f')
        face[:, 24] = .32
        face[8:19, 2:5] = .46
        face[11:14, 8:10] = 1.
        face[22:25, 35:37] = .7
        base = face.copy()
        active = np.ones(n, 'f')
        active[-4:] = 0.
        affect = np.tile(NEUTRAL, (n, 1))
        SpeechCoupling().apply(face, np.full((n, 5), .01, 'f'), affect, active, np.zeros(n), np.zeros(n))
        self.assertGreater(face[9, 20], base[9, 20])
        self.assertLess(abs(face[31, 20]-base[31, 20]), abs(face[9, 20]-base[9, 20]))
        np.testing.assert_array_equal(face[11:14, 20:22], base[11:14, 20:22])
        np.testing.assert_array_equal(face[22:25, 22:], base[22:25, 22:])
        np.testing.assert_array_equal(face[-4:], base[-4:])
        np.testing.assert_array_equal(face[:, 8:18], base[:, 8:18])
        np.testing.assert_array_equal(face[:, [24,26,31,37]], base[:, [24,26,31,37]])

    def test_marked_intent_owns_the_eye_opening(self):
        n = 21
        face = np.full((n, len(FACE)), .1, dtype='f')
        face[7:, 2:5] = .5
        initial = face.copy()
        intent = np.tile(NEUTRAL, (n, 1))
        intent[:, 1] = .6
        SpeechCoupling().apply(face, np.zeros((n,5), 'f'), intent, np.ones(n), np.zeros(n), np.zeros(n))
        np.testing.assert_array_equal(face[:, 18:22], initial[:, 18:22])

    def test_aperture_uses_the_lip_margins_as_well_as_the_jaw(self):
        f = np.zeros((3, len(FACE)), dtype='f')
        f[:, 24] = .17
        f[:, 26] = [.19, .19, .7]
        f[0, 33:35] = .31
        f[0, 47:49] = .18
        f[0, 31] = .10
        gap = portrait_aperture(f)
        self.assertGreater(gap[0], .09)
        self.assertLess(gap[2], 0.)
        self.assertGreater(portrait_exposure(f)[0], portrait_exposure(f)[1])

    def test_dental_correction_yields_to_contact_rounding_and_silence(self):
        f = np.full((20, len(FACE)), .04, dtype='f')
        f[:, 24], f[:, 26] = .18, .08
        f[:, 33:35], f[:, 47:49] = .23, .15
        f[:, 31] = .11
        f[12:14, 35:37] = .7
        f[14:16, 37] = .7
        original = f.copy()
        contact = np.zeros(len(f), 'f')
        contact[10:12] = 1.
        activity = np.ones(len(f), 'f')
        activity[16:18] = 0.
        evidence = np.full(len(f), .81, 'f')
        evidence[18:] = 0.
        SpeechCoupling().apply(f, np.zeros((len(f), 5), 'f'), np.tile(NEUTRAL, (len(f), 1)),
                               activity, contact, f[:, 37], coverage=evidence)
        self.assertLess(portrait_exposure(f)[8], portrait_exposure(original)[8])
        self.assertGreater(portrait_aperture(f)[8], .045)
        np.testing.assert_array_equal(f[10:], original[10:])
        np.testing.assert_array_equal(f[:, [31, 37, 39, 40]], original[:, [31, 37, 39, 40]])

    def test_uncertain_coverage_preserves_exposure_and_small_vowels(self):
        n = 18
        base = np.full((n, len(FACE)), .055, dtype='f')
        base[:, 24], base[:, 26] = .185, .067
        base[:, 31] = .15
        base[:, 33:35], base[:, 47:49] = .24, .16
        intent = np.tile(NEUTRAL, (n, 1))

        def apply(amount):
            f = base.copy()
            SpeechCoupling().apply(f, np.zeros((n, 5), 'f'), intent, np.ones(n), np.zeros(n),
                                   np.full(n, .15, 'f'), coverage=np.full(n, amount, 'f'))
            return f

        weak, strong = apply(.60), apply(.92)
        self.assertTrue(np.all(portrait_exposure(weak) >= .52*portrait_exposure(base)-1.e-6))
        self.assertGreater(portrait_exposure(weak)[-1], portrait_exposure(strong)[-1])
        base[:, 24], base[:, 26] = .14, .28
        base[:, 33:35] = .075
        self.assertTrue(np.all(portrait_aperture(apply(.95)) >= .035-1.e-6))

    def test_coverage_comes_from_the_current_acoustic_centers(self):
        sr, pcm = wavfile.read(Path(__file__).parent/'fixtures/expression/turn.wav')
        frames = offline(pcm.astype('f') / 32768., sr)[:42]

        def run(audio, sizes):
            actor = JawRefiner('我明白')
            outputs = []

            def drive(centers, phon):
                outputs.append(phon)
                return np.zeros((len(centers), 219), dtype='f')

            i = 0
            for n in sizes:
                actor.push_driven(audio[i:i+n], drive, final=i+n == len(audio))
                i += n
            for packet in outputs:
                self.assertEqual(len(packet['lip_coverage']), len(packet['visible_travel']))
            return np.concatenate([packet['lip_coverage'] for packet in outputs])

        values = run(frames, [42])
        self.assertGreater(values.max(), .3)
        np.testing.assert_allclose(values, run(frames, [1, 7, 16, 18]), atol=1.e-6)
        np.testing.assert_array_equal(run(np.zeros_like(frames), [42]), np.zeros(42))

    def test_native_vertical_steps_are_monotone_and_packet_independent(self):
        targets = np.zeros((6, len(FACE)), 'f')
        targets[:, 24] = [.10, .42, .28, .25, .08, .46]
        targets[:, 47] = [.01, .33, .07, .12, .06, .23]
        raw = np.zeros((len(targets)*2, len(FACE)), 'f')
        raw[1::2, 43] = .1
        targets[:, 43] = .15
        seal = np.array([0., 0., 0., .95, 0., 0.])
        full = NativeFaceAnchor().apply(raw, targets, seal)
        anchor = NativeFaceAnchor()
        split = np.concatenate([anchor.apply(raw[2*i:2*i+2], targets[i:i+1], seal[i:i+1])
                                for i in range(len(targets))])
        np.testing.assert_array_equal(full, split)
        for slot in (24, 47):
            np.testing.assert_allclose(full[1:6:2, slot], targets[:3, slot], atol=1.e-6)
            np.testing.assert_allclose(full[2:6:2, slot], .5*(targets[:2, slot]+targets[1:3, slot]))
        np.testing.assert_allclose(full[1::2, 43]-full[::2, 43], .1)
        self.assertTrue(np.all(full[6:8, 24] <= .15))
        self.assertTrue(np.all(full[6:8, 26] >= full[6:8, 24]))

    def test_recording_and_coupling_are_packet_invariant(self):
        fixture = Path(__file__).resolve().parents[1]/'tests/fixtures/expression/rising.wav'
        sr, pcm = wavfile.read(fixture)
        audio = offline(pcm.astype('f') / 32768., sr)
        n = len(audio)
        windows = audio[(np.arange(n)[:, None]+OFFSETS).clip(0, n-1)]
        silence = np.zeros_like(windows[:2])
        np.testing.assert_array_equal(predict_travel(silence), np.zeros((2, 5)))
        base = np.full((n, len(FACE)), .11, dtype='f')
        base[:, 24] = .3
        base[:, 2:5] += np.linspace(0., .2, n)[:, None]

        scores = np.linspace(.57, .94, n, dtype='f')

        def run(size, use_coverage=False):
            actor = SpeechCoupling()
            face = base.copy()
            for i in range(0, n, size):
                ix = slice(i, i+size)
                k = len(face[ix])
                actor.apply(face[ix], predict_travel(windows[ix]), np.tile(NEUTRAL, (k, 1)),
                            np.ones(k), np.zeros(k), np.zeros(k),
                            coverage=scores[ix] if use_coverage else None)
            return face

        full = run(n)
        np.testing.assert_allclose(full, run(1), atol=1.e-6)
        np.testing.assert_allclose(full, run(7), atol=1.e-6)
        self.assertGreater(np.ptp(full[:, 47]), .06)
        self.assertTrue((full >= 0.).all() and (full <= 1.).all())
        calibrated = run(n, True)
        np.testing.assert_allclose(calibrated, run(1, True), atol=1.e-6)
        np.testing.assert_allclose(calibrated, run(7, True), atol=1.e-6)
        self.assertGreater(np.max(calibrated[:, 26] - full[:, 26]), .02)
        np.testing.assert_array_equal(calibrated[:, :22], full[:, :22])
        np.testing.assert_array_equal(calibrated[:, 43:45], full[:, 43:45])
