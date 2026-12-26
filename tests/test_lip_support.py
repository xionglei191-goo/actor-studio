"""The learned lip drive must not change jaw timing, create contacts or split a frame pair."""

import unittest

import numpy as np

from runtime.facial_response import FacialStream, PREVIEW
from runtime.features import AUDIO_DIM
from runtime.lip_support import LowerLipSupport, predict_support
from runtime.phonetics import OFFSETS
from runtime.rig import FACE
from training.fit_lip_support import DEV, TRAIN, REPLAY_TEXTS, supervision


JAW = FACE.index("jawOpen")
CHIN = FACE.index("mouthShrugLower")
DOWN = FACE.index("mouthLowerDownLeft")
ROLL = FACE.index("mouthRollLower")


def example(n):
    f = np.zeros((n, len(FACE)), dtype="f")
    f[:, JAW] = .21
    f[:, CHIN] = .09
    f[:, DOWN:DOWN+2] = [.22, .19]
    return {
        "motion": f, "native": np.repeat(f[:, None], 2, axis=1),
        "lip_support": np.tile(np.array([.90, .30], "f"), (n, 1)),
        "speech_gate": np.ones(n, "f"), "seal": np.zeros(n, "f"),
        "bilabial_stiffness": np.zeros(n, "f"), "labiodental_stiffness": np.zeros(n, "f"),
        "tongue": np.zeros((n, 4), "f"), "apical": np.zeros(n, "f"),
        "affect": np.zeros((n, 14), "f"),
    }


class LipSupportTests(unittest.TestCase):
    def test_targets_follow_relative_motion_only(self):
        t = np.arange(500) / 250.
        lower = np.sin(t * 7.)
        track = np.column_stack((t, t, 5. - lower, t * 0. + 4.))
        y = supervision(250, track, 60)
        self.assertGreater(y[:, 0].std(), .5)
        self.assertGreater(y[:, 1].std(), .1)
        track[:, 2:] += np.cos(t * 19.)[:, None]
        track[:, 3] += 2.5
        np.testing.assert_allclose(supervision(250, track, 60), y, atol=1.e-6)
        track[:100, 2] = np.nan
        self.assertIsNone(supervision(250, track, 60))
        self.assertFalse(set(TRAIN) & set(DEV))
        self.assertFalse((set(TRAIN) | set(DEV)) & {"F001", "M002", "F003", "M001"})
        self.assertTrue({"0703", "0736", "0745"} <= REPLAY_TEXTS)

    def test_readout_is_independent_of_packet_size(self):
        x = np.random.default_rng(21).normal(size=(23, len(OFFSETS), AUDIO_DIM)).astype("f")
        full = predict_support(x)
        self.assertEqual(full.shape, (23, 2))
        self.assertTrue(np.isfinite(full).all())
        self.assertTrue(np.all(full.std(0) > 0.01))
        np.testing.assert_array_equal(full, np.vstack([predict_support(v[None]) for v in x]))

    def test_unchanged_clock_protected_slots_and_joint_asymmetry(self):
        for rate in (1, 2):
            data = example(32)
            data["seal"][9] = .82
            data["bilabial_stiffness"][13] = .5
            data["labiodental_stiffness"][18] = .39
            data["speech_gate"][23] = 0.
            data["motion"][26, ROLL] = .6
            data["motion"][28, JAW] = .01
            f = np.repeat(data["motion"], rate, axis=0)
            old = f.copy()
            LowerLipSupport(rate).apply(f, data)
            fixed = [i for i in range(len(FACE)) if i not in (CHIN, DOWN, DOWN+1)]
            np.testing.assert_array_equal(f[:, fixed], old[:, fixed])
            np.testing.assert_allclose(f[:, DOWN] - f[:, DOWN+1], .03, atol=1.e-6)
            self.assertGreater(f[6*rate, CHIN], old[6*rate, CHIN])
            self.assertLess(f[6*rate, DOWN], old[6*rate, DOWN])
            for row in (9, 13, 18, 23, 26, 28):
                section = slice(rate*row, rate*(row+1))
                np.testing.assert_array_equal(f[section], old[section])
            # The shared buffer must leave room to relax before the seal.
            self.assertLess(f[9*rate-1, CHIN], f[9*rate-2, CHIN])
            self.assertLessEqual(f[9*rate-1, CHIN]-old[9*rate-1, CHIN], .076/rate)

    def test_single_free_interval_between_contacts_across_chunks(self):
        # A short labiodental release followed by a bilabial seal.
        data = example(11)
        data["labiodental_stiffness"][4] = .60
        data["seal"][6] = 1.
        for rate in (1, 2):
            solver = LowerLipSupport(rate)
            f = np.repeat(data["motion"], rate, axis=0)
            old = f.copy()
            for i in range(11):
                row = {k: v[i:i+1] for k, v in data.items()}
                future = {k: v[i+1:i+4] for k, v in data.items()}
                solver.apply(f[i*rate:(i+1)*rate], row, future)
            np.testing.assert_array_equal(f[4*rate:7*rate], old[4*rate:7*rate])
            self.assertGreater(f[8*rate, CHIN], old[8*rate, CHIN])

    def test_velocity_changes_shape_without_jaw_motion_or_drift(self):
        results = []
        for sign in (-1., 1.):
            rows = example(200)
            rows["lip_support"][:] = [0., sign * .6]
            rows["motion"][:, JAW] = .35
            f = rows["motion"].copy()
            LowerLipSupport(1).apply(f, rows)
            np.testing.assert_array_equal(f[:, JAW], rows["motion"][:, JAW])
            self.assertTrue(((f >= 0.) & (f <= 1.)).all())
            np.testing.assert_allclose(f[100], f[190], atol=1.e-6)
            results.append(f[100, CHIN])
        self.assertGreater(results[1] - results[0], .08)

    def test_packet_splits_preview_and_final_flush(self):
        data = example(41)
        rng = np.random.default_rng(58)
        data["lip_support"] = rng.normal(size=(41, 2)).astype("f")
        data["speech_gate"][13:15] = 0.
        data["seal"][18:21] = .9
        data["labiodental_stiffness"][26] = .5
        data["native"][:, :, JAW] = rng.uniform(.10, .44, (41, 2))

        def render(sizes, enabled=True):
            stream = FacialStream("generic", True)
            out, pos = [], 0
            for n in sizes:
                part = {k: v[pos:pos+n].copy() for k, v in data.items()}
                if not enabled:
                    part.pop("lip_support")
                emitted = stream.push(part)
                if emitted:
                    out.append(emitted)
                pos += n
                self.assertEqual(len(stream.tail["motion"]), min(pos, PREVIEW))
            out.append(stream.push({}, final=True))
            self.assertFalse(stream.tail)
            return [np.concatenate([row[key] for row in out]) for key in ("motion", "native")]

        full = render([41])
        for sizes in ([1] * 41, [4, 6, 1, 7, 9, 14]):
            for a, b in zip(full, render(sizes), strict=True):
                np.testing.assert_array_equal(a, b)
        for a, b in zip(full, render([41], False), strict=True):
            self.assertGreater(np.max(abs(a[..., CHIN]-b[..., CHIN])), .01)
            np.testing.assert_array_equal(a[..., JAW], b[..., JAW])

    def test_api_and_shape_checks(self):
        from runtime.serve import _validate_affect_params, meta

        self.assertTrue(meta()["lip_support"])
        self.assertIsNone(_validate_affect_params({"lip_support": False}))
        for value in (1, None, "no"):
            self.assertEqual(_validate_affect_params({"lip_support": value}), "invalid lip_support")
        with self.assertRaises(ValueError):
            LowerLipSupport(3)
        with self.assertRaises(ValueError):
            LowerLipSupport(2).apply(example(3)["motion"], example(3))
