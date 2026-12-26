"""Checks for oral timing on both output clocks and across audio boundaries."""

import unittest

import numpy as np

from runtime.articulation import NativeFaceAnchor
from runtime.facial_response import FacialStream, PREVIEW
from runtime.oral_timing import coordinate_release
from runtime.phonetics import _hydrostat_constrain
from runtime.rig import FACE


JAW = FACE.index("jawOpen")
CHIN = FACE.index("mouthShrugLower")
DEPRESS = FACE.index("mouthLowerDownLeft")
LIFT = FACE.index("mouthUpperUpLeft")


def gestures(n):
    face = np.zeros((n, len(FACE)), np.float32)
    face[:, JAW] = .13
    face[:, CHIN] = .08
    face[:, DEPRESS:DEPRESS + 2] = (.17, .14)
    face[:, LIFT:LIFT + 2] = (.12, .13)
    face[:, FACE.index("mouthPucker")] = .50
    return dict(
        motion=face, native=np.repeat(face[:, None], 2, axis=1),
        speech_gate=np.ones(n, "f"), seal=np.zeros(n, "f"),
        bilabial_stiffness=np.zeros(n, "f"), labiodental_stiffness=np.zeros(n, "f"),
        tongue=np.full((n, 4), .21, "f"), apical=np.zeros(n, "f"),
        affect=np.zeros((n, 14), "f"),
    )


class OralTimingTests(unittest.TestCase):
    def test_support_requires_upcoming_release_and_respects_asymmetry(self):
        for rate in (1, 2):
            rows = gestures(12)
            face = np.repeat(rows["motion"], rate, axis=0)
            face[5*rate:, JAW] = .30
            old = face.copy()
            coordinate_release(face, rows, 6, rate)
            np.testing.assert_array_equal(face[:3*rate], old[:3*rate])
            np.testing.assert_array_equal(face[5*rate:], old[5*rate:])
            self.assertGreater(face[4*rate, JAW], old[4*rate, JAW])
            self.assertGreater(face[4*rate, CHIN], old[4*rate, CHIN])
            self.assertLess(face[4*rate, DEPRESS], old[4*rate, DEPRESS])
            for left in (DEPRESS, LIFT):
                np.testing.assert_allclose(face[:, left] - face[:, left+1],
                                           old[:, left] - old[:, left+1], atol=1e-7)

    def test_no_anticipation_across_intervening_contact_or_silence(self):
        for rate in (1, 2):
            for field, value in (("bilabial_stiffness", .60), ("seal", .55),
                                 ("labiodental_stiffness", .39), ("speech_gate", 0.)):
                rows = gestures(8)
                rows[field][3] = value
                face = np.repeat(rows["motion"], rate, axis=0)
                face[4*rate:, JAW] = .34
                old = face.copy()
                coordinate_release(face, rows, 8, rate)
                np.testing.assert_array_equal(face, old, err_msg=field)

    def test_no_double_lift_for_apical_contact_or_open_jaw(self):
        for jaw, apical in ((.14, .85), (.33, .0)):
            rows = gestures(8)
            rows["apical"][:] = apical
            f = rows["motion"]
            f[:, JAW] = np.linspace(jaw, jaw+.12, len(f))
            old = f.copy()
            coordinate_release(f, rows, 8, 1)
            np.testing.assert_array_equal(f[:, CHIN], old[:, CHIN])
            self.assertLessEqual(f[:, JAW].max(), old[:, JAW].max())

    def test_unchanged_preview_length_and_chunk_independence(self):
        n = 43
        rng = np.random.default_rng(11)
        data = gestures(n)
        data["motion"][:, JAW] = rng.uniform(.05, .42, n)
        data["native"][:, :, JAW] = rng.uniform(.05, .42, (n, 2))
        data["tongue"] = rng.random((n, 4), dtype="f")
        data["height"] = rng.uniform(-10, 10, n).astype("f")
        data["lateral"] = rng.uniform(-1, 1, n).astype("f")
        data["apical"] = rng.random(n, dtype="f")
        data["seal"][::11] = .92
        data["detail"] = rng.random((n, 2, 4), dtype="f")
        data["depth"] = rng.uniform(-.2, .2, (n, 2)).astype("f")

        def drive(sizes):
            m = FacialStream("generic", True)
            a = NativeFaceAnchor()
            result = []
            pos = 0
            for size in [*sizes, 0]:
                part = {k: v[pos:pos+size].copy() for k, v in data.items()} if size else {}
                rows = m.push(part, final=not size)
                pos += size
                if size:
                    self.assertEqual(len(m.tail["motion"]), min(pos, PREVIEW))
                if not rows:
                    continue
                a.preview = m.tail
                result.append((
                    rows["motion"], rows["native"], a.tongue(rows["detail"], rows["tongue"]),
                    a.lateral(rows["lateral"]), a.tip_height_mm(rows["height"]), a.apical(rows["apical"]),
                    a.lip_forward(rows["depth"], rows["seal"], rows["labiodental_stiffness"]),
                ))
            self.assertFalse(m.tail)
            return [np.concatenate(v) for v in zip(*result)]

        full = drive([n])
        for sizes in ([1]*n, [7, 3, 11, 1, 21]):
            for expected, actual in zip(full, drive(sizes), strict=True):
                np.testing.assert_array_equal(expected, actual)
        self.assertEqual(full[0].shape, (n, 51))
        tongue = full[2]
        np.testing.assert_allclose(tongue.reshape(n, 2, 4).mean(1),
                                   _hydrostat_constrain(data["tongue"]), atol=2e-7)
        np.testing.assert_allclose(tongue, _hydrostat_constrain(tongue), atol=2e-7)
        for frames, key, limit in zip(full[3:6], ("lateral", "height", "apical"), (1., 8., 1.)):
            np.testing.assert_allclose(frames.reshape(n, 2).mean(1),
                                       data[key].clip(-limit, limit), atol=1e-6)
            self.assertLessEqual(abs(frames).max(), limit)

    def test_lip_depth_reaches_each_endpoint_and_stops_at_contacts(self):
        a = NativeFaceAnchor()
        a.preview = {}
        d = np.array([[.0, .0], [.1, -.12], [.2, -.2], [0., 0.], [.08, .09]], "f")
        for field in (0, 1):
            pressure = np.zeros((2, len(d)), "f")
            pressure[field, 3] = .65
            out = a.lip_forward(d, *pressure)
            np.testing.assert_array_equal(out[1::2], d)
            np.testing.assert_allclose(out[2], .5 * (d[0] + d[1]))
            np.testing.assert_array_equal(out[6:8], 0.)
            np.testing.assert_array_equal(out[8], d[4])
            self.assertIsNone(a.lip_forward(None, *pressure))

    def test_api_switch_accepts_only_boolean_values(self):
        from runtime.serve import _validate_affect_params, meta

        self.assertTrue(meta()["oral_timing"])
        for value in (False, True):
            self.assertIsNone(_validate_affect_params({"oral_timing": value}))
        for value in ("false", 1, None, []):
            self.assertEqual(_validate_affect_params({"oral_timing": value}), "invalid oral_timing")

    def test_legacy_opt_out_and_rest(self):
        data = gestures(9)
        data["motion"][:, JAW] = np.linspace(.1, .3, 9)
        prior = data["motion"].copy()
        stream = FacialStream("generic", False, oral_timing=False)
        np.testing.assert_array_equal(stream.push(data, True)["motion"][:, JAW], prior[:, JAW])
        a = NativeFaceAnchor()
        depth = np.arange(12, dtype="f").reshape(6, 2) / 50.
        np.testing.assert_array_equal(a.lip_forward(depth, np.zeros(6), np.zeros(6)), np.repeat(depth, 2, 0))
        a.preview = {}
        center = np.ones((6, 4), "f") * .21
        center[2:4] = 0.
        out = a.tongue(np.ones((12, 4), "f"), center)
        np.testing.assert_array_equal(out[4:8], 0.)
