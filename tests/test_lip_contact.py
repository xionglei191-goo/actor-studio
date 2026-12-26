"""Final-pose labiodental contact on the H and V10 face clocks."""

import unittest

import numpy as np

from runtime.lip_contact import contact_clearance_mm, fit_labiodental_contact
from runtime.rig import FACE


def pose(n):
    x = np.zeros((n, len(FACE)), dtype=np.float32)
    for name, value in (
        ("jawOpen", 0.088),
        ("mouthClose", 0.042),
        ("mouthRollLower", 0.63),
        ("mouthShrugLower", 0.50),
        ("mouthRollUpper", 0.01),
        ("mouthShrugUpper", 0.025),
        ("mouthPucker", 0.055),
        ("mouthFunnel", 0.055),
    ):
        x[:, FACE.index(name)] = value
    for side in ("Left", "Right"):
        for name, value in (("mouthUpperUp", 0.48), ("mouthLowerDown", 0.02), ("mouthPress", 0.065)):
            x[:, FACE.index(name + side)] = value
    return x


def cues(n):
    return {
        "labiodental_stiffness": np.full(n, 0.9, dtype="f"),
        "bilabial_stiffness": np.zeros(n, dtype="f"),
        "rounding_stiffness": np.zeros(n, dtype="f"),
        "speech_gate": np.ones(n, dtype="f"),
    }


class ContactTests(unittest.TestCase):
    def test_same_phone_approaches_or_releases_depending_on_expression(self):
        x = pose(3)
        for side in ("Left", "Right"):
            x[1, FACE.index("mouthSmile" + side)] = 0.37
        x[2, FACE.index("mouthPucker")] = 0.014
        x[2, FACE.index("mouthFunnel")] = 0.04
        before = x.copy()
        gap, _ = contact_clearance_mm(x)
        self.assertGreater(gap[0], 0.4)
        self.assertLess(gap[1], 0.0)
        self.assertTrue(0.16 < gap[2] < 0.20)
        fit_labiodental_contact(x, cues(3), np.zeros(3))
        gap, opening = contact_clearance_mm(x)
        self.assertTrue(np.all((gap[[0, 2]] > 0.10) & (gap[[0, 2]] < 0.25)))
        # A broad smile has more fit uncertainty than the neutral lip.
        self.assertGreater(gap[1], gap[0])
        self.assertLess(gap[1], 0.30)
        self.assertGreater(opening.min(), 0.25)
        self.assertGreater(x[0, FACE.index("mouthRollLower")], before[0, FACE.index("mouthRollLower")])
        self.assertLess(x[1, FACE.index("mouthShrugLower")], before[1, FACE.index("mouthShrugLower")])
        np.testing.assert_array_equal(x[2], before[2])

    def test_avoid_two_lip_closure_even_when_already_compressed(self):
        x = pose(2)
        for side in ("Left", "Right"):
            x[:, FACE.index("mouthUpperUp" + side)] = 0.19
        x[1, FACE.index("mouthFunnel")] = 0.01
        x[1, FACE.index("mouthPucker")] = 0.10
        self.assertLess(contact_clearance_mm(x)[1][1], 0.0)
        fit_labiodental_contact(x, cues(2), np.zeros(2))
        self.assertGreater(contact_clearance_mm(x)[1].min(), 0.20)

    def test_silence_other_phones_and_release_are_unchanged(self):
        x = pose(8)
        h, seal = cues(8), np.zeros(8)
        h["labiodental_stiffness"][0] = 0.0
        h["labiodental_stiffness"][1] = 0.38
        h["rounding_stiffness"][2] = 0.75
        h["speech_gate"][3] = 0.0
        h["bilabial_stiffness"][4] = 0.75
        seal[5] = 0.8
        x[6, FACE.index("jawOpen")] = 0.25
        x[7, FACE.index("mouthPucker")] = 0.35
        before = x.copy()
        fit_labiodental_contact(x, h, seal)
        fit_labiodental_contact(x, {}, seal)
        np.testing.assert_array_equal(x, before)

    def test_native_subframes_use_their_own_pose_and_preserve_chunk_boundaries(self):
        x = pose(12)
        x[::2, FACE.index("jawOpen")] = 0.23
        h = cues(6)
        h["labiodental_stiffness"][:] = [0.1, 0.56, 0.9, 0.72, 0.42, 0.0]
        seal = np.zeros(6)
        full, split = x.copy(), x.copy()
        fit_labiodental_contact(full, h, seal, subframes=2)
        for i in range(6):
            fit_labiodental_contact(
                split[2 * i : 2 * i + 2],
                {k: v[i : i + 1] for k, v in h.items()},
                seal[i : i + 1],
                subframes=2,
            )
        np.testing.assert_allclose(full, split, atol=1e-6)
        np.testing.assert_array_equal(full[::2], x[::2])
        np.testing.assert_array_equal(full[-2:], x[-2:])
        self.assertGreater(abs(full[5] - x[5]).max(), 0.04)
        free = [
            i
            for i, name in enumerate(FACE)
            if name not in ("mouthRollLower", "mouthShrugLower", "mouthFunnel", "mouthPucker")
        ]
        np.testing.assert_array_equal(full[:, free], x[:, free])
        self.assertTrue(np.all((0 <= full) & (full <= 1)))
