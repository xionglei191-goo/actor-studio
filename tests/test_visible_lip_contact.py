import unittest

import numpy as np

from tools.check_mandarin_visible_contacts import lip_contact_with_bright_area, visible_lip_thinning


class VisibleLipContactTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(n=4, events=[dict(start=0, last=1, release=2, phoneme="b")])
        self.human = {
            0: np.array([0.012, 0.0, 0.040, 0.060]),
            1: np.array([0.015, 0.001, 0.050, 0.070]),
            2: np.array([0.090, 0.008, 0.065, 0.040]),
            3: np.array([0.110, 0.012, 0.075, 0.050]),
        }

    def test_bright_slit_does_not_count_as_visually_shut(self):
        actor = {j: frame.copy() for j, frame in self.human.items()}
        actor[1][1] = 0.010
        events = lip_contact_with_bright_area(self.case, self.human, actor, {0: 11, 1: 11, 2: 12, 3: 13})
        self.assertEqual((events[0]["frames"], events[0]["source_pictures"]), (2, 1))
        self.assertEqual((events[0]["tight"], events[0]["clear_bright_band"]), (1, 1))
        self.assertEqual(events[0]["following_misclosed"], 0)

    def test_local_surface_change_preserves_distinct_upper_and_lower_directions(self):
        actor = {j: frame + [0.0, 0.0, 0.02, 0.03] for j, frame in self.human.items()}
        observed = visible_lip_thinning(self.case, self.human, actor)[0]
        np.testing.assert_allclose(observed["human"], [0.025, -0.020])
        np.testing.assert_allclose(observed["actor"], observed["human"])
        self.assertEqual(observed["informative"], [True, True])
        self.assertEqual(visible_lip_thinning(self.case, self.human, {0: actor[0]}), [])
