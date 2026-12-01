import unittest

import numpy as np

from runtime.speaking_gaze import SpeakingGaze
from runtime.speaking_intent import primary_choices


class RecallDwellTests(unittest.TestCase):
    def test_a_new_external_event_interrupts_a_long_thinking_glance(self):
        driver = SpeakingGaze()
        driver.recall_durations = dict(quantiles=[0.1, 0.9], away=[4.0, 4.0], partner=[4.0, 4.0])
        affect = primary_choices()["neutral"]["affect"]
        for i in range(60):
            driver.sample(i / 30, affect, {"gaze_recall": True}, 0.2, 23, speech_active=True)
        self.assertEqual(driver.target, "recall")
        self.assertGreater(driver.until, 3.0)
        driver.sample(2.0, affect, {"gaze_orient": True}, 0.2, 23, speech_active=True)
        self.assertEqual(driver.target, "orient")
        self.assertFalse(driver.recall_dwell)

    def test_looking_at_the_partner_can_include_more_than_one_face_feature(self):
        driver = SpeakingGaze()
        driver.recall_durations = dict(quantiles=[0.1, 0.9], away=[0.5, 0.5], partner=[4.0, 4.0])
        affect = primary_choices()["neutral"]["affect"]
        features = set()
        for i in range(150):
            driver.sample(i / 30, affect, {"hesitation": True}, 0.2, 23, speech_active=True)
            if driver.target == "partner" and driver.face_feature_mm is not None:
                features.add(driver.face_feature_mm)
        self.assertGreaterEqual(len(features), 2)
        driver.reset()
        self.assertIsNone(driver.next_face_feature)
        self.assertIsNone(driver.face_feature_mm)

    def test_identical_timing_for_alertness_and_reassurance(self):
        for cues in ({"gaze_orient": True}, {"gaze_reassure": True}, {}):
            before, after = SpeakingGaze(), SpeakingGaze()
            before.recall_durations = None
            after.recall_durations = dict(quantiles=[0.1, 0.9], away=[4.0, 4.0], partner=[4.0, 4.0])
            affect = primary_choices()["surprise"]["affect"]
            for i in range(200):
                args = (i / 30, affect, cues, 0.2, 23)
                np.testing.assert_array_equal(before.sample(*args), after.sample(*args))
                self.assertEqual(before.face_feature_mm, after.face_feature_mm)
