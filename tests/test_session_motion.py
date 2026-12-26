import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from runtime.bioframe import BioFrame
from runtime.rig import ROOT
from runtime.session_motion import LIMIT, SessionMotion, replay
from training.eval_session_duration import centered
from training.fit_long_motion import SEQ, candidates, cut_short, regime
from training.long_motion_data import hand_overlap, offset_map

EVIDENCE = ROOT / "tests/fixtures/motion"
PROFILE = EVIDENCE / "long.npz"


class SessionMotionTests(unittest.TestCase):
    def test_both_profiles_keep_causal_state_and_stay_bounded(self):
        x = np.random.default_rng(16).normal(size=(240, 67)).astype("f")
        x[90:190, 64] = -3
        for profile in (PROFILE, EVIDENCE / "short.npz"):
            player = SessionMotion(profile, 31)
            y = player.offsets(x)
            split = SessionMotion(profile, 31)
            parts = [split.offsets(u) for u in np.split(x, [1, 24, 24, 50, 104, 151, 200])]
            np.testing.assert_allclose(y, np.vstack(parts), atol=3.0e-6)
            self.assertTrue((abs(y) <= LIMIT).all())

    def test_silence_is_stateful_not_frozen_and_sampling_can_be_disabled(self):
        x = np.zeros((300, 67), "f")
        x[:, 64] = -3
        player = SessionMotion(PROFILE)
        sampled = player.offsets(x)
        self.assertGreater(player.quiet, 0.99)
        self.assertGreater(np.std(sampled[-100:, 5]), 0.01)
        pure = SessionMotion(PROFILE, seed=2).offsets(x, variation=0)
        np.testing.assert_array_equal(pure, SessionMotion(PROFILE, seed=47).offsets(x, variation=0))
        self.assertGreater(np.max(np.abs(sampled - pure)), 0.01)
        x[:, 64] = 1.0
        player.offsets(x[:30])
        self.assertLess(player.quiet, 0.01)

    def test_missing_or_unstable_regimes_fail_before_playback(self):
        with self.assertRaises(ValueError):
            SessionMotion(ROOT / "tests/fixtures/motion/personal-motion.npz")
        with TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.npz"
            with np.load(PROFILE) as a:
                params = dict(a)
            params["quiet_A"] = np.ones((10, 5))
            np.savez(bad, **params)
            with self.assertRaises(ValueError):
                SessionMotion(bad)

    def test_contact_blink_frame_clock_and_articulation_survive(self):
        q = BioFrame().to_dict()
        q["l3_organs"].update(bilabial_seal=1.0, upper_lid_l=1.0, upper_lid_r=1.0)
        q["l2_face"] = [0.125] * 51
        x = np.ones((60, 67), "f")
        with self.assertRaises(ValueError):
            replay([q], x, PROFILE)
        result, _ = replay([q] * 120, x, PROFILE)
        for frame in result:
            self.assertEqual(frame["l2_face"][5:], q["l2_face"][5:])
            for k in ("l0_affect", "l3_organs", "clock", "seq", "timestamp_ms"):
                self.assertEqual(frame[k], q[k])
        self.assertEqual(q["l2_face"], [0.125] * 51)

    def test_hidden_frames_never_count_toward_training_duration(self):
        mask = np.ones((6600, 6), bool)
        mask[:120] = False
        mask[250:1200] = False
        take = {"m": mask, "time": np.arange(len(mask)) / 30}
        for sub in [centered(take, 135)[0], cut_short(take)]:
            self.assertEqual(sub["m"][:, 0].sum(), 4050)
            self.assertTrue((np.diff(sub["time"]) > 0.03).all())
            for start in candidates(sub):
                self.assertLessEqual(start + SEQ, len(sub["time"]))
        rng = np.random.default_rng(1)
        values = rng.normal(size=mask.shape)
        t = {"m": mask, "quiet": np.ones(len(mask), bool), "target": values}
        fit1, _ = regime([t], [values * 0], True)
        values[~mask] = 500
        fit2, _ = regime([t], [values * 0], True)
        for k, v in fit1.items():
            np.testing.assert_array_equal(v, fit2[k])

    def test_filter_a_false_cheek_proposal_and_unreliable_sync(self):
        n = 30
        tracks = {
            "points": np.ones((n, 9, 2)) * 60,
            "t": np.arange(n) / 15,
            "box": np.tile([10, 10, 110, 110], (n, 1)),
        }
        palm = np.full((1, 17), 60.0)
        palm[0, [0, 3, 4]] = [1.0, 40.0, 0.45]
        self.assertFalse(hand_overlap(tracks, palm).any())
        palm[0, 4] = 0.9
        self.assertTrue(hand_overlap(tracks, palm)[15])
        entries = [
            {
                "start": i * 20,
                "seconds": 15,
                "confidence": 4,
                "audio_minus_video_frames": k,
                "half_offsets": [k, k],
            }
            for i, k in enumerate([0, 0, 5, 0, 0])
        ]
        shift, _ = offset_map(entries, np.arange(100))
        np.testing.assert_array_equal(shift, 0.0)


if __name__ == "__main__":
    unittest.main()
