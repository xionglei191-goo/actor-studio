import copy
import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from runtime.bioframe import BioFrame, validate_bioframe
from runtime.personal_motion import PersonalMotion, apply_file, compose
from runtime.rig import ROOT

PROFILE = ROOT / "tests/fixtures/motion/personal-motion.npz"


class PersonalMotionTests(unittest.TestCase):
    def test_chunk_boundaries_preserve_clock_and_history(self):
        x = np.random.default_rng(12).normal(size=(108, 67)).astype("f")
        stream = PersonalMotion(PROFILE)
        y = np.vstack([stream.offsets(block) for block in np.split(x, [1, 2, 2, 19, 59, 93])])
        np.testing.assert_allclose(y, PersonalMotion(PROFILE).offsets(x), atol=2e-6)
        self.assertEqual(y.shape, (216, 6))
        self.assertTrue((abs(y) <= [0.088, 0.045, 0.04, 2.0, 1.5, 2.5]).all())
        self.assertFalse(y[:, 2].any())

    def test_sampled_motion_is_optional_and_reproducible(self):
        x = np.zeros((150, 67), "f")
        x[:, :64] = -1.46
        x[:, 64] = -3.0

        def play(seed, variation):
            return PersonalMotion(PROFILE, seed).offsets(x, variation=variation)

        np.testing.assert_array_equal(play(3, 0), play(4, 0))
        np.testing.assert_array_equal(play(3, 0.32), play(3, 0.32))
        self.assertGreater(np.std((play(3, 0.32) - play(4, 0.32))[-60:, 5]), 0.01)

    def test_contact_gaze_blink_and_other_channels_are_preserved(self):
        base = BioFrame().to_dict()
        base["l2_face"] = [0.12] * 51
        base["l3_organs"].update(upper_lid_l=1.0, bilabial_seal=1.0)
        keep = copy.deepcopy(base)
        packet = compose(base, [0.07, 0.04, 0.03, 1.0, 0.1, 2.0])
        self.assertTrue(validate_bioframe(packet))
        self.assertEqual(keep, base)
        self.assertEqual(packet["l3_organs"], base["l3_organs"])
        self.assertEqual(packet["l0_affect"], base["l0_affect"])
        self.assertEqual(packet["clock"], base["clock"])
        self.assertEqual(
            [i for i, (a, b) in enumerate(zip(base["l2_face"], packet["l2_face"])) if a != b], [7, 19]
        )
        self.assertEqual([k for k, v in base["l1_body"].items() if v != packet["l1_body"][k]], ["Head"])
        self.assertEqual(base, compose(base, np.zeros(6)))

    def test_incompatible_and_invalid_inputs(self):
        player = PersonalMotion(PROFILE)
        for x in (np.zeros(67), np.zeros((2, 68)), np.full((5, 67), np.nan)):
            with self.assertRaises(ValueError):
                player.predict(x)
        with self.assertRaises(ValueError):
            player.offsets(np.zeros((2, 67)), variation=1.1)
        with self.assertRaises(ValueError):
            compose({}, np.full(6, np.inf))
        with TemporaryDirectory() as folder:
            file = Path(folder) / "m.npz"
            with np.load(PROFILE) as f:
                weights = dict(f)
            for key, val in [
                ("base_hash", "wrong"),
                ("xs", np.zeros(15)),
                ("gru.weight_ih_l0", np.zeros((1, 2))),
                ("var_A", np.full((10, 5), np.nan)),
            ]:
                np.savez(file, **{**weights, key: val})
                with self.assertRaises(ValueError):
                    PersonalMotion(file)

    def test_packet_replay_refuses_time_mismatch_and_overwrite(self):
        with TemporaryDirectory() as folder:
            wav, src, out = [Path(folder) / name for name in ("tone.wav", "in.gz", "out.gz")]
            src.write_bytes(gzip.compress(json.dumps([BioFrame().to_dict()] * 4).encode()))
            sf.write(wav, np.zeros(800), 24000)
            with self.assertRaises(ValueError):
                apply_file(PROFILE, wav, src, out)
            self.assertFalse(out.exists())
            sf.write(wav, np.zeros(1600), 24000)
            self.assertEqual(apply_file(PROFILE, wav, src, out), 4)
            self.assertEqual(len(json.loads(gzip.decompress(out.read_bytes()))), 4)
            with self.assertRaises(FileExistsError):
                apply_file(PROFILE, wav, src, out)


if __name__ == "__main__":
    unittest.main()
