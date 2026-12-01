"""Unit tests for full-channel bipolar antagonist unfolding & UE5 rig inverse calibration."""
from __future__ import annotations

import unittest

import numpy as np

from runtime.rig import FACE
from runtime.rig_calibration import (
    FACE_IDX,
    invert_observed_delta_to_ue_face,
    predict_ue_visible_geometry_delta_pct_iod,
    transfer_head_and_gaze,
)


class TestRigCalibration(unittest.TestCase):
    def test_exact_neutral_identity(self) -> None:
        rng = np.random.default_rng(42)
        base = rng.uniform(0.0, 0.35, size=(24, len(FACE))).astype(np.float32)
        base[:, FACE_IDX["eyeBlinkLeft"]] = 0.0
        base[:, FACE_IDX["eyeBlinkRight"]] = 0.0
        zero_delta = np.zeros_like(base)
        zero_geom = np.zeros((24, 6), dtype=np.float32)
        out, diag = invert_observed_delta_to_ue_face(base, zero_delta, geom_delta_iod=zero_geom)
        np.testing.assert_allclose(out, base, atol=1e-6)
        self.assertEqual(diag["hard_clipped_fraction"], 0.0)

    def test_negative_brow_and_smile_unfold_onto_antagonists(self) -> None:
        base = np.zeros((10, len(FACE)), dtype=np.float32)
        base[:, FACE_IDX["browInnerUp"]] = 0.05
        base[:, FACE_IDX["mouthSmileLeft"]] = 0.03
        base[:, FACE_IDX["mouthSmileRight"]] = 0.03

        delta = np.zeros_like(base)
        # Typical MediaPipe Anger/Sadness deltas: negative browInnerUp + negative mouthSmile + chin shrug
        delta[:, FACE_IDX["browInnerUp"]] = -0.28
        delta[:, FACE_IDX["browDownLeft"]] = 0.14
        delta[:, FACE_IDX["browDownRight"]] = 0.14
        delta[:, FACE_IDX["mouthSmileLeft"]] = -0.18
        delta[:, FACE_IDX["mouthSmileRight"]] = -0.18
        delta[:, FACE_IDX["mouthShrugLower"]] = 0.12

        out, diag = invert_observed_delta_to_ue_face(base, delta)
        self.assertTrue(np.all(out[:, FACE_IDX["browDownLeft"]] > 0.55))
        self.assertTrue(np.all(out[:, FACE_IDX["mouthFrownLeft"]] > 0.25))
        self.assertTrue(np.all(out[:, FACE_IDX["mouthShrugLower"]] > 0.35))
        self.assertLess(diag["hard_clipped_fraction"], 0.02)

        geom = predict_ue_visible_geometry_delta_pct_iod(out - base)
        # Inner brow must visibly depress (< -3% IOD) and mouth corners must visibly drop (> +1.5% IOD)
        self.assertLess(float(geom[:, 0].mean()), -3.0)
        self.assertGreater(float(geom[:, 4].mean()), 1.5)

    def test_disgust_nose_sneer_restoration_without_bilabial_leak(self) -> None:
        base = np.zeros((12, len(FACE)), dtype=np.float32)
        # First 6 frames open vowel, next 6 frames tight bilabial /b/ seal
        base[6:, FACE_IDX["jawOpen"]] = 0.10
        base[6:, FACE_IDX["mouthClose"]] = 0.14
        seal = np.array([0.0] * 6 + [0.92] * 6, dtype=np.float32)

        delta = np.zeros_like(base)
        delta[:, FACE_IDX["browInnerUp"]] = -0.25
        delta[:, FACE_IDX["browDownLeft"]] = 0.22
        delta[:, FACE_IDX["browDownRight"]] = 0.22
        delta[:, FACE_IDX["eyeBlinkLeft"]] = 0.18
        delta[:, FACE_IDX["eyeBlinkRight"]] = 0.18
        delta[:, FACE_IDX["mouthShrugLower"]] = 0.12
        delta[:, FACE_IDX["mouthUpperUpLeft"]] = 0.25
        delta[:, FACE_IDX["mouthUpperUpRight"]] = 0.25

        geom = np.zeros((12, 6), dtype=np.float32)
        geom[:, 3] = 0.012  # +1.2% IOD alar sneer elevation

        out, _ = invert_observed_delta_to_ue_face(base, delta, geom_delta_iod=geom, bilabial_seal=seal)
        # Nose sneer active throughout
        self.assertGreater(float(out[:, FACE_IDX["noseSneerLeft"]].mean()), 0.35)
        # Open frames allow upper-lip sneer; closed bilabial frames suppress lip parting completely
        self.assertGreater(float(out[:6, FACE_IDX["mouthUpperUpLeft"]].mean()), 0.15)
        np.testing.assert_allclose(out[6:, FACE_IDX["mouthUpperUpLeft"]], 0.0, atol=1e-6)
        self.assertTrue(np.all(out[6:, FACE_IDX["mouthClose"]] >= out[6:, FACE_IDX["jawOpen"]]))
        # Eyelid Authority Rule preserved
        np.testing.assert_allclose(out[:, FACE_IDX["eyeBlinkLeft"]], 0.0, atol=1e-7)

    def test_head_and_gaze_unit_norms(self) -> None:
        base_q = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (15, 1))
        euler_deg = np.tile(np.array([-2.5, 1.5, -0.5], dtype=np.float32), (15, 1))
        d51 = np.zeros((15, len(FACE)), dtype=np.float32)
        d51[:, FACE_IDX["eyeLookDownLeft"]] = 0.20
        d51[:, FACE_IDX["eyeLookDownRight"]] = 0.20

        hq, el, er = transfer_head_and_gaze(base_q, euler_deg, d51)
        np.testing.assert_allclose(np.linalg.norm(hq, axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(el, axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(er, axis=1), 1.0, atol=1e-5)
        self.assertTrue(np.all(el[:, 1] < -0.02))


if __name__ == "__main__":
    unittest.main()
