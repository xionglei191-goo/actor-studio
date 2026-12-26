"""Regression checks for the offline portrait transfer study."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tools.portrait_transfer import fit_response, response, retarget
from training.fit_performance_trajectory import Trajectory, batch, scores


class PortraitTransferTests(unittest.TestCase):
    def test_demonstration_actor_does_not_affect_training_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            records = {}
            for actor in (1, 5, 7, 12):
                a = np.full((6, 79), actor, dtype="f")
                a[:, -1] = 1
                records[f"01-01-01-01-01-01-{actor:02d}"] = a
            np.savez(Path(directory) / "trajectories.npz", **records)
            _, splits, norm = batch(Path(directory), exclude_actors=[12])
            self.assertEqual(splits["train"]["actors"], [1])
            self.assertEqual(splits["development"]["actors"], [5])
            self.assertEqual(splits["heldout"]["actors"], [7])
            self.assertTrue(torch.all(norm["mu"] == 1))

    def test_filter_timing_and_track_shape(self):
        x = np.random.default_rng(23).uniform(size=(96, 8))
        x[:, -1] = 1.0
        y = response(x, 2, 0.55)[1::2] @ [0.35, -0.1, 0.03, 0.12, 0.09, -0.03, -0.15, 0.01]
        result = fit_response([(x, y)])
        self.assertEqual(result["lag_60hz"], 2)
        self.assertAlmostEqual(result["feedback"], 0.55)
        self.assertLess(result["rmse"], 1.0e-8)
        with self.assertRaises(ValueError):
            fit_response([(x, y[1:])])

    def test_calibration_preserves_source_and_seal(self):
        n = 44
        g = np.zeros((n, 7))
        g[:, 3:5] = [0.31, 0.8]
        g[10:25, 5] = 0.16
        face = np.zeros((n, 51))
        face[:, 24] = 0.18
        reference = face.copy()
        d = dict(face=face, geom=g, head=np.zeros((n, 3)))
        au = {k: np.zeros(n) for k in (1, 2, 4, 6, 7, 12, 15)}
        au[1][12:24] = 1.7
        au[4][12:24] = 2.0
        m = dict(weights=[0.35, -0.1, 0, 0.12, 0, 0, 0, 0], feedback=0.65, lag_60hz=1)
        y = retarget(m, d, au, d)["face"]
        np.testing.assert_equal(face, reference)
        self.assertGreater(y[17, 2], y[8, 2])
        self.assertGreater(y[17, 24], y[8, 24])
        self.assertTrue((y[g[:, 5] == 0, 24] <= 0.07001).all())
        self.assertTrue(((y >= 0) & (y <= 1)).all())
        au[4][0] = np.nan
        with self.assertRaises(ValueError):
            retarget(m, d, au, d)

    def test_frame_and_recurrent_models_dont_see_future_input(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(91)
            x = torch.randn(3, 48, 20)
            for recurrent in [False, True]:
                net = Trajectory(recurrent).eval()
                torch.testing.assert_close(net(x[:, :21]), net(x)[:, :21])

    def test_temporal_error_ignores_clip_mean_and_padding(self):
        y = torch.arange(2 * 30 * 11, dtype=torch.float32).reshape(2, 30, 11)
        h = y + torch.tensor([20.0, -12.0])[:, None, None]
        h[:, -4:] = 1.0e4
        mask = torch.ones(2, 30, 1)
        mask[:, -4:] = 0.0
        result = scores(y, h, mask)
        self.assertLess(result["centered_ratio"], 1.0e-7)
        self.assertGreater(result["mse"], 1.0)
        self.assertAlmostEqual(scores(y, torch.zeros_like(y), mask)["centered_ratio"], 1.0)
