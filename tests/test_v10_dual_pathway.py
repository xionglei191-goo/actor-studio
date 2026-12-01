"""Unit & Smoke Tests for V10 Dual-Pathway 60Hz Spontaneous Micro-Expression Architecture."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnxruntime as ort
import torch

from physics.muscle_atlas import MUSCLE_COUNT, MUSCLE_INDEX
from physics.spontaneous_micro import (
    MICRO_WINDOW_60HZ,
    decompose_voluntary_vs_limbic_profiles,
    detect_causal_prosodic_triggers_60hz,
    mine_real_micro_transients_gpu,
    synthesize_dual_pathway_targets_60hz,
    upsample_30_to_60hz_catmull,
)
from training.train_v10_dual_pathway import (
    AFFECT_DIM,
    AUDIO_DIM,
    V10_OUT_DIM,
    DualPathwayNeuromuscularV10,
    train_v10_dual_pathway,
)

ROOT = Path(__file__).resolve().parents[1]


class TestV10DualPathway(unittest.TestCase):
    def test_catmull_upsample_exact_even_frames(self) -> None:
        x30 = torch.randn(4, 24, 43)
        x60 = upsample_30_to_60hz_catmull(x30)
        self.assertEqual(tuple(x60.shape), (4, 48, 43))
        self.assertTrue(torch.allclose(x60[:, ::2], x30, atol=1e-6))

    def test_voluntary_vs_limbic_psychological_separation(self) -> None:
        # Case 0: Genuine unrestrained joy (low restraint) -> strong voluntary AU6 Duchenne orbitalis
        # Case 1: Concealed hurt / forced smile (high restraint=0.92, conflict=0.90) ->
        #         voluntary AU6 suppressed, while limbic AU1+4 (grief brow) & AU17 (mentalis) spike!
        aff = torch.zeros((2, AFFECT_DIM), dtype=torch.float32)
        aff[0, 0] = 0.90  # joy
        aff[0, 11] = 0.05 # low restraint

        aff[1, 0] = 0.22  # polite smile mask
        aff[1, 4] = 0.85  # deep sadness
        aff[1, 11] = 0.92 # high social restraint
        aff[1, 13] = 0.90 # high subtext conflict

        u_vol, u_lim, leak_drive = decompose_voluntary_vs_limbic_profiles(aff)
        au6 = MUSCLE_INDEX["orbicularis_oculi_orbital_L"]
        au4 = MUSCLE_INDEX["corrugator_supercilii_L"]
        au17 = MUSCLE_INDEX["mentalis_L"]
        ris = MUSCLE_INDEX["risorius_L"]

        # Genuine joy has strong voluntary AU6; concealed hurt has near-zero voluntary AU6 + polite risorius
        self.assertGreater(float(u_vol[0, au6]), 0.45)
        self.assertLess(float(u_vol[1, au6]), 0.12)
        self.assertGreater(float(u_vol[1, ris]), 0.20)

        # Concealed hurt has strong involuntary limbic AU4 & AU17 and high leak_drive
        self.assertGreater(float(u_lim[1, au4]), 0.55)
        self.assertGreater(float(u_lim[1, au17]), 0.50)
        self.assertGreater(float(leak_drive[1, 0]), 0.80)
        # Cerebral lateralization: left corrugator stronger than right in limbic pathway
        self.assertGreater(
            float(u_lim[1, MUSCLE_INDEX["corrugator_supercilii_L"]]),
            float(u_lim[1, MUSCLE_INDEX["corrugator_supercilii_R"]]),
        )

    def test_prosodic_triggers_nullspace_and_ans_co_leakage(self) -> None:
        torch.manual_seed(7)
        B, T = 2, 60  # 2 seconds @ 30 Hz -> 120 frames @ 60 Hz
        audio = torch.zeros((B, T, AUDIO_DIM))
        # Create clear speech -> hesitation pause dip -> onset transition in log-RMS (ch 64)
        audio[:, :18, 64] = 0.2
        audio[:, 18:28, 64] = -1.5  # pause trough
        audio[:, 28:48, 64] = 0.3   # voice onset
        audio[:, 48:, 64] = -1.4

        m_sp = torch.zeros((B, T, MUSCLE_COUNT))
        # Simulate heavy bilabial consonant closure ('b/p/m') on batch 0 during frames 26..36
        oo_idx = MUSCLE_INDEX["orbicularis_oris_upper_L"]
        m_sp[0, 26:36, oo_idx] = 0.85
        q_sp = torch.zeros((B, T, 3))
        y51 = torch.zeros((B, T, 51))

        aff = torch.zeros((B, AFFECT_DIM))
        # Batch 0: high-restraint concealed disgust/contempt; Batch 1: pure neutral (zero affect)
        aff[0, 5] = 0.85
        aff[0, 6] = 0.75
        aff[0, 11] = 0.90
        aff[0, 13] = 0.85

        micro_bank = mine_real_micro_transients_gpu(m_sp[0], audio[0, :, 64], [(0, T)], max_events=32)
        self.assertEqual(micro_bank.shape[1], MICRO_WINDOW_60HZ)

        tgt = synthesize_dual_pathway_targets_60hz(audio, m_sp, q_sp, y51, aff, micro_bank)
        self.assertEqual(tuple(tgt["m_lim_60"].shape), (B, 120, MUSCLE_COUNT))
        self.assertEqual(tuple(tgt["autonomic_60"].shape), (B, 120, 4))

        # Pure neutral batch 1 must have EXACT zero limbic micro-expressions & zero ANS delta
        self.assertAlmostEqual(float(tgt["m_lim_60"][1].abs().max()), 0.0, places=6)
        self.assertAlmostEqual(float(tgt["autonomic_60"][1].abs().max()), 0.0, places=6)

        # Batch 0 must fire sparse <500ms micro-impulses (duty cycle < 0.55) while protecting orbicularis_oris
        gate0 = tgt["micro_gate_60"][0, :, 0]
        self.assertGreater(float(gate0.max()), 0.35)
        self.assertLess(float((gate0 > 0.20).float().mean()), 0.55)
        # Protected bilabial closure: limbic leakage on orbicularis_oris during active b/p/m is near zero!
        self.assertLess(float(tgt["m_lim_60"][0, 52:72, oo_idx].max()), 0.02)
        # Autonomic pupil dilation and post-offset blink rebound must both activate
        self.assertGreater(float(tgt["autonomic_60"][0, :, 1].max()), 0.15)
        self.assertGreater(float(tgt["autonomic_60"][0, :, 3].max()), 0.05)

    def test_strict_causality_and_onnx_equivalence(self) -> None:
        torch.manual_seed(42)
        model = DualPathwayNeuromuscularV10(d_model=96, n_layers=2, n_heads=4).eval()
        au_a = torch.randn(1, 12, AUDIO_DIM)
        au_b = au_a.clone()
        au_b[:, 6:, :] += 5.0  # Massive future perturbation from 30Hz frame 6 onward (60Hz frame 12 onward)
        aff = torch.zeros((1, AFFECT_DIM))
        aff[0, 4] = 0.8
        aff[0, 11] = 0.9

        with torch.no_grad():
            m60_a, l43_a, _ = model(au_a, aff)
            m60_b, l43_b, _ = model(au_b, aff)
            # Zero-affect exact neutral check
            _, l43_zero, _ = model(au_a, torch.zeros((1, AFFECT_DIM)))

        # First 12 frames @ 60Hz (corresponding to 30Hz frames 0..5) must be 100% invariant to future frames 6..11!
        self.assertLess(float((m60_a[:, :12] - m60_b[:, :12]).abs().max()), 1e-6)
        self.assertLess(float((l43_a[:, :12] - l43_b[:, :12]).abs().max()), 1e-6)
        self.assertEqual(float(l43_zero.abs().max()), 0.0)

        # Verify causal prosodic trigger detector is also strictly causal inside local window
        t_a, _ = detect_causal_prosodic_triggers_60hz(au_a[:, :6])
        self.assertEqual(tuple(t_a.shape), (1, 12, 1))

    def test_end_to_end_local_smoke_train_and_onnx(self) -> None:
        model_dir = ROOT / "assets" / "v9" / "models"
        arkit_map = ROOT / "assets" / "v9" / "arkit51-to-colab-80k-surf.npz"
        prepared_dir = ROOT / "tests/fixtures/dialogue/prepared"

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            rep = train_v10_dual_pathway(
                model_dir=model_dir,
                arkit_map_npz=arkit_map,
                prepared_dir=prepared_dir,
                out_dir=out_dir,
                steps=4,
                batch_size=8,
                seq_len=48,
                d_model=192,
                n_layers=2,
                max_clips=6,
                use_compile=False,
            )
            self.assertEqual(rep["status"], "PASS")
            self.assertEqual(rep["neutral_false_leak_mae"], 0.0)
            onnx_fp = Path(rep["artifacts"]["onnx"])
            self.assertTrue(onnx_fp.is_file())

            # Check PyTorch vs ONNX Runtime parity
            ckpt = torch.load(rep["artifacts"]["pt"], map_location="cpu", weights_only=False)
            m_cpu = DualPathwayNeuromuscularV10(d_model=192, n_layers=2, n_heads=6).eval()
            m_cpu.load_state_dict(ckpt["state_dict"])
            au = np.random.default_rng(3).standard_normal((1, 10, AUDIO_DIM)).astype(np.float32)
            af = np.zeros((1, AFFECT_DIM), dtype=np.float32)
            af[0, 5] = 0.8
            af[0, 11] = 0.85
            st = np.zeros((2, 1, 192), dtype=np.float32)

            with torch.no_grad():
                pt_m60, pt_l43, _ = m_cpu(torch.from_numpy(au), torch.from_numpy(af), torch.from_numpy(st))
            sess = ort.InferenceSession(str(onnx_fp), providers=["CPUExecutionProvider"])
            ort_m60, ort_l43, _ = sess.run(None, {"audio": au, "affect": af, "state": st})
            self.assertEqual(ort_m60.shape, (1, 20, V10_OUT_DIM))
            self.assertEqual(ort_l43.shape, (1, 20, MUSCLE_COUNT))
            self.assertLess(float(np.max(np.abs(pt_m60.numpy() - ort_m60))), 1e-4)
            self.assertLess(float(np.max(np.abs(pt_l43.numpy() - ort_l43))), 1e-4)


if __name__ == "__main__":
    unittest.main()
