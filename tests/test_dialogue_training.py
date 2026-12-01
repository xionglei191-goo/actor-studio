"""Unit & integration tests for Mandarin dialogue training & evaluation pipeline (F11)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.features import AUDIO_DIM
from runtime.semantics import DIM
from runtime.student import STYLE
from training.datasets_dialogue import (
    STAGE_TO_ID,
    VALID_STAGES,
    Beat2DialogueAdapter,
    MultiIntentContextAugmentor,
    SuSuInterActsAdapter,
    _resample_linear,
    _resample_quats_nlerp,
    _speech_mask_from_textgrid,
    parse_textgrid_words,
)
from training.train_dialogue_control import (
    DialogueHierarchicalStudent,
    export_dialogue_onnx,
    select_device,
)


class DialogueDatasetsTests(unittest.TestCase):
    def test_susu_missing_fallback_and_20fps_63joint_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ACTOR_SUSU_DIR", None)
                adapter = SuSuInterActsAdapter(tmp_path, target_fps=30)
            self.assertFalse(adapter.available)
            self.assertEqual(adapter.LICENSE, "CC BY-NC 4.0")
            self.assertEqual(adapter.load_windows(), [])

            # 20 fps, 63 joints, 51 face -> 30 fps, 42 normalized unit-quaternion joints
            n20 = 20
            raw_joints = np.random.default_rng(7).normal(size=(n20, 63, 4)).astype(np.float32)
            raw_face = np.linspace(0.0, 0.8, n20 * 51, dtype=np.float32).reshape(n20, 51)
            out = adapter.resample_and_map(
                {"fps": 20, "joints": raw_joints, "face": raw_face, "stage": "listening"}
            )
            self.assertEqual(out["face"].shape, (30, 51))
            self.assertEqual(out["joints"].shape, (30, 42, 4))
            self.assertTrue(np.isfinite(out["face"]).all())
            self.assertTrue(np.isfinite(out["joints"]).all())
            norms = np.linalg.norm(out["joints"], axis=-1)
            np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-5)
            self.assertEqual(out["license"], "CC BY-NC 4.0")

            # Alias convert_sample
            out2 = adapter.convert_sample(
                {"fps": 20, "joints": raw_joints, "face": raw_face, "stage": "speaking"}
            )
            self.assertEqual(out2["stage"], "speaking")
            self.assertEqual(out2["stage_id"], STAGE_TO_ID["speaking"])

    def test_susu_mounted_directory_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            susu_dir = Path(tmp) / "SuSuInterActs"
            susu_dir.mkdir(parents=True, exist_ok=True)
            n20 = 10
            np.savez(
                susu_dir / "clip_01.npz",
                fps=np.array(20.0, dtype=np.float32),
                joints=np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (n20, 63, 1)),
                face=np.zeros((n20, 51), dtype=np.float32),
                stage=np.array("pre_speech"),
            )
            manifest = {
                "dataset": "SuSuInterActs",
                "license": "CC BY-NC 4.0",
                "recordings": [{"file": "clip_01.npz", "split": "train", "stage": "pre_speech", "fps": 20}],
            }
            (susu_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
            adapter = SuSuInterActsAdapter(Path(tmp), target_fps=30)
            self.assertTrue(adapter.available)
            wins = adapter.load_windows(split="train")
            self.assertEqual(len(wins), 1)
            self.assertEqual(wins[0]["face"].shape, (15, 51))
            self.assertEqual(wins[0]["joints"].shape, (15, 42, 4))

    def test_susu_rejects_invalid_fps_and_empty_sequences(self):
        adapter = SuSuInterActsAdapter(None, target_fps=30)
        valid_joints = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (4, 63, 1))
        valid_face = np.zeros((4, 51), dtype=np.float32)

        bad_fps_values = (
            0.0,
            -5.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            np.bool_(True),
            1e-12,
        )
        for bad_fps in bad_fps_values:
            with self.subTest(bad_fps=bad_fps):
                payload = {
                    "fps": bad_fps,
                    "joints": valid_joints,
                    "face": valid_face,
                    "stage": "listening",
                }
                with self.assertRaises(ValueError):
                    adapter.resample_and_map(payload)
                with self.assertRaises(ValueError):
                    adapter.convert_sample(payload)

        for bad_target_fps in (0, -30, 0.5, True, float("nan"), float("inf")):
            with (
                self.subTest(bad_target_fps=bad_target_fps),
                self.assertRaises(ValueError),
            ):
                SuSuInterActsAdapter(None, target_fps=bad_target_fps)  # type: ignore[arg-type]

        # Empty sequence (N=0) must raise ValueError instead of fabricating 1 frame
        for joint_count in (42, 63):
            empty_payload = {
                "fps": 20.0,
                "joints": np.zeros((0, joint_count, 4), dtype=np.float32),
                "face": np.zeros((0, 51), dtype=np.float32),
                "stage": "listening",
            }
            with self.assertRaises(ValueError):
                adapter.resample_and_map(empty_payload)
            with self.assertRaises(ValueError):
                adapter.convert_sample(empty_payload)

        # Invalid ndim / channel / frame-count mismatches
        invalid_shapes = (
            {
                "fps": 20.0,
                "joints": valid_joints,
                "face": np.zeros((4, 50), dtype=np.float32),
            },
            {
                "fps": 20.0,
                "joints": np.zeros((4, 63, 3), dtype=np.float32),
                "face": valid_face,
            },
            {
                "fps": 20.0,
                "joints": np.zeros((4, 63, 4), dtype=np.float32),
                "face": np.zeros((3, 51), dtype=np.float32),
            },
            {
                "fps": 20.0,
                "joints": np.zeros((4, 4), dtype=np.float32),
                "face": valid_face,
            },
            {
                "fps": 20.0,
                "joints": valid_joints,
                "face": np.zeros((51,), dtype=np.float32),
            },
        )
        for bad_payload in invalid_shapes:
            with self.assertRaises(ValueError):
                adapter.resample_and_map(bad_payload)

        # Valid N=1 single-frame 20 fps -> 30 fps conversion continues passing
        n1_payload = {
            "fps": 20.0,
            "joints": np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (1, 63, 1)),
            "face": np.full((1, 51), 0.25, dtype=np.float32),
            "stage": "listening",
        }
        out_n1 = adapter.convert_sample(n1_payload)
        self.assertEqual(out_n1["joints"].shape, (2, 42, 4))
        self.assertEqual(out_n1["face"].shape, (2, 51))
        self.assertTrue(np.isfinite(out_n1["joints"]).all())
        self.assertTrue(np.isfinite(out_n1["face"]).all())
        n1_norms = np.linalg.norm(out_n1["joints"], axis=-1)
        np.testing.assert_allclose(n1_norms, np.ones_like(n1_norms), atol=1e-5)

    def test_beat2_4stage_textgrid_rms_fallback_and_split_isolation(self):
        adapter = Beat2DialogueAdapter(ROOT / "tests/fixtures/dialogue", window_len=64)
        all_wins = adapter.load_windows()
        self.assertGreater(len(all_wins), 0)
        first_200_stages = {w["stage"] for w in all_wins[:200]}
        self.assertEqual(first_200_stages, set(VALID_STAGES))

        val_wins = adapter.load_windows(split="val")
        test_wins = adapter.load_windows(split="test")
        train_wins = adapter.load_windows(split="train")
        self.assertTrue(any(w["vad_method"] == "textgrid" for w in test_wins))
        self.assertTrue(any(w["vad_method"] == "rms_vad" for w in val_wins))

        train_spk = {w["speaker"] for w in train_wins}
        val_spk = {w["speaker"] for w in val_wins}
        test_spk = {w["speaker"] for w in test_wins}
        self.assertEqual(train_spk & val_spk, set())
        self.assertEqual(train_spk & test_spk, set())
        self.assertEqual(val_spk & test_spk, set())

    def test_h3_visible_only_rule_and_context_augmentor(self):
        src = (ROOT / "training/datasets_dialogue.py").read_text(encoding="utf8")
        self.assertNotIn("blocks.24", src)
        self.assertNotIn("blocks.36", src)

        aug = MultiIntentContextAugmentor(ROOT / "tests/fixtures/dialogue")
        for sp in ("train", "val", "test"):
            h3_rows = aug.load_h3_visible_rows(split=sp)
            self.assertGreater(len(h3_rows), 0)
            for row in h3_rows:
                self.assertNotIn("teacher", row)
                self.assertNotIn("latent_t", row)
                self.assertIn("audio", row)
                self.assertIn("y", row)
                self.assertIn("mask", row)
        self.assertGreater(len(aug.load_cavfa_rows("val")), 0)
        self.assertGreater(len(aug.load_cavfa_rows("test")), 0)
        self.assertIsNotNone(aug.load_context_pair_cache())

    def test_parse_textgrid_malformed_tokens_and_rms_vad_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corrupt_tg = tmp_path / "corrupt.TextGrid"
            corrupt_tg.write_text(
                'File type = "ooTextFile"\n'
                'name = "words"\n'
                'xmin = .\nxmax = 1.0\ntext = "dot"\n'
                'xmin = 1.2.3\nxmax = 2.0\ntext = "multi"\n'
                'xmin = +-\nxmax = 2.0\ntext = "sign"\n'
                'xmin = e\nxmax = 2.0\ntext = "exp"\n'
                'xmin = 0.0\nxmax = 1e400\ntext = "inf"\n'
                'xmin = 5.0\nxmax = 2.0\ntext = "inv"\n',
                encoding="utf8",
            )
            self.assertEqual(parse_textgrid_words(corrupt_tg), [])
            self.assertEqual(Beat2DialogueAdapter.parse_textgrid(corrupt_tg), [])
            self.assertEqual(Beat2DialogueAdapter(tmp_path).parse_textgrid(corrupt_tg), [])

            mixed_tg = tmp_path / "mixed.TextGrid"
            mixed_tg.write_text(
                corrupt_tg.read_text(encoding="utf8")
                + 'xmin = 0.25\nxmax = 0.75\ntext = "ni_hao"\n',
                encoding="utf8",
            )
            self.assertEqual(parse_textgrid_words(mixed_tg), [(0.25, 0.75, "ni_hao")])
            self.assertEqual(Beat2DialogueAdapter.parse_textgrid(mixed_tg), [(0.25, 0.75, "ni_hao")])

            # Direct _speech_mask_from_textgrid must tolerate non-finite or huge finite bounds without OverflowError
            mask = _speech_mask_from_textgrid(
                [
                    (0.0, float("inf"), "inf"),
                    (float("nan"), 1.0, "nan"),
                    (5.0, 2.0, "inv"),
                    (0.0, 1e308, "huge"),
                ],
                n_frames=30,
                fps=30,
            )
            self.assertEqual(mask.shape, (30,))
            self.assertTrue(bool(mask.all()))

            # End-to-end Beat2DialogueAdapter loading with corrupt TextGrid must fall back to rms_vad
            prep_dir = tmp_path / "cache" / "prepared"
            cap_dir = tmp_path / "cache" / "captures"
            tg_dir = cap_dir / "zh" / "99_bad_2_1_1"
            prep_dir.mkdir(parents=True, exist_ok=True)
            tg_dir.mkdir(parents=True, exist_ok=True)
            (tg_dir / "alignment.TextGrid").write_text(corrupt_tg.read_text(encoding="utf8"), encoding="utf8")

            n_frames = 30
            audio = np.zeros((n_frames, AUDIO_DIM), dtype=np.float32)
            audio[:15, 64] = -1.2
            audio[15:, 64] = -0.2
            y = np.zeros((n_frames, 51 + 42 * 4), dtype=np.float32)
            y[:, 51 + 3 :: 4] = 1.0
            m = np.ones((n_frames, 51 + 42 * 4), dtype=bool)
            np.savez(prep_dir / "beat_99_bad_2_1_1.npz", audio=audio, y=y, mask=m)
            (prep_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "recordings": [
                            {
                                "source": "BEAT",
                                "speaker": "99",
                                "language": "zh",
                                "split": "val",
                                "text": "测试",
                                "history": "",
                                "file": "beat_99_bad_2_1_1.npz",
                            }
                        ]
                    }
                ),
                encoding="utf8",
            )
            (cap_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "recordings": [
                            {
                                "id": "99_bad_2_1_1",
                                "speaker": "99",
                                "language": "zh",
                                "alignment": "zh/99_bad_2_1_1/alignment.TextGrid",
                            }
                        ]
                    }
                ),
                encoding="utf8",
            )
            wins = Beat2DialogueAdapter(tmp_path / "cache", window_len=16).load_windows(split="val")
            self.assertGreater(len(wins), 0)
            self.assertTrue(all(w["vad_method"] == "rms_vad" for w in wins))

    def test_tier5_textgrid_mask_and_resample_invalid_bounds(self) -> None:
        intervals = [(0.0, 1.0, "ni_hao")]
        for bad_n in (-5, -1, 0):
            mask = _speech_mask_from_textgrid(intervals, bad_n, 30)
            self.assertEqual(mask.shape, (0,))
            self.assertEqual(mask.dtype, bool)

        for bad_fps in (0, -30, 0.0, float("nan"), float("inf"), float("-inf"), True):
            mask = _speech_mask_from_textgrid(intervals, 30, bad_fps)
            self.assertEqual(mask.shape, (30,))
            self.assertEqual(mask.dtype, bool)
            self.assertFalse(bool(mask.any()))

        huge_fps_mask = _speech_mask_from_textgrid(intervals, 30, 1e308)
        self.assertEqual(huge_fps_mask.shape, (30,))
        self.assertTrue(bool(huge_fps_mask.all()))

        arr = np.ones((4, 51), dtype=np.float32)
        quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 42, 1))
        for bad_n in (-3, -1, 0):
            r_lin = _resample_linear(arr, bad_n)
            self.assertEqual(r_lin.shape, (0, 51))
            r_q = _resample_quats_nlerp(quats, bad_n)
            self.assertEqual(r_q.shape, (0, 42, 4))


class DialogueModelAndPipelineTests(unittest.TestCase):
    def test_pytorch_vs_4input_onnx_parity_and_device_guard(self):
        model = DialogueHierarchicalStudent(width=128).eval()
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = export_dialogue_onnx(model, Path(tmp), "H-dialogue-test")
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.assertEqual([i.name for i in sess.get_inputs()], ["audio", "embedding", "style_noise", "state"])
            self.assertEqual([o.name for o in sess.get_outputs()], ["motion", "next_state"])

            for t_len in (1, 4, 24):
                aud = torch.randn(1, t_len, AUDIO_DIM)
                emb = torch.randn(1, DIM)
                noi = torch.randn(1, STYLE)
                st = torch.zeros(2, 1, 128)
                with torch.inference_mode():
                    pt_m, pt_s = model(aud, emb, noi, st)
                ort_m, ort_s = sess.run(
                    None,
                    {
                        "audio": aud.numpy(),
                        "embedding": emb.numpy(),
                        "style_noise": noi.numpy(),
                        "state": st.numpy(),
                    },
                )
                np.testing.assert_allclose(ort_m, pt_m.numpy(), atol=3e-5)
                np.testing.assert_allclose(ort_s, pt_s.numpy(), atol=3e-5)

        # VRAM guard must fall back to CPU if free < 2 GiB
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
            "torch.cuda.mem_get_info", return_value=(512 * 1024**2, 12288 * 1024**2)
        ):
            dev, info = select_device("auto")
            self.assertEqual(dev.type, "cpu")
            self.assertEqual(info["selected"], "cpu")

    def test_smoke_cli_does_not_touch_baseline_selection(self):
        sel_before = (ROOT / "assets/models/selection.json").read_bytes()
        base_pt_mtime = (ROOT / "assets/models/H-dialogue-w128-s23.pt").stat().st_mtime_ns
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "training/train_dialogue_control.py"),
                    "--smoke",
                    "--cache", str(ROOT / "tests/fixtures/dialogue"),
                    "--steps",
                    "3",
                    "--out-dir",
                    tmp,
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertTrue((Path(tmp) / "H-dialogue-w128-s23.pt").is_file())
            self.assertTrue((Path(tmp) / "H-dialogue-w128-s23.onnx").is_file())
            self.assertTrue((Path(tmp) / "H-dialogue-w128-s23.json").is_file())
            meta = json.loads((Path(tmp) / "H-dialogue-w128-s23.json").read_text(encoding="utf8"))
            self.assertLess(meta["peak_vram_mb"], 1536.0)
        self.assertEqual((ROOT / "assets/models/selection.json").read_bytes(), sel_before)
        self.assertEqual((ROOT / "assets/models/H-dialogue-w128-s23.pt").stat().st_mtime_ns, base_pt_mtime)

    def test_eval_report_schema_and_quantitative_thresholds(self):
        report_path = ROOT / "tests/fixtures/dialogue-control-eval.json"
        rep = json.loads(report_path.read_text(encoding="utf8"))
        for key in ("real_heldout", "synthetic_h3", "baseline_vs_trained", "dataset_sources"):
            self.assertIn(key, rep)
        rh = rep["real_heldout"]
        self.assertLess(rh["listening_jaw_open"], 0.03)
        self.assertLess(rh["pre_speech_lead_err_ms"], 50.0)
        self.assertLessEqual(rh["jaw_lag_ms"], 33.33)
        self.assertGreaterEqual(rh["bilabial_hit"], 0.90)
        self.assertLessEqual(rh["tongue_volume_drift"], 0.021)
        for k in ("listening_head_jerk", "turn_transition_jerk", "post_speech_jerk", "oral_29ch_mae", "listening_backchannel_smoothness"):
            self.assertIn(k, rh)
        self.assertIn("mean_nonlip_change", rep["synthetic_h3"])


if __name__ == "__main__":
    unittest.main()
