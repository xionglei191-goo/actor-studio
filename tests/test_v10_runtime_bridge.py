"""Integration tests for V10 60Hz Dual-Pathway + Autonomic BioFrame Runtime Bridge."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from runtime.action_director import ActionPlan
from runtime.attention import SpatialAttentionController
from runtime.bioframe import validate_bioframe
from runtime.bioframe_stream import BioFrameBroadcaster
from runtime.ocular_physiology import BinocularOcularSystem
from runtime.rig import FACE, JOINTS
from runtime.v9_performance import (
    PLUTCHIK_PRESETS,
    V10PerformanceEngine,
    affect_vector_from_plan,
)
from training.train_v10_dual_pathway import AFFECT_DIM, AUDIO_DIM, DualPathwayNeuromuscularV10

ROOT = Path(__file__).resolve().parents[1]


class TestV10RuntimeBridge(unittest.TestCase):
    def test_attended_stage_preserves_current_frame_autonomic_signal(self) -> None:
        from unittest.mock import patch

        bc = BioFrameBroadcaster(udp_enabled=False)
        SpatialAttentionController().attach_to_broadcaster(bc)
        plan = ActionPlan(objective="回忆", archetype="calm_routine", arousal=.3, valence=.1, restraint=.3,
                          tts_instruct="自然地说", speech_blink_scale=.86)
        uid = bc.start_utterance("autonomic", plan, sample_rate=24000, pre_duration_s=.02)
        n = 12
        track = np.repeat(bc._neutral_frame[None], n, axis=0)
        signals = np.tile([.3, .48, .7, .43], (n, 1)).astype("f")
        bc.push_speech_chunk(uid, track, np.zeros((n, 4)), np.zeros(n),
                             sample_start=0, pcm_samples=4800, sample_rate=24000, fps_in=60, autonomic_4=signals)
        with patch.object(bc.ocular, 'step_stage', wraps=bc.ocular.step_stage) as solve:
            for _ in range(7):
                frame = bc.step_frame(1/60)
            self.assertEqual(frame.clock.stage, "speaking")
            self.assertEqual(solve.call_count, 7)
            args = solve.call_args.kwargs
            self.assertEqual(args['speech_blink_scale'], .86)
            np.testing.assert_allclose([args['pupil_delta_mm'], args['blink_inhibit'], args['blink_rebound']], signals[0, 1:])
            bc.interrupt()
            bc.step_frame(1/60)
            args = solve.call_args.kwargs
            self.assertEqual([args['pupil_delta_mm'], args['blink_inhibit'], args['blink_rebound']], [0., 0., 0.])

    def test_sustained_rebound_only_triggers_on_a_new_excursion(self) -> None:
        eye = BinocularOcularSystem(seed=19).left
        eye.next_blink = float('inf')
        for level, count, expected in [(.6, 120, 1), (.38, 8, 1), (.65, 45, 1), (.1, 6, 1), (.6, 30, 2)]:
            for _ in range(count):
                eye.step(1/60, {'blinkRebound': level})
            self.assertEqual(eye.blink_count, expected)

    def test_ocular_autonomic_pupil_and_blink_rebound_coupling(self) -> None:
        oc_base = BinocularOcularSystem(seed=1234)
        oc_micro = BinocularOcularSystem(seed=1234)

        # Advance 0.3s with zero ANS delta -> bit-exact parity!
        s_b = oc_base.step_stage(0.30, stage="speaking", arousal=0.3, restraint=0.8)
        s_m = oc_micro.step_stage(
            0.30, stage="speaking", arousal=0.3, restraint=0.8, pupil_delta_mm=0.0, blink_inhibit=0.0, blink_rebound=0.0
        )
        self.assertEqual(s_b["pupil_mm"], s_m["pupil_mm"])
        self.assertEqual(s_b["upper_lid_l"], s_m["upper_lid_l"])

        # Sympathetic micro-expression pupil boost dilates pupil vs baseline
        for _ in range(12):
            s_b = oc_base.step_stage(1.0 / 60.0, stage="speaking", arousal=0.3, restraint=0.8)
            s_m = oc_micro.step_stage(
                1.0 / 60.0, stage="speaking", arousal=0.3, restraint=0.8, pupil_delta_mm=0.65, blink_inhibit=0.85
            )
        self.assertGreater(s_m["pupil_mm"], s_b["pupil_mm"] + 0.15)

        # Post-suppression blink_rebound triggers compensatory rebound blink closure!
        s_reb = oc_micro.step_stage(
            0.05, stage="speaking", arousal=0.3, restraint=0.8, pupil_delta_mm=0.2, blink_inhibit=0.0, blink_rebound=0.75
        )
        self.assertGreater(s_reb["upper_lid_l"], 0.25)

    def test_v10_streamer_60hz_to_bioframe_broadcaster(self) -> None:
        field_onnx = ROOT / "assets" / "v9" / "models" / "v9-soft-tissue-field.onnx"
        if not field_onnx.is_file():
            self.skipTest("Phase 3A v9-soft-tissue-field.onnx not present")

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = Path(tmp) / "v10-dualpath-60hz.onnx"
            m = DualPathwayNeuromuscularV10(d_model=96, n_layers=2, n_heads=4).eval()
            torch.onnx.export(
                m,
                (
                    torch.zeros((1, 6, AUDIO_DIM)),
                    torch.zeros((1, AFFECT_DIM)),
                    torch.zeros((2, 1, 96)),
                ),
                str(onnx_path),
                input_names=["audio", "affect", "state"],
                output_names=["motion_60", "limbic_43", "next_state"],
                dynamic_axes={
                    "audio": {0: "batch", 1: "frames_30"},
                    "affect": {0: "batch"},
                    "state": {1: "batch"},
                    "motion_60": {0: "batch", 1: "frames_60"},
                    "limbic_43": {0: "batch", 1: "frames_60"},
                    "next_state": {1: "batch"},
                },
                opset_version=17,
                dynamo=False,
            )

            eng = V10PerformanceEngine(perf_onnx=onnx_path)
            aff = affect_vector_from_plan(None, affect_preset="forced_smile")
            streamer = eng.create_streamer(aff, lookback=16, fps=60.0)

            audio_30 = np.random.default_rng(9).standard_normal((10, AUDIO_DIM)).astype(np.float32)
            out = streamer.push(audio_30)
            self.assertEqual(out["face_51_60"].shape, (20, len(FACE)))
            self.assertEqual(out["face_51"].shape, (10, len(FACE)))
            self.assertEqual(out["autonomic_4_60"].shape, (20, 4))
            # Eyelid Authority Rule strictly preserved at both 60Hz and 30Hz!
            self.assertEqual(float(np.max(np.abs(out["face_51_60"][:, 8:10]))), 0.0)
            self.assertEqual(float(np.max(np.abs(out["face_51"][:, 8:10]))), 0.0)

            # Push native 60Hz stream into BioFrameBroadcaster and validate emitted BioFrame v1 packets!
            bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
            plan = ActionPlan(
                objective="掩饰内心失落并保持礼貌微笑",
                archetype="concealed_hurt",
                valence=-0.45,
                arousal=0.52,
                restraint=0.88,
                tts_instruct="语气礼貌克制，略带轻微停顿",
            )
            utt_id = bc.start_utterance("utt-v10-test", plan, sample_rate=24000, pre_duration_s=0.02)
            n_joints = 1 + len(JOINTS)
            quats_60 = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (20, n_joints))
            tr60 = np.column_stack([out["face_51_60"], quats_60]).astype(np.float32)
            bc.push_speech_chunk(
                utt_id,
                tr60,
                out["tongue_4_60"],
                np.zeros(20, dtype=np.float32),
                sample_start=0,
                pcm_samples=8000,
                sample_rate=24000,
                fps_in=60.0,
                autonomic_4=out["autonomic_4_60"],
            )
            # Step past pre_speech into 60Hz speaking frames
            for _ in range(8):
                frame = bc.step_frame(1.0 / 60.0)
                validate_bioframe(frame)
            self.assertEqual(frame.clock.stage, "speaking")


if __name__ == "__main__":
    unittest.main()
