"""Unit tests for word-level lexical-prosodic phrase expression timing."""
from __future__ import annotations

import unittest

import numpy as np

from runtime.articulation import JawRefiner
from runtime.features import AUDIO_DIM
from runtime.phonetics import OFFSETS, PhoneticCoarticulator
from runtime.phrase_expression_timing import PhraseExpressionTiming, build_lexical_contour
from runtime.rig import FACE


class TestPhraseExpressionTiming(unittest.TestCase):
    def test_lexical_contour_peaks_on_focal_feet_and_dips_on_particles(self) -> None:
        text = "归因，它是连接运动员内心世界与外在表现的桥梁，是推动个人成长、团队协同的隐形引擎。"
        coart = PhoneticCoarticulator(text)
        contour = build_lexical_contour(
            coart.syllables, coart.pause_after, coart._clause_by_syllable, use_bge=True
        )
        chars = [s["char"] for s in coart.syllables]
        joined = "".join(chars)
        idx_chengzhang = joined.index("个人成长")
        idx_xietong = joined.index("团队协同")
        idx_yinqing = joined.index("隐形引擎")
        idx_de = joined.rindex("的")

        w = contour["warmth"]
        v = contour["valley"]
        r = contour["rheme"]

        # "个人成长" and sentence-final rheme "隐形引擎" must exceed middle coordination "团队协同" and particle "的"
        self.assertGreater(float(w[idx_chengzhang : idx_chengzhang + 4].mean()), float(w[idx_xietong : idx_xietong + 4].mean()) + 0.08)
        self.assertGreater(float(w[idx_yinqing : idx_yinqing + 4].mean()), float(w[idx_xietong : idx_xietong + 4].mean()) + 0.10)
        self.assertGreater(float(r[idx_yinqing : idx_yinqing + 4].mean()), 0.35)
        self.assertGreater(float(v[idx_de]), 0.70)

    def test_bit_exact_streaming_chunk_invariance(self) -> None:
        rng = np.random.default_rng(19)
        n = 64
        windows = rng.normal(0.0, 0.35, size=(n, len(OFFSETS), AUDIO_DIM)).astype(np.float32)
        windows[:, :, 64] = rng.uniform(-0.4, 0.6, size=(n, len(OFFSETS))).astype(np.float32)
        windows[:, :, 66] = 0.85
        coart = PhoneticCoarticulator("今天我们一同来看看运动对健康有哪些益处。")
        syl_idx = np.linspace(0, len(coart.syllables) - 1, n).astype(np.int32)
        syl_ph = np.mod(np.linspace(0.0, 8.0, n), 1.0).astype(np.float32)

        batch_pt = PhraseExpressionTiming(coart.syllables, coart.pause_after, coart._clause_by_syllable, use_bge=False)
        c_batch, b_batch = batch_pt.step(windows, syl_idx, syl_ph)

        stream_pt = PhraseExpressionTiming(coart.syllables, coart.pause_after, coart._clause_by_syllable, use_bge=False)
        c_parts, b_parts = [], []
        for i in range(0, n, 3):
            sl = slice(i, i + 3)
            cp, bp = stream_pt.step(windows[sl], syl_idx[sl], syl_ph[sl])
            c_parts.append(cp)
            b_parts.append(bp)

        np.testing.assert_array_equal(np.concatenate(c_parts), c_batch)
        np.testing.assert_array_equal(np.concatenate(b_parts), b_batch)

    def test_negative_emotion_never_recruits_positive_smile(self) -> None:
        rng = np.random.default_rng(7)
        audio = rng.normal(0.0, 0.2, size=(45, AUDIO_DIM)).astype(np.float32)
        audio[:, 64] = 0.35
        audio[:, 66] = 0.85
        base = np.zeros((45, len(FACE)), dtype=np.float32)

        sad_affect = (0.0, 0.0, 0.05, 0.0, 0.90, 0.0, 0.0, 0.0, 0.05, 0.08, 0.18, 0.35, 0.55, 0.15)
        refiner = JawRefiner(
            "这是推动个人成长、团队协同的隐形引擎。",
            valence=-0.80,
            arousal=0.35,
            restraint=0.25,
            affect=sad_affect,
        )
        refiner_no_pt = JawRefiner(
            "这是推动个人成长、团队协同的隐形引擎。",
            valence=-0.80,
            arousal=0.35,
            restraint=0.25,
            affect=sad_affect,
        )
        refiner_no_pt.phrase_timing = None
        out_no_pt = refiner_no_pt.push(audio, base, final=True)

        out = refiner.push(audio, base, final=True)
        sm_l = FACE.index("mouthSmileLeft")
        sm_r = FACE.index("mouthSmileRight")
        np.testing.assert_array_equal(out[:, [sm_l, sm_r]], out_no_pt[:, [sm_l, sm_r]])
        self.assertLess(float(out[:, [sm_l, sm_r]].max()), 0.03)


if __name__ == "__main__":
    unittest.main()
