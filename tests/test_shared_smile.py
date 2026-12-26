"""An actor note and the audio can share a pull without duplicating it."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from runtime.action_director import ActionPlan
from runtime.acting import ActingDirector
from runtime.bioframe_stream import _NEUTRAL_FRAME_219
from runtime.dialogue_intent import delivery_span
from runtime.expressive_motion import ExpressionMotion, SharedSmile, apply_motion
from runtime.phrase_intent import NEUTRAL, primary
from runtime.speaking_intent import resolve_speaking_plan


class SharedSmileTests(unittest.TestCase):
    def test_scope_is_an_acting_beat_on_an_existing_break(self):
        encoder = Mock()
        encoder.encode.return_value = np.ones(512, "f") / np.sqrt(512.)
        words = "雨停了，我们去散步吧。"
        note = "语速自然。前半句认真，后半句带笑。"
        plan, _ = resolve_speaking_plan(encoder, None, words, "", delivery_note=note)
        self.assertEqual(plan.affect_source, "delivery")
        self.assertEqual(plan.tts_instruct, note)
        self.assertFalse(plan.affect_keys)
        beat, = ActingDirector(plan, words).beats
        self.assertEqual((beat.start, beat.stop, beat.kind), (3, 9, "joy"))
        self.assertEqual(delivery_span("开头有点笑意，后半句平静。", words), (0, 3))
        self.assertEqual(delivery_span(note, "太阳出来了"), (2, 5))
        self.assertEqual(ActingDirector(plan, words, []).beats, ())

    def test_scope_requires_a_plain_and_a_directed_half(self):
        for note in ("开头微笑。", "开头悲伤，后半句开心。", "前面平静，后半句不要微笑",
                     "他前半句说‘你好’，后半句带笑。", "后半句带笑。"):
            self.assertIsNone(delivery_span(note, "今天出发。"))
        self.assertIsNone(delivery_span("前面认真，后半句带笑。", "好。"))

    def test_unscored_automatic_intentions_only(self):
        plan = ActionPlan("test", .4, .2, .1, "", affect=tuple(primary(0, .42)))
        def active(p, **kw):
            return ExpressionMotion(p, "今天出发。", coordinated=True, **kw).shared is not None
        self.assertTrue(active(plan))
        self.assertFalse(active(plan, scored=True))
        self.assertIsNone(ExpressionMotion(plan, "今天出发。").shared)
        for name in ("style", "explicit", "preset", "timeline"):
            self.assertFalse(active(replace(plan, affect_source=name)))
        for a in (NEUTRAL, primary(2, .55), primary(4, .36)):
            self.assertFalse(active(replace(plan, affect=tuple(a))))

    def test_sound_cannot_choose_intent_and_a_pause_releases_gradually(self):
        state = SharedSmile("")
        row = np.zeros(35)
        row[:2] = row[32] = 1.
        for _ in range(30):
            self.assertEqual(state.step(row, NEUTRAL, 0.), 0.)
        joy = primary(0, .4)
        for _ in range(30):
            before = state.step(row, joy, 0.)
        short = state.step(row, joy, 1.)
        for _ in range(30):
            after = state.step(row, joy, 1.)
        self.assertLess(before, short)
        self.assertLess(short, before + .1)
        self.assertGreater(after, short + .2)

    def test_compression_never_recruits_or_reschedules_other_muscles(self):
        original = np.tile(_NEUTRAL_FRAME_219, (4, 1))
        original[:, :51] = .09
        original[:, 43:45] = [[.06, .04], [.13, .19], [.42, .48], [.7, .6]]
        original[:, [6, 7, 18, 19]] = .31
        original[2, 8] = 1.
        original[3, 37] = 1.
        alt = original.copy()
        for x, overlap in ((original, None), (alt, np.full((4, 1), .6))):
            apply_motion(x, np.zeros((4, 21)), np.zeros(4), 1., coordinated=True, overlap=overlap)
        same = list(set(range(51)) - {6, 7, 18, 19, 43, 44})
        np.testing.assert_array_equal(alt[:, same], original[:, same])
        self.assertTrue((alt[:, 43:45] <= original[:, 43:45]).all())
        np.testing.assert_equal(alt[0, 43:45], original[0, 43:45])
        self.assertAlmostEqual(float(alt[1, 44] - alt[1, 43]), .06, places=6)
        np.testing.assert_equal(alt[2, [6, 7, 18, 19]], original[2, [6, 7, 18, 19]])

    def test_packet_boundaries_do_not_replay_evidence(self):
        n = 93
        rng = np.random.default_rng(17)
        x = rng.normal(size=(n, 67)).astype("f")
        x[37:52, 64] = -3.
        plan = ActionPlan("test", .4, .2, .1, "轻声，带着笑意。",
                          affect=tuple(primary(0, .35)), affect_source="delivery")

        def run(parts):
            engine = ExpressionMotion(plan, "今天出发。", coordinated=True)
            rows = []
            for idx in parts:
                clock = SimpleNamespace(last_syllable_indices=idx // 25,
                                        last_syllable_phases=(idx % 25) / 25.)
                engine.advance(x[idx], clock)
                rows.append(engine.overlap)
            return np.concatenate(rows)
        ids = np.arange(n)
        np.testing.assert_allclose(run([ids]), run(np.split(ids, [1, 3, 24, 41, 77, 92])), atol=1.e-6)
