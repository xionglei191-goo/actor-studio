import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from runtime import serve
from runtime.action_director import ActionPlan
from runtime.attention import SpatialAttentionController
from runtime.bioframe_stream import _NEUTRAL_FRAME_219, BioFrameBroadcaster
from runtime.expression_intent import Intention, local_cues
from runtime.expression_state import SCALE, SLOTS, Predictor, SpeakerReference, weights
from runtime.expressive_motion import (
    ExpressionMotion,
    ListeningMotion,
    apply_motion,
    limit_corners,
)
from runtime.phrase_intent import NEUTRAL, primary
from training.fit_expression_state import labels, split_sessions


def plan(**kw):
    return replace(ActionPlan("demo", 0.22, 0.0, 0.1, "", affect=tuple(NEUTRAL)), **kw)


def phones(n):
    return {
        "bilabial_stiffness": np.zeros(n),
        "labiodental_stiffness": np.zeros(n),
        "rounding_stiffness": np.zeros(n),
        "speech_gate": np.ones(n),
    }


class ExpressionStateTests(unittest.TestCase):
    def test_plateau_retains_direction_in_both_bands_combined(self):
        v = np.zeros((900, 16))
        v[375:525, 0] = 0.4
        m = np.ones((900, 6), bool)
        a, b, _, _, _ = labels(v, m)
        left, right, *_ = labels(v[:, [1, 0, *range(2, 16)]], m)
        np.testing.assert_allclose(((a + b) * SCALE)[450, :2], [0.4, 0.0], atol=1.0e-6)
        np.testing.assert_allclose(((left + right) * SCALE)[450, :2], [0.0, 0.4], atol=1.0e-6)
        old = v[:, :2].mean(1)
        # Less than 0.1% of the intended plateau survives the previous short-change target.
        residual = (gaussian_filter1d(old, 1.35) - gaussian_filter1d(old, 22))[450]
        self.assertLess(abs(residual) / old[450], 0.001)

    def test_blink_and_visual_gaps_never_leak_into_neighboring_labels(self):
        m = np.ones((400, 6), bool)
        m[60:97] = False
        m[120:137, 1] = False
        track = np.random.default_rng(63).normal(size=(400, 16))
        a = labels(track, m)
        track[60:97] = 999
        track[120:137, 2:4] = 999
        for expected, observed in zip(a, labels(track, m), strict=True):
            np.testing.assert_array_equal(expected, observed)

    def test_session_ids_do_not_cross_partitions(self):
        takes = {k: {"role": k, "id": k, "channel_id": "c"} for k in ("train", "validation", "test")}
        self.assertEqual(split_sessions(takes), (["train"], "validation", "test"))
        takes["test"]["id"] = "train"
        self.assertRaises(ValueError, split_sessions, takes)

    def test_speaker_reference_ignores_silence_and_stream_boundaries(self):
        a = np.ones((100, 15), "f")
        a[:, 5] = np.linspace(0.1, 0.9, 100)
        a[35:60, 4] = -3.0
        shifted = a.copy()
        shifted[:, 5] += 0.45
        ref = SpeakerReference()
        both = np.vstack([ref.apply(r, True) for r in np.split(a, [1, 11, 48, 55])])
        np.testing.assert_allclose(both, SpeakerReference().apply(shifted, True), atol=2.0e-6)

    def test_invalid_or_unstable_profile_rejected(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.npz"
            for k, v in (
                ("pause_A", np.ones((32, 16))),
                ("speech_scale", np.full(16, np.nan)),
                ("base_hash", "wrong"),
            ):
                np.savez(p, **{**weights(), k: v})
                self.assertRaises(ValueError, Predictor, p)
        self.assertRaises(ValueError, Predictor().predict, np.ones((2, 65)))

    def test_semantic_choices_and_manual_priority(self):
        self.assertEqual(local_cues("请稍等一下，我看看手机上的消息。")[0].action, "check")
        self.assertEqual(local_cues("你猜，我找到了什么？")[0].action, "invite")
        self.assertFalse(any(c.warmth for c in local_cues("我一直记得她伤心的眼泪。")))
        self.assertFalse(local_cues("记得把报告发给我。"))
        for owner in ("explicit", "timeline", "style"):
            state = Intention(plan(affect_source=owner), "你猜，收到消息了吗？")
            self.assertFalse(state.cues)
        self.assertFalse(Intention(plan(), "你猜猜？", scored=True).cues)

    def test_one_syllable_alignment_overshoot_holds_then_releases(self):
        state = Intention(plan(), "你猜猜？我还有一条线索。")
        for i in range(24):
            state.step(i // 8, 0, 0)
        start = state.step(3, 0.33, 0.0)[0][0]
        early = state.step(-1, 0.0, 0.3)[0][0]
        late = state.step(-1, 0.0, 4.0)[0][0]
        self.assertGreater(start, 0.4)
        self.assertAlmostEqual(early, start)
        self.assertLess(late, 0.08)
        state.step(5, 0, 0)
        self.assertEqual(state.step(1, 0, 0)[0][0], 0.0)

    def test_contact_rounding_and_blink_veto(self):
        n = 32
        q = np.tile(_NEUTRAL_FRAME_219, (n, 1))
        q[:, :51] = 0.08
        q[:10, 8:10] = 1.0
        q[14:16, 35:37] = 1.0
        q[16:18, 37] = 1.0
        phon = phones(n)
        phon["labiodental_stiffness"][18:20] = 0.6
        seal = np.zeros(n)
        seal[10:14] = 0.25
        before = q.copy()
        apply_motion(q, np.full((n, 21), 0.22), seal, 1.0, phon, np.zeros(7))
        limit_corners(q, seal, phon, None, 1)
        np.testing.assert_array_equal(q[10:20, 43:45], before[10:20, 43:45])
        np.testing.assert_array_equal(q[:10, [6, 7, 18, 19]], before[:10, [6, 7, 18, 19]])
        keep = list(set(range(51)) - set(SLOTS) - {6, 7})
        np.testing.assert_array_equal(q[:, keep], before[:, keep])

    def test_soft_limit_spares_small_movements(self):
        q = np.tile(_NEUTRAL_FRAME_219, (2, 1))
        q[:, 43:45] = np.array([0.17, 0.9])[:, None]
        apply_motion(q, np.zeros((2, 21)), np.zeros(2), 1.0)
        self.assertAlmostEqual(float(q[0, 43]), 0.17)
        self.assertLess(float(q[1, 43]), 0.39)
        self.assertGreater(float(q[1, 43]), 0.3)

    def test_full_stack_chunked_replay_both_clocks(self):
        rng = np.random.default_rng(23)
        n = 340
        x = rng.normal(size=(n, 67)).astype("f")
        x[115:260, 64] = -3.0

        def run(parts, seed):
            engine = ExpressionMotion(plan(gaze_seed=seed), "你猜猜？我想想。")
            tracks = []
            gazes = []
            native = []
            for ix in parts:
                m = len(ix)
                clock = SimpleNamespace(
                    last_syllable_indices=ix // 14, last_syllable_phases=(ix % 14) / 14.0
                )
                data = np.tile(_NEUTRAL_FRAME_219, (m, 1))
                phon = phones(m)
                seal = (ix % 33 == 0).astype("f")
                gazes.append(engine.apply(data, x[ix], clock, phon, seal, None))
                tracks.append(data)
                f = np.repeat(data[:, :51], 2, axis=0)
                engine.apply_native(f, seal, phon)
                native.append(f)
            return np.vstack(tracks), np.vstack(gazes), np.vstack(native)

        ids = np.arange(n)
        a = run([ids], 8)
        b = run(np.split(ids, [1, 8, 38, 76, 110, 200, 223, 264, 336]), 8)
        for expected, observed in zip(a, b, strict=True):
            np.testing.assert_allclose(expected, observed, atol=5.0e-6)
        self.assertGreater(np.std(a[0][168:250, 2]), 0.001)
        self.assertGreater(abs(a[0] - run([ids], 14)[0]).max(), 0.01)
        self.assertTrue(np.all(np.isfinite(a[0])))

    def test_quiet_clock_is_independent_of_drawing_rate(self):
        series = []
        for fps in (30, 60):
            idle = ListeningMotion(plan())
            samples = []
            for _ in range(fps * 7):
                frame = _NEUTRAL_FRAME_219.copy()
                idle.apply(frame, 1 / fps)
                samples.append(frame)
            series.append(np.asarray(samples))
        np.testing.assert_allclose(series[0], series[1][1::2], atol=1e-6)
        self.assertGreater(np.ptp(series[0][90:, 2]), 0.01)

    def test_real_listener_and_new_classic_turn_do_not_share_state(self):
        actor = BioFrameBroadcaster(udp_enabled=False)
        intent = plan(affect=tuple(primary(0, 0.6)))
        idle = ListeningMotion(intent)
        actor.start_utterance("new", intent, listening_motion=idle)
        actor.interrupt("new")
        for _ in range(120):
            actor.step_frame(1 / 60)
        self.assertEqual(idle.response.noise.ticks, 60)
        actor.start_utterance("other", intent)
        actor.interrupt("other")
        for _ in range(60):
            actor.step_frame(1 / 60)
        self.assertEqual(idle.response.noise.ticks, 60)

    def test_spatial_attention_forwards_live_cues_and_clears_them_after_stop(self):
        actor = BioFrameBroadcaster(udp_enabled=False, fps=60)
        SpatialAttentionController().attach_to_broadcaster(actor)
        idle = ListeningMotion(plan())
        uid = actor.start_utterance("live", plan(), listening_motion=idle)
        cue = np.array([0.9, 3.0, -7.0, 0.04, 0.0])
        actor.push_speech_chunk(
            uid,
            np.tile(_NEUTRAL_FRAME_219, (48, 1)),
            np.zeros((48, 4)),
            np.zeros(48),
            sample_start=0,
            pcm_samples=48 * 800,
            sample_rate=24000,
            attention_curve=np.tile(cue, (48, 1)),
        )
        actor.finish_utterance(uid)
        reactions = []
        original = actor.ocular.step_stage

        def tap(*args, **kwargs):
            reactions.append(kwargs.get("reaction"))
            return original(*args, **kwargs)

        actor.ocular.step_stage = tap
        for _ in range(40):
            actor.step_frame(1 / 60)
        np.testing.assert_allclose(reactions[-1], cue)
        self.assertEqual(idle.response.noise.ticks, 0)
        actor.interrupt(uid)
        actor.step_frame(1 / 30)
        self.assertIsNone(reactions[-1])
        self.assertEqual(idle.response.noise.ticks, 1)

    def test_optional_request(self):
        for value in ("classic", "continuous"):
            self.assertIsNone(serve._validate_affect_params({"expression_profile": value}))
        for value in (None, {}, "custom", 12, False):
            self.assertEqual(
                serve._validate_affect_params({"expression_profile": value}), "invalid expression_profile"
            )
