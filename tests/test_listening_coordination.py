"""Quiet movement, speech direction, and the exact boundaries of a live handoff."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from runtime.action_director import ActionPlan
from runtime.bioframe import BioFrame, JOINT_NAMES, ListenerObservation
from runtime.bioframe_stream import _NEUTRAL_FRAME_219
from runtime.dialogue_delivery import Delivery, select_body_style
from runtime.dialogue_intent import delivery_quality
from runtime.dialogue_motion import DialogueMotion
from runtime.listener_coordination import ListenerCadence, ListeningGesture, MUSCLES, STEPS, dictionary
from runtime.listener_response import appraisal
from runtime.reaction_live import LiveListener
from runtime.reaction_spec import DEFAULT_INTENT
from runtime.rig import FACE, ROOT
from runtime.turn_continuity import TurnContinuity


def spoken(*, smile=.28, cheek=.23, mood=.24):
    f = BioFrame()
    f.clock.stage = "speaking"
    f.l0_affect.valence = mood
    for side in ("Left", "Right"):
        f.l2_face[FACE.index("mouthSmile" + side)] = smile
        f.l2_face[FACE.index("cheekSquint" + side)] = cheek
    return f


class TestListening(unittest.TestCase):
    def test_dictionary_starts_at_current_pose_and_is_bounded(self):
        data, features = dictionary()
        self.assertGreater(len(data), 24)
        self.assertEqual(data.shape[1:], (STEPS, len(MUSCLES) + 12))
        self.assertEqual(features.shape, (len(data), 3))
        self.assertFalse(data.flags.writeable or features.flags.writeable)
        self.assertTrue(np.isfinite(data).all())
        np.testing.assert_array_equal(data[:, [0, -1]], 0.)
        self.assertLess(np.abs(data[:, :, :len(MUSCLES)]).max(), .23)
        angles = data[:, :, len(MUSCLES):].reshape(len(data), STEPS, 4, 3)
        speeds = np.linalg.norm(30. * np.diff(angles, axis=1), axis=-1)
        self.assertTrue(np.all(speeds.max(axis=(0, 1)) <= [15.001, 6.001, 8.001, 8.001]))

    def test_paired_handoff_uses_individual_regions_and_forgets_by_wall_time(self):
        from runtime.listener_coordination import brow_release

        gains = np.stack([brow_release(i/60) for i in range(241)])
        self.assertEqual(gains.shape, (241, 5))
        self.assertTrue(np.all(np.diff(gains, axis=0) <= 1.e-8))
        np.testing.assert_array_equal(gains[0], np.ones(5))
        np.testing.assert_array_equal(gains[180:], 0.)
        np.testing.assert_array_equal(gains[:, 1], gains[:, 2])
        np.testing.assert_array_equal(gains[:, 3], gains[:, 4])
        self.assertGreater(np.ptp(gains[90]), .01)

        def reply(age, obs, attending=True, stage="listening", engaged=.49, fps=60):
            motion = DialogueMotion("generic", 27)
            motion.attending = attending
            turns = TurnContinuity("test", motion)
            for i in range(fps + 1):
                f = spoken()
                f.timestamp_ms = 1000*i/fps
                f.l2_face[2:5] = [engaged, .35, .39]
                turns.compose(f, "speech")
                turns.commit(f)
            frame = BioFrame(timestamp_ms=(1+age)*1000, listener_observation=obs)
            frame.clock.stage = stage
            return np.asarray(turns.compose(frame, "mic").l2_face)

        live = ListenerObservation(activity=.85)
        passive = reply(.6, None)
        raised = reply(.6, live)
        self.assertGreater(raised[2], passive[2] + .08)
        np.testing.assert_array_equal(raised[5:], passive[5:])
        np.testing.assert_allclose(raised, reply(.6, live, fps=30), atol=1.e-7)
        np.testing.assert_array_equal(reply(.6, live, False), passive)
        np.testing.assert_array_equal(reply(.6, replace(live, directed=True)), passive)
        np.testing.assert_array_equal(reply(.6, replace(live, cue=-1)), passive)
        np.testing.assert_array_equal(reply(.6, live, stage="speaking"), reply(.6, None, stage="speaking"))
        np.testing.assert_array_equal(reply(3.1, live), reply(3.1, None))
        self.assertEqual(reply(.6, live, engaged=0.)[2], 0.)

    def test_release_fit_excludes_resumed_speech_and_cannot_invent_a_second_peak(self):
        from training.listening_coordination import exchanges, fit_release

        levels = np.full((2, 145), -3.)
        levels[0, 5:55] = levels[1, 55:98] = levels[0, 98:135] = 0.
        face = np.zeros((145, len(FACE)))
        face[20:55, :5] = .3
        face[98:, :5] = .88
        turns = list(exchanges(levels, [(None, face, None)]*2))
        self.assertGreater(len(turns), 0)
        first = turns[0]
        self.assertTrue(np.isfinite(first[:8]).all())
        self.assertTrue(np.isnan(first[8:]).all())
        data = np.tile(np.array([1., .7, .2, .5, -.2])[None, :, None], (5, 1, 3))
        data[0, 3:] = np.nan
        gain = fit_release(data)
        np.testing.assert_allclose(gain[:, 0], [.7, 1/3, 1/3, 0.], atol=1.e-6)
        with self.assertRaises(ValueError):
            fit_release(np.zeros_like(data))

    def test_empty_noise_and_packet_sizes(self):
        x, rate = sf.read(ROOT / "tests/fixtures/speech/zh-01-partner.wav", dtype="float32")
        def play(audio, block):
            live = LiveListener("small-timing", 37, DEFAULT_INTENT, "unit", dialogue=True)
            frames = [f for j in range(0, len(audio), block) for f in live.push(audio[j:j+block])]
            self.assertNotIn("listener_observation", frames[-1].to_dict())
            return [f.listener_observation for f in frames]
        speech = np.r_[x[-3*rate:], np.zeros(rate, "f")]
        a = play(speech, 137)
        self.assertEqual(a, play(speech, 1600))
        beats = sorted({o.beat[0] for o in a if o.beat})
        self.assertTrue(beats)
        self.assertTrue(all(j-i >= 32 for i, j in zip(beats, beats[1:])))
        self.assertTrue(all(o.activity == 0. and not o.beat for o in a[-12:]))
        t = np.arange(rate * 2) / rate
        noise = np.random.default_rng(103).normal(0., .08, len(t))
        for sound in (t*0., np.sin(2*np.pi*188*t)*.14, noise, noise*(t < .05)):
            self.assertFalse(any(o.beat or o.activity for o in play(sound, 720)))
        legacy = LiveListener("small-timing", 37, DEFAULT_INTENT, "unit")
        self.assertTrue(all(f.listener_observation is None for f in legacy.push(speech[:8000])))

    def test_only_recent_voice_can_support_a_laugh(self):
        words = "哈哈哈。"
        for bad in ("哈哈", "他哈哈哈地笑", "如果我说哈哈哈", "可不是嘛。"):
            self.assertIsNone(appraisal(bad, contextual=True), bad)
        self.assertEqual(appraisal("哈哈哈？", contextual=True)[0], "询问")
        self.assertIsNone(appraisal(words))
        cue = appraisal(words, contextual=True)
        self.assertEqual(cue[0], "笑声")
        self.assertIsNone(cue[3])
        f = ListenerCadence()
        x = np.zeros(67)
        x[64:67] = [.42, .21, .8]
        f.observe(x, 0., None, laughter=True)
        self.assertEqual(f.observation.cue, 0)
        for _ in range(15):
            f.observe(x, .8, None)
        f.observe(x, .8, None, laughter=True)
        self.assertEqual(f.observation.cue, 2)
        f.observe(x, .7, (.3, -.5, .2), directed=True, laughter=True)
        self.assertLess(f.observation.cue, 0)
        for _ in range(50):
            f.observe(x, 0., None)
        self.assertEqual(f.observation, ListenerObservation())

        live = LiveListener("small-timing", 29, DEFAULT_INTENT, "test", dialogue=True)
        pending = live.push(np.zeros(751, "f"))
        timing = live.confirm_recognized(cue)
        self.assertEqual(timing["first_hop"], 2)
        self.assertTrue(all(row.listener_observation.cue == 0 for row in pending))
        live.confirm_partner(.35, -.6, 1150)
        later = live.push(np.zeros(3600, "f"))
        self.assertFalse(any(row.listener_observation.cue > 0 for row in later))
        self.assertTrue(any(row.listener_observation.cue < 0 for row in later))

    def test_no_mirroring_or_replaying_the_previous_turn(self):
        action = ListenerObservation((36, .7, .3, 0), 2, 1.)
        for frame in (spoken(smile=0.), spoken(cheek=0.), spoken(mood=-.33), spoken()):
            g = ListeningGesture(43)
            for _ in range(120):
                g.commit(frame, 1/60, False)
            motion = []
            for _ in range(80):
                motion.append(g.advance(1/60, action, np.zeros(3)).copy())
                g.commit(BioFrame(), 1/60, False)
            self.assertEqual(g.count, 1)  # one input held for several display ticks
            self.assertGreater(np.std(motion), .05)
            face = np.zeros(len(FACE))
            g.apply(face)
            if frame.l0_affect.valence > 0 and frame.l2_face[6] and frame.l2_face[43]:
                self.assertGreater(face[43], .25)
                self.assertLessEqual(face[24], .08)
            else:
                self.assertEqual((face[43], face[24]), (0., 0.))
            g.commit(frame, .02, True)
            self.assertEqual(g.warmth, 0.)
            self.assertEqual(g.lift, 0.)
            np.testing.assert_array_equal(g.value, 0.)
            np.testing.assert_array_equal(g.balance, 0.)

    def test_quiet_ending_can_answer_laughter_without_freezing_a_smile(self):
        # A sustained smile, a softly delivered closing phrase and a late
        # recognition. Only an observed partner laugh can recall the peak.
        laugh = ListenerObservation(cue=2)
        def listen(*, cue=laugh, shown=None, veto=None, pause=1.7, count=70):
            g = ListeningGesture(82)
            for _ in range(count):
                g.commit(spoken(), 1/60, False, shown=shown)
            quiet = spoken(smile=.064, cheek=.14)
            for _ in range(114):
                g.commit(quiet, 1/60, False)
            if veto == "opposition":
                g.commit(spoken(mood=-.13), 1/60, False)
            if veto == "new":
                quiet.clock.utterance_id = "another"
                g.commit(quiet, 1/60, False)
            if veto in ("directed", "loss"):
                g.advance(1/60, ListenerObservation(directed=veto == "directed",
                                                   cue=-1 if veto == "loss" else 0), np.zeros(3))
            for _ in range(round(60 * pause)):
                g.advance(1/60, None, np.zeros(3))
                g.commit(BioFrame(), 1/60, False)
            for _ in range(30):
                g.advance(1/60, cue, np.zeros(3))
                g.commit(BioFrame(), 1/60, False)
            return g.lift
        self.assertGreater(listen(), .26)
        self.assertEqual(listen(cue=None), 0.)
        self.assertEqual(listen(count=1), 0.)
        self.assertEqual(listen(shown=spoken(smile=0.)), 0.)
        self.assertEqual(listen(pause=9.5), 0.)
        for conflict in ("directed", "loss", "opposition", "new"):
            self.assertEqual(listen(veto=conflict), 0., conflict)

    def test_lip_contact_and_lost_input_take_priority(self):
        motion = DialogueMotion("generic", 28)
        motion.attending = True
        motion.gesture.lift = .34
        motion.gesture.value[7:13] = .13
        frame = BioFrame(listener_observation=ListenerObservation(activity=1.))
        frame.l3_organs.bilabial_seal = .82
        self.assertEqual(motion.compose(frame).l2_face[22:49], frame.l2_face[22:49])
        frame.l3_organs.bilabial_seal = 0.
        frame.l2_face[29:31] = [.2, .2]
        self.assertEqual(motion.compose(frame).l2_face[43], 0.)
        motion.gesture.commit(frame, .40, False)
        self.assertEqual(motion.gesture.lift, 0.)
        self.assertEqual(motion.gesture.warmth, 0.)

    def test_silent_smile_release_stops_before_audio_even_on_a_late_start(self):
        for lead in (0, 1, 5, 12, 24):
            run = TurnContinuity("a")
            reference = TurnContinuity("b")
            f = BioFrame()
            shown = replace(f, l2_face=list(f.l2_face))
            shown.l2_face[43:45] = [.32, .28]
            run.commit(shown, articulation=f)
            reference.commit(f)
            lift = []
            for k in range(1, 30):
                raw = BioFrame(timestamp_ms=k*1000/60)
                raw.clock.stage = "speaking" if k > lead else "pre_speech"
                raw.clock.sample_index = max(0, (k-lead)*400)
                raw.l2_face[24] = .18
                raw.l2_face[43] = .1
                new = run.compose(raw, "talk")
                prior = reference.compose(raw, "talk")
                run.commit(new)
                reference.commit(prior)
                if k > lead or k >= 9:
                    self.assertEqual(new.l2_face, prior.l2_face)
                else:
                    lift.append(new.l2_face[43] - prior.l2_face[43])
                    np.testing.assert_array_equal(new.l2_face[:43], prior.l2_face[:43])
            if lead:
                self.assertGreater(lift[0], .29)
                self.assertTrue(np.all(np.diff(lift) < 0.))

    def test_last_shown_expression_releases_without_a_microphone_or_retrigger(self):
        def end(mood, *, neutral_last=False, oppose=False, fps=60):
            motion = DialogueMotion("generic", 47)
            step = 1/fps
            current = spoken(mood=mood)
            for k in range(fps):
                motion.gesture.commit(current, step, False, shown=current)
            post = spoken(smile=0. if neutral_last else .22, cheek=.17, mood=mood)
            post.clock.stage = "post_speech"
            for k in range(fps//2):
                motion.gesture.commit(post, step, False, shown=post)
            captures = []
            for k in range(4*fps):
                quiet = BioFrame(timestamp_ms=1000 * step * k)
                if oppose:
                    quiet.l2_face[29:31] = [.24, .24]
                result = motion.compose(quiet)
                captures.append(result.l2_face)
                motion.gesture.commit(quiet, step, False, shown=result)
            return np.asarray(captures)

        warm = end(.2)
        self.assertAlmostEqual(warm[0,43], .22)
        self.assertGreater(warm[60,43], .10)
        self.assertTrue((np.diff(warm[:,43]) <= 1.e-8).all())
        self.assertFalse(warm[-30:,43].any())
        np.testing.assert_allclose(warm[::2, 43], end(.2, fps=30)[:, 43], atol=1e-6)
        self.assertFalse(warm[:,22:43].any())
        self.assertFalse(end(-.2)[:,43].any())
        self.assertFalse(end(.2, neutral_last=True)[:,43].any())
        self.assertFalse(end(.2, oppose=True)[:,43].any())

    def test_a_break_after_sustained_speech_can_release_gaze_once(self):
        from runtime.listener_focus import ListenerFocus

        def listen(n):
            f = ListenerFocus()
            feat = np.zeros(67)
            for k in range(n):
                feat[64:67] = [.2, -.32, .8]
                f.observe(feat, .95, None)
            for k in range(6):
                f.observe(feat, 0., None)
            return f, feat
        short, _ = listen(30)
        self.assertLessEqual(abs(short.point[0]), 31.)
        longer, x = listen(104)
        self.assertGreater(abs(longer.point[0]), 100.)
        self.assertLess(longer.point[1], -86.)
        longer.observe(x, .8, (.4, .6, .2))
        self.assertFalse(longer.aside)
        self.assertEqual(longer.point[1], 0.)
        f, x = listen(104)
        for k in range(45):
            f.observe(x, 0., None)
        self.assertEqual(f.point, (0.,0.))
        self.assertEqual(f.heard, 0.)


class TestMatchedReplay(unittest.TestCase):
    def test_distinguish_local_audio_slip_from_codec_padding(self):
        from tools.check_performance_session import audio_alignment

        source = np.random.default_rng(29).normal(size=8000).astype("f")
        events = [dict(start=0, stop=10), dict(start=10, stop=20)]
        result = audio_alignment(source, np.pad(source, (0, 192)), events)
        self.assertEqual(result["largest_abs_audio_offset_samples"], 0)
        self.assertEqual(result["min_audio_correlation"], 1.)
        shifted = source.copy()
        shifted[4000:] = np.roll(shifted[4000:], 176)
        self.assertEqual(audio_alignment(source, shifted, events)["largest_abs_audio_offset_samples"], 176)
        with self.assertRaises(ValueError):
            audio_alignment(source, source[:-1], events)
        with self.assertRaises(ValueError):
            audio_alignment(source, np.zeros_like(source), events)

    def test_only_observed_corners_can_decay_in_a_silent_lead(self):
        from copy import deepcopy
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tools.check_performance_session import compare_listener_response

        frames = []
        for i, stage in enumerate(["listening"] + ["pre_speech"]*10 + ["speaking", "post_speech"]):
            frame = BioFrame(seq=i, timestamp_ms=1000*i/60)
            frame.clock.stage = stage
            frames.append(frame.to_dict())
        corner = FACE.index("mouthSmileLeft")
        with TemporaryDirectory() as directory:
            path = Path(directory)
            for trial in ("a", "b"):
                (path/trial).mkdir()

            def compare(rows, **options):
                for trial, seq in (("a", frames), ("b", rows)):
                    (path/trial/"frames.json").write_text(json.dumps(seq), encoding="utf8")
                return compare_listener_response(path, "a", "b", **options)

            shown = deepcopy(frames)
            for i, row in enumerate(shown[:9]):
                row["l2_face"][corner] = .27 - .03*i
            self.assertEqual(compare(shown)["pre_speech_corner_frames"], 8)
            for k, slot, value in [(1, corner, .30), (3, corner, -.01), (10, corner, .01),
                                   (1, FACE.index("jawOpen"), .011), (11, corner, .07),
                                   (12, FACE.index("mouthPucker"), .03)]:
                with self.subTest(i=k, slot=slot):
                    bad = deepcopy(shown)
                    bad[k]["l2_face"][slot] = value
                    with self.assertRaises(ValueError):
                        compare(bad)
            for name in ("timestamp_ms", "seq"):
                bad = deepcopy(shown)
                bad[4][name] += 1
                with self.assertRaisesRegex(ValueError, "clock"):
                    compare(bad)
            bad = deepcopy(shown)
            bad[0]["l3_organs"]["bilabial_seal"] = .15
            with self.assertRaisesRegex(ValueError, "Articulation"):
                compare(bad)
            for rows in (frames, shown):
                rows[1]["clock"]["sample_index"] = 400
            with self.assertRaises(ValueError):
                compare(shown)
            shown[1]["l2_face"][corner] = 0.
            with self.assertRaises(ValueError):
                compare(shown, different_cues=True)  # A later reset cannot reopen the lead.


class TestPhysicalDelivery(unittest.TestCase):
    def test_manner_and_affect_do_not_confuse_a_negation_with_an_idiom(self):
        from runtime.dialogue_intent import delivery_affect

        for text in ("忍不住笑了，语气轻快。", "忍俊不禁", "忍不住轻轻地笑"):
            self.assertEqual(delivery_quality(text), "amused")
            self.assertGreater(delivery_affect(text)[0], .32)
        for note in ("不要笑", "她忍不住笑了", "别忍不住笑出声", "如果笑出声", "请念“笑着说”",
                     "不带笑意", "假装开心", "冷笑着说", "忍住笑", "不想开玩笑"):
            self.assertIsNone(delivery_quality(note), note)
            self.assertIsNone(delivery_affect(note), note)
        self.assertEqual(delivery_quality("温柔地轻声说"), "quiet")
        self.assertEqual(delivery_quality("有点不好意思，声音轻下来"), "reserved")
        self.assertEqual(delivery_quality("轻松地打趣"), "playful")

    def test_chunking_and_exclusive_control(self):
        plan = ActionPlan("test", .4, .36, .2, "", gaze_seed=67)
        x = np.zeros((95, 67), "f")
        x[:,64:67] = np.column_stack((.34 + .56 * np.sin(np.arange(len(x))/5.),
                                     np.cos(np.arange(len(x))*.4), np.full(len(x), .87)))
        x[:10,64:] = x[48:58,64:] = [-2., 0., 0.]
        base = np.repeat(_NEUTRAL_FRAME_219[None, :], len(x), axis=0)
        base[:,22:49] = np.random.default_rng(87).random((len(x), 27)) * .4
        initial = np.zeros((len(x), 5), "f")
        initial[19:35] = [1., -5., 2., .2, .4]
        def play(chunk, note):
            d = Delivery(plan, note, None, None)
            motion = base.copy()
            attention = np.concatenate([d.apply(motion[i:i+chunk], x[i:i+chunk], initial[i:i+chunk])
                                        for i in range(0, len(x), chunk)])
            return motion, attention
        for note in ("温柔地轻声说", "有点害羞", "打趣", "忍不住笑了"):
            motion, att = play(95, note)
            for size in (1, 7, 23):
                packet, look = play(size, note)
                np.testing.assert_allclose(motion, packet, atol=1e-6)
                np.testing.assert_allclose(att, look, atol=1e-6)
            np.testing.assert_allclose(motion[:10], base[:10], atol=1.e-6)
            np.testing.assert_array_equal(motion[:,5:51], base[:,5:51])
            np.testing.assert_array_equal(att[19:35], initial[19:35])
            self.assertGreater(abs(motion[:,51:]-base[:,51:]).max(), .003)
            np.testing.assert_allclose(np.linalg.norm(motion[:,51:].reshape(-1, 4), axis=1), 1., atol=1.e-6)
        self.assertGreater(abs(play(95, "温柔地轻声说")[1][50:60,1:3]).max(), 2.)
        np.testing.assert_array_equal(play(95, "平稳介绍")[0], base)
        self.assertFalse(Delivery(plan, "打趣", "loss", None).light)

    def test_probe_uses_only_the_first_available_real_centres(self):
        plan = ActionPlan("test", .4, .33, .2, "")
        stance = (np.zeros((5, 3)), np.zeros((5, 3)))
        runner = Mock()
        runner.run.return_value = (np.zeros((1, 6, 51+6*len(JOINT_NAMES))), np.ones((2, 1, 128)))
        audio = np.random.default_rng(18).standard_normal((22, 67)).astype("f")
        h = np.zeros((2, 1, 128), "f")
        note = Delivery(plan, "打趣", None, stance)
        selected = select_body_style(runner, 12, h, np.zeros((1,512)), stance, "joy", onset=audio, delivery=note)
        self.assertEqual(runner.run.call_count, 24)
        for call in runner.run.call_args_list:
            np.testing.assert_array_equal(call.args[1]["audio"], audio[None,:6])
            self.assertFalse(call.args[1]["state"].any())
        np.testing.assert_array_equal(selected, np.random.default_rng(12).standard_normal((1,12)).astype("f"))
