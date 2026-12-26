"""Closed-loop regression for the conversation, not one audio file or character."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np
import soundfile as sf
from scipy.spatial.transform import Rotation

from runtime.attention import SpatialAttentionController
from runtime.bioframe import BioFrame, JOINT_NAMES
from runtime.bioframe_stream import BioFrameBroadcaster, _NEUTRAL_FRAME_219
from runtime.dialogue_delivery import posture_cost, select_body_style
from runtime.dialogue_intent import delivery_affect
from runtime.dialogue_motion import DialogueMotion
from runtime.listener_focus import ListenerFocus
from runtime.ocular_physiology import DEFAULT_HEAD_WORLD_M, partner_feature_world
from runtime.phrase_intent import NEUTRAL
from runtime.reaction_live import LiveListener
from runtime.reaction_spec import DEFAULT_INTENT
from runtime.rig import FACE, ROOT
from runtime.speaking_intent import resolve_speaking_plan
from runtime.turn_continuity import TurnContinuity


class TestDialogueDelivery(unittest.TestCase):
    def test_acoustic_fixation_packetization_and_distractors(self):
        def play(x, size):
            live = LiveListener("small-timing", 27, DEFAULT_INTENT, "test", dialogue=True)
            return [frame.listener_focus_mm for i in range(0, len(x), size)
                    for frame in live.push(x[i:i+size])]

        pcm, rate = sf.read(ROOT / "tests/fixtures/speech/zh-01-partner.wav", dtype="float32")
        x = np.r_[pcm[-3*rate:], np.zeros(2*rate, "f")]
        a = play(x, 137)
        self.assertEqual(a, play(x, 1600))
        self.assertGreater(len(set(a)), 1)
        self.assertEqual(set(a[-30:]), {(0., 0.)})
        time = np.arange(rate * 2) / rate
        noise = np.random.default_rng(72).normal(0., .08, len(time))
        for distractor in (np.sin(2*np.pi*195*time)*.12, noise, time*0., noise*(time < .065)):
            self.assertEqual(set(play(distractor, 800)), {(0., 0.)})

    def test_pause_and_cue_require_evidence(self):
        f = ListenerFocus()
        x = np.zeros(67)
        x[64:67] = [.3, -.25, .83]
        for _ in range(40):
            f.observe(x, 0., (.5, -.7, .1))
        self.assertEqual(f.point, (0., 0.))
        for _ in range(24):
            f.observe(x, .83, None)
        self.assertEqual(f.point, (-31., 0.))
        x[64] = .7
        f.observe(x, .9, None)
        self.assertEqual(f.point, (0., -70.))
        for _ in range(12):
            f.observe(x, 0., None)
        self.assertEqual(f.point[1], 0.)
        f.observe(x, .7, (.38, -.4, .2))
        self.assertLess(f.point[1], -70.)
        f.observe(x, .7, (.38, .5, .2))
        self.assertEqual(f.point[1], 0.)
        for _ in range(60):
            f.observe(x, 0., None)
        self.assertEqual(f.point, (0., 0.))

    def test_focus_is_local_to_consumed_packet_and_session(self):
        bc = BioFrameBroadcaster(fps=60, udp_enabled=False)
        ctrl = SpatialAttentionController()
        ctrl.attach_to_broadcaster(bc)
        bc.open_listener("first", performance_session="room", dialogue_profile="generic")
        m = bc._turns.dialogue
        now = bc._stream_start_mono
        body = dict(zip(JOINT_NAMES, _NEUTRAL_FRAME_219[51:].reshape(-1, 4).tolist()))
        f = BioFrame(l1_body=body, listener_focus_mm=(31., 0.))
        self.assertNotIn("listener_focus_mm", f.to_dict())
        self.assertIsNone(m.stance())
        frames = [replace(f, seq=k) for k in range(10)]
        bc._recording[1].append(frames, now)
        self.assertIsNone(m.stance())
        shown = bc.emit_tick(1/60, now+.04)
        self.assertIsNotNone(m.stance())
        point = partner_feature_world(ctrl.portrait_partner(), DEFAULT_HEAD_WORLD_M, (31., 0.))
        self.assertLess(point[1], ctrl.interlocutor_world_m[1])
        other = SpatialAttentionController(interlocutor_world_m=[.1, 1.8, 1.])
        self.assertEqual(other.portrait_partner(), [.1, 1.8, 1.])
        np.testing.assert_allclose(shown.l3_organs.gaze_target_world, point)
        self.assertLess(abs(m.orient[1, 1]), abs(m.orient[0, 1]))
        target = [.05, 1.52, .93]
        ctrl.set_attention(target, duration_s=.04, label="interlocutor", now=now+.05)
        manual = bc.emit_tick(1/60, now+.06)
        np.testing.assert_allclose(manual.l3_organs.gaze_target_world, target)
        self.assertIsNone(manual.listener_focus_mm)
        for k in range(5):
            resumed = bc.emit_tick(1/60, now+.08+k/60)
        np.testing.assert_allclose(resumed.l3_organs.gaze_target_world, point)
        bc.open_listener("new", performance_session="other", dialogue_profile="generic")
        self.assertIsNone(bc._turns.dialogue.stance())
        self.assertFalse(bc.append_listener("first", frames))

    def test_context_follows_publication_and_expires(self):
        for fps in (30, 60):
            m = DialogueMotion("generic", 33)
            m.base = m.rest * Rotation.from_euler("x", 4., degrees=True)
            frame = BioFrame()
            frame.clock.stage = "speaking"
            self.assertIsNone(m.stance())
            for k in range(fps):
                frame.timestamp_ms = k * 1000 / fps
                m.commit(frame, frame, live=False)
            current, trace = m.stance()
            self.assertAlmostEqual(current[0, 0], 4.)
            self.assertGreater(trace[0, 0], 2.)
            trace[:] = -4.
            self.assertGreater(m.stance()[1][0, 0], 2.)
            frame.clock.stage = "listening"
            for k in range(13*fps):
                frame.timestamp_ms += 1000 / fps
                m.commit(frame, frame, live=False)
            self.assertIsNone(m.stance())

    def test_physical_criterion_and_disposable_network_state(self):
        baseline = np.zeros((5, 3))
        poses = np.zeros((3, 5, 3))
        poses[:, 0, 0] = [-2., 0., 3.]
        for goal, i in [("loss", 2), ("relief", 0), (None, 1)]:
            self.assertEqual(posture_cost(poses, (baseline, baseline), goal).argmin(), i)
        self.assertEqual(posture_cost(poses, (poses[2], baseline), None).argmin(), 2)
        # An unplayed gesture must never seed another candidate, the caller's
        # audio path, or a later exchange.
        runner = Mock()
        runner.run.return_value = (np.zeros((1, 9, 51+6*len(JOINT_NAMES))), np.ones((2, 1, 128)))
        state = np.zeros((2, 1, 128), "f")
        choice = select_body_style(runner, 19, state, np.zeros((1, 512)), (baseline, baseline), None)
        expected = np.random.default_rng(19).standard_normal((1, 12)).astype("f")
        np.testing.assert_array_equal(choice, expected)
        for call in runner.run.call_args_list:
            self.assertTrue(np.all(call.args[1]["audio"][..., 64] < -2.))
            self.assertFalse(call.args[1]["state"].any())

    def test_only_coordinated_smile_survives_a_handoff(self):
        def play(cheek, enabled=True, opposing=False):
            motion = DialogueMotion("generic", 17)
            motion.contextual = enabled
            turns = TurnContinuity("conversation", motion)
            s = FACE.index("mouthSmileLeft")
            f = BioFrame()
            f.clock.stage = "speaking"
            for side in ("Left", "Right"):
                f.l2_face[FACE.index("mouthSmile" + side)] = .26
                f.l2_face[FACE.index("cheekSquint" + side)] = cheek
            for k in range(40):
                turn = replace(f, timestamp_ms=k * 1000 / 60)
                turns.commit(turns.compose(turn, "speaking"))
            heard = BioFrame()
            if opposing:
                for side in ("Left", "Right"):
                    heard.l2_face[FACE.index("mouthFrown" + side)] = .25
            result = []
            for k in range(40, 400):
                tick = replace(heard, timestamp_ms=k * 1000 / 60)
                shown = turns.compose(tick, "listening")
                turns.commit(shown)
                self.assertEqual(shown.l2_face[FACE.index("jawOpen")], 0.)
                result.append(shown.l2_face[s])
            return result
        sustained = play(.22)
        baseline = play(.22, False)
        self.assertGreater(sustained[34], baseline[34] + .07)
        # Our extra support expires within 3 s. The pre-existing quiet floor
        # has its own 5 s lifetime, so compare to it before testing full rest.
        np.testing.assert_array_equal(sustained[180:], baseline[180:])
        self.assertAlmostEqual(sustained[-1], 0.)
        np.testing.assert_array_equal(play(0.), play(0., False))
        np.testing.assert_array_equal(play(.22, opposing=True), play(.22, False, True))

    def test_actor_notes_respect_stronger_authority(self):
        for note in ("正常语速", "不要微笑", "不带笑意", "先开心再悲伤", "带笑，但有一点难过", "温和地介绍"):
            self.assertIsNone(delivery_affect(note))
        self.assertGreater(delivery_affect("轻轻地微笑")[0], .30)
        self.assertGreater(delivery_affect("意外的惊喜")[3], .1)
        self.assertGreater(delivery_affect("轻声说，有一些失落")[4], .30)
        encoder = Mock()
        encoder.encode.return_value = np.ones(512, "f") / np.sqrt(512.)
        note = "含笑说话"
        plan, _ = resolve_speaking_plan(encoder, None, "收到。", "", delivery_note=note)
        self.assertEqual(plan.affect_source, "delivery")
        self.assertEqual(plan.tts_instruct, note)
        self.assertGreater(plan.affect[0], .32)
        manual, _ = resolve_speaking_plan(encoder, None, "收到。", "", delivery_note=note,
                                           affect=NEUTRAL.tolist())
        self.assertEqual(manual.affect_source, "explicit")
        self.assertNotEqual(manual.tts_instruct, note)
        self.assertEqual(manual.affect[0], 0.)
