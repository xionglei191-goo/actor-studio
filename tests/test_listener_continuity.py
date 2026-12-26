"""Causal listening, controlled handoffs and actor replies on the local rig."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
import soundfile as sf
from scipy.spatial.transform import Rotation

from runtime.action_director import ActionPlan
from runtime.acting import ActingDirector
from runtime.bioframe import BioFrame
from runtime.bioframe_stream import _NEUTRAL_FRAME_219
from runtime.dialogue_intent import partner_event, reply_attitude
from runtime.dialogue_motion import DialogueMotion
from runtime.listener_response import MonoMotion, _gesture_axes, appraisal
from runtime.ocular_physiology import BinocularOcularSystem
from runtime.phrase_intent import NEUTRAL
from runtime.reaction_control import ListeningEvidence
from runtime.reaction_live import LiveListener
from runtime.reaction_spec import DEFAULT_INTENT
from runtime.rig import FACE, ROOT


class TestListenerContinuity(unittest.TestCase):
    def test_persistent_evidence_needs_recent_variable_received_voice(self):
        gate = ListeningEvidence()
        x = np.zeros(67)
        x[66] = .95
        p = np.array([.17, .22, .9])
        for _ in range(18):
            gate.observe(x, (True, False))
            self.assertFalse(gate.select(p).any())
        for i in range(4):
            x[64] = .2 if i % 2 else -.4
            gate.observe(x, (True, False))
        self.assertFalse(gate.select(p).any())
        # Two observations still fall below the body threshold.
        self.assertEqual(gate.select(p)[0], 0.)
        self.assertTrue((gate.select(p) > 0.).all())
        gate.observe(x, (True, True))
        self.assertFalse(gate.select(p).any())
        self.assertEqual(len(gate.support), 0)
        for _ in range(5):
            gate.observe(x, (False, False))
        self.assertFalse(gate.select(np.ones(3)).any())

    def test_real_audio_across_packet_sizes_and_negative_controls(self):
        speech, rate = sf.read(ROOT/'tests/fixtures/speech/zh-01-partner.wav', dtype='float32')
        self.assertEqual(rate, 16000)
        # The partner starts speaking only in the second half of this duplex take.
        speech = speech[-3*rate:]
        def play(pcm, packet, enabled=True):
            v = LiveListener('small-timing', 11, DEFAULT_INTENT, 'test', dialogue=enabled)
            frames = [f for i in range(0, len(pcm), packet) for f in v.push(pcm[i:i+packet])]
            return np.array([f.l1_body['Head'] for f in frames]), v.ctrl.evidence
        head, gate = play(speech, 137)
        other, _ = play(speech, 1600)
        np.testing.assert_allclose(head, other, atol=1.e-6)
        self.assertGreater(gate.accepted[0], 0)
        quiet, _ = play(speech*0., 1600)
        self.assertGreater(abs(head-quiet).max(), .0001)
        time = np.arange(len(speech))/rate
        noise = np.random.default_rng(11).normal(0., .08, len(time))
        for sound in (np.sin(time*2*np.pi*195)*.12, noise, speech*0, noise*(time < .065)):
            pose, gate = play(sound, 1600)
            np.testing.assert_array_equal(gate.accepted, 0)
            np.testing.assert_allclose(pose, quiet, atol=1.e-7)
        self.assertIsNone(play(speech[:100], 100, False)[1])

    def test_reaction_choice_uses_attitude_and_does_not_replay_same_take(self):
        x = np.zeros(67)
        x[64:67] = [.3, .35, .81]
        motion = MonoMotion(23)
        motion.observe(x, True, 0, True, attitude=DEFAULT_INTENT)
        self.assertEqual(motion.count, 0)
        for i, (mood, axis) in enumerate([((.5, .1, .1), 0), ((.4, -.5, .1), 2),
                                          ((.4, -.5, .1), 2), ((.4, .01, .1), 1)]):
            old = motion.selected
            for k in range(6):
                motion.observe(x, True, i*190+2*k, k == 5, attitude=mood)
            self.assertEqual(_gesture_axes()[motion.selected], axis)
            self.assertNotEqual(motion.selected, old)
            self.assertLess(motion.gain, 1.)

    def test_visible_posture_is_bounded_and_releases_on_both_clocks(self):
        for fps in (30, 60):
            m = DialogueMotion('generic', 11)
            m.previous = m.rest * Rotation.from_euler('x', 12., degrees=True)
            m.stage = 'speaking'
            rest = dict(zip(m.joints, m.rest.as_quat().tolist()))
            frame = BioFrame(seq=0, timestamp_ms=0)
            for k in range(14*fps):
                pose = m.prepare_body(rest, 1/fps, 'listening')
                frame.l1_body.update(pose)
                frame.timestamp_ms = k*1000/fps
                m.commit(frame, frame, live=False)
                angles = np.degrees(np.linalg.norm(m.offset, axis=1))
                self.assertLessEqual(angles[0], 4.)
                self.assertLessEqual(angles[-1], 2.4)
                if k == fps:
                    self.assertGreater(angles[0], 2.5)
                    self.assertGreater(angles[-1], 1.5)
            self.assertLess(angles.max(), .21)

    def test_confirmed_events_and_ambiguous_replies(self):
        for clause in ('万一找到了。', '也许找到了。', '并没有解决了。', '别以为成功了。'):
            self.assertIsNone(appraisal(clause, contextual=True), clause)
        for phrase in ('如果比赛取消了', '他找到了', '报名没有取消了', '还是没找到', '差点错过了',
                       '问题还没解决', '找到了吗？', '门口有一辆车。'):
            self.assertIsNone(partner_event(phrase), phrase)
        for phrase in ('方案没通过。', '航班延期了。', '末班车没赶上。'):
            self.assertEqual(appraisal(phrase, contextual=True)[0], '关切')
            self.assertEqual(reply_attitude(phrase, '嗯，我明白了。')[0], 'loss')
        self.assertEqual(reply_attitude('申请通过了！', '嗯，我明白了。')[0], 'relief')
        offer = '我们一起去看看，好不好？'
        self.assertEqual(reply_attitude(offer, '行呀。')[0], 'joy')
        for prior, answer in ((offer, '好啊，但是我不想去。'), (offer, '好。'),
                              ('如果我们一起去呢？', '行呀。'), ('找到了吗？', '嗯。'),
                              ('咱们还是不要一起去了。', '好啊。'), ('他约我们一起去吗？', '好呀。'),
                              ('上次咱们一起去的。', '好呀。'), ('航班取消了。楼下还有车。', '嗯。')):
            self.assertIsNone(reply_attitude(prior, answer), (prior, answer))

    def test_context_preserves_explicit_direction_and_all_oral_channels(self):
        plan = ActionPlan('test', .4, .1, .2, '', confidence=.2, affect=tuple(NEUTRAL))
        history, answer = '我们一块儿去吧。', '好啊。'
        for override, score in ((plan, []), (replace(plan, confidence=.8), None),
                                 (replace(plan, affect_source='style'), None),
                                 (plan, [dict(kind='loss', start=0, stop=1, strength=.6)])):
            self.assertIsNone(ActingDirector(override, answer, score, dialogue_history=history).reply)
        actor = ActingDirector(plan, answer, dialogue_history=history)
        self.assertEqual(actor.public_plan(plan, history)['reply_source'], 'dialogue')
        n = 24
        clock = SimpleNamespace(last_syllable_indices=np.arange(n)//12,
                                last_syllable_phases=(np.arange(n)%12)/12.)
        phon = {key:np.zeros(n) for key in ('bilabial_stiffness', 'labiodental_stiffness', 'rounding_stiffness')}
        motion = np.tile(_NEUTRAL_FRAME_219, (n, 1))
        motion[:, :51] = .23
        before = motion.copy()
        actor.apply_reply(motion, clock, phon, np.linspace(0., 1., n), None)
        slots = [i for i, name in enumerate(FACE) if name.startswith(('mouth', 'jaw', 'eyeBlink'))]
        np.testing.assert_array_equal(motion[:, slots], before[:, slots])
        self.assertGreater(abs(motion[:, :8]-before[:, :8]).max(), .02)
        self.assertGreater(abs(motion[:, 51:]-before[:, 51:]).max(), .001)

    def test_automatic_relief_releases_tension_without_changing_speech_or_manual_beats(self):
        plan = ActionPlan('test', .4, .1, .2, 'weak prior', confidence=.2, affect=tuple(NEUTRAL))
        history, answer = '手续办好了，已经通过了。', '嗯，我知道了。'
        n = 48
        clock = SimpleNamespace(last_syllable_indices=np.arange(n)//10,
                                last_syllable_phases=(np.arange(n)%10)/10.)
        phon = {k:np.zeros(n) for k in ('bilabial_stiffness','labiodental_stiffness','rounding_stiffness')}
        base = np.tile(_NEUTRAL_FRAME_219, (n, 1))
        base[:, :51] = .23
        for level in (0., .26):
            auto = ActingDirector(plan, answer, dialogue_history=history)
            self.assertFalse(auto.reply.scored)
            base[:, :3] = level
            face = base.copy()
            auto.apply_reply(face, clock, phon, np.zeros(n), None)
            self.assertTrue(np.all((face[:, :3] >= 0.) & (face[:, :3] <= level)))
            np.testing.assert_array_equal(face[:4, :3], base[:4, :3])
            if level:
                self.assertTrue(np.all(face[25, :3] < level*.8))
            np.testing.assert_array_equal(face[:, 22:51], base[:, 22:51])
        manual = ActingDirector(plan, answer, auto.describe(), dialogue_history=history)
        self.assertIsNone(manual.reply)
        pose = base.copy()
        manual.apply(pose, clock, phon, np.zeros(n))
        self.assertGreater(pose[25, 2], base[25, 2])
        self.assertEqual(manual.public_plan(plan, history)['tts_instruct'], plan.tts_instruct)

    def test_blink_recovery_survives_turns_and_manual_override(self):
        for seed in (11, 23, 47):
            eyes = BinocularOcularSystem(seed=seed)
            eyes.left.pace_dialogue = eyes.right.pace_dialogue = True
            starts = []
            for step in range(900):
                if step % 180 == 0:
                    eyes.prepare_speech(seed)
                speaking = step % 180 < 132
                count = eyes.left.blink_count
                eyes.step_stage(1/60, stage='speaking' if speaking else 'listening',
                                speech_active=True if speaking else None, speech_blink_scale=2.2)
                if count < eyes.left.blink_count:
                    starts.append(eyes.left.last_blink)
            self.assertGreaterEqual(len(starts), 2)
            self.assertGreaterEqual(min(np.diff(starts)), .82-1.e-7)
            # An explicit closure still follows the physical lid travel.
            manual = [eyes.step_stage(1/60, blink_override=1.)['blink_pulse'] for _ in range(6)]
            self.assertEqual(manual[-1], 1.)
