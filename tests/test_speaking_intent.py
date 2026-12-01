import unittest
from unittest.mock import Mock, patch

import numpy as np

from runtime.action_director import ActionPlan
from runtime.affect_engine import appraisal_from_plan
from runtime.bioframe_stream import _NEUTRAL_FRAME_219, _speaking_plan, build_bioframes_for_chunk
from runtime.features import AUDIO_DIM
from runtime.phonetics import OFFSETS
from runtime.ocular_physiology import BinocularOcularSystem
from runtime.reaction_replay import FrameMixer, NEUTRAL_Q, Speaker
from runtime.reaction_spec import BODY_DIM, FACE_DIM
from runtime.rig import FACE
from runtime.speaking_expression import SpeakingExpression
from runtime.speaking_intent import primary_choices, resolve_speaking_plan
from runtime.v9_performance import PLUTCHIK_PRESETS, affect_vector_from_plan


class SpeakingIntentTests(unittest.TestCase):
    def setUp(self):
        self.encoder, self.director = Mock(), Mock()
        self.encoder.encode.return_value = np.zeros(512, np.float32)
        self.director.direct.return_value = ActionPlan('接住好消息', .7, .9, .1, '开心地说', 'joyful_surprise')
        self.controls = primary_choices()

    def plan(self, **kwargs):
        return resolve_speaking_plan(self.encoder, self.director, '太好了，真的？', '大家都笑了。', **kwargs)[0]

    def test_external_vector_precedes_preset_style_and_words_in_all_consumers(self):
        target = self.controls['disgust']['affect']
        plan = self.plan(affect=target, preset='joy', style='warm_smile')
        self.director.direct.assert_not_called()
        self.assertEqual((plan.affect_source, plan.archetype), ('explicit', 'disgust'))
        self.assertIn('厌恶', plan.tts_instruct)
        self.encoder.encode.assert_any_call('太好了，真的？', plan.tts_instruct)
        self.assertTrue(plan.discourse_cues['question'])
        for stored in (plan, plan.to_dict()):
            np.testing.assert_allclose(affect_vector_from_plan(stored), target)
        appraisal = appraisal_from_plan(_speaking_plan(plan.to_dict()))
        np.testing.assert_allclose([appraisal.novelty, appraisal.goal_congruence, appraisal.coping_control,
                                   appraisal.social_restraint, appraisal.intimacy, appraisal.subtext_conflict],
                                  [target[8], 2*target[9]-1, 2*target[10]-1, *target[11:]], atol=1.e-7)

    def test_auto_and_named_compound_and_single_primary(self):
        auto = self.plan(preset='live')
        self.assertEqual(auto.affect_source, 'text')
        self.assertGreater(auto.affect[0], 0)
        self.assertGreater(auto.affect[3], 0)
        preset = self.plan(preset='fear')
        np.testing.assert_allclose(preset.affect, PLUTCHIK_PRESETS['fear'])
        for name, control in self.controls.items():
            self.assertEqual(np.count_nonzero(control['affect'][:8]), int(name != 'neutral'))
            self.assertEqual(len(control['affect']), 14)
        self.assertEqual(self.plan(style='held_smile').affect_source, 'style')

    def test_mixture_strength_and_masking(self):
        neutral = self.controls['neutral']['affect']
        weak, strong = neutral.copy(), neutral.copy()
        weak[3], strong[3] = .3, .9
        self.assertLess(self.plan(affect=neutral).arousal, self.plan(affect=weak).arousal)
        self.assertLess(self.plan(affect=weak).arousal, self.plan(affect=strong).arousal)
        mixed = strong.copy()
        mixed[0], mixed[11], mixed[13] = .7, .82, .8
        plan = self.plan(affect=mixed)
        for label in ('喜悦', '惊讶', '克制'):
            self.assertIn(label, plan.tts_instruct)
        np.testing.assert_allclose(plan.affect, mixed)

    def test_replaying_the_text_routers_vector_keeps_the_same_physical_plan(self):
        local = self.plan()
        direct = self.plan(affect=local.affect)
        for key in ('affect', 'arousal', 'valence', 'restraint', 'tts_instruct', 'breathing_hz', 'discourse_cues', 'speech_blink_scale'):
            self.assertEqual(getattr(local, key), getattr(direct, key))

    def test_own_delivery_reaches_manual_and_routed_plans_and_older_plans_load(self):
        from runtime.rig import ROOT
        with np.load(ROOT / 'assets/speaking-blink-context.npz') as model:
            direction = model['weight']
        empty = np.zeros_like(direction)
        self.encoder.encode.side_effect = lambda text, history: direction if text == '太好了，真的？' and not history else empty
        target = self.controls['anger']['affect']
        scales = [self.plan(**options).speech_blink_scale
                  for options in ({}, {'affect': target}, {'preset': 'joy'}, {'style': 'calm'})]
        self.assertTrue(.8 < scales[0] < .9)
        self.assertEqual(len(set(scales)), 1)
        stored = self.plan().to_dict()
        self.assertEqual(_speaking_plan(stored).speech_blink_scale, scales[0])
        del stored['speech_blink_scale']
        self.assertEqual(_speaking_plan(stored).speech_blink_scale, 1.)

    def test_projection_preserves_contact_and_chunk_boundaries(self):
        seq = np.random.default_rng(91)
        windows = seq.normal(size=(43,len(OFFSETS),AUDIO_DIM)).astype('f')
        base = seq.uniform(0,.32,(43,len(FACE))).astype('f')
        target = self.controls['surprise']['affect']
        all_rows, split = base.copy(), base.copy()
        SpeakingExpression(target).apply(all_rows, windows)
        state = SpeakingExpression(target)
        state.apply(split[:11], windows[:11])
        state.apply(split[11:], windows[11:])
        np.testing.assert_allclose(all_rows, split)
        for name in ('jawOpen','mouthClose','mouthRollUpper','mouthRollLower','eyeBlinkLeft'):
            np.testing.assert_array_equal(all_rows[:,FACE.index(name)], base[:,FACE.index(name)])
        wide = FACE.index('eyeWideLeft')
        self.assertGreater(all_rows[:,wide].mean(), base[:,wide].mean())

    def test_disgust_releases_shared_smile_and_preserves_deliberate_mask(self):
        target = self.controls['disgust']['affect'].copy()
        target[13] = 0.
        windows = np.zeros((50,len(OFFSETS),AUDIO_DIM), dtype='f')
        rows = np.zeros((50,len(FACE)), dtype='f')
        corners = [FACE.index('mouthSmile'+side) for side in ('Left','Right')]
        rows[:,corners] = [.42,.32]
        direct = rows.copy()
        SpeakingExpression(target).apply(direct,windows)
        self.assertLess(direct[-1,corners[1]], .02)
        self.assertAlmostEqual(float(direct[-1,corners[0]]-direct[-1,corners[1]]), .10, places=5)
        target[13] = 1.
        concealed = rows.copy()
        SpeakingExpression(target).apply(concealed,windows)
        np.testing.assert_array_equal(concealed[:,corners], rows[:,corners])

    def test_web_mirror_delivers_all_four_native_autonomic_channels(self):
        eye = Mock(wraps=BinocularOcularSystem())
        values = np.array([[.3, .53, .16, .08]], dtype='f')
        kwargs = dict(plan=self.plan(affect=self.controls['fear']['affect']).to_dict(),
                      sample_start=0, pcm_samples=800, sample_rate=24000, frame_start=0, utterance_id='check')
        args = (_NEUTRAL_FRAME_219[None], np.zeros((1,4)), [0.])
        kwargs['plan']['speech_blink_scale'] = .83
        frames = build_bioframes_for_chunk(*args, ocular=eye, autonomic_4=values, **kwargs)
        actual = eye.step_stage.call_args.kwargs
        self.assertEqual(actual['speech_blink_scale'], .83)
        np.testing.assert_allclose([actual['pupil_delta_mm'], actual['blink_inhibit'], actual['blink_rebound']], values[0,1:])
        base = build_bioframes_for_chunk(*args, **kwargs)
        self.assertGreater(frames[0]['l0_affect']['tear_wetness'], base[0]['l0_affect']['tear_wetness'])

    def test_duplex_updates_delivery_on_own_transcript_and_releases_it_between_turns(self):
        from runtime.rig import ROOT
        with np.load(ROOT / 'assets/speaking-blink-context.npz') as model:
            direction = model['weight']
        self.encoder.encode.side_effect = lambda words, history: direction if words == '讲解' else -direction
        self.director.semantics = self.encoder
        speaker = Speaker.__new__(Speaker)
        speaker.gap, speaker.blend, speaker.history = 4, 0., ''
        speaker.lateral, speaker.speech_blink_scale = np.zeros(2), 1.
        with patch('runtime.reaction_replay.language_tools', return_value=(None, self.director)):
            speaker.observe(None, 10, False, None, {'text': '讲解'}, None)
            self.assertEqual(speaker.speech_blink_scale, 1.)
            speaker.observe(None, 11, False, {'text': '讲解'}, None, None)
            scale = speaker.speech_blink_scale
            self.assertLess(scale, .9)
            speaker.observe(None, 12, False, None, {'text': '回应'}, None)
            self.assertEqual(speaker.speech_blink_scale, scale)
            speaker.gap = 20
            speaker.observe(None, 30, False, None, None, None)
            self.assertEqual(speaker.speech_blink_scale, 1.)

    def test_listener_cannot_change_a_fully_speaking_characters_pose(self):
        speaker = Mock(blend=1., axes=np.array([.8,-.5,.2]), body=NEUTRAL_Q,
                       face=np.zeros((2,len(FACE)),'f'), tongue=np.zeros((2,4)), lateral=np.array([-.35,.2]),
                       tip_height_mm=np.array([-1.75,.8]), ans=np.zeros((2,4)), seal=0.)
        ctrl = Mock(voices=(True,True), feedback=[0.,0.], recruitment=[0.,0.,0.], calls=1)
        ctrl.appraisal.inner = np.array([.15,.7,.8])
        results = []
        for amount in (0.,.9):
            ctrl.sample.return_value = (np.full(BODY_DIM,amount), np.full(FACE_DIM,amount), np.full(FACE_DIM,amount))
            packet, _ = FrameMixer(23,'recording').step(4,ctrl,speaker)
            results.append(packet.to_dict())
        for layer in ('l0_affect','l1_body','l2_face','l3_organs'):
            self.assertEqual(results[0][layer],results[1][layer])
        self.assertEqual(results[1]['l0_affect']['valence'], -.5)
        self.assertEqual(results[1]['l3_organs']['tongue_tip_height_mm'], -1.75)
        self.assertAlmostEqual(results[1]['l3_organs']['tongue_lateral_aperture'],-.35)
