import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from runtime import serve
from runtime.bioframe_stream import BioFrameBroadcaster, _NEUTRAL_FRAME_219, build_bioframes_for_chunk
from runtime.ocular_physiology import BinocularOcularSystem
from runtime.performance_motion import Dynamics, PerformanceMotion
from runtime.phrase_intent import NEUTRAL, infer_local, route_keys, validate_keys
from runtime.speaking_intent import primary_choices, resolve_speaking_plan
from runtime.v9_performance import get_v10_engine
from training.train_expression_dynamics import Dynamics as TrainDynamics, temporal_loss
from cloud.emotiontalk_full.round8_hybrid_trainer import temporal_face_loss


def manual(seed=23, profile='balanced'):
    encoder = Mock()
    encoder.encode.return_value = np.zeros(512, dtype='f')
    choices = primary_choices()
    keys = [dict(syllable=i, affect=choices[key]['affect']) for i,key in [(0,'fear'),(4,'trust')]]
    plan, embedding = resolve_speaking_plan(encoder, None, '青山绿水，四季如春。', '',
        affect=NEUTRAL.tolist(), preset='anger', style='warm_smile', gaze_seed=seed,
        affect_keys=keys, expressivity=profile)
    return PerformanceMotion(plan, encoder, '青山绿水，四季如春。', embedding)


def run_steps(motion, begin=0, end=80):
    frames = np.arange(begin, end)
    x = np.zeros((len(frames),67),dtype='f')
    x[:,64] = .52*np.sin(frames/5.)
    return motion.advance(x, SimpleNamespace(last_syllable_indices=frames//10,
            last_syllable_phases=(frames%10)/10, last_clause_indices=frames//40))


class TestIntentClock(unittest.TestCase):
    def test_first_person_negation_and_reported_speech(self):
        for i,text in enumerate(('我很开心','我信任你','我害怕','没料到','我伤心','我反胃','我气坏了','我很期待')):
            self.assertEqual(np.argmax(infer_local(None,text)[:8]), i)
        np.testing.assert_array_equal(infer_local(None,'我并不害怕'), NEUTRAL)
        self.assertIsNone(infer_local(None,'别人说他特别生气'))
        self.assertEqual(np.argmax(infer_local(None,'我不再害怕')[:8]),1)

    def test_abstain_for_exposition_but_keep_the_context_path(self):
        guess = np.full(14,.52,dtype='f')
        for text in ('大家来了解地形。','他非常愤怒。','工人把木材搬到仓库，工作结束了。'):
            self.assertIsNone(infer_local(None,text))
            np.testing.assert_equal(route_keys(None,text,guess,.65)[0][1],NEUTRAL)
        np.testing.assert_equal(route_keys(None,'说完了。',guess,.6,'听到坏消息。')[0][1],guess)

    def test_validate_request_before_playback(self):
        vector = NEUTRAL.tolist()
        valid = dict(syllable=0,affect=vector)
        self.assertEqual(len(validate_keys([valid], '这是两句。')), 1)
        for keys in ([], [valid]*2, [dict(valid,syllable=2)], [valid,dict(valid,syllable=4)],
                     [dict(valid,syllable=True)], [dict(valid,affect=vector[:-1])],
                     [dict(valid,affect=[np.nan]*14)], [dict(valid,affect=[True]*14)]):
            self.assertIsNotNone(serve._validate_affect_params(dict(text='这是两句。',affect_keys=keys)))
        self.assertIsNotNone(serve._validate_affect_params(dict(expressivity='random')))

    def test_ending_nod_and_replay(self):
        plan = manual().plan
        keys = validate_keys(plan.to_dict()['affect_keys'], '青山绿水，四季如春。')
        self.assertEqual(plan.affect_keys, keys)
        encoder = Mock()
        encoder.encode.return_value = np.zeros(512,dtype='f')
        for text,want,override in [('谢谢。',True,None),('随便看看。',False,None),
                                   ('谢谢。',False,False),('请留步。',True,True)]:
            plan,_ = resolve_speaking_plan(encoder,None,text,'',affect=NEUTRAL.tolist(),ending_nod=override)
            self.assertEqual(plan.discourse_cues['yield_nod'],want)
        self.assertIsNotNone(serve._validate_affect_params(dict(ending_nod='yes')))

    def test_interrupt_and_clock_interpolation(self):
        a = manual().plan
        stage = BioFrameBroadcaster(fps=60,udp_enabled=False)
        left, right = (np.array(x[1]) for x in a.affect_keys)
        def push(uid, offset, v):
            stage.push_speech_chunk(uid,np.tile(_NEUTRAL_FRAME_219,(2,1)),np.zeros((2,4)),np.zeros(2),
                sample_start=offset,pcm_samples=800,sample_rate=24000,fps_in=60,body_at_half_rate=True,
                affect_curve=np.tile(v,(2,1)))
        uid = stage.start_utterance('first',a)
        push(uid,0,left)
        push(uid,800,right)
        np.testing.assert_allclose(stage._speech_keyframes[1].affect, (left+right)/2)
        self.assertEqual(stage._plan.affect, a.affect)
        stage.interrupt(uid)
        new = stage.start_utterance('second',a)
        push(uid,1600,right)
        push(new,0,left)
        self.assertEqual(len(stage._speech_keyframes),2)
        np.testing.assert_allclose(stage._speech_keyframes[-1].affect,left)
        frames = build_bioframes_for_chunk(np.tile(_NEUTRAL_FRAME_219,(2,1)),np.zeros((2,4)),np.zeros(2),
            plan=a, frame_start=0, utterance_id='mirror', sample_start=0, pcm_samples=1600,
            sample_rate=24000, affect_curve=np.stack([left,right]))
        self.assertLess(frames[0]['l0_affect']['valence'],0.)
        self.assertGreater(frames[-1]['l0_affect']['valence'],0.)

    def test_shared_motion_is_causal_across_packets(self):
        whole = manual()
        self.assertEqual(whole.plan.affect_source,'timeline')
        full = run_steps(whole)
        other = manual()
        split = [run_steps(other,lo,hi) for lo,hi in [(0,33),(33,38),(38,80)]]
        for name in vars(full):
            np.testing.assert_allclose(getattr(full,name),np.vstack([getattr(s,name) for s in split]),atol=1e-6)
        self.assertLess(full.affect[10,9],.5)
        self.assertGreater(full.affect[64,9],.5)
        self.assertLess(np.max(abs(np.diff(full.affect[:,9]))),.12)
        self.assertGreater(np.max(abs(full.expression-run_steps(manual(71)).expression)),.001)
        self.assertGreater(run_steps(manual(profile='animated')).affect[:30,2].mean(),
                           run_steps(manual(profile='reserved')).affect[:30,2].mean())

    def test_lips_and_blink_ownership(self):
        motion = manual()
        batch = run_steps(motion)
        x = np.tile(_NEUTRAL_FRAME_219,(80,1)).copy()
        x[:,24],x[:,43:45],x[:,47:49] = .36,.12,.18
        before = x.copy()
        phon = {key:np.zeros(80) for key in ['bilabial_stiffness','labiodental_stiffness','rounding_stiffness']}
        phon['speech_gate'] = np.ones(80)
        motion.compose(x,batch,phon,np.ones(80))
        np.testing.assert_array_equal(x[:,22:49],before[:,22:49])
        np.testing.assert_array_equal(x[:,8:18],before[:,8:18])
        np.testing.assert_allclose(np.linalg.norm(x[:,51:].reshape(-1,4),axis=-1),1.,atol=1.e-6)
        oc = BinocularOcularSystem()
        oc.prepare_speech(23)
        wait = oc.left.speech_blink_wait
        self.assertEqual(wait,oc.right.speech_blink_wait)
        oc.prepare_speech(71)
        self.assertNotEqual(wait,oc.left.speech_blink_wait)

    def test_runtime_matches_temporal_gru(self):
        live = Dynamics()
        model = TrainDynamics(len(live.state))
        model.load_state_dict({k:torch.from_numpy(live.w[k.replace('.','_')]) for k in model.state_dict()})
        rng = np.random.default_rng(23)
        x = rng.normal(size=(45,67)).astype('f')
        with torch.no_grad():
            expected = model(torch.from_numpy(((x-live.w['mean'])/live.w['std'])[None]))[0].numpy()
        np.testing.assert_allclose(np.vstack([live.predict(x[:15]),live.predict(x[15:])]),expected,atol=1.e-5)

    def test_gap_masks_and_differentiable_temporal_loss(self):
        x = torch.tensor([[0.],[0.],[1.],[1.]],requires_grad=True)
        mask = torch.tensor([False, True, False, True])
        def penalty(step):
            return temporal_face_loss(x,torch.zeros_like(x),torch.ones(1),4,step).sum()
        self.assertEqual(penalty(mask).item(), penalty(torch.zeros_like(mask)).item())
        loss = penalty(torch.ones_like(mask))
        self.assertGreater(loss.item(),penalty(mask).item())
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        pred = torch.randn((1,30,4))
        active = torch.arange(30)[None]<22
        a = temporal_loss(pred,torch.zeros_like(pred),active)
        pred[:,22:] = 999.
        torch.testing.assert_close(a,temporal_loss(pred,torch.zeros_like(pred),active))

    def test_v10_rejects_malformed_conditions(self):
        stream = get_v10_engine().create_streamer(NEUTRAL,lookback=4,fps=60.)
        for bad in [np.zeros((1,14)), np.full((2,14),1.1), np.full((2,14),np.nan)]:
            with self.assertRaises(ValueError):
                stream.push(np.zeros((2,67),dtype='f'),affect_curve=bad)

    def test_projected_surface_error_decreases(self):
        engine = get_v10_engine()
        delta = np.random.default_rng(71).normal(size=(40,engine._cross.shape[1])).astype('f')
        raw = np.clip(delta@engine._P_arkit.T,0.,1.)
        fit = engine._surface_controls(delta)
        fixed = np.setdiff1d(np.arange(51),engine._free)
        np.testing.assert_array_equal(fit[:,fixed],raw[:,fixed])
        def energy(weights):
            return np.sum(weights*(weights@engine._gram-2*delta@engine._cross.T),axis=1)
        self.assertTrue(np.all(energy(fit)<=energy(raw)+1.e-5))
        self.assertLess(energy(fit).mean(),energy(raw).mean())
