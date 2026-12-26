import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from runtime import serve
from runtime.action_director import ActionPlan, HESITATION_RE
from runtime.acting import ActingDirector, infer_beats, validate_beats
from runtime.bioframe_stream import (BioFrameBroadcaster, _NEUTRAL_FRAME_219, build_bioframes_for_chunk)
from runtime.ocular_physiology import BinocularOcularSystem
from runtime.phrase_intent import NEUTRAL, infer_local, route_keys, primary
from runtime.speaking_gaze import gaze_cues


TEXT = '我很开心，可是想到要分别，我有点难过。'
SCORE = [{'start':0,'stop':4,'kind':'joy','strength':.72},
         {'start':4,'stop':16,'kind':'loss','strength':.8}]


def plan(keys=(), source='text', style='balanced'):
    q = tuple((i,tuple(map(float,v))) for i,v in keys)
    return ActionPlan('test', .5,.1,.1,'',affect=q[0][1] if q else tuple(NEUTRAL),
                      affect_keys=q,affect_source=source, expressivity=style)


def run(director, i=0, j=148, pressure=0., rounding=0., word=None):
    n = j-i
    y = np.tile(_NEUTRAL_FRAME_219,(n,1)).copy()
    y[:, :51] = .12
    k = np.arange(i,j)
    syll = k//9
    syll[(k>45)&(k<52)] = -1
    syll[k==66] = 2
    clock = SimpleNamespace(last_syllable_indices=syll,last_syllable_phases=(k%9)/9.)
    phon = dict(bilabial_stiffness=np.zeros(n),labiodental_stiffness=np.zeros(n),
                rounding_stiffness=np.full(n,rounding),phrase_corners=word)
    att = director.apply(y,clock,phon,np.full(n,pressure))
    return y,att


class ActingTests(unittest.TestCase):
    def test_mandarin_negation_and_reversal(self):
        self.assertGreater(infer_local(None,'我特别高兴')[0],.6)
        for text in ('别高兴','并不高兴','没有特别高兴','别太高兴'):
            np.testing.assert_equal(infer_local(None,text),NEUTRAL)
        other = '我特别高兴，可是想起过去，我又有些舍不得。'
        keys = route_keys(None,other,NEUTRAL,1.)
        self.assertEqual([k[0] for k in keys],[0,5])
        self.assertEqual([b.kind for b in infer_beats(plan(keys),other)], ['joy','loss'])
        self.assertFalse(HESITATION_RE.search('他不仅是工程师，还是老师。'))
        self.assertFalse(HESITATION_RE.search('甲、乙、丙'))
        self.assertTrue(HESITATION_RE.search('还是算了吧。'))

    def test_anticipate_only_an_actual_release(self):
        for sentence in ('刚才很担心。现在我终于安心了。','刚才很害怕。现在我终于能松一口气了。'):
            keys = route_keys(None,sentence,NEUTRAL,1.)
            self.assertEqual([k[0] for k in keys],[0,5])
            self.assertEqual([b.kind for b in infer_beats(plan(keys),sentence)],['concern','relief'])
        keys = route_keys(None,'刚才很担心。现在我终于明白了。',NEUTRAL,1.)
        self.assertNotIn('relief',[b.kind for b in infer_beats(plan(keys),TEXT)])

    def test_return_to_noun_requires_spoken_warmth_and_a_dip(self):
        self.assertFalse(ActingDirector(plan(),'一直没有取得进展。').share)
        phrase = '进展体现了大家的努力。'
        director = ActingDirector(plan(),phrase)
        self.assertEqual(director.resolutions,(7,))
        quiet,_ = run(ActingDirector(plan(),phrase),word=np.full(148,-.12))
        self.assertLessEqual(quiet[:,43].max(),.121)
        contact = np.r_[np.full(33,.26),np.full(115,-.19)]
        y,_ = run(director,word=contact)
        self.assertGreater(y[75,43],y[48,43]+.12)
        self.assertLess(y[-1,43],y[75,43]-.10)

    def test_public_neutral_goal_does_not_invent_a_conversation(self):
        original = plan()
        for words, expected in [('我们分享进展。','重音'), ('有趣的是，小猫回来了。','短暂带笑'),
                                ('明天九点取件。','平静')]:
            director = ActingDirector(original,words)
            view = director.public_plan(original,'')
            self.assertIn(expected,view.pop('objective'))
            self.assertEqual(view,{k:v for k,v in original.to_dict().items() if k!='objective'})
            self.assertEqual(director.public_plan(original,'久别重逢'),original.to_dict())

    def test_gaze_requires_a_scene(self):
        e = Mock()
        e.encode.side_effect = lambda s,h: np.array([float('异响' in s or '运动' in s)])
        self.assertEqual(gaze_cues(e,'运动是健康的基础。',''),{})
        self.assertTrue(gaze_cues(e,'刚才什么异响？','')['gaze_orient'])

    def test_manual_validation_and_explicit_control(self):
        self.assertEqual(len(validate_beats(SCORE,TEXT)),2)
        for x in [SCORE[::-1],SCORE*2,[{**SCORE[0],'start':False}],
                  [{**SCORE[0],'stop':100}],[{**SCORE[0],'strength':float('nan')}],
                  [{**SCORE[0],'kind':'invalid'}],['joy'],{}]:
            self.assertIsNotNone(serve._validate_affect_params({'text':TEXT,'acting_beats':x}))
        automatic = plan([(0,primary(2,.8)),(4,primary(1,.7))])
        self.assertEqual([b.kind for b in infer_beats(automatic,TEXT)],['concern','relief'])
        self.assertEqual(ActingDirector(automatic,TEXT,[]).describe(),[])
        self.assertEqual(ActingDirector(automatic,TEXT,SCORE).describe(),SCORE)
        reverse=plan([(0,primary(1,.8)),(4,primary(2,.8))],'timeline')
        self.assertEqual([b.kind for b in infer_beats(reverse,TEXT)],['concern'])
        self.assertEqual(infer_beats(plan(source='explicit'),'有趣的是，星星眨了眨眼。'),())
        self.assertEqual(infer_beats(plan(),'并不有趣的是，这很麻烦。'),())
        self.assertFalse(infer_beats(plan(),'明天九点来取。'))
        self.assertEqual(infer_beats(plan(),'有趣的是，两只猫又回来了。')[0].kind,'aside')

    def test_inferred_shift_leaves_blinks_to_the_eye_controller(self):
        for before,after,kind in [(2,1,'relief'),(0,4,'loss')]:
            with self.subTest(kind=kind):
                p = plan([(0,primary(before,.8)),(4,primary(after,.8))])
                director = ActingDirector(p,TEXT)
                score = director.describe()
                self.assertEqual(score[1]['kind'],kind)
                auto_motion,auto = run(director)
                explicit_motion,scored = run(ActingDirector(p,TEXT,score))
                np.testing.assert_array_equal(auto_motion,explicit_motion)
                np.testing.assert_array_equal(auto[:,:4],scored[:,:4])
                self.assertFalse(auto[:,4].any())
                self.assertEqual(np.sum(np.diff(np.r_[0,scored[:,4]])>0),1)

    def test_causality_and_release(self):
        y,att = run(ActingDirector(plan(),TEXT,SCORE))
        d = ActingDirector(plan(),TEXT,SCORE)
        parts = [run(d,i,j) for i,j in [(0,15),(15,39),(39,45),(45,47),(47,89),(89,148)]]
        np.testing.assert_allclose(y,np.vstack([v for v,_ in parts]),atol=1.e-6)
        np.testing.assert_allclose(att,np.vstack([v for _,v in parts]),atol=1.e-6)
        self.assertEqual(np.sum(np.diff(np.r_[0,att[:,4]])>0),1)
        self.assertLess(np.argmax(abs(att[:,1])),np.argmax(y[:,2]))
        self.assertGreater(y[22,43],y[76,43])
        self.assertGreater(y[76,29],y[22,29])
        self.assertGreater(y[76,2],y[22,2])
        self.assertLessEqual(np.max(abs(np.diff(y[:,2]))),.08)
        np.testing.assert_allclose(np.linalg.norm(y[:,51:].reshape(-1,4),axis=1),1.,atol=1.e-6)
        self.assertTrue(np.isfinite(y).all())
        self.assertTrue(((y[:,:51]>=0)&(y[:,:51]<=1)).all())

    def test_protected_roles_contacts_and_volume(self):
        base = np.tile(_NEUTRAL_FRAME_219,(148,1)).copy()
        base[:,:51] = .12
        a,_ = run(ActingDirector(plan(style='animated'),TEXT,SCORE))
        b,_ = run(ActingDirector(plan(style='reserved'),TEXT,SCORE))
        self.assertGreater(a[:34,43].mean(),b[:34,43].mean())
        slots = [*range(8,18),*range(22,29),*range(31,43),*range(45,51)]
        np.testing.assert_equal(a[:,slots],base[:,slots])
        for pressure,rounding in ((1.,0.),(0.,1.)):
            d = ActingDirector(plan(),TEXT,SCORE)
            run(d,0,30)
            y,_ = run(d,30,90,pressure,rounding)
            np.testing.assert_equal(y[:,22:51],base[30:90,22:51])

    def test_neutral_word_contour(self):
        word = np.r_[np.full(38,.20),np.full(40,-.28),np.full(70,.20)]
        matter,_ = run(ActingDirector(plan(),'请在右侧登记。'),word=word)
        context,_ = run(ActingDirector(plan(),'让我们分享一下进展。'),word=word)
        self.assertLessEqual(matter[:,43].max(),.121)
        self.assertLess(matter[72,43],.11)
        self.assertGreater(context[30,43],context[73,43]+.25)
        self.assertGreater(context[132,43],context[73,43]+.25)
        neutral,attention=run(ActingDirector(plan(source='explicit'),'分享进展。'),word=word)
        self.assertIsNone(attention)
        np.testing.assert_allclose(neutral[:,43],.12)

    def test_clock_interruption_and_rejection(self):
        stage=BioFrameBroadcaster(fps=60,udp_enabled=False)
        uid=stage.start_utterance('first',plan())
        def push(who,curve):
            stage.push_speech_chunk(who,np.tile(_NEUTRAL_FRAME_219,(2,1)),np.zeros((2,4)),np.zeros(2),
                sample_start=0,pcm_samples=800,sample_rate=24000,fps_in=60,body_at_half_rate=True,
                attention_curve=curve)
        for bad in [np.zeros((2,4)),np.full((2,5),np.nan),np.full((2,5),2.)]:
            with self.assertRaises(ValueError):push(uid,bad)
        q=np.array([[1.,5.,-7.,.12,.8]]*2)
        push(uid,q);push(uid,np.zeros((2,5)))
        np.testing.assert_allclose(stage._speech_keyframes[1].attention, q[0]/2.)
        push(uid,q)
        stage.finish_utterance(uid)
        self.assertEqual(stage._post_keyframes[0].attention[4],0.)
        self.assertLess(stage._post_keyframes[-1].attention[3],.005)
        stage.interrupt(uid)
        fresh=stage.start_utterance('fresh',plan())
        push(uid,q);push(fresh,None)
        self.assertTrue(all(f.attention is None for f in stage._speech_keyframes))

    def test_eyelids_and_mirror(self):
        q=np.array([[1.,5.,-7.,.16,0.]]*3)
        opts=dict(plan=plan(),frame_start=0,utterance_id='mirror',sample_start=0,pcm_samples=2400,sample_rate=24000)
        a=np.tile(_NEUTRAL_FRAME_219,(3,1))
        def mirror(curve):
            return build_bioframes_for_chunk(a,np.zeros((3,4)),np.zeros(3),attention_curve=curve,**opts)[-1]
        self.assertGreater(mirror(q)['l3_organs']['upper_lid_l'],mirror(None)['l3_organs']['upper_lid_l']+.10)
        oc=BinocularOcularSystem()
        args=dict(stage='speaking',affect=NEUTRAL.tolist(),blink_override=0.)
        self.assertLess(oc.step_stage(1/60,reaction=q[0],**args)['upper_lid_l'],.10)

