import unittest
from types import SimpleNamespace

import numpy as np

from runtime.reaction_timing import TimingFeatures
from runtime.reaction_turns import eligible
from training.eval_turn_model import Replay, dialogue_phases, phase_counts
from training.train_turn_model import average_precision
from training.turn_training_data import activity_targets, usable_motion


class TurnResponse(unittest.TestCase):
    def test_gate_accepts_short_pause_excludes_speech_and_cold_silence(self):
        state=TimingFeatures()
        audio=np.zeros(67,"f")
        for i in range(120):
            x=state.observe(audio,audio,(False,False))
            self.assertFalse(bool(eligible(x)))
        state.observe(audio,audio,(True,False))
        for age in range(1,29):
            self.assertEqual(bool(eligible(state.observe(audio,audio,(False,False)))),age<=27)
        self.assertFalse(eligible(state.observe(audio,audio,(True,True))))

    def test_future_speech_is_an_offline_label(self):
        flags=np.zeros((75,2),bool)
        flags[:10,0]=True
        flags[22:32,1]=True
        x=activity_targets(flags,np.array([22]),np.array([10]))
        self.assertEqual(x[0,1],0)
        self.assertAlmostEqual(float(x[0,3]),10/24)
        self.assertEqual(x[0,4],1)
        self.assertEqual(dialogue_phases(flags)[10],3)

    def test_tracking_dropout_is_unknown_and_cannot_create_a_reaction(self):
        flags=np.zeros((120,2),bool)
        flags[:,0]=True
        values=np.zeros((120,8),"f")
        values[55:60,0]=.35
        ok=np.ones(120,bool)
        ok[58]=False
        events,quiet,valid=usable_motion(values,ok,flags)
        self.assertEqual(len(events),0)
        self.assertFalse(valid[46:71].any())
        self.assertFalse(quiet[46:71].any())
        self.assertTrue(quiet[83])

    def test_shift_preserves_number_of_scorable_events_and_global_phase_matching(self):
        flags=np.zeros((88,2),bool)
        flags[12:20,0]=True
        valid=np.ones(88,bool)
        valid[17]=False
        t=SimpleNamespace(flags=flags,valid=valid,events=np.array([[15,17,18]]))
        req=Replay.__new__(Replay)
        req.t=t
        req.hops=np.arange(0,88,4)
        req.allowed=np.ones(len(req.hops),bool)
        shifted=req.displaced([[13,17],[17,21],[21,25]],23)
        self.assertEqual(len(shifted),2)
        self.assertTrue(all(valid[a] for a,b in shifted))
        scores=phase_counts(t,dialogue_phases(flags),[[12,15],[19,21]])
        self.assertEqual(scores[:,2].sum(),1)
        self.assertEqual(scores[:,4].sum(),1)

    def test_average_precision_groups_tied_thresholds(self):
        truth=np.array([1,0,0,1])
        self.assertEqual(average_precision(truth,np.ones(4)),.5)
        self.assertEqual(average_precision(truth,truth),1)
