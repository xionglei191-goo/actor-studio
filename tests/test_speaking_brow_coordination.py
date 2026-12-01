import unittest

import numpy as np

from runtime.articulation import JawRefiner
from runtime.bioframe_stream import _NEUTRAL_FRAME_219
from runtime.features import AUDIO_DIM
from runtime.phonetics import OFFSETS
from runtime.rig import FACE
from runtime.speaking_expression import SpeakingExpression


def affect(fear=0.,surprise=0.):
    return [0.,0.,fear,surprise,0.,0.,0.,0.,0.,.5,.5,.1,.5,0.]


def apply(driver,count):
    rows = np.tile(np.full(len(FACE),.16),(count,1))
    rows[:,FACE.index('browDownRight')] = .27
    rows[:,FACE.index('mouthPucker')] = .74
    audio = np.zeros((count,len(OFFSETS),AUDIO_DIM))
    audio[:,:,64] = .68
    driver.apply(rows,audio)
    return rows


class SpeakingBrowCoordinationTests(unittest.TestCase):
    def test_sustained_height_relaxes_while_medial_tension_continues(self):
        rows = apply(SpeakingExpression(affect(fear=.9),prepared=True), 90)
        raised, knit = FACE.index('browInnerUp'), FACE.index('browDownLeft')
        self.assertGreater(rows[8,raised], rows[-1,raised]+.15)
        self.assertGreater(rows[-1,knit], rows[8,knit])

    def test_lateral_tension_survives_a_narrow_jaw_and_yields_to_lip_rounding(self):
        sound = np.zeros((14, AUDIO_DIM), dtype='f')
        sound[:,64] = .65
        sound[:,66] = .9
        track = np.tile(_NEUTRAL_FRAME_219, (len(sound), 1))
        stretch = FACE.index('mouthStretchLeft')
        for word in ('衣', '乌', '鱼'):
            poses = []
            for level in (0., .9):
                state = JawRefiner(word, affect=affect(fear=level), prepared=True)
                state.session = None
                rows, _ = state.push_with_tongue(sound, track, final=True)
                poses.append(rows[4])
            neutral, fearful = poses
            if word == '衣':
                self.assertGreater(fearful[stretch], neutral[stretch]+.35)
                self.assertLess(fearful[FACE.index('jawOpen')], .15)
            else:
                np.testing.assert_allclose(fearful[[stretch, FACE.index('mouthPucker')]],
                                           neutral[[stretch, FACE.index('mouthPucker')]], atol=.015)

    def test_shape_survives_packet_boundaries_and_preserves_oral_pose(self):
        fear,surprise = affect(fear=.9),affect(surprise=.9)
        full = apply(SpeakingExpression(fear,prepared=True),30)
        controller = SpeakingExpression(fear,prepared=True)
        chunks = np.concatenate([apply(controller,n) for n in (3,11,1,15)])
        np.testing.assert_allclose(full,chunks,atol=1.e-7)
        other = apply(SpeakingExpression(surprise,prepared=True),30)
        inner,outer,down = [FACE.index(k) for k in ('browInnerUp','browOuterUpLeft','browDownLeft')]
        self.assertGreater(full[-1,inner]-full[-1,outer],other[-1,inner]-other[-1,outer]+.20)
        self.assertGreater(full[-1,down],other[-1,down]+.14)
        self.assertGreater(full[-1,FACE.index('browDownRight')],full[-1,down])
        oral = [FACE.index(k) for k in ('mouthPucker','mouthFunnel','mouthClose','mouthRollLower','jawOpen')]
        np.testing.assert_array_equal(full[:,oral],other[:,oral])

    def test_change_of_intent_releases_the_previous_coordination_smoothly(self):
        driver = SpeakingExpression(affect(fear=.9),prepared=True)
        before = apply(driver,40)
        driver.set_affect(affect(surprise=.9))
        after = apply(driver,100)
        ids = [FACE.index(k) for k in ('browInnerUp','browOuterUpLeft','browDownLeft')]
        self.assertLess(np.max(abs(after[0,ids]-before[-1,ids])),.10)
        self.assertGreater(after[-1,ids[1]],before[-1,ids[1]]+.20)
        self.assertTrue(np.isfinite(after).all())
        self.assertTrue(((after>=0.) & (after<=1.)).all())

