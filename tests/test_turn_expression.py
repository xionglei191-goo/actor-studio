import unittest

import numpy as np

from runtime.action_director import generate_post_speech_frames
from runtime.attention import SpatialAttentionController, attach_to_broadcaster
from runtime.bioframe_stream import AudioPlayoutClock, BioFrameBroadcaster, _NEUTRAL_FRAME_219
from runtime.rig import FACE
from runtime.turn_face import PauseFace, mouth_rest_posture, release_mouth


def routed(cues=None):
    return dict(arousal=.7, valence=-.45, restraint=.1, gaze_seed=23, discourse_cues=cues or {},
                affect=[0.,0.,.9,0.,0.,0.,0.,0.,0.,.5,.5,.1,.5,0.])


def schedule(cues=None, wrapped=False):
    clock = AudioPlayoutClock()
    stage = BioFrameBroadcaster(fps=60, udp_enabled=False)
    if wrapped:
        attach_to_broadcaster(stage, SpatialAttentionController())
    uid = stage.start_utterance('take', routed(cues), audio_playout=clock)
    raw = np.tile(_NEUTRAL_FRAME_219, (35, 1))
    raw[:, FACE.index('browInnerUp')] = .5
    raw[:, FACE.index('mouthClose')] = .86
    raw[:, FACE.index('mouthRollUpper')] = .57
    raw[:, FACE.index('jawOpen')] = .025
    stage.push_speech_chunk(uid, raw, np.zeros((35,4)), np.full(35,.9), sample_start=0,
                            pcm_samples=28000, sample_rate=24000)
    stage.finish_utterance(uid)
    rows = {}
    for i in range(-55, 13):
        t = i/60
        now = 1000.+t
        if i >= -14:
            clock.update(dict(sample=max(0,round(t*24000)), rate=24000, buffered=28000,
                              lead_ms=min(0.,1000*t), moving=True), now=now)
        rows[i] = stage.step_frame(1/60, timestamp_now=now)
    return stage, rows


class TurnExpressionTests(unittest.TestCase):
    def test_trailing_pcm_and_turn_end_share_the_same_mouth_release_clock(self):
        neutral = _NEUTRAL_FRAME_219.copy()
        visible = neutral.copy()
        visible[FACE.index('browInnerUp')] = .65
        times = np.arange(1,16) / 30.
        posture = mouth_rest_posture(routed()['affect'])
        continuous = np.tile(visible, (len(times),1))
        release_mouth(continuous, visible-neutral, posture, times)
        for n in (2,5,8):
            post = generate_post_speech_frames(continuous[n-1], neutral, routed(), trailing_silence_s=times[n-1])
            for key in ('jawOpen','mouthLowerDownLeft','mouthStretchRight'):
                ch = FACE.index(key)
                np.testing.assert_allclose(post[:len(times)-n,ch], continuous[n:,ch], atol=2.e-6)
        active = [False, False, True, False, False, True]
        ages = PauseFace().apply(np.tile(visible, (len(active),1)), active)
        np.testing.assert_allclose(ages, [0.,0.,0.,1/30,2/30,0.])
        jaw = FACE.index('jawOpen')
        inferred = np.tile(visible, (7,1))
        inferred[:,jaw] = [.18,.18,.70,.60,.60,.05,.12]
        PauseFace().apply(inferred, [True,True,False,False,False,False,True],
                          phone_room=[1.,1.,1.,1.,1.,0.,1.])
        np.testing.assert_allclose(inferred[2:5,jaw], .18*np.exp(-np.arange(1,4)/(30*.12)), atol=1.e-6)
        self.assertAlmostEqual(inferred[5,jaw], .05, places=6)

    def test_end_of_speech_keeps_a_decaying_expression_after_the_final_consonant(self):
        neutral = _NEUTRAL_FRAME_219.copy()
        last = neutral.copy()
        for side in ('Left','Right'):
            last[FACE.index('eyeWide'+side)] = .55
        last[FACE.index('mouthClose')] = .84
        plain = generate_post_speech_frames(last, neutral, {**routed(), 'affect': None})
        fear = generate_post_speech_frames(last, neutral, routed())
        surprise = generate_post_speech_frames(last, neutral, {**routed(), 'affect': {'surprise': .9, 'restraint': .1}})
        mouth = FACE.index('mouthPucker')
        self.assertGreater(surprise[5, mouth], fear[5, mouth]+.035)
        self.assertGreater(fear[5, FACE.index('mouthStretchLeft')], surprise[5, FACE.index('mouthStretchLeft')]+.045)
        np.testing.assert_allclose(fear[:, FACE.index('mouthClose')], plain[:, FACE.index('mouthClose')])
        aged = generate_post_speech_frames(last, neutral, routed(), trailing_silence_s=2.)
        self.assertGreater(fear[5, FACE.index('jawOpen')], aged[5, FACE.index('jawOpen')]+.04)
        self.assertLess(surprise[-1, mouth], surprise[5, mouth])
        blinking = last.copy()
        blinking[FACE.index('browInnerUp')] = .60
        for side in ('Left','Right'):
            blinking[FACE.index('eyeWide'+side)] = 0.
            blinking[FACE.index('eyeBlink'+side)] = 1.
        with_blink = generate_post_speech_frames(blinking, neutral, routed())
        np.testing.assert_allclose(with_blink[:,FACE.index('jawOpen')], fear[:,FACE.index('jawOpen')])

    def test_anticipation_waits_for_audio_and_meets_the_first_bilabial(self):
        stage, rows = schedule()
        brow, lip = FACE.index('browInnerUp'), FACE.index('mouthClose')
        self.assertLess(rows[-22].l2_face[brow], .04)
        self.assertLess(rows[-22].l2_face[lip], .04)
        self.assertGreater(rows[-5].l2_face[brow], .25)
        self.assertGreater(rows[-2].l3_organs.bilabial_seal, .65)
        self.assertGreater(rows[-2].l2_face[FACE.index('mouthRollUpper')], .4)
        self.assertLess(abs(rows[0].l2_face[brow] - rows[-1].l2_face[brow]), .05)
        self.assertLess(abs(rows[0].l2_face[lip] - rows[-1].l2_face[lip]), .07)
        self.assertTrue(all(f.clock.sample_index==0 for i,f in rows.items() if i<0))
        self.assertEqual(rows[0].clock.stage, 'speaking')
        stage.interrupt('take')
        self.assertEqual(stage.step_frame().clock.stage, 'listening')
        self.assertIsNone(stage._turn_onset)

    def test_only_a_scheduled_contextual_glance_can_precede_speech(self):
        for wrapped in (False, True):
            _, looking = schedule({'gaze_orient':True}, wrapped)
            _, comfort = schedule({'gaze_reassure':True}, wrapped)
            baseline = np.asarray(looking[-35].l3_organs.gaze_target_world)
            early = np.asarray(looking[-4].l3_organs.gaze_target_world)
            self.assertGreater(np.linalg.norm(early-baseline), .04)
            np.testing.assert_allclose(looking[0].l3_organs.gaze_target_world, early, atol=.002)
            np.testing.assert_allclose(comfort[-35].l3_organs.gaze_target_world,
                                       comfort[-4].l3_organs.gaze_target_world, atol=.002)

    def test_pause_carries_a_visible_expression_without_moving_a_rounded_vowel(self):
        brow, smile, pucker = [FACE.index(k) for k in ('browDownLeft','mouthSmileLeft','mouthPucker')]
        faces = np.zeros((71, len(FACE)), 'f')
        faces[:12, [brow, smile]] = [.55, .60]
        faces[12:, pucker] = .8
        active = np.arange(len(faces)) < 12
        room = np.where(active, 1., .35)
        together = faces.copy()
        PauseFace().apply(together, active, room)
        self.assertGreater(together[20,brow], .38)
        self.assertLess(together[-1,brow], .10)
        np.testing.assert_array_equal(together[12:,smile], faces[12:,smile])
        np.testing.assert_array_equal(together[:,pucker], faces[:,pucker])
        split = faces.copy()
        controller = PauseFace()
        for i in range(0,len(faces),7):
            controller.apply(split[i:i+7], active[i:i+7], room[i:i+7])
        np.testing.assert_array_equal(together, split)

    def test_release_starts_with_the_last_face_and_uses_prior_silent_time(self):
        neutral = _NEUTRAL_FRAME_219.copy()
        last = neutral.copy()
        brow, corner, seal = [FACE.index(k) for k in ('browInnerUp','mouthSmileLeft','mouthClose')]
        last[[brow,corner,seal]] = [.60,.40,.86]
        direct = generate_post_speech_frames(last, neutral, routed())
        delayed = generate_post_speech_frames(last, neutral, routed(), trailing_silence_s=12.)
        self.assertGreater(direct[6,corner], .32)
        self.assertLess(direct[6,seal], .18)
        self.assertTrue(np.all(np.diff(direct[:,brow])<=1.e-6))
        self.assertLess(delayed[-1,brow], direct[-1,brow])
        np.testing.assert_allclose(generate_post_speech_frames(neutral,neutral,routed())[:,[brow,corner]],
                                   np.zeros((18,2)), atol=1.e-6)

