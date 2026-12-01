import unittest

import numpy as np

from runtime.bioframe import BioFrame, validate_bioframe
from runtime.bioframe_stream import BioFrameBroadcaster, build_bioframes_for_chunk
from runtime.lip_projection import LipProjection, calibration
from runtime.rig import FACE


class LipMotionTests(unittest.TestCase):
    def test_connected_speech_preserves_the_calibrated_isolated_vowels(self):
        from runtime.articulation import JawRefiner
        for token in ('衣', '屋', '雨', '边', 'yu1'):
            self.assertIsNone(JawRefiner(token).lip_projection)
        if calibration() is not None:
            self.assertIsInstance(JawRefiner('穿雨衣').lip_projection, LipProjection)

    def test_signed_lip_controls_share_the_playout_clock_and_default_to_zero(self):
        bc = BioFrameBroadcaster(udp_enabled=False)
        row = bc._neutral_frame.copy()
        rows = np.repeat(row[None], 3, axis=0)
        tongue = np.zeros((3, 4))
        seal = np.zeros(3)
        delta = np.array([[.3, -.15], [.1, .2], [-.2, .1]])
        plan = dict(objective='ordinary speech', valence=0., arousal=.3, restraint=.2)
        timing = dict(sample_start=0, pcm_samples=2400, sample_rate=24000)
        mirror = build_bioframes_for_chunk(rows, tongue, seal, plan=plan, frame_start=0,
                                           utterance_id='lips', lip_forward=delta, **timing)
        for packet, pair in zip(mirror, delta):
            organs = BioFrame.from_dict(packet).l3_organs
            np.testing.assert_allclose([organs.upper_lip_forward, organs.lower_lip_forward], pair)
        old = mirror[0].copy()
        old['l3_organs'] = {k:v for k,v in old['l3_organs'].items()
                            if k not in ('upper_lip_forward','lower_lip_forward')}
        self.assertEqual(BioFrame.from_dict(old).to_dict()['l3_organs'], old['l3_organs'])
        for bad in (np.nan, 1.3, True):
            with self.assertRaises(ValueError):
                validate_bioframe(dict(old, l3_organs=dict(old['l3_organs'], upper_lip_forward=bad)))
        uid = bc.start_utterance('lips', plan, pre_duration_s=0.)
        bc.push_speech_chunk(uid, rows, tongue, seal, lip_forward=delta, **timing)
        with self.assertRaises(ValueError):
            bc.push_speech_chunk(uid, rows, tongue, seal, lip_forward=np.zeros((2, 2)), **timing)
        from runtime.bioframe_stream import _interpolate_keyframes
        a,b = list(bc._speech_keyframes)[:2]
        np.testing.assert_allclose(_interpolate_keyframes(a,b,.5)[3], (delta[0]+delta[1])/2)
        from dataclasses import replace
        sealed = replace(b, bilabial=1., lip_forward=(0., 0.))
        for phase in np.linspace(0., 1., 21):
            closing = _interpolate_keyframes(a, sealed, phase)
            opening = _interpolate_keyframes(sealed, a, 1.-phase)
            np.testing.assert_allclose(closing[3], opening[3], atol=1e-6)
            if closing[2] >= .62:
                np.testing.assert_array_equal(closing[3], [0., 0.])

    def test_projection_is_packet_invariant_and_releases_before_a_strong_seal(self):
        model = calibration()
        if model is None:
            self.skipTest('Requires the studio lip projection calibration')
        n = 24
        face = np.zeros((n, len(FACE)))
        face[:, FACE.index('mouthPucker')] = .42
        face[:, FACE.index('mouthFunnel')] = .32
        seal = np.r_[np.zeros(15), np.ones(9)]
        targets = np.tile([5.6, .1, .85, 0.], (n, 1))
        whole = LipProjection(model).corrections(face, seal, targets)
        stream = LipProjection(model)
        pieces = [stream.corrections(face[i:i+5], seal[i:i+5], targets[i:i+5]) for i in range(0,n,5)]
        np.testing.assert_allclose(whole, np.vstack(pieces), atol=1e-6)
        self.assertGreater(whole[8,0], whole[8,1])
        self.assertTrue(np.array_equal(whole[15:], np.zeros((9,2))))
