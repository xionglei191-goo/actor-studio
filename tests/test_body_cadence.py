import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.bioframe_stream import AudioPlayoutClock, BioFrameBroadcaster, native_speech_track
from runtime.reaction_control import ReactionController


def stage_for_body(clock=None, preparation=0.):
    stage = BioFrameBroadcaster(fps=60, udp_enabled=False)
    stage.start_utterance("body", {"arousal": .4, "valence": .1, "restraint": .3},
                          audio_playout=clock, pre_duration_s=preparation)
    return stage


class BodyCadenceTests(unittest.TestCase):
    def test_native_body_midpoints_cross_packets_and_take_the_short_arc(self):
        rotations = np.tile([0., 0., 0., 1.], (4, 42, 1)).astype("f")
        rotations[:, 0] = Rotation.from_rotvec(np.column_stack(([166, 176, 186, 174], np.zeros((4, 2)))), degrees=True).as_quat()
        rotations[1::2] *= -1
        face = np.repeat(np.linspace(.1, .8, 8, dtype="f")[:, None], 51, axis=1)
        tongue = face[:, :4].copy()

        def drive(stops):
            stage = stage_for_body()
            lo = 0
            for hi in stops:
                span = slice(2*lo, 2*hi)
                track = native_speech_track(face[span], rotations[lo:hi].reshape(-1, 168))
                stage.push_speech_chunk("body", track, tongue[span], None, fps_in=60, body_at_half_rate=True,
                                        sample_start=800*lo, pcm_samples=800*(hi-lo), sample_rate=24000)
                lo = hi
            queue = stage._speech_keyframes
            np.testing.assert_array_equal([f.sample_index for f in queue], np.arange(8)*400)
            np.testing.assert_array_equal([f.tongue4 for f in queue], tongue)
            return np.stack([f.motion_219 for f in queue])

        result = drive([1, 3, 4])
        np.testing.assert_array_equal(result, drive([4]))
        np.testing.assert_array_equal(result[:, :51], face)
        np.testing.assert_array_equal(result[::2, 51:], rotations.reshape(4, -1))
        angles = np.array([166, 171, 176, 181, 186, 180, 174, 174])
        expected = Rotation.from_rotvec(np.column_stack((angles, np.zeros((8, 2)))), degrees=True)
        np.testing.assert_allclose((expected.inv()*Rotation.from_quat(result[:, 51:55])).magnitude(), 0., atol=1e-6)

    def test_head_moves_continuously_into_first_audio_pose_even_when_audio_arms_late(self):
        for lead in (.30, 0.):
            with self.subTest(lead=lead):
                clock = AudioPlayoutClock()
                stage = stage_for_body(clock, .3)
                neutral = stage._current_motion.copy()
                target = Rotation.from_quat(neutral[51:55]) * Rotation.from_euler("x", 12, degrees=True)
                track = np.repeat(neutral[None], 30, axis=0)
                track[:, 51:55] = target.as_quat()
                stage.push_speech_chunk("body", track, np.zeros((30, 4)), None, sample_start=0,
                                        pcm_samples=24000, sample_rate=24000)
                poses = []
                for i in range(-24, 25):
                    t = i/60
                    if t >= -lead:
                        clock.update(dict(sample=max(0, i*400), rate=24000, buffered=24000,
                                          lead_ms=min(0., t)*1000, moving=True, finished=False), now=10000+t)
                    frame = stage.step_frame(1/60, timestamp_now=10000+t)
                    if t < 0:
                        self.assertEqual(frame.clock.sample_index, 0)
                    poses.append(frame.l1_body["Head"])
                observed = Rotation.from_quat(poses)
                steps = (observed[:-1].inv()*observed[1:]).magnitude()
                self.assertLess(np.rad2deg(steps.max()), 1.8)
                self.assertLess((observed[-1].inv()*target).magnitude(), 1e-6)

    def test_listener_body_travels_between_l1_updates(self):
        control = ReactionController(None)
        control.recruitment[0] = 1.
        control.target[0] = .8
        body = [float(control.sample(k)[0][0]) for k in range(8)]
        self.assertTrue(np.all(np.diff(body) > 0.))
        self.assertAlmostEqual(body[3], .7*.24*.8)
        self.assertAlmostEqual(body[7], .7*(1.-.76**2)*.8)
        self.assertEqual(control.updates.tolist(), [2, 4, 8])
        self.assertEqual(control.calls, 0)
