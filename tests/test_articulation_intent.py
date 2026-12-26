"""Regression coverage for utterance-local emotion, speech contact and routing."""
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.io import wavfile

from runtime.articulation import JawRefiner
from runtime.bioframe_stream import _NEUTRAL_FRAME_219
from runtime.features import offline
from runtime.phrase_intent import NEUTRAL, primary, route_keys, transcript_direction, transcript_weights
from runtime.rig import FACE
from runtime.v9_performance import MUSCLE_COUNT, V10PerformanceStreamer
from tests.test_continuous_expression import manual, run_steps


class ArticulationIntentTests(unittest.TestCase):
    def test_sentence_boundary_and_shared_appraisal(self):
        for intro in ('什么？', '前面有人在追我，'):
            v = route_keys(None, intro+'我怕极了！', NEUTRAL, .15)
            self.assertGreater(v[0][1][2], .5)
        for intro in ('我们坐在门口。', '我们坐在门口，后来'):
            v = route_keys(None, intro+'我很高兴。', NEUTRAL, .15)
            np.testing.assert_array_equal(v[0][1], NEUTRAL)
            self.assertEqual(v[1][0], 6)
            self.assertGreater(v[1][1][0], .5)

    def test_text_head_is_optional_for_non_bge_inputs_and_context(self):
        names, w, b = transcript_weights()
        self.assertEqual((len(names), w.size + b.size), (7, 3591))
        enc = Mock()
        for invalid in (np.zeros(512), np.ones(9), np.full(512, np.nan)):
            enc.encode.return_value = invalid
            self.assertIsNone(transcript_direction(enc, '短句'))
        enc.encode.return_value = w[1] / np.linalg.norm(w[1])
        self.assertGreater(transcript_direction(enc, '短句')[0], 0)
        np.testing.assert_array_equal(route_keys(enc, '短句', NEUTRAL, .55, history='有上下文')[0][1],
                                      NEUTRAL)

    def test_lip_sharing_only_on_open_nonrounded_vowels(self):
        motion = manual()
        batch = run_steps(motion, end=5)
        x = np.tile(_NEUTRAL_FRAME_219, (5, 1)).copy()
        x[:, 24] = .30
        x[:, 33:35] = .36
        ref = x.copy()
        ref[:, 33:35] = 0.
        phon = dict(speech_gate=np.ones(5), bilabial_stiffness=np.eye(5)[1],
                    labiodental_stiffness=np.eye(5)[2], rounding_stiffness=np.eye(5)[3])
        for data in (x, ref):
            motion.compose(data, batch, phon, np.eye(5)[4])
        up = x[:, 47:49] - ref[:, 47:49]
        down = .36 - x[:, 33:35]
        self.assertGreater(up[0].min(), .08)
        np.testing.assert_allclose(up[1:], 0., atol=1e-7)
        np.testing.assert_allclose(1.932*up, 1.852*down, atol=1e-6)
        np.testing.assert_allclose(x[:, 24], .30)

    def test_sustained_focus_does_not_retrigger_and_pitch_can_accent(self):
        actor = manual()
        row = np.zeros(67)
        row[66] = .9
        for _ in range(90):
            actor._step(row, 0, 0., 0, np.zeros(4), .48)
        self.assertLess(actor.pulse, .01)
        # One second without an accent lets the speaker's baseline settle.
        for _ in range(30):
            actor._step(row, 0, 0., 0, np.zeros(4), 0.)
        row[65] = 1.
        actor._step(row, 0, 0., 0, np.zeros(4), .08)
        self.assertGreater(actor.pulse, .5)

    def test_v10_release_uses_one_call_and_preserves_jaw_and_tongue(self):
        engine = Mock()
        engine.d_model = 2

        def predict(_, data):
            conditions = data['affect']
            size, n, _ = data['audio'].shape
            result = np.full((size, 2*n, MUSCLE_COUNT+20), .28, dtype='f')
            # Model a saturated emotion that persists at low intensities.
            result[:, :, :MUSCLE_COUNT] = (conditions[:, 0] > 0.)[:, None, None]
            return result, result[:, :, :MUSCLE_COUNT].copy(), None

        engine.perf_sess.run.side_effect = predict
        engine.project_to_arkit51.side_effect = lambda m, *args: np.zeros((len(m), len(FACE)), dtype='f')
        actor = V10PerformanceStreamer(engine, NEUTRAL)
        curve = np.stack([primary(0, z) for z in (.8, .3, .10, .05)])
        result = actor.push(np.zeros((4, 67), dtype='f'), affect_curve=curve)
        engine.perf_sess.run.assert_called_once()
        self.assertLessEqual(len(engine.perf_sess.run.call_args.args[1]['affect']), 3)
        self.assertLess(result['v9_muscles_60'][-1, 0], .3)
        self.assertGreater(result['v9_muscles_60'][0, 0], .95)
        np.testing.assert_allclose(result['v9_muscles_60'][:, MUSCLE_COUNT:], .28)
        np.testing.assert_allclose(result['tongue_4_60'], .28)

    def test_actual_speech_curve_is_independent_of_packet_size(self):
        path = Path(__file__).resolve().parents[1]/'tests/fixtures/expression/turn.wav'
        sr, pcm = wavfile.read(path)
        audio = offline(pcm.astype('f') / 32768, sr)
        # One continuous opposing-intent transition, deliberately misaligned with packets.
        mix = np.clip((np.arange(len(audio))-39) / 23, 0., 1.)[:, None]
        curve = (1.-mix)*primary(2, .78) + mix*primary(0, .87)
        base = np.full((len(audio), len(FACE)), .11, dtype='f')

        def capture(size):
            actor = JawRefiner('我刚才真的很害怕，看到你平安回来，我终于放心了。', affect=curve[0])
            cursor = 0
            def drive(centers, phon):
                nonlocal cursor
                start = cursor
                cursor += len(centers)
                actor.expression.curve = curve[start:cursor]
                return base[start:cursor].copy()
            outputs = []
            for i in range(0, len(audio), size):
                motion, tongue = actor.push_with_tongue(audio[i:i+size], base[i:i+size],
                                                       final=i+size >= len(audio), drive=drive)
                outputs.append(np.column_stack((motion, tongue)))
            self.assertEqual(cursor, len(audio))
            return np.concatenate(outputs)
        whole = capture(len(audio))
        for size in (3, 11):
            np.testing.assert_allclose(capture(size), whole, atol=3e-6)
