import unittest
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from runtime.attention import SpatialAttentionController, attach_to_broadcaster
from runtime.bioframe_stream import BioFrameBroadcaster, _NEUTRAL_FRAME_219, build_bioframes_for_chunk
from runtime.features import AUDIO_DIM
from runtime.labial_timing import LabialTiming, calibration as contact_model
from runtime.ocular_physiology import BinocularOcularSystem
from runtime.phonetics import OFFSETS, ORAL_INDEX, PhoneticCoarticulator, parse_syllable, text_to_pinyin
from runtime.speaking_gaze import SpeakingGaze, gaze_seed_for_line
from runtime.spoken_lip_dynamics import SpokenLipDynamics
from runtime.speech_alignment import SpeechAlignment, analysis_packets
from runtime.speaking_expression import SpeakingExpression
from runtime.speaking_intent import primary_choices
from runtime.rig import FACE


class MandarinGestureTests(unittest.TestCase):
    def test_signed_height_releases_in_silence_and_accepts_older_weights(self):
        import tempfile
        from pathlib import Path
        from runtime import mandarin_tongue
        source = mandarin_tongue.ROOT / "assets/mandarin-tongue.npz"
        windows = np.zeros((2, len(OFFSETS), AUDIO_DIM), dtype=np.float32)
        windows[:, :, 64] = -3.
        np.testing.assert_array_equal(mandarin_tongue.MandarinTongueMotion(source).tip_height_mm(windows), [0., 0.])
        with np.load(source, allow_pickle=False) as weights, tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tongue.npz"
            previous = {k: weights[k] for k in weights.files if not k.startswith("signed_")}
            np.savez(path, **previous)
            self.assertIsNone(mandarin_tongue.MandarinTongueMotion(path).tip_height_mm(windows))
            np.savez(path, **previous, signed_b3=np.float32(1.))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                mandarin_tongue.MandarinTongueMotion(path)

    def test_signed_height_subframes_keep_the_audio_centers_and_reset_between_speakers(self):
        from runtime.articulation import NativeFaceAnchor
        target = np.array([-7., -1., 0., 3., 1., -2.], dtype=np.float32)
        anchor = NativeFaceAnchor()
        full = anchor.tip_height_mm(target)
        np.testing.assert_allclose(full.reshape(-1, 2).mean(1), target)
        self.assertIsNone(anchor.tip_height_mm(None))
        np.testing.assert_array_equal(full, np.r_[anchor.tip_height_mm(target[:2]), anchor.tip_height_mm(target[2:])])

    def test_tongue_side_subframes_keep_sign_neutral_and_chunk_invariance(self):
        from runtime.articulation import NativeFaceAnchor
        targets = np.array([-.95,-.15,0.,.60,1.,0.,-.45],dtype="f")
        samples = NativeFaceAnchor().lateral(targets)
        anchor = NativeFaceAnchor()
        np.testing.assert_array_equal(samples,np.r_[anchor.lateral(targets[:3]),anchor.lateral(targets[3:])])
        pairs = samples.reshape(-1,2)
        np.testing.assert_allclose(pairs.mean(axis=1),targets,atol=1.e-7)
        self.assertTrue(np.all(pairs[targets==0.] == 0.))
        self.assertTrue(np.all(pairs*targets[:,None] >= 0.))
        self.assertLessEqual(float(np.abs(pairs).max()),1.)

    def test_verified_initial_takes_precedence_only_near_its_landmark(self):
        from runtime.lingual_lateral import LATERAL_INPUTS,lateral_prediction
        # Deliberately ambiguous acoustics. Check planned /li/, confirmed /na/ and an unlabelled frame.
        rows = np.zeros((3,LATERAL_INPUTS),dtype="f")
        rows[0,5*4] = 1.
        rows[1,1] = rows[1,32] = 1.
        weights = dict(lateral_mean=np.zeros(LATERAL_INPUTS),lateral_scale=np.ones(LATERAL_INPUTS),
                       lateral_w1=np.zeros((LATERAL_INPUTS,32)),lateral_b1=np.zeros(32),
                       lateral_w2=np.zeros((32,9)),lateral_b2=np.zeros(9),lateral_curves_z=np.zeros((8,11)))
        _,prob,phase = lateral_prediction(rows,weights)
        self.assertEqual(prob[0,5],1.)
        self.assertEqual(prob[1,0],1.)
        np.testing.assert_allclose(prob[2],.125)
        np.testing.assert_allclose(phase,.5)

    def test_alveolar_landmarks_identify_the_initial_and_following_vowel(self):
        from runtime.lingual_onsets import ApicalSchedule, apical_class, SCHEDULE_WIDTH, APICAL_CONTEXTS
        for initial,final in (("n","a"),("l","i"),("l","u"),("n","e")):
            schedule = ApicalSchedule([{"initial":initial,"final":final}])
            context = np.zeros(4*APICAL_CONTEXTS)
            schedule.sample(np.zeros(SCHEDULE_WIDTH),0,.22,1.,5.,None,context)
            self.assertEqual(np.flatnonzero(context).tolist(),[4*apical_class(initial,final)])
            self.assertEqual(float(context.max()),1.)
        context.fill(0.)
        ApicalSchedule([{"initial":"s","final":"an"}]).sample(np.zeros(SCHEDULE_WIDTH),0,.22,1.,5.,None,context)
        self.assertFalse(context.any())

    def test_streamed_contact_survives_packet_edges_and_stops_at_punctuation(self):
        controller = PhoneticCoarticulator('白布，衣裳')
        clock = SpeechAlignment(controller.syllables, None)
        clock.anchors = {0: 4., 1: 11., 2: 18., 3: 26.}
        audio = np.random.default_rng(75).normal(size=(32, AUDIO_DIM)).astype('f')
        audio[:, 64:] = [.1, .2, .65]
        windows = audio[(np.arange(32)[:, None]+OFFSETS).clip(0, 31)]
        weights, settings = contact_model()
        # Even a strong vote for closure cannot reach a vowel in the next clause.
        vote = dict(weights, vector=np.zeros_like(weights['vector']), bias=np.float32(2.4))
        def drive(lengths):
            timing = LabialTiming(controller.syllables, controller._clause_by_syllable, (vote, settings))
            parts = []
            start = 0
            for n in lengths:
                timing.begin(n)
                for j in range(n):
                    idx, sub = divmod(start+j, 8)
                    timing.observe(j, idx, sub/8., clock, .22)
                zero = np.zeros(n, dtype='f')
                parts.append(timing.refine(windows[start:start+n], start, zero, zero, zero))
                start += n
            return np.concatenate(parts)
        result = drive([32])
        np.testing.assert_array_equal(result, drive([1, 11, 2, 6, 12]))
        self.assertGreater(result[:16].max(), .1)
        np.testing.assert_array_equal(result[16:], 0.)

    def test_a_persistent_external_sound_has_one_room_location_across_glances(self):
        eyes = BinocularOcularSystem()
        affect = primary_choices()['surprise']['affect']
        looks, phases = [], []
        for i in range(480):
            angle = .16*np.sin(i/32.)
            state = eyes.step_stage(1/60, stage='speaking', affect=affect, gaze_seed=17,
                    speech_time_s=i/60, speech_active=True, discourse_cues={'gaze_orient':True},
                    head_quat_xyzw=[0., np.sin(angle/2), 0., np.cos(angle/2)])
            focus = state['gaze_focus']
            if not phases or phases[-1] != focus:
                phases.append(focus)
            if focus == 'orient':
                looks.append(state['gaze_target_world'])
        self.assertGreater(phases.count('orient'), 2)
        np.testing.assert_allclose(np.ptp(looks, axis=0), 0., atol=1e-10)
        eyes.step_stage(1/60, stage='listening')
        self.assertIsNone(eyes.speaking_gaze.orient_world)

    def test_late_vowel_observation_disqualifies_a_stop_on_the_preceding_word(self):
        driver = PhoneticCoarticulator('孔边')
        driver.timing = SpeechAlignment(driver.syllables, None)
        driver.timing.anchors = {0: 31.5}
        driver.syl_idx, driver.phase = 1, .15
        driver.stop_anchor = (1, 28)
        window = np.zeros((len(OFFSETS), AUDIO_DIM), dtype='f')
        window[:, 64] = .4
        self.assertEqual(driver._stop_contact(window, 33, .92), .92)
        self.assertIsNone(driver.stop_anchor)
        # A genuine preceding closure remains single when the cursor reaches its vowel.
        driver.timing.anchors[1] = 36.5
        driver.stop_anchor = (1, 33)
        self.assertGreater(driver._stop_contact(window, 33, .4), .9)
        self.assertEqual(driver._stop_contact(window, 37, .4), 0.)

    def test_visible_aperture_persists_across_packets_and_respects_contact(self):
        rng = np.random.default_rng(41)
        frames = rng.normal(size=(42, AUDIO_DIM)).astype('f')
        windows = frames[(np.arange(len(frames))[:, None] + OFFSETS).clip(0, len(frames)-1)]
        expected = SpokenLipDynamics().opening(windows)
        # JawRefiner also supplies packed windows during a live utterance.
        packed = windows.reshape(len(windows), -1)
        np.testing.assert_array_equal(SpokenLipDynamics().opening(packed), expected)
        streamed = SpokenLipDynamics()
        np.testing.assert_array_equal(expected, np.r_[streamed.opening(windows[:7]), streamed.opening(windows[7:])])
        self.assertGreater(np.ptp(expected), .03)
        neutral = np.full((len(windows), len(ORAL_INDEX)), .1)
        neutral[:, ORAL_INDEX['jawOpen']] = .32
        output = neutral.copy()
        contact = np.tile([0., 1.], len(windows)//2)
        SpokenLipDynamics().apply(output, windows, neutral, np.ones(len(contact)), contact, np.zeros(len(contact)))
        np.testing.assert_array_equal(output[1::2], neutral[1::2])
        for name in ('mouthPucker', 'mouthFunnel', 'mouthStretchLeft', 'mouthRollUpper'):
            np.testing.assert_array_equal(output[:, ORAL_INDEX[name]], neutral[:, ORAL_INDEX[name]])
        self.assertGreater(np.max(abs(output[:, ORAL_INDEX['jawOpen']]-neutral[:, ORAL_INDEX['jawOpen']])), .03)

    def test_spoken_lip_margins_remain_continuous_and_yield_at_consonant_contact(self):
        rng = np.random.default_rng(9041)
        frames = rng.normal(size=(39, AUDIO_DIM)).astype('f')
        frames[:, 64:] = [.6, .2, .8]
        windows = frames[(np.arange(len(frames))[:, None] + OFFSETS).clip(0, len(frames)-1)]
        rest = np.full((len(frames), len(ORAL_INDEX)), .15, dtype='f')
        contact = np.zeros(len(frames), dtype='f')
        contact[13:18] = 1.
        def advance(sizes):
            motor = SpokenLipDynamics()
            out = rest.copy()
            begin = 0
            for size in sizes:
                rows = slice(begin, begin+size)
                motor.apply(out[rows], windows[rows].reshape(size, -1), rest[rows], np.ones(size),
                            contact[rows], np.zeros(size))
                begin += size
            return out
        full = advance([len(frames)])
        np.testing.assert_array_equal(full, advance([7, 1, 9, 13, 9]))
        np.testing.assert_array_equal(full[13:18], rest[13:18])
        np.testing.assert_array_equal(full[:, ORAL_INDEX['mouthPucker']], rest[:, ORAL_INDEX['mouthPucker']])
        self.assertGreater(np.max(full[:, ORAL_INDEX['mouthShrugLower']]-rest[:, ORAL_INDEX['mouthShrugLower']]), 0.)

    def test_closed_lips_allow_independent_incisor_travel(self):
        from runtime.articulation import JawRefiner
        windows = np.zeros((8, len(OFFSETS), AUDIO_DIM), dtype='f')
        windows[..., 64] = .6
        neutral = np.full((len(windows), len(ORAL_INDEX)), .12, dtype='f')

        def render(position, evidence):
            driver = JawRefiner('ba1')
            phon = driver.coarticulator.step_windows(windows)
            phon['bilabial_stiffness'][:] = 1.
            phon['labiodental_stiffness'][:] = 0.
            driver.coarticulator.step_windows = Mock(return_value=phon)
            driver.spoken_lips.apply = Mock(return_value=(position, evidence))
            return driver._refine_oral(windows.reshape(len(windows), -1), neutral.copy())[0]

        target = np.linspace(.02, .32, len(windows), dtype='f')
        moving = render(target, np.ones(len(windows)))
        old = render(target, np.zeros(len(windows)))
        jaw, close = ORAL_INDEX['jawOpen'], ORAL_INDEX['mouthClose']
        self.assertGreater(np.ptp(moving[:, jaw]), .10)
        self.assertTrue(np.all(moving[:, jaw] <= .150001))
        self.assertTrue(np.all(moving[:, close] >= .86))
        np.testing.assert_array_equal(np.delete(moving, jaw, axis=1), np.delete(old, jaw, axis=1))

    def test_soft_spread_vowel_keeps_its_visible_aperture(self):
        driver = SpokenLipDynamics()
        driver.opening = Mock(return_value=np.full(3, .005))
        windows = np.zeros((3, len(OFFSETS), AUDIO_DIM), dtype='f')
        windows[:, :, :64] = np.linspace(-1, 1, 64)
        oral = np.zeros((3, len(ORAL_INDEX)))
        jaw = ORAL_INDEX['jawOpen']
        oral[:, jaw] = .16
        pose = oral.copy()
        pose[:, jaw] = .25
        for side in ('Left', 'Right'):
            pose[1:, ORAL_INDEX['mouthStretch' + side]] = .36
        driver.apply(oral, windows, pose, np.ones(3), np.array([0., 0., 1.]), np.zeros(3))
        self.assertLess(oral[0, jaw], .16)
        self.assertGreater(oral[1, jaw], .16)
        self.assertEqual(oral[2, jaw], .16)

    def test_analysis_packets_preserve_audio_across_input_sizes(self):
        pcm=np.arange(24321, dtype='f')
        for size in (1200,7680,len(pcm)):
            source=((pcm[i:i+size],24000) for i in range(0,len(pcm),size))
            packets=list(analysis_packets(source,threading.Event()))
            self.assertEqual([len(a) for a,_,_ in packets],[7680,7680,7680,1281])
            self.assertEqual([last for _,_,last in packets],[False,False,False,True])
            np.testing.assert_array_equal(np.concatenate([a for a,_,_ in packets]),pcm)

    def test_overlapped_recognition_never_applies_the_next_packets_words(self):
        ahead = threading.Event()
        recognizer = Mock()
        recognizer.create_stream.return_value.result = SimpleNamespace(
            tokens=list('白布'), timestamps=[.10, .36])
        recognizer.decode_stream.side_effect = lambda _: ahead.set()
        words = text_to_pinyin('白布在窗边')
        timing, reference = (SpeechAlignment(words, recognizer) for _ in range(2))
        packet = (np.zeros(5120, 'f'), 16000, False, None)
        tail = (packet[0][:500], 16000, True, None)
        cursor = SimpleNamespace(syl_idx=0)
        stream = timing.pipelined(iter([packet] * 3 + [tail]), threading.Event(), cursor)
        for i, (pcm, rate, final, _) in enumerate(stream):
            if i == 0:
                self.assertTrue(ahead.wait(3))
                self.assertEqual(timing.anchors, {})
            reference.push(pcm, rate, cursor.syl_idx, final=final)
            self.assertEqual(timing.anchors, reference.anchors)
            cursor.syl_idx += 1
        self.assertEqual(cursor.syl_idx, 4)
        self.assertEqual(timing.indices, [0, 1])
        self.assertEqual(timing.samples, reference.samples)

    def test_cancel_joins_the_alignment_decoder_without_applying_its_result(self):
        started, stop, done = (threading.Event() for _ in range(3))
        def decode(_):
            started.set()
            stop.wait(3)
            done.set()

        recognizer = Mock()
        recognizer.decode_stream.side_effect = decode
        recognizer.create_stream.return_value.result = SimpleNamespace(
            tokens=list('白布'), timestamps=[.10, .36])
        timing = SpeechAlignment(text_to_pinyin('白布'), recognizer)
        packet = (np.zeros(5120, 'f'), 16000, False, None)
        stream = timing.pipelined(iter([packet] * 9), stop, SimpleNamespace(syl_idx=0))
        next(stream)
        self.assertTrue(started.wait(3))
        stop.set()
        stream.close()
        self.assertTrue(done.is_set())
        self.assertEqual(timing.samples, 10240)
        self.assertFalse(timing.anchors)

    def test_word_timing_uses_adjacent_matches_and_bounded_future_context(self):
        recognizer = Mock()
        stream = recognizer.create_stream.return_value
        stream.result = SimpleNamespace(tokens=['白','布','我'], timestamps=[.10,.32,.49])
        timing = SpeechAlignment(text_to_pinyin('白布放在圆桌旁'), recognizer)
        chunk = np.zeros(4800, np.float32)
        timing.push(chunk, 16000, 0)
        recognizer.decode_stream.assert_not_called()
        timing.push(chunk, 16000, 0)
        self.assertEqual(timing.indices, [0,1])
        self.assertAlmostEqual(timing.position((.32+.055)*30, 5.),1.53)
        self.assertIsNone(timing.position(50,5.))
        stream.result = SimpleNamespace(tokens=['鱼','鹅'], timestamps=[.20,.40])
        saved = dict(timing.anchors)
        timing.push(np.zeros(9600,'f'),16000,2)
        self.assertEqual(timing.anchors,saved)

    def test_exact_length_speech_finalizes_word_times_before_flushing_lips(self):
        recognizer = Mock()
        stream = recognizer.create_stream.return_value
        timing = SpeechAlignment(text_to_pinyin('白布在窗边'), recognizer)
        stream.result = SimpleNamespace(tokens=['白','布'], timestamps=[.10,.36])
        block = np.zeros(5120, dtype=np.float32)
        for _ in range(3):
            timing.push(block, 16000, 0)
        self.assertEqual(timing.indices, [0, 1])
        stream.result = SimpleNamespace(tokens=list('白布在窗边'), timestamps=[.10,.36,.52,.71,.89])
        timing.finish(16000, 3)
        self.assertEqual(timing.indices, [0, 1, 2, 3, 4])
        self.assertEqual(timing.samples, 3 * len(block))
        timing.finish(16000, 3)
        self.assertEqual(recognizer.decode_stream.call_count, 2)
        timing.push(block[:800],16000,4,final=True)
        timing.finish(16000,4)
        self.assertEqual(recognizer.decode_stream.call_count, 3)

    def test_subhop_ending_includes_the_tail_without_shifting_the_observed_window(self):
        recognizer = Mock()
        recognizer.create_stream.return_value.result = SimpleNamespace(tokens=['白','布'], timestamps=[.1,.4])
        clock = SpeechAlignment(text_to_pinyin('白布'), recognizer)
        clock.push(np.arange(64000, dtype=np.float32), 16000, 0)
        original = clock.pcm.copy()
        clock.push(np.array([.25], dtype=np.float32), 16000, 0, final=True)
        np.testing.assert_array_equal(clock.pcm[:-1], original)
        self.assertEqual(clock.pcm[-1], .25)
        self.assertEqual(clock.samples, 64001)

    def test_two_observed_neighbors_restore_a_lost_word_without_snapping_the_lips(self):
        driver = PhoneticCoarticulator('乌衣把鹅飞过去')
        driver.timing = SpeechAlignment(driver.syllables, None)
        driver.timing.anchors = {1: 5., 2: 10.}
        driver.timing.indices = [1, 2]
        driver.timing.centers = [5., 10.]
        self.assertFalse(driver.timing.between_word_centers(14))
        self.assertTrue(driver.timing.between_word_centers(7))
        driver.syl_idx, driver.phase = 5, .48
        driver.frame_offset = 7
        driver.started, driver.in_pause = True, False
        window = np.zeros((1, len(OFFSETS), AUDIO_DIM), dtype=np.float32)
        window[:, :, 64] = .4
        window[:, :, 66] = .8
        first = driver.step_windows(window)
        self.assertEqual(driver.syl_idx, 1)
        old_target = driver.reentry_pose[0]
        undershoot = float(np.clip((driver.syl_rate - 4.2) / 3.4, 0., 1.))
        new_target = driver._blend_at(driver.syl_idx, driver.phase, undershoot, first['focus'][0])[0]
        self.assertGreater(np.linalg.norm(old_target - new_target), .1)
        np.testing.assert_allclose(first['oral_target'][0], (2 * old_target + new_target) / 3, atol=1e-4)
        driver.step_windows(np.repeat(window, 2, axis=0))
        self.assertIsNone(driver.reentry_pose)

    def test_labiodental_tucks_only_the_lower_lip(self):
        from runtime.articulation import JawRefiner
        audio = np.zeros((12, AUDIO_DIM), 'f')
        audio[:, 64:67] = [.3,.2,.65]
        a=JawRefiner('非')
        rows=a.push(audio,np.full((len(audio),len(FACE)),.08,'f'),final=True)
        i=int(np.argmax(rows[:5,FACE.index('mouthRollLower')]))
        self.assertGreater(rows[i,FACE.index('mouthShrugLower')],.20)
        self.assertLess(rows[i,FACE.index('mouthRollUpper')],.1)
        self.assertLess(rows[i,FACE.index('mouthClose')],.1)
        self.assertLess(a.last_bilabial[i],.3)

    def test_vowel_quality_before_nasals_and_in_particles(self):
        for token, expected in (('xian1','eh_front'), ('yuan2','eh_front'), ('xiang1','a'), ('wan3','a'),
                                ('dianr3','eh_front'), ('de5','schwa'), ('de2','e_back'),
                                ('zhe5','schwa'), ('lü4','ü'), ('zhi1','apical_retroflex'), ('zi1','apical_dental')):
            self.assertEqual(parse_syllable(token)['nucleus'], expected, token)
        self.assertEqual(parse_syllable('er2')['coda'], '')
        self.assertEqual(parse_syllable('ng2')['nucleus'], 'ng_syllabic')
        self.assertEqual([(x['nucleus'], x['tone']) for x in text_to_pinyin('lu:4 ê̌')],
                         [('ü', 4), ('eh_front', 3)])

    def test_stiffness_at_spread_lips_does_not_mean_protrusion(self):
        idx = ORAL_INDEX
        spread = PhoneticCoarticulator('衣')._blend_at(0,.58,0.,0.)
        back = PhoneticCoarticulator('乌')._blend_at(0,.58,0.,0.)
        front = PhoneticCoarticulator('鱼')._blend_at(0,.58,0.,0.)
        self.assertGreater(spread[1][idx['mouthPucker']], .6)
        self.assertEqual(spread[-1], 0.)
        for target in (back, front):
            self.assertGreater(target[-1], .7)
            self.assertGreater(target[0][idx['mouthPucker']], spread[0][idx['mouthPucker']])
        self.assertGreater(front[2][1], back[2][1]+.5)

    def test_high_vowel_nuclei_separate_projection_width_and_opening(self):
        idx = ORAL_INDEX
        gestures = {word: PhoneticCoarticulator(word)._blend_at(0, .58, 0., 0.)
                    for word in ('衣', '屋', '淤', '我')}
        spread, back, front, mid = [gestures[w][0] for w in ('衣', '屋', '淤', '我')]
        self.assertGreater(spread[idx['jawOpen']], max(front[idx['jawOpen']], back[idx['jawOpen']]))
        # Preserve the measured separation of front and back rounding on this rig.
        self.assertLess(front[idx['mouthPucker']], .65 * back[idx['mouthPucker']])
        self.assertGreater(front[idx['mouthStretchLeft']], back[idx['mouthStretchLeft']])
        for word in ('屋', '淤'):
            target, _, _, bilabial, labiodental, rounding = gestures[word]
            self.assertLess(max(bilabial, labiodental), .1)
            self.assertGreater(rounding, .7)
            self.assertLess(target[idx['mouthFunnel']], mid[idx['mouthFunnel']])

    def test_diphthongs_move_into_their_own_offglides(self):
        for token,channel in [('bai2','mouthStretchLeft'), ('bei1','mouthStretchLeft'),
                              ('hao3','mouthPucker'), ('qiao3','mouthPucker'), ('ou1','mouthPucker')]:
            align=PhoneticCoarticulator(token)
            early,late=[align._blend_at(0,t,0.,0.)[0] for t in (.45,.89)]
            self.assertLess(late[ORAL_INDEX['jawOpen']], early[ORAL_INDEX['jawOpen']], token)
            self.assertGreater(late[ORAL_INDEX[channel]], early[ORAL_INDEX[channel]], token)
        for token in ('an1', 'ang1', 'eng1'):
            self.assertLess(PhoneticCoarticulator(token)._blend_at(0,.85,0.,0.)[3], .1)

    def test_comma_can_be_spoken_through_and_real_silence_holds(self):
        window=np.zeros((1,len(OFFSETS),AUDIO_DIM),'f')
        window[:,:,64]=.4
        window[:,:,66]=.75
        for text in ('衣，乌，鱼', '只要你愿意，我陪你去取'):
            align=PhoneticCoarticulator(text)
            for _ in range(100):
                align.step_windows(window)
            self.assertEqual(align.syl_idx,len(align.syllables)-1)
        align=PhoneticCoarticulator('衣，白')
        for _ in range(7):
            align.step_windows(window)
        silence=window.copy()
        silence[:,:,64]=-2.
        silence[:,:,66]=0.
        for _ in range(15):
            q=align.step_windows(silence)
        self.assertEqual(q['speech_gate'][0],0.)
        self.assertEqual(q['bilabial_stiffness'][0],0.)


class RegionalExpressionTests(unittest.TestCase):
    def test_emotional_lip_opening_preserves_jaw_contacts_and_rounded_vowels(self):
        from runtime.articulation import JawRefiner
        audio = np.zeros((36, AUDIO_DIM), dtype='f')
        audio[:, 64], audio[:, 66] = .6, .85
        track = np.tile(_NEUTRAL_FRAME_219, (len(audio), 1))
        def render(word, fear, restraint=0., packet=36):
            affect = [0.] * 14
            affect[2], affect[11] = fear, restraint
            driver = JawRefiner(word, affect=affect)
            driver.session = None
            chunks, seals = [], []
            for i in range(0, len(track), packet):
                rows = driver.push(audio[i:i+packet], track[i:i+packet], final=i+packet >= len(track))
                chunks.append(rows)
                seals.append(driver.last_bilabial.copy())
            return np.concatenate(chunks), np.concatenate(seals)

        upper = FACE.index('mouthUpperUpLeft')
        lower = FACE.index('mouthLowerDownLeft')
        jaw = FACE.index('jawOpen')
        neutral, _ = render('a1', 0.)
        fear, _ = render('a1', 1.)
        held, _ = render('a1', 1., restraint=1.)
        np.testing.assert_allclose(fear[:, jaw], neutral[:, jaw])
        self.assertGreater((fear[:, lower] - neutral[:, lower]).max(), .25)
        self.assertGreater((fear[:, upper] - held[:, upper]).max(), .15)
        np.testing.assert_allclose(fear, render('a1', 1., packet=2)[0], atol=1.e-6)
        for word in ('wo3', 'o1', 'wu1', 'yu2'):
            base, _ = render(word, 0.)
            moved, _ = render(word, 1.)
            np.testing.assert_allclose(moved[:, [upper, lower, jaw]], base[:, [upper, lower, jaw]], atol=1.e-6,
                                       err_msg=word)
        for word in ('ba1', 'pa1', 'ma1'):
            moved, seals = render(word, 1.)
            contact = seals > .5
            self.assertTrue(contact.any())
            self.assertTrue((moved[contact, jaw] <= .15 + 1.e-6).all())
            self.assertTrue((moved[contact, FACE.index('mouthClose')] >= moved[contact, jaw]).all())

    def test_cheek_can_tighten_while_an_incompatible_smile_releases(self):
        actor = SpeakingExpression([0., 0., 0., 0., 0., 1., 0., 0., 0., .5, .5, 0., .5, 0.])
        audio = np.zeros((60, len(OFFSETS), AUDIO_DIM), dtype='f')
        audio[:, :, 64] = .9
        face = np.zeros((len(audio), len(FACE)), dtype='f')
        for side in ('Left', 'Right'):
            face[:, FACE.index('mouthSmile' + side)] = .25
        actor.apply(face, audio)
        self.assertLess(face[-1, FACE.index('mouthSmileLeft')], .01)
        self.assertGreater(face[-1, FACE.index('cheekSquintLeft')], .4)
        self.assertGreater(face[-1, FACE.index('browDownLeft')], .40)

    def test_regions_have_distinct_time_courses_and_release_when_intent_changes(self):
        surprise = primary_choices()['surprise']['affect']
        actor = SpeakingExpression(surprise)
        windows = np.zeros((80, len(OFFSETS), AUDIO_DIM), dtype='f')
        windows[:, :, 64] = 1.
        face = np.zeros((len(windows), len(FACE)), dtype='f')
        actor.apply(face, windows)
        inner = FACE.index('browInnerUp')
        lid = FACE.index('eyeWideLeft')
        self.assertLess(np.argmax(face[:, inner] >= .5 * face[-1, inner]),
                        np.argmax(face[:, lid] >= .5 * face[-1, lid]))
        actor.set_affect(primary_choices()['neutral']['affect'])
        released = np.zeros_like(face)
        actor.apply(released[:1], windows[:1])
        actor.apply(released[1:], windows[1:])
        self.assertGreater(released[0, inner], .8 * face[-1, inner])
        self.assertLess(released[-1, inner], .01)
        self.assertEqual(released[:, FACE.index('mouthClose')].max(), 0.)


class SpeakingGazeTests(unittest.TestCase):
    def test_studio_seed_repeats_a_line_and_varies_between_lines(self):
        self.assertEqual(gaze_seed_for_line(23, '你来了？'), gaze_seed_for_line(23, ' 你 来了。'))
        self.assertNotEqual(gaze_seed_for_line(23, '你来了'), gaze_seed_for_line(23, '雨停了'))
        self.assertNotEqual(gaze_seed_for_line(23, '你来了'), gaze_seed_for_line(71, '你来了'))

    def test_partner_features_stay_on_the_face_over_distance_and_head_roll(self):
        affect = primary_choices()['trust']['affect']
        offsets = []
        for distance, roll in ((.55, 0.), (1.65, .42)):
            eyes = BinocularOcularSystem()
            target = np.array([0., 1.5, distance])
            head = (0., 0., np.sin(roll/2), np.cos(roll/2))
            observed = []
            for i in range(250):
                state = eyes.step_stage(1/30, stage='speaking', speech_time_s=i/30, gaze_seed=17,
                    affect=affect, head_pos_world_m=[0., 1.5, 0.], head_quat_xyzw=head, target_world_m=target)
                if state['gaze_focus'] == 'face':
                    observed.append((state['gaze_target_world']-target)*1000.)
            offsets.append(np.array(observed))
        np.testing.assert_allclose(offsets[0], offsets[1], atol=1e-6)
        self.assertGreater(np.max(abs(offsets[0][:,0])), 25.)
        self.assertLess(np.min(offsets[0][:,1]), -60.)

    def test_playout_and_mirror_receive_the_audible_frame_with_a_fixed_jaw(self):
        n = 21
        track = np.tile(_NEUTRAL_FRAME_219, (n, 1))
        features = np.zeros((n, AUDIO_DIM), dtype='f')
        features[:, 64] = np.repeat([.5, -3., .5], 7)
        tongue = np.zeros((n, 4))
        plan = dict(arousal=.3, restraint=.1, valence=0., affect=primary_choices()['trust']['affect'])
        timing = dict(sample_start=0, pcm_samples=n*800, sample_rate=24000)
        for wrapped in (False, True):
            stage = BioFrameBroadcaster(fps=60, udp_enabled=False)
            if wrapped:
                attach_to_broadcaster(stage, SpatialAttentionController())
            _, breath = stage.respiratory_state().apply(track, features, plan)
            probe = Mock(wraps=stage.ocular.speaking_gaze.sample)
            stage.ocular.speaking_gaze.sample = probe
            uid = stage.start_utterance('fixture', plan, pre_duration_s=0.)
            stage.push_speech_chunk(uid, track, tongue, np.zeros(n), respiration=breath, **timing)
            stage.finish_utterance(uid)
            for i in range(2*n+5):
                stage.step_frame(1/60, timestamp_now=1000+i/60)
            states = [call.kwargs['speech_active'] for call in probe.call_args_list
                      if call.kwargs.get('speech_active') is not None]
            self.assertEqual([v for i, v in enumerate(states) if i == 0 or v != states[i-1]],
                             [True, False, True])
        eye = BinocularOcularSystem()
        probe = Mock(wraps=eye.speaking_gaze.sample)
        eye.speaking_gaze.sample = probe
        build_bioframes_for_chunk(track, tongue, np.zeros(n), plan=plan, frame_start=0,
                                  utterance_id='fixture', ocular=eye, respiration=breath, **timing)
        self.assertEqual([call.kwargs['speech_active'] for call in probe.call_args_list],
                         [True]*7 + [False]*7 + [True]*7)

    def test_only_heard_pause_releases_a_fixation_when_pcm_is_available(self):
        affect = primary_choices()['trust']['affect']
        cues = {'gaze_reassure': True}
        for pause in (False, True):
            eyes = SpeakingGaze()
            eyes.sample(0., affect, cues, .2, 23, speech_active=True)
            eyes.target, eyes.until = 'face', 2.
            for i in range(1, 15):
                eyes.sample(i/60, affect, cues, .30 if pause else .02, 23, speech_active=not pause)
            eyes.sample(.25, affect, cues, .32, 23, speech_active=True)
            self.assertEqual(eyes.target, 'partner' if pause else 'face')

    def path(self, name, cues=None, seed=23):
        driver=SpeakingGaze()
        affect=primary_choices()[name]['affect']
        return np.array([driver.sample(k/60,affect,cues or {}, .22, seed) for k in range(240)])

    def test_emotion_and_context_choose_fixations(self):
        neutral=self.path('neutral')
        for name in primary_choices():
            p=self.path(name)
            if name!='neutral':
                self.assertFalse(np.array_equal(p,neutral),name)
            # Targets are held between saccades. All eight presets must return to the partner.
            self.assertLess(np.sum(np.any(np.diff(p,axis=0),axis=1)),12)
            self.assertTrue((p[(np.flatnonzero(p[:,0])[0]+1):]==0.).all(axis=1).any(),name)
        recall=self.path('neutral',{'gaze_recall':True})
        comfort=self.path('neutral',{'gaze_reassure':True})
        self.assertGreater(np.max(abs(recall[:,0])),2*np.max(abs(comfort[:,0])))
        np.testing.assert_array_equal(recall,self.path('neutral',{'gaze_recall':True}))
        self.assertFalse(np.array_equal(recall,self.path('neutral',{'gaze_recall':True},seed=71)))

    def test_audio_hold_and_stage_reset(self):
        eye=BinocularOcularSystem()
        options=dict(affect=primary_choices()['fear']['affect'],discourse_cues={'gaze_orient':True},stage='speaking')
        initial=eye.step_stage(1/60,speech_time_s=0.,**options)
        for _ in range(120):
            hold=eye.step_stage(1/60,speech_time_s=0.,**options)
        self.assertEqual(initial['gaze_target_mm'],hold['gaze_target_mm'])
        event=eye.step_stage(1/60,speech_time_s=.90,**options)
        self.assertEqual(event['gaze_focus'],'orient')
        self.assertNotEqual(event['left_eye_dir'],event['right_eye_dir'])
        self.assertEqual(eye.step_stage(1/60,stage='post_speech')['gaze_target_mm'],initial['gaze_target_mm'])
        self.assertEqual(eye.step_stage(1/60,speech_time_s=0.,**options)['gaze_target_mm'],initial['gaze_target_mm'])

    def test_live_attention_wrapper_and_broadcaster_both_publish_the_fixation(self):
        plan=dict(arousal=.2,restraint=.2,valence=0.,gaze_seed=71,
                  affect=primary_choices()['neutral']['affect'],discourse_cues={'gaze_recall':True})
        for wrapped in (False,True):
            bc=BioFrameBroadcaster(fps=60,udp_enabled=False)
            if wrapped:
                attach_to_broadcaster(bc,SpatialAttentionController())
            count=90
            uid=bc.start_utterance('fixture',plan,pre_duration_s=0.)
            bc.push_speech_chunk(uid,np.repeat(_NEUTRAL_FRAME_219[None],count,axis=0),np.zeros((count,4)),np.zeros(count),
                                 sample_start=0,pcm_samples=800*count,sample_rate=24000)
            bc.finish_utterance(uid)
            targets=[bc.step_frame(1/60,timestamp_now=1000+k/60).l3_organs.gaze_target_world for k in range(130)]
            self.assertGreater(np.ptp(np.asarray(targets)[:,0]),.05)
