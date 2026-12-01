import json
import unittest
from pathlib import Path

from scipy.io import wavfile

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.articulation import JawRefiner, NativeFaceAnchor
from runtime.features import offline
from runtime.phonetics import OFFSETS, ORAL_INDEX, PhoneticCoarticulator, _hydrostat_constrain, align_utterance
from runtime.mandarin_tongue import approach_alveolar_ridge, tongue_model
from runtime.bioframe import BioFrame
from runtime.bioframe_stream import BioFrameBroadcaster, _NEUTRAL_FRAME_219
from runtime.respiration import Respiration, thoracic_offsets
from runtime.rig import FACE
from runtime.speaking_posture import SpeakingPosture


class IntrinsicExpressionTests(unittest.TestCase):
    def test_rounded_glide_precedes_the_wider_vowel_aperture(self):
        for word in ("我", "窝", "握", "多", "说", "过"):
            with self.subTest(word=word):
                actor = PhoneticCoarticulator(word)
                early, late = [actor._blend_at(0, phase, 0., .3) for phase in (.18, .60)]
                first, last = early[0]*early[1], late[0]*late[1]
                for key in ("mouthFunnel", "jawOpen"):
                    self.assertGreater(last[ORAL_INDEX[key]], first[ORAL_INDEX[key]])
                self.assertGreater(first[ORAL_INDEX["mouthPucker"]], last[ORAL_INDEX["mouthPucker"]])
        for word in ("啊", "一"):
            target, *_ = PhoneticCoarticulator(word)._blend_at(0, .18, 0., .3)
            self.assertEqual(target[ORAL_INDEX["mouthPucker"]], 0.)

    def test_recorded_wo_rounds_then_releases_into_b_across_packets(self):
        root = Path(__file__).resolve().parents[1]
        rate, pcm = wavfile.read(root / "tests/fixtures/speech/phrase-3.wav")
        audio = offline(pcm.astype("f") / 32768, rate)
        base = np.full((len(audio), len(FACE)), .1, dtype="f")
        text = "我把备用钥匙放回木盒，明早再拿。"
        whole = JawRefiner(text).push(audio,base,final=True)
        streamed, chunks = JawRefiner(text), []
        for i in range(0,len(audio),3):
            chunks.append(streamed.push(audio[i:i+3],base[i:i+3]))
        chunks.append(streamed.push(audio[:0],base[:0],final=True))
        np.testing.assert_allclose(np.concatenate(chunks), whole, atol=2e-6)
        puck, funnel, jaw, close = whole[:10,[FACE.index(k) for k in
                                              ("mouthPucker","mouthFunnel","jawOpen","mouthClose")]].T
        self.assertLessEqual(np.argmax(puck[:7])+2, np.argmax(funnel[:7]))
        self.assertGreater(jaw[5], jaw[2])
        self.assertLess(close[3], jaw[3])
        self.assertGreater(close[8], .8)
        self.assertLess(puck[8], .06)
        rig_file = root / "ue5/ActorStudioUE/Config/MetaHumanRigLogicMap.json"
        poses = json.loads(rig_file.read_text(encoding="utf-8"))["poses"]
        for quadrant in ("UL", "UR", "DL", "DR"):
            curve = "CTRL_expressions_mouthLipsTowards" + quadrant
            forward = puck * poses["mouthPucker"].get(curve, 0.) + funnel * poses["mouthFunnel"].get(curve, 0.)
            # Both lips project through the vowel opening and release for the following b.
            self.assertGreater(min(forward[2], forward[5]), .55)
            self.assertLess(forward[8], .12)

    def test_preroll_prepares_the_buffered_vowel_and_respects_a_stop(self):
        slot = FACE.index("mouthPucker")
        for seal in (0.,1.):
            bc = BioFrameBroadcaster(fps=60,udp_enabled=False)
            utt = bc.start_utterance("initial",dict(arousal=.2,valence=0.,restraint=.1))
            for i in range(6):
                self.assertEqual(bc.step_frame(1/60).l2_face[slot], 0.)
            track = np.tile(_NEUTRAL_FRAME_219,(3,1))
            track[:,slot] = .62
            bc.push_speech_chunk(utt,track,np.zeros((3,4)),np.full(3,seal),
                                 sample_start=0,pcm_samples=2400,sample_rate=24000)
            frames = [bc.step_frame(1/60) for _ in range(16)]
            pre = [f.l2_face[slot] for f in frames if f.clock.stage=="pre_speech"]
            if seal:
                self.assertEqual(max(pre),0.)
            else:
                self.assertGreater(pre[-1],.5)
                self.assertLess(max(np.diff(pre)),.09)

    def test_speaking_intent_changes_brows_across_stream_chunks(self):
        root = Path(__file__).resolve().parents[1]
        rate, samples = wavfile.read(root / "tests/fixtures/speech/必须.wav")
        audio = offline(samples.astype("f") / 32768, rate)
        base = np.full((len(audio), len(FACE)), .08, dtype="f")
        base[:, FACE.index("browOuterUpRight")] = .14

        def play(question, size):
            actor = JawRefiner(text="我必须把这件事办好。", valence=.04, arousal=.94,
                               restraint=.32, question=question)
            actor.session = None
            return np.concatenate([actor.push(audio[i:i+size], base[i:i+size], final=i+size >= len(audio))
                                   for i in range(0, len(audio), size)])

        firm = play(False, 7)
        inquiry = play(True, 19)
        np.testing.assert_allclose(firm, play(False, len(audio)), atol=1e-6)
        self.assertGreater(np.ptp(firm[:, FACE.index("browDownLeft")]), .25)
        self.assertGreater(np.ptp(inquiry[:, FACE.index("browInnerUp")]),
                           np.ptp(firm[:, FACE.index("browInnerUp")]) + .15)
        self.assertTrue(np.all(inquiry[:, FACE.index("browOuterUpRight")] > inquiry[:, FACE.index("browOuterUpLeft")]))
        np.testing.assert_array_equal(firm[:, 5:], inquiry[:, 5:])

    def test_only_the_question_clause_receives_the_inquiry_accent(self):
        root = Path(__file__).resolve().parents[1]
        rate, samples = wavfile.read(root / "tests/fixtures/speech/phrase-2.wav")
        audio = offline(samples.astype("f") / 32768, rate)
        base = np.full((len(audio), len(FACE)), .08, dtype="f")
        takes = []
        for question in (False, True):
            actor = JawRefiner("那盆薄荷搬到窗边，会不会更好一些？", arousal=.45, question=question)
            actor.session = None
            takes.append(actor.push(audio, base, final=True))
        statement, inquiry = takes
        np.testing.assert_array_equal(statement[:65], inquiry[:65])
        self.assertGreater(np.max(inquiry[100:, FACE.index("browInnerUp")]
                                  - statement[100:, FACE.index("browInnerUp")]), .25)

    def test_steady_voice_and_silence_do_not_cycle_brows(self):
        from runtime.speaking_brows import SpeakingBrows
        from runtime.phonetics import OFFSETS
        actor = SpeakingBrows(question=True)
        signal = np.zeros((160, len(OFFSETS), 67), dtype="f")
        signal[:, :, 64:67] = [.42, .15, .80]
        signal[80:, :, 64:67] = [-3., 0., 0.]
        baseline = np.full((len(signal), len(FACE)), .12, dtype="f")
        actual = baseline.copy()
        actor.apply(actual, signal, valence=.1, arousal=.85, restraint=.3)
        np.testing.assert_array_equal(actual, baseline)

    def test_bi_closure_survives_the_estimated_syllable_boundary(self):
        root = Path(__file__).resolve().parents[1]
        rate, samples = wavfile.read(root / "tests/fixtures/speech/必须.wav")
        features = offline(samples.astype("f") / 32768, rate)
        gestures = align_utterance(features, "我必须把这件事办好。")
        # /b/ of 必 overlaps the estimated start of its vowel on frame 14.
        contact = gestures["bilabial_stiffness"]
        self.assertGreater(float(contact[12:15].min()), .80)
        self.assertLess(float(contact[16:19].max()), .2)

    def test_recorded_bilabial_contact_precedes_release_across_chunks(self):
        # In the fixed PCM the release of /b/ in 边 is at 3.51 s.
        root = Path(__file__).resolve().parents[1]
        rate, samples = wavfile.read(root / "tests/fixtures/speech/phrase-1.wav")
        audio = offline(samples.astype("f") / 32768, rate)
        text = "妈妈把蓝布铺好，慢慢抚平了边角。"
        motion = np.zeros((len(audio), 51), dtype="f")
        motion[:, FACE.index("jawOpen")] = .27

        def replay(strength, chunk):
            actor = JawRefiner(text=text, arousal=strength)
            actor.session = None
            poses, contacts = [], []
            for i in range(0, len(audio), chunk):
                rows = actor.push(audio[i:i+chunk], motion[i:i+chunk], final=i+chunk >= len(audio))
                poses.append(rows)
                contacts.append(actor.last_bilabial.copy())
            return np.concatenate(poses), np.concatenate(contacts)

        normal, seal = replay(.2, 7)
        batch, batch_seal = replay(.2, len(audio))
        firm, firm_seal = replay(.94, 11)
        np.testing.assert_allclose(batch, normal, atol=1e-6)
        np.testing.assert_allclose(batch_seal, seal, atol=1e-6)
        np.testing.assert_allclose(firm_seal, seal, atol=1e-6)
        self.assertGreater(seal[103:106].min(), .8)
        self.assertLess(seal[107:111].max(), .2)
        for key in ("mouthRollUpper", "mouthRollLower", "mouthPressLeft", "mouthPressRight"):
            self.assertGreater(firm[104, FACE.index(key)] - normal[104, FACE.index(key)], .20)
        self.assertGreater(normal[104, FACE.index("mouthClose")], .8)
        # The measured portrait can seal the lips throughout this jaw interval.
        self.assertLessEqual(normal[104, FACE.index("jawOpen")], .150001)
        self.assertGreater(normal[110, FACE.index("jawOpen")], normal[104, FACE.index("jawOpen")] + .05)
        # The same acoustic dip cannot impose a two-lip seal on a known vowel or /f/.
        for single in ("发", "啊"):
            other = align_utterance(audio, single)
            self.assertLessEqual(float(other["bilabial_stiffness"].max()), .35)

    def test_quiet_speech_and_refill(self):
        for fps in (30, 60):
            state = Respiration()
            quiet = [state.step(1/fps, 0, 0) for _ in range(12*fps)]
            self.assertGreater(max(b.nasal for b in quiet), .40)
            self.assertGreater(max(b.volume for b in quiet) - min(b.volume for b in quiet), .42)
            self.assertLess(max(abs(quiet[i].volume - quiet[i-1].volume) for i in range(1,len(quiet))), .04)
            speech = [state.step(1/fps, 1, .25) for _ in range(4*fps)]
            self.assertLess(speech[-1].volume, speech[0].volume)
            self.assertLess(speech[-1].nasal, .001)
            gap = [state.step(1/fps, 0, .12) for _ in range(round(.10*fps))]
            self.assertFalse(state.inhaling)
            pause = [state.step(1/fps, 0, .02) for _ in range(fps)]
            self.assertGreater(max(b.nasal for b in pause), max(b.nasal for b in gap) + .25)
            self.assertEqual(set(thoracic_offsets(pause[-1].volume)), {"Spine1", "Spine2"})

    def test_native_pair_keeps_asymmetric_motion_and_seal(self):
        jaw, close, corner = [FACE.index(n) for n in ("jawOpen", "mouthClose", "mouthSmileLeft")]
        native = np.full((4, 51), .25, dtype="f")
        native[1::2, corner] += .08
        center = np.full((2, 51), .35, dtype="f")
        center[:, jaw], center[:, close] = .19, .12
        result = NativeFaceAnchor().apply(native, center, [.95, 0])
        np.testing.assert_allclose(result[1::2,corner]-result[::2,corner], .08, atol=1e-6)
        np.testing.assert_allclose(result.reshape(2,2,51).mean(axis=1)[:,corner], center[:,corner], atol=1e-6)
        self.assertTrue(np.all(result[:2,jaw] <= .15))
        self.assertTrue(np.all(result[:2,close] >= result[:2,jaw]))
        self.assertAlmostEqual(result[-1,jaw], .19, places=5)

    def test_native_tongue_preserves_each_measured_target_and_rest(self):
        rng = np.random.default_rng(23)
        center = _hydrostat_constrain(rng.random((18, 4)).astype("f"))
        center[6:9] = 0.
        raw = rng.random((36, 4)).astype("f")
        all_frames = NativeFaceAnchor().tongue(raw, center)
        state = NativeFaceAnchor()
        by_chunk = np.concatenate([state.tongue(raw[2*a:2*b], center[a:b]) for a,b in ((0,3),(3,11),(11,18))])
        np.testing.assert_array_equal(all_frames, by_chunk)
        np.testing.assert_allclose(all_frames.reshape(-1, 2, 4).mean(axis=1), center, atol=2.e-7)
        np.testing.assert_allclose(_hydrostat_constrain(all_frames), all_frames, atol=2.e-7)
        np.testing.assert_array_equal(all_frames[12:18], 0.)
        self.assertGreater(abs(all_frames[0::2] - all_frames[1::2]).max(), .01)
        with self.assertRaises(ValueError):
            state.tongue(raw[2:], center)

    def test_ema_tongue_is_chunk_independent_and_settles_in_silence(self):
        sr = 24000
        time = np.arange(sr//2) / sr
        pcm = np.r_[.12*np.sin(2*np.pi*(160*time+75*time*time)), np.zeros(sr//2)].astype("f")
        x = offline(pcm, sr)
        w = x[(np.arange(len(x))[:, None] + OFFSETS).clip(0, len(x)-1)]
        phon = PhoneticCoarticulator("舌头").step_windows(w)
        model = tongue_model()
        self.assertIsNotNone(model)
        expected = model.apply(w, phon)
        stop = 8
        def sub(sl):
            return model.apply(w[sl], {key: phon[key][sl] for key in ("speech_gate","tongue4")})
        np.testing.assert_array_equal(np.concatenate((sub(slice(stop)), sub(slice(stop,None)))), expected)
        self.assertGreater(expected[:15].max(), .10)
        self.assertLess(expected[-1].max(), .006)
        track = np.zeros((len(x), 219), dtype="f")
        refiner = JawRefiner(text="舌头")
        self.assertIs(refiner.tongue_model, model)
        _, actual = refiner.push_with_tongue(x, track, final=True)
        np.testing.assert_allclose(expected, actual, atol=1.e-7)

    def test_apical_target_respects_the_final_jaw_and_tongue_bounds(self):
        faces = np.zeros((4, len(FACE)), dtype="f")
        faces[:, FACE.index("jawOpen")] = [.12, .12, .38, .55]
        tongue = np.tile(np.array([.18, .20, .42, .50], dtype="f"), (4, 1))
        before = faces.copy()
        output = approach_alveolar_ridge(tongue, faces, [0., 1., 1., 1.])
        np.testing.assert_array_equal(output[0], tongue[0])
        np.testing.assert_array_equal(output[:,2:], tongue[:,2:])
        np.testing.assert_array_equal(faces, before)
        self.assertGreater(output[1,0], tongue[1,0])
        self.assertGreater(output[2,1], output[1,1])
        self.assertTrue(np.all(output[:,:2]*.72 + output[:,3:] <= 1.05+1.e-6))
        self.assertTrue(np.all(output[:,1] + output[:,2] <= 1.15+1.e-6))
        with self.assertRaises(ValueError):
            approach_alveolar_ridge(tongue, faces[:-1], np.ones(4))

    def test_apical_timing_distinguishes_initials_and_keeps_native_clock(self):
        root = Path(__file__).resolve().parents[1]
        rate, pcm = wavfile.read(root / "tests/fixtures/speech/phrase-3.wav")
        features = offline(pcm.astype("f") / 32768, rate)
        windows = features[(np.arange(len(features))[:,None]+OFFSETS).clip(0,len(features)-1)]
        model = tongue_model()
        for word in ("缩", "说", "山"):
            phon = PhoneticCoarticulator(word).step_windows(windows)
            self.assertFalse(phon["apical_candidate"].any())
            self.assertFalse(model.estimate(windows, phon)[1].any())
        nasal = PhoneticCoarticulator("拿").step_windows(windows)
        amount = model.estimate(windows, nasal)[1]
        self.assertGreater(amount.max(), .1)
        full = NativeFaceAnchor().apical(amount)
        anchor = NativeFaceAnchor()
        split = np.concatenate([anchor.apical(part) for part in np.array_split(amount, 6)])
        np.testing.assert_array_equal(full, split)
        np.testing.assert_allclose(full.reshape(-1,2).mean(axis=1), amount, atol=1.e-7)
        self.assertTrue(np.all((full >= 0.) & (full <= 1.)))

    def test_audio_only_contact_threshold_releases_without_speech(self):
        model = tongue_model()
        low = model.weights["contact_limits"][1]
        high = model.weights["contact_audio_full"]
        p = np.array([0., low, (low+high)/2., high, 1.], dtype="f")
        expected = np.array([0., 0., .5, 1., 0.], dtype="f")
        contact = model.observed_contact(p, np.array([1., 1., 1., 1., 0.], dtype="f"))
        np.testing.assert_allclose(contact, expected, atol=5.e-7)

    def test_heard_apical_landmark_recovers_a_displaced_script_cursor(self):
        from types import SimpleNamespace
        from runtime.lingual_onsets import ApicalSchedule, SCHEDULE_WIDTH
        initials = ("sh","s","z","w","y","m","l","sh")
        route = ApicalSchedule([{"initial":p} for p in initials])
        timing = SimpleNamespace(indices=[5,6,7], centers=[24.,32.,40.], anchors={5:24.,6:32.,7:40.})
        at_l = np.zeros(SCHEDULE_WIDTH,"f")
        at_sh = np.zeros_like(at_l)
        route.sample(at_l,1,.3,32.,4.,timing)
        route.sample(at_sh,1,.3,40.,4.,timing)
        self.assertEqual(at_l[4],1.)
        self.assertLess(at_sh[4],.001)
        self.assertEqual(at_sh[15],1.)
        self.assertEqual(at_l[12],0.)

    def test_connected_tongue_gesture_is_invariant_to_packet_boundaries(self):
        root = Path(__file__).resolve().parents[1]
        rate, pcm = wavfile.read(root / "tests/fixtures/speech/phrase-3.wav")
        audio = offline(pcm.astype("f")/32768,rate)
        windows = audio[(np.arange(len(audio))[:,None]+OFFSETS).clip(0,len(audio)-1)]
        model = tongue_model()
        def run(parts):
            speech = PhoneticCoarticulator("我把备用钥匙放回木盒，明早再拿。")
            out = []
            for w in parts:
                phon = speech.step_windows(w)
                out.append(model.estimate(w,phon)[1])
            return np.concatenate(out)
        whole = run([windows])
        split = run(np.array_split(windows,11))
        np.testing.assert_allclose(split, whole, rtol=0.,atol=2.e-6)
        self.assertTrue(np.isfinite(split).all())
        self.assertTrue(((split>=0.) & (split<=1.)).all())

    def test_posture_keeps_sustained_intent_and_independent_limb(self):
        support = SpeakingPosture()
        q = np.tile([0.,0.,0.,1.], (42,1))
        audio = np.zeros(67, dtype="f")
        support.apply(q,audio,.7)
        desired = q.copy()
        desired[support.joints] = Rotation.from_rotvec([.13,0,.05]).as_quat()
        desired[0] = Rotation.from_rotvec([0,.25,0]).as_quat()
        first = support.apply(desired,audio,.7)
        self.assertLess(Rotation.from_quat(first[support.joints[0]]).magnitude(), .10)
        for _ in range(150):
            last = support.apply(desired,audio,.7)
        np.testing.assert_allclose(last[support.joints], desired[support.joints], atol=.002)
        np.testing.assert_allclose(first[0], desired[0], atol=1e-6)

    def test_optional_wire_fields_preserve_old_recordings(self):
        old = BioFrame().to_dict()
        self.assertNotIn("nasal_inhale", old["l0_affect"])
        self.assertEqual(BioFrame.from_dict(old).to_dict(), old)
        old["l0_affect"].update(nasal_inhale=.18,breath_volume=.43)
        self.assertEqual(BioFrame.from_dict(old).to_dict(), old)
        old["l0_affect"]["nasal_inhale"] = 2
        with self.assertRaises(ValueError):
            BioFrame.from_dict(old)
