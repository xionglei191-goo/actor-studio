import unittest

import numpy as np
from scipy.io import wavfile

from runtime.action_director import generate_post_speech_frames
from runtime.articulation import JawRefiner
from runtime.bioframe_stream import _NEUTRAL_FRAME_219
from runtime.features import AUDIO_DIM, offline
from runtime.phonetics import OFFSETS
from runtime.rig import FACE, ROOT
from runtime.speaking_smile import SpeakingSmile


class SpeakingSmileTests(unittest.TestCase):
    def test_unilateral_blink_preserves_the_other_eyes_speech_effort(self):
        n = 80
        windows = np.zeros((n, len(OFFSETS), AUDIO_DIM), dtype='f')
        windows[:, :, 64:] = [.45, .16, .8]
        windows[22:, :, :64] = np.repeat([-.9, -.3, .55, 1., .45, -.55, .65, .8], 8)
        blink = [FACE.index('eyeBlink' + s) for s in ('Left', 'Right')]
        lid = [FACE.index('eyeSquint' + s) for s in ('Left', 'Right')]

        def play(closures, step):
            face = np.full((n, len(FACE)), .24, dtype='f')
            face[:, blink] = closures
            actor = SpeakingSmile()
            for i in range(0, n, step):
                part = slice(i, i + step)
                size = len(face[part])
                actor.apply(face[part], windows[part], .9, .55, .1, np.zeros(size, int), np.ones(size))
            return face[:, lid]

        open_eyes = play([0., 0.], n)
        shut = play([1., 1.], n)
        self.assertGreater(np.abs(shut - open_eyes).max(), .001)
        for closed, other in ((0, 1), (1, 0)):
            closure = np.zeros((n, 2), dtype='f')
            closure[30:62, closed] = np.linspace(0., 1., 32)
            observed = play(closure, 7)
            np.testing.assert_allclose(observed[:, other], open_eyes[:, other], rtol=0., atol=2e-7)
            expected = open_eyes[:, closed] + closure[:, closed] * (shut[:, closed] - open_eyes[:, closed])
            np.testing.assert_allclose(observed[:, closed], expected, rtol=0., atol=2e-7)

    def test_voiced_spectrum_changes_a_warm_smile_and_respects_the_lips(self):
        n = 96
        windows = np.zeros((n, len(OFFSETS), AUDIO_DIM), dtype='f')
        windows[:, :, 64:] = [.45, .16, .8]
        changed = windows.copy()
        changed[28:, :, :64] = np.repeat([-.9, -.3, .55, 1., .45, -.55, .65, .8], 8)
        room = np.ones(n)
        room[58:70] = 0.
        corner, cheek = [FACE.index(k) for k in ('mouthSmileLeft', 'cheekSquintLeft')]

        def run(sound, warmth, step):
            actor = SpeakingSmile()
            face = np.full((n, len(FACE)), .24, dtype='f')
            for i in range(0, n, step):
                part = slice(i, i + step)
                actor.apply(face[part], sound[part], warmth, .55, .1,
                            np.zeros(len(face[part]), dtype=int), room[part])
            return face

        reference = run(windows, .9, n)
        warm = run(changed, .9, 7)
        np.testing.assert_allclose(warm, run(changed, .9, n), atol=2e-7, rtol=0)
        np.testing.assert_array_equal(reference[:28], warm[:28])
        np.testing.assert_array_equal(reference[58:70, corner], warm[58:70, corner])
        self.assertGreater(np.abs(warm[70:, corner] - reference[70:, corner]).max(), .01)
        self.assertGreater(np.abs(warm[58:70, cheek] - reference[58:70, cheek]).max(), .005)
        np.testing.assert_array_equal(run(windows, .3, n), run(changed, .3, 11))

    def test_same_audio_and_positive_attitude_do_not_restart_on_every_clause(self):
        n = 180
        windows = np.zeros((n, len(OFFSETS), AUDIO_DIM), dtype='f')
        windows[:, :, 64:67] = [.45, .16, .8]
        clauses = np.repeat(np.arange(3), 60)
        baseline = np.full((n, len(FACE)), .08, dtype='f')
        cheek = FACE.index('cheekSquintLeft')
        slots = [FACE.index(region+side) for region in ('mouthSmile','cheekSquint','eyeSquint')
                 for side in ('Left','Right')]

        def apply(valences):
            actor = SpeakingSmile()
            actor.set_clause_valences(valences)
            result = baseline.copy()
            actor.apply(result, windows, .72, .52, .12, clauses, np.ones(n))
            return result

        greeting = apply([.02, -.07, .04])
        np.testing.assert_allclose(greeting[64:, cheek], .08, atol=1e-5)
        self.assertGreater(greeting[:60, cheek].max(), .24)
        warm_later = apply([.02, .22, .21])
        np.testing.assert_array_equal(warm_later[:60, cheek], baseline[:60, cheek])
        self.assertGreater(warm_later[60:120, cheek].max(), .24)
        other = np.setdiff1d(np.arange(len(FACE)), slots)
        np.testing.assert_array_equal(warm_later[:, other], baseline[:, other])

    def test_restraint_and_contact_across_chunk_sizes(self):
        rate, pcm = wavfile.read(ROOT/'tests/fixtures/speech/phrase-1.wav')
        audio = offline(pcm.astype('f')/32768, rate)
        base = np.full((len(audio), len(FACE)), .06, dtype='f')
        def play(restraint, size):
            actor = JawRefiner('妈妈把蓝布铺好，慢慢抚平了边角。', valence=.72, arousal=.5, restraint=restraint)
            chunks, seals, tongues = [], [], []
            for i in range(0,len(audio),size):
                part, tongue = actor.push_with_tongue(audio[i:i+size], base[i:i+size], i+size>=len(audio))
                chunks.append(part)
                tongues.append(tongue)
                seals.append(actor.last_bilabial.copy())
            return np.concatenate(chunks), np.concatenate(seals), np.concatenate(tongues)

        warm, contacts, tongue = play(.12, 7)
        for a,b in zip((warm,contacts,tongue), play(.12,len(audio))):
            np.testing.assert_allclose(a,b,atol=2e-6)
        held, again, held_tongue = play(.75, 11)
        np.testing.assert_array_equal(contacts,again)
        np.testing.assert_array_equal(tongue,held_tongue)
        self.assertGreater(warm[:,FACE.index('mouthSmileLeft')].max(),
                           held[:,FACE.index('mouthSmileLeft')].max()+.12)
        peak = contacts>.83
        self.assertTrue(peak.any())
        self.assertTrue(np.all(warm[peak,FACE.index('mouthClose')] >= .85))
        self.assertTrue(np.all(warm[peak,FACE.index('jawOpen')] <= .150001))
        self.assertGreater(np.ptp(warm[peak,FACE.index('jawOpen')]), .025)

    def test_post_speech_releases_the_pose_that_was_actually_present(self):
        neutral = _NEUTRAL_FRAME_219.copy()
        plan = dict(valence=.7, arousal=.4, restraint=.15)
        slots = [FACE.index(part+'Left') for part in ('mouthSmile','cheekSquint','eyeSquint')]
        flat = generate_post_speech_frames(neutral, neutral, plan)
        np.testing.assert_allclose(flat[:,slots], np.tile(neutral[slots], (len(flat),1)), atol=1e-6)
        end = neutral.copy()
        end[slots] += [.55,.3,.15]
        release = generate_post_speech_frames(end, neutral, plan)
        self.assertTrue(np.all(np.diff(release[:,slots], axis=0)<=1e-6))
        np.testing.assert_allclose(release[-1,slots], neutral[slots], atol=1e-6)
        self.assertLess(release[2,slots[0]],end[slots[0]]-.015)
        self.assertGreater(release[2,slots[1]],end[slots[1]]-.005)


if __name__ == '__main__':
    unittest.main()
