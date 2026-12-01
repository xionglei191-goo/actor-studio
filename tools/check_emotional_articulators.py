"""Replay recorded Mandarin syllables under all eight routed emotions and check articulatory contacts."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from runtime.articulation import JawRefiner
from runtime.bioframe_stream import _NEUTRAL_FRAME_219
from runtime.features import offline
from runtime.phonetics import text_to_pinyin
from runtime.rig import FACE
from runtime.v9_performance import PLUTCHIK_NAMES
from tools.check_speech_articulators import capture, choose_recordings

CHANNELS = ('jawOpen', 'mouthClose', 'mouthRollLower', 'mouthRollUpper', 'mouthPucker',
            'mouthFunnel', 'mouthUpperUpLeft', 'mouthLowerDownLeft', 'mouthStretchLeft')
SLOTS = [FACE.index(name) for name in CHANNELS]


def replay(features, word, emotion, packet_size):
    affect = [0.] * 8 + [0., .5, .5, .1, .5, 0.]
    if emotion in PLUTCHIK_NAMES:
        affect[PLUTCHIK_NAMES.index(emotion)] = .9
    driver = JawRefiner(word, affect=affect, prepared=True)
    track = np.tile(_NEUTRAL_FRAME_219, (len(features), 1))
    chunks = []
    for start in range(0, len(track), packet_size):
        end = min(start + packet_size, len(track))
        face = driver.push(features[start:end], track[start:end], final=end == len(track))
        chunks.append(np.column_stack((face[:, SLOTS], driver.last_bilabial)))
    return np.concatenate(chunks)


def audit(folder):
    _, speakers, cases = choose_recordings(folder)
    emotions = ('neutral', *PLUTCHIK_NAMES)
    metrics = {emotion: Counter() for emotion in emotions}
    max_packet_delta = max_rounding_delta = 0.
    tests = []
    for j, ((recording, start, end, word), groups) in enumerate(sorted(cases.items())):
        rate, pcm, _, _ = capture(recording)
        samples = pcm[round(start*rate):round(end*rate)].astype('f') / np.iinfo(pcm.dtype).max
        features = offline(samples if samples.ndim == 1 else samples.mean(axis=1), rate)
        syl = text_to_pinyin(word)[0]
        scores = {}
        for emotion in emotions:
            rows = replay(features, word, emotion, len(features))
            if not np.isfinite(rows).all():
                raise ValueError((word, emotion))
            if j % 17 == 0:
                partial = replay(features, word, emotion, 2)
                max_packet_delta = max(max_packet_delta, float(np.max(abs(rows - partial))))
            if emotion == 'neutral':
                neutral = rows.copy()
            counts = metrics[emotion]
            jaw, close, lower_roll, upper_roll, pucker, funnel, upper, lower, stretch, seal = rows.T
            onset = slice(0, max(1, (len(rows) + 1) // 2))
            rhyme = slice(len(rows) // 2, None)
            contact = seal > .5
            counts['contact_frames'] += int(contact.sum())
            counts['broken_contact_frames'] += int(np.sum(contact & ((jaw > .15001) | (close + 1e-5 < jaw))))
            if syl['initial'] in ('b', 'p', 'm'):
                counts['bilabial_syllables'] += 1
                counts['bilabial_onsets_with_contact'] += int(np.any(contact[onset]))
            if syl['initial'] == 'f':
                counts['labiodental_syllables'] += 1
                lip_to_teeth = (lower_roll - upper_roll > .15) & (close < .2) & (jaw < .20)
                counts['labiodental_onsets_with_lower_lip'] += int(np.any(lip_to_teeth[onset]))
            if syl['nucleus'] in ('o', 'u', 'ü') and not syl['coda']:
                counts['round_syllables'] += 1
                max_rounding_delta = max(max_rounding_delta, float(abs(rows[rhyme, 4:6] - neutral[rhyme, 4:6]).max()))
            scores[emotion] = round(float(np.median((upper + lower)[rhyme] - neutral[rhyme, 6:8].sum(axis=1))), 5)
        tests.append(dict(recording=recording.name, start=start, end=end, word=word, groups=sorted(groups),
                          extra_lip_activity=scores))
    return dict(intervals=len(tests), emotions=list(emotions), speakers=sorted(speakers), runs=len(tests)*len(emotions),
                metrics=metrics, max_packet_delta=max_packet_delta, max_rounding_channel_delta=max_rounding_delta,
                cases=tests)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.captures), ensure_ascii=False, separators=(',', ':')), encoding='utf8')
