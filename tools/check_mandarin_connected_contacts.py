"""Measure b/p/m onset contact in continuous Mandarin, using independently aligned BEAT2 words."""
import argparse
from collections import defaultdict
import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from runtime.features import AudioFrames
from runtime.phonetics import OFFSETS, PhoneticCoarticulator, text_to_pinyin
from runtime.speech_alignment import SpeechAlignment, aligner_recognizer
from tools.check_speech_articulators import capture
from training.datasets_dialogue import parse_textgrid_words


def passage(grid):
    words = [(a,b,w) for a,b,w in parse_textgrid_words(grid) if len(w) == 1 and '\u4e00' <= w <= '\u9fff']
    choices = []
    for k in range(0, len(words)-15, 3):
        segment = words[k:k+16]
        initials = [text_to_pinyin(w)[0]['initial'] for _, _, w in segment]
        if sum(i in ('b', 'p') for i in initials) < 2 or not 3. < segment[-1][1] - segment[0][0] < 7.:
            continue
        if any(b[0]-a[1] > .40 for a, b in zip(segment, segment[1:])):
            continue
        rank = hashlib.sha256(('stop-resync:'+grid.parent.name+str(k)).encode()).digest()
        choices.append((rank, segment, initials))
    return min(choices) if choices else None


def contact_track(pcm, text, recognizer, *, controller=None):
    align = PhoneticCoarticulator(text) if controller is None else controller
    align.timing = SpeechAlignment(align.syllables, recognizer)
    frames = AudioFrames(24000)
    audio = np.empty((0, 67), 'f')
    out = []
    def produce(ready):
        if ready > len(out):
            idx = (np.arange(len(out), ready)[:, None] + OFFSETS).clip(0, len(audio)-1)
            out.extend(align.step_windows(audio[idx])['bilabial_stiffness'])

    for start in range(0, len(pcm), 7680):
        block = pcm[start:start+7680]
        last = start + len(block) == len(pcm)
        align.timing.push(block, 24000, align.syl_idx, final=last and len(block) < 7680)
        audio = np.concatenate((audio, frames.push(block)))
        produce(len(audio)-int(OFFSETS[-1]))
    align.timing.finish(24000, align.syl_idx)
    produce(len(audio))
    return np.asarray(out)


def measure(folder):
    recognizer = aligner_recognizer()
    if recognizer is None:
        raise ValueError('This speech-clock evaluation requires the installed Mandarin recognizer')
    records, groups = [], defaultdict(list)
    for grid in sorted(folder.glob('*/alignment.TextGrid')):
        if grid.parent.name.split('_')[2] != '2':
            continue
        picked = passage(grid)
        if picked is None:
            continue
        _, words, initials = picked
        rate, pcm, _, _ = capture(grid.parent)
        start, end = max(0., words[0][0]-.12), words[-1][1]+.12
        wave = pcm[round(start*rate):round(end*rate)].astype('f') / 32768.
        divisor = gcd(rate, 24000)
        wave = resample_poly(wave if wave.ndim == 1 else wave.mean(1), 24000//divisor, rate//divisor)
        seal = contact_track(wave, ''.join(w for _, _, w in words), recognizer)
        times = start + np.arange(len(seal))/30.
        for j, ((a,b,w), initial) in enumerate(zip(words, initials)):
            if initial in ('b','p','m'):
                group, lo, hi, threshold = initial, a-.08, a+min(.12,.40*(b-a)), .50
            elif 0 < j < len(words)-1 and all(v not in ('b','p','m') for v in initials[j-1:j+2]):
                group, lo, hi, threshold = 'other_vowel', a+.38*(b-a), a+.72*(b-a), .75
            else:
                continue
            selected = seal[(times >= lo) & (times <= hi)]
            if len(selected):
                present = bool(selected.max() >= threshold)
                groups[group].append(present)
                records.append(dict(recording=grid.parent.name, text=w, onset=a, group=group, contact=present))
    return dict(recordings=len({r['recording'] for r in records}),
                groups={k: dict(intervals=len(v), with_contact=sum(v)) for k,v in groups.items()}, records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.captures), ensure_ascii=False, indent=2), encoding='utf8')
