"""Check Mandarin gestures and replay word-aligned BEAT2 recordings through the studio mouth driver.

Run from the studio root: python -m tools.check_speech_articulators --output review.json
"""
import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from runtime.articulation import JawRefiner
from runtime.bioframe_stream import _NEUTRAL_FRAME_219
from runtime.features import offline
from runtime.phonetics import OFFSETS, ORAL_INDEX, PhoneticCoarticulator, _lexicon, parse_syllable, syllable_gestures, text_to_pinyin
from runtime.rig import FACE
from training.datasets_dialogue import parse_textgrid_words

ROOT = Path(__file__).resolve().parents[1]
LIPS = ("jawOpen", "mouthClose", "mouthPucker", "mouthFunnel", "mouthStretchLeft",
        "mouthRollUpper", "mouthRollLower", "mouthLowerDownLeft")


def summary(values):
    return float(np.round(np.median(values), 5))


def template_coverage():
    tokens = sorted({word for word in _lexicon()[0] if word})
    syllables = [parse_syllable(word) for word in tokens]
    for syl in syllables:
        gestures = syllable_gestures(syl)
        assert gestures
        for g in gestures:
            for v in (g.oral_target, g.tongue_target, g.oral_stiffness):
                assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1, syl
    examples = {}
    for text in ('啊', '衣', '乌', '鱼', '我', '白', '杯', '好', '口', '先', '香', '圆', '元',
                 '的', '诗', '资', '恩', '风', '边', '怕', '妈', '发', '嗯', '儿'):
        co = PhoneticCoarticulator(text)
        measures = []
        for t in (.16, .48, .85):
            target, stiff, tongue, bi, labio, rounding = co._blend_at(0, t, 0., 0.)
            values = [*(target[ORAL_INDEX[k]] for k in LIPS), *tongue, bi, labio, rounding]
            measures.append([round(float(x), 4) for x in values])
        examples[text] = measures
    return dict(toned_tokens=len(tokens), syllables=len({s['plain'] for s in syllables}),
                initials=sorted({s['initial'] for s in syllables if s['initial']}),
                finals=sorted({s['final'] for s in syllables}), samples=examples,
                phase=[.16, .48, .85], sample_channels=[*LIPS, 'tip', 'blade', 'back', 'root', 'seal', 'lower_lip_to_teeth', 'rounding'])


def choose_recordings(folder):
    # Keep one example per category per speaker. Select on interval duration only.
    grids = sorted(folder.glob('*/alignment.TextGrid'))
    if not grids:
        raise FileNotFoundError(folder)
    by_phone = defaultdict(dict)
    speakers = set()
    for grid in grids:
        speaker = grid.parent.name.split('_')[1]
        speakers.add(speaker)
        for start, end, char in parse_textgrid_words(grid):
            if len(char) != 1 or not '\u4e00' <= char <= '\u9fff' or not .14 <= end-start <= .62:
                continue
            word = text_to_pinyin(char)[0]
            for group in ('I/' + word['initial'], 'F/' + word['final']):
                rank = abs(end-start - .30)
                previous = by_phone[group].get(speaker)
                if previous is None or rank < previous[0]:
                    by_phone[group][speaker] = (rank, grid.parent, start, end, char)
    cases = defaultdict(set)
    for group, by_speaker in sorted(by_phone.items()):
        for _, recording, start, end, char in by_speaker.values():
            cases[recording, start, end, char].add(group)
    return grids, speakers, cases


@lru_cache(maxsize=2)
def capture(folder):
    rate, pcm = wavfile.read(folder/'wav.wav', mmap=True)
    with np.load(folder/'pose.npz') as archive:
        jaw = np.linalg.norm(archive['poses'][:, 66:69], axis=1)
        fps = float(archive['mocap_frame_rate'])
    return rate, pcm, jaw, fps


def replay(audio, text, chunk):
    base = np.repeat(_NEUTRAL_FRAME_219[None], len(audio), axis=0)
    driver = JawRefiner(text)
    faces, tongues, seals = [], [], []
    for i in range(0, len(audio), chunk):
        end = min(i+chunk, len(audio))
        face, tongue = driver.push_with_tongue(audio[i:end], base[i:end], final=end == len(audio))
        faces.append(face[:, [FACE.index(k) for k in LIPS]])
        tongues.append(tongue)
        seals.append(driver.last_bilabial.copy())
    return np.column_stack((np.concatenate(faces), np.concatenate(tongues), np.concatenate(seals)))


def stream_positions(folder, start, end, text, recognizer):
    rate, pcm, _, _ = capture(folder)
    speech = pcm[round(start * rate):round(end * rate)].astype('f') / 32768.
    if speech.ndim == 2:
        speech = speech.mean(axis=1)
    features = offline(speech, rate)
    align = PhoneticCoarticulator(text)
    if recognizer is not None:
        from runtime.speech_alignment import SpeechAlignment
        align.timing = SpeechAlignment(align.syllables, recognizer)
    indices = []
    chunk = round(rate * .32)
    for offset in range(0, len(speech), chunk):
        packet = speech[offset:offset + chunk]
        end_sample = offset + len(packet)
        last = end_sample == len(speech)
        if align.timing is not None:
            align.timing.push(packet, rate, align.syl_idx, final=last and len(packet) < chunk)
        ready = len(features) if last else max(0, end_sample * 30 // rate - int(OFFSETS[-1]))
        for i in range(len(indices), min(ready, len(features))):
            align.step_windows(features[(i + OFFSETS).clip(0, len(features) - 1)][None])
            indices.append(align.syl_idx)
    return indices


def aligned_phrases(grids, recognizer=None):
    """Stress a comma spoken without a break, at the same position in each recording."""
    results = {}
    for grid in grids:
        speaker = grid.parent.name.split('_')[1]
        if speaker in results:
            continue
        words = []
        for start, end, char in parse_textgrid_words(grid):
            if len(char) != 1 or not '\u4e00' <= char <= '\u9fff':
                words = []
                continue
            if words and start - words[-1][1] > .04:
                words = []
            words.append((start, end, char))
            if len(words) >= 14 and 2. < end - words[-14][0] < 4.5:
                break
        else:
            continue
        words = words[-14:]
        start, end = words[0][0], words[-1][1]
        text = ''.join(w[2] for w in words)
        indices = stream_positions(grid.parent, start, end, text[:7] + '，' + text[7:], recognizer)
        midpoints = [round(((a+b)*.5 - start)*30) for a,b,_ in words]
        offsets = [indices[min(i,len(indices)-1)]-j for j,i in enumerate(midpoints)]
        results[speaker] = dict(text=text, recording=grid.parent.name, start=start, end=end,
                                syllables_visited=len(set(indices)), error_in_syllables_at_centers=offsets,
                                fraction_within_one=round(float(np.mean(np.abs(offsets)<=1)), 3))
    return results


def connected_speech(grids, recognizer=None):
    by_speaker = defaultdict(list)
    for grid in grids:
        by_speaker[grid.parent.name.split('_')[1]].append(grid)
    selected = {files[i] for files in by_speaker.values() for i in (0, 2, 4, 6, -1) if len(files) > abs(i)}
    report = {}
    for split, candidates in [('calibration', selected), ('evaluation', set(grids) - selected)]:
        phrases = [item for grid in sorted(candidates) for item in aligned_phrases([grid], recognizer).values()]
        if not phrases:
            continue
        errors = np.asarray([r['error_in_syllables_at_centers'] for r in phrases])
        report[split] = dict(recordings=len(phrases), centers=errors.size,
                             exact_fraction=round(float(np.mean(errors == 0)), 4),
                             within_one_fraction=round(float(np.mean(abs(errors) <= 1)), 4),
                             mean_absolute_error_in_syllables=round(float(np.mean(abs(errors))), 4),
                             phrases=phrases)
    return report


def long_phrases(folder, evaluation, recognizer):
    """Three disjoint sets of longer passages, selected without reading their scores."""
    by_speaker = defaultdict(list)
    for row in evaluation:
        recording = row['recording']
        by_speaker[recording.split('_')[1]].append(recording)
    results = []
    for recordings in by_speaker.values():
        review = recordings[:2]
        more = sorted(recordings[2:], key=lambda name: hashlib.sha256(name.encode()).digest())
        for group, names in [('review', review), ('development', more[:2]), ('heldout', more[2:4])]:
            for name in names:
                grid = folder / name / 'alignment.TextGrid'
                words = [(a,b,w) for a,b,w in parse_textgrid_words(grid) if len(w) == 1 and '\u4e00' <= w <= '\u9fff']
                offset = len(words) // 3
                words = words[offset:offset + 48]
                if len(words) != 48 or words[-1][1] - words[0][0] > 20:
                    continue
                text = ''.join(('，' if i and (i % 15 == 0 or a-words[i-1][1] > .22) else '') + w
                               for i, (a, _, w) in enumerate(words))
                start, end = words[0][0], words[-1][1]
                indices = stream_positions(grid.parent, start, end, text, recognizer)
                centers = [int(((a+b) * .5 - start) * 30) for a,b,_ in words]
                errors = [indices[min(center, len(indices)-1)] - i for i, center in enumerate(centers)]
                results.append(dict(recording=name, group=group, text=text, start=start, end=end,
                                    error_in_syllables_at_centers=errors))
    return results


def recordings(folder, recognizer=None, include_long=False):
    grids, speakers, cases = choose_recordings(folder)
    outputs = []
    max_chunk_delta = 0.
    groups = defaultdict(list)
    for j, ((recording, start, end, char), tags) in enumerate(sorted(cases.items())):
        rate, pcm, jaw, fps = capture(recording)
        seg = pcm[round(start*rate):round(end*rate)]
        wave = seg.astype('f') / max(1, np.iinfo(seg.dtype).max) if seg.dtype.kind in 'iu' else seg.astype('f')
        if wave.ndim == 2:
            wave = wave.mean(axis=1)
        if rate != 24000:
            g = gcd(rate, 24000)
            wave = resample_poly(wave, 24000//g, rate//g).astype('f')
        audio = offline(wave, 24000)
        out = replay(audio, char, len(audio))
        assert np.isfinite(out).all() and len(out) == len(audio)
        if j % 7 == 0:
            max_chunk_delta = max(max_chunk_delta, float(abs(out-replay(audio, char, 2)).max()))
        # Aligned intervals include the onset and rhyme. Summarize the second half
        # for vowels, the first half for consonant contact.
        late = out[len(out)//2:]
        onset = out[:max(1, (len(out)+1)//2)]
        ref = jaw[int(start*fps):max(int(start*fps)+1, int(end*fps))]
        row = dict(recording=recording.name, speaker=recording.name.split('_')[1], text=char,
                   start=start, end=end, groups=sorted(tags), frames=len(out), jaw_capture_rad=summary(ref),
                   jaw=summary(late[:, 0]), width=summary(late[:, 4]), pucker=summary(late[:, 2]),
                   funnel=summary(late[:, 3]), blade=summary(late[:, 9]), back=summary(late[:, 10]),
                   onset_seal=round(float(onset[:, -1].max()), 5),
                   lower_roll=round(float(onset[:, 6].max()), 5), upper_roll=round(float(onset[:, 5].max()), 5))
        outputs.append(row)
        for tag in tags:
            groups[tag].append(row)
    by_group = {}
    for name, items in sorted(groups.items()):
        by_group[name] = dict(count=len(items), **{k:summary([r[k] for r in items]) for k in
                              ('jaw','width','pucker','funnel','blade','back','onset_seal','lower_roll','upper_roll','jaw_capture_rad')})
    connected = connected_speech(grids, recognizer)
    report = dict(available_recordings=len(grids), speakers=sorted(speakers), intervals=len(outputs),
                  used_recordings=len({r['recording'] for r in outputs}), max_chunk_delta=max_chunk_delta,
                  groups=by_group, intervals_detail=outputs, continuous_phrases=connected)
    if include_long and 'evaluation' in connected:
        report['long_phrases'] = long_phrases(folder, connected['evaluation']['phrases'], recognizer)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--captures', type=Path, default=ROOT/'.cache/captures/zh')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--speech-clock', action='store_true', help='Run the live text and audio alignment on 320 ms PCM packets')
    p.add_argument('--long-phrases', action='store_true', help='Also test longer 48-character extracts from the evaluation recordings')
    args = p.parse_args()
    recognizer = None
    if args.speech_clock:
        from runtime.speech_alignment import aligner_recognizer
        recognizer = aligner_recognizer()
        if recognizer is None:
            raise FileNotFoundError("The local SenseVoice assets are required for --speech-clock")
    result = dict(templates=template_coverage(), recorded=recordings(args.captures, recognizer, args.long_phrases))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf8')
    print(result['templates']['syllables'], 'syllables,', result['recorded']['intervals'], 'recorded intervals,',
          'chunk delta', result['recorded']['max_chunk_delta'], flush=True)


if __name__ == '__main__':
    main()
