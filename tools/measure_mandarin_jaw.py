"""Compare captured BEAT2 Mandarin jaw opening within speaker, pinyin and syllable duration."""
import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from runtime.phonetics import text_to_pinyin
from training.datasets_dialogue import parse_textgrid_words


# Authors' speech script IDs (BEAT documentation, Dataset section).
SCRIPT_ENDS = ((64, 'neutral'), (72, 'joy'), (80, 'anger'), (86, 'sadness'),
               (94, 'contempt'), (102, 'surprise'), (110, 'fear'), (118, 'disgust'))


@lru_cache(maxsize=None)
def pronunciation(char):
    return text_to_pinyin(char)[0]['plain']


def samples(folders):
    visited = set()
    for folder in folders:
        for file in sorted(folder.glob('*/pose.npz')):
            name = file.parent.name
            _, speaker, kind, start_id, end_id = name.split('_')
            grid = file.with_name('alignment.TextGrid')
            if kind != '2' or start_id != end_id or name in visited or not grid.is_file():
                continue
            emotion = next((label for end, label in SCRIPT_ENDS if int(start_id) <= end), None)
            if not emotion:
                continue
            visited.add(name)
            with np.load(file, allow_pickle=False) as capture:
                fps = float(capture['mocap_frame_rate'].item())
                jaw = np.degrees(capture['poses'][:, 66])  # SMPL-X jaw joint, local x rotation
            for start, end, char in parse_textgrid_words(grid):
                duration = end - start
                if len(char) != 1 or not '\u4e00' <= char <= '\u9fff' or not .12 <= duration <= .65:
                    continue
                left = int(np.ceil((start + .35 * duration) * fps))
                right = int(np.floor((start + .80 * duration) * fps)) + 1
                if right > len(jaw) or right-left < 2:
                    continue
                yield speaker, name, emotion, pronunciation(char), duration, float(np.median(jaw[left:right]))


def compare(folders):
    records = list(samples(folders))
    controls = defaultdict(list)
    for speaker, _, emotion, phone, duration, angle in records:
        if emotion == 'neutral':
            controls[speaker, phone].append((duration, angle))
    controls = {key: np.asarray(rows) for key, rows in controls.items()}
    by_take = defaultdict(list)
    for speaker, name, emotion, phone, duration, angle in records:
        if emotion == 'neutral' or (speaker, phone) not in controls:
            continue
        candidates = controls[speaker, phone]
        matched = candidates[np.abs(np.log(candidates[:, 0] / duration)) <= np.log(1.4), 1]
        if len(matched) >= 3:
            by_take[speaker, emotion, name].append(angle - float(np.median(matched)))
    people = defaultdict(list)
    for (speaker, emotion, _), values in by_take.items():
        if len(values) >= 8:
            people[speaker, emotion].append((float(np.median(values)), len(values)))
    result = {}
    for (speaker, emotion), takes in sorted(people.items()):
        result.setdefault(emotion, {})[speaker] = dict(recordings=len(takes), matched_syllables=sum(n for _, n in takes),
            jaw_delta_deg=round(float(np.median([v for v, _ in takes])), 4))
    recording_ids = sorted({r[1] for r in records})
    return dict(recordings=len(recording_ids), recording_ids=recording_ids, syllables=len(records),
                speakers=sorted({r[0] for r in records}), by_emotion=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.folders), ensure_ascii=False, indent=2), encoding='utf8')
