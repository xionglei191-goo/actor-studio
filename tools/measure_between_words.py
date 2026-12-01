"""Measure sustained facial posture in word-aligned BEAT speech without mixing speakers."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from runtime.rig import ROOT
from training.datasets_dialogue import parse_textgrid_words


CHANNELS = ('browInnerUp', 'browOuterUp', 'browDown', 'eyeWide', 'cheekSquint', 'eyeSquint',
            'mouthSmile', 'mouthFrown', 'noseSneer', 'jawOpen', 'mouthClose', 'mouthUpperUp',
            'mouthLowerDown', 'mouthStretch', 'mouthPucker', 'mouthFunnel')


def intervals(words):
    spoken = [(a, b) for a,b,w in words if w.strip().lower() not in ('', 'sp', 'sil', 'spn', '<unk>')]
    if not spoken:
        return {}
    start, end = spoken[0][0], spoken[-1][1]
    pauses = [(b+.075, a-.075) for (_,b),(a,_) in zip(spoken, spoken[1:]) if .25 <= a-b <= 2.]
    return dict(before=[(start-.32,start-.08)], pause=pauses, after=[(end+.08,end+.32)], voice=spoken)


def recording(folder):
    words = parse_textgrid_words(folder/'alignment.TextGrid')
    data = json.loads((folder/'face.json').read_text(encoding='utf-8-sig'))
    names = data['names']
    times = np.asarray([fr['time'] for fr in data['frames']])
    if not words or abs(max(b for _,b,_ in words) - times[-1]) > .35:
        return {}
    values = np.asarray([fr['weights'] for fr in data['frames']], dtype='f')
    regions = np.column_stack([values[:,names.index(name)] if name in names else
                               .5*(values[:,names.index(name+'Left')]+values[:,names.index(name+'Right')])
                               for name in CHANNELS])
    blink = np.maximum(values[:,names.index('eyeBlinkLeft')], values[:,names.index('eyeBlinkRight')])
    regions[blink > .45, CHANNELS.index('eyeWide')] = np.nan
    result = {}
    for phase, spans in intervals(words).items():
        samples = []
        for start, end in spans:
            a,b = np.searchsorted(times, (start,end))
            if b-a >= 4:
                v = regions[a:b]
                if np.isfinite(v[:,3]).sum() >= 2:
                    samples.append(np.nanmedian(v,axis=0))
        if samples:
            result[phase] = np.median(samples,axis=0)
    return result


def collect(manifest, root):
    selected = json.loads(manifest.read_text(encoding='utf8'))
    recordings = defaultdict(list)
    for row in selected:
        for phase,v in recording(root/row['folder']).items():
            recordings[row['person'],row['group'],phase].append(v)
    pairs = defaultdict(dict)
    for (person, emotion, phase), rows in recordings.items():
        baseline = recordings.get((person,'neutral',phase))
        if baseline and emotion != 'neutral':
            pairs[emotion,phase][person] = np.median(rows,axis=0)-np.median(baseline,axis=0)
    results = {}
    for (emo,phase), values in sorted(pairs.items()):
        group = {}
        for split, residues in [('train', (0,1,2)), ('dev', (3,)), ('test', (4,))]:
            cohort = {p:v for p,v in values.items() if p%5 in residues}
            if cohort:
                a = np.array(list(cohort.values()))
                group[split] = dict(people=sorted(cohort), median=np.median(a,axis=0).round(5).tolist(),
                                    positive=(a>0).sum(0).tolist())
        results.setdefault(emo,{})[phase] = group
    return dict(selected=len(selected), accepted=sum(len(v) for (p,e,k),v in recordings.items() if k=='voice'),
                channels=CHANNELS, groups=results, ids=[r['name'] for r in selected])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.manifest,args.root),indent=2,allow_nan=False),encoding='utf8')
