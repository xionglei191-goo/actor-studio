"""Recheck the fixed audit probes and matched-voice trials with production streaming, no live output."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.rig import FACE
from runtime.speaking_intent import resolve_speaking_plan
from runtime.v9_performance import PLUTCHIK_NAMES
from tools.check_speech_transitions import Recording, performance, serve


# Pairs of implicit, deliberately ambiguous sentences. Report separately from known regressions.
INDIRECT = (
    ('joy','订单真的签下来了，我笑了一路。','我简直要乐开花了！'),
    ('trust','后面的事情就托付给你了。','这件事由你来办最稳妥。'),
    ('fear','楼道突然没了灯，我连气都不敢喘。','门外又响了，我的手一直在抖。'),
    ('surprise','什么？名单上也有我？','这可完全出乎我的意料。'),
    ('sadness','看到他留下的围巾，我眼泪一下就掉下来了。','她走后，屋子里空落落的。'),
    ('disgust','这股味道让我直想吐。','快拿走，我一口也咽不下去。'),
    ('anger','凭什么又把错全算在我头上！','你一次次骗我，我忍无可忍了！'),
    ('anticipation','还有两天就能见面了，真想快进到那一刻。','我每天都在倒数出发的日子。'),
)


def dominant(v):
    return PLUTCHIK_NAMES[int(np.argmax(v[:8]))] if max(v[:8]) > 0 else 'neutral'


def constant_fraction(delta):
    return float(np.sum(delta.mean(0)**2) / max(1.e-15, np.mean(np.sum(delta**2, axis=1))))


def check(audit):
    import torch
    torch.set_num_threads(2)
    serve.encoder = serve.Semantics()
    serve.director = serve.ActionDirector(serve.encoder)
    probes = []
    for entry in audit['router']:
        plan, _ = resolve_speaking_plan(serve.encoder, serve.director, entry['text'], entry['history'])
        probes.append(dict(text=entry['text'], group=entry['group'], old=entry['dominant'],
                           new=dominant(plan.affect), fear=plan.affect[2],
                           keys=[(i,dominant(a)) for i,a in plan.affect_keys]))
    indirect = []
    for expected,*lines in INDIRECT:
        for text in lines:
            plan,_ = resolve_speaking_plan(serve.encoder,serve.director,text,'')
            indirect.append(dict(text=text,expected=expected,new=dominant(plan.affect)))
    controls = audit['controls']
    slots = [FACE.index(name) for name in controls['channels']]
    lids = [i for i,name in enumerate(controls['channels']) if name.startswith('eye')]
    trials = []
    for i, entry in enumerate(controls['phrases'],1):
        serve.voice = rec = Recording(entry)
        base = None
        for label, affect in controls['primary_14'].items():
            _, frames = performance(serve.V10_MODEL_NAME, entry['text'], affect, rec, history=controls['history'])
            frames = frames[84:84+2*(len(rec.pcm)//800)][18:-18]
            track = np.array([f['l2_face'] for f in frames])[:,slots]
            if label == 'neutral':
                base = track
                continue
            delta = track-base
            trials.append(dict(phrase=i, emotion=label, frames=len(track), L2_all=constant_fraction(delta),
                               L2_lids=constant_fraction(delta[:, lids]),
                               rms=float(np.sqrt((delta**2).sum(1).mean()))))
        print('phrase',i,len(track),flush=True)
    for old,new in zip(controls['contrast'],trials,strict=True):
        assert (new['phrase'],new['emotion'],new['frames']) == (old['phrase'],old['emotion'],old['frames'])
    return dict(router=probes, indirect=indirect, contrast=trials, medians={
        key:{phase:float(np.median([row[key] for row in rows])) for phase,rows in
             [('before',controls['contrast']),('current',trials)]} for key in ['L2_all','L2_lids']})


def check_turns():
    """Two fixed utterances, including the reversed-intent counterfactual shown in direction.mp4."""
    import torch
    from runtime.speaking_intent import primary_choices
    from tools.check_layered_affect import PCM
    torch.set_num_threads(2)
    serve.encoder = serve.Semantics()
    serve.director = serve.ActionDirector(serve.encoder)
    control = primary_choices()
    path = ROOT/'tests/fixtures/expression'
    clips = {'turn':'我刚才真的很害怕，看到你平安回来，我终于放心了。',
             'rising':'本来我挺开心的，可一想到明天就要分别，我又有点难过。'}

    def keys(a,b):
        return [dict(syllable=pos, affect=control[target]['affect']) for pos,target in [(0,a),(8,b)]]

    runs = {'turn':{}, 'rising':{}, 'forward':{'affect_keys':keys('fear','trust')},
            'reverse':{'affect_keys':keys('trust','fear')}, 'neutral':{}}
    windows = {}
    for name,params in runs.items():
        key = 'rising' if name=='rising' else 'turn'
        serve.voice = rec = PCM(path/(key+'.wav'))
        target = control['neutral']['affect'] if name=='neutral' else None
        times, frames = performance(serve.V10_MODEL_NAME,clips[key],target,rec,history='',**params)
        values = np.asarray([[f['l0_affect']['valence'],f['l2_face'][20],f['l2_face'][43],
                              f['l3_organs']['upper_lid_l']] for f in frames])
        # Match the 60 Hz film readout. Omit the partial last frame before trimming.
        first = int(np.searchsorted(times, 0.))
        count = int(len(rec.pcm)/rec.rate*60)
        section = values[first:first+count][18:-18]
        windows[name] = [row.mean(0).tolist() for row in (section[:54],section[-72:])]
    for name,sign in [('turn',1),('forward',1),('reverse',-1),('rising',-1)]:
        start,end = windows[name]
        assert sign*start[0]<-.10 and sign*end[0]>.10, (name,start,end)
        if name!='rising':
            assert sign*(start[1]-end[1])>.15 and sign*(end[2]-start[2])>.04, (name,start,end)
    assert all(abs(row[0])<1.e-6 for row in windows['neutral'])
    return dict(channels=['valence','eyeWideLeft','mouthSmileLeft','upper_lid_l'],windows=windows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', type=Path, default=ROOT/'tests/fixtures/annotations/expression-probes.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--turns-only', action='store_true')
    args = parser.parse_args()
    results = check_turns() if args.turns_only else check(json.loads(args.audit.read_bytes()))
    print(results.get('medians',results))
    args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
