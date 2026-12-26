"""Measure the speaking layers on matched PCM, independently of text interpretation or TTS."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import serve
from runtime.bioframe_stream import BioFrameBroadcaster
from runtime.rig import FACE
from runtime.v9_performance import PLUTCHIK_NAMES

RECORDINGS = ROOT / 'tests/fixtures/speech'
MODELS = {'H': serve.BODY_MODEL, 'V10': serve.V10_MODEL_NAME}
REGIONS = ('mouthSmile', 'cheekSquint', 'noseSneer', 'eyeWide', 'eyeSquint',
           'browInnerUp', 'browOuterUp', 'browDown', 'mouthFrown')
JOINTS = ('Head', 'Spine2', 'LeftShoulder', 'RightShoulder')
PHASES = (.20, .45, .70, .85)


class Recording:
    def __init__(self, entry):
        path = RECORDINGS / entry['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
        self.rate, pcm = wavfile.read(path)
        self.pcm = pcm.astype(np.float32) / 32768

    def stream(self, text, history, seed, instruct_override=None):
        self.instruction = instruct_override
        for offset in range(0, len(self.pcm), 4800):
            yield self.pcm[offset:offset + 4800], self.rate


class PCM(Recording):
    """Play a local reference through the same 24 kHz motion interface as the voice."""
    def __init__(self, path):
        import math
        import soundfile as sf
        from scipy.signal import resample_poly

        data, rate = sf.read(path, dtype="float32", always_2d=True)
        divisor = math.gcd(rate, 24000)
        self.pcm = resample_poly(data.mean(1), 24000 // divisor, rate // divisor).astype("f")
        self.rate = 24000


def take(model, text, target):
    broadcaster = BioFrameBroadcaster(fps=60, udp_enabled=False)
    packets = []
    request = dict(text=text, history='两人坐在桌边核对日常记录。', model=model, seed=23, affect=target)
    serve.perform(request, threading.Event(), packets.append, broadcaster)
    if packets[-1]['type'] != 'end':
        raise RuntimeError(packets[-1])
    frames = []
    for i in range(2 * packets[-1]['frames'] + 160):
        frame = broadcaster.step_frame(1 / 60, timestamp_now=10000 + i / 60).to_dict()
        if frame['clock']['stage'] == 'speaking':
            frames.append(frame)
        elif frames:
            break
    assert abs(len(frames) / 2 - packets[-1]['frames']) < 1.6
    assert packets[0]['plan']['tts_instruct'] == serve.voice.instruction
    return packets[0]['plan'], frames


def measure(frames, reference):
    assert len(frames) == len(reference)
    face = np.array([f['l2_face'] for f in frames])
    neutral = np.array([f['l2_face'] for f in reference])
    delta = (face - neutral)[18:]
    result = {r: round(float(delta[:, [i for i,n in enumerate(FACE) if n.startswith(r)]].mean()), 5)
              for r in REGIONS}
    angles = []
    for joint in JOINTS:
        moved = Rotation.from_quat([f['l1_body'][joint] for f in frames[18:]])
        base = Rotation.from_quat([f['l1_body'][joint] for f in reference[18:]])
        angles.append(np.degrees((base.inv() * moved).magnitude()))
    result['body_deg_rms'] = round(float(np.sqrt(np.square(angles).mean())), 5)
    pupils = np.array([f['l3_organs']['pupil_mm'] - b['l3_organs']['pupil_mm']
                       for f, b in zip(frames[18:], reference[18:], strict=True)])
    result['pupil_mm_rms'] = round(float(np.sqrt(np.square(pupils).mean())), 5)
    result['eyeWide_max'] = float(face[:, FACE.index('eyeWideLeft')].max())
    contact = np.array([f['l3_organs']['bilabial_seal'] > .5 for f in frames])
    jaw, close = face[:, FACE.index('jawOpen')], face[:, FACE.index('mouthClose')]
    result['contact_frames'] = int(contact.sum())
    result['closure_errors'] = int(np.sum(contact & ((jaw > .15001) | (close + 1e-5 < jaw))))
    return result


def replay_router(entries, out):
    layers = ('l0_affect', 'l1_body', 'l2_face', 'l3_organs')
    comparisons = []
    for j, entry in enumerate(entries, 1):
        serve.voice = Recording(entry)
        for model, name in MODELS.items():
            local, original = take(name, entry['text'], None)
            replayed, replay = take(name, entry['text'], local['affect'])
            assert local['affect_source'] == 'text' and replayed['affect_source'] == 'explicit'
            assert local['tts_instruct'] == replayed['tts_instruct']
            counts = {k: sum(a[k] != b[k] for a,b in zip(original, replay, strict=True)) for k in layers}
            assert not any(counts.values()), (entry['text'], model, counts)
            comparisons.append(dict(phrase=j, model=model, frames=len(original), different_frames=counts))
    (out/'router-replay.json').write_text(json.dumps(comparisons,indent=2), encoding='utf8')


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--samples', action='store_true', help='also store the four native pose packets per take')
    parser.add_argument('--strength', type=float, default=.90)
    parser.add_argument('--replay-router', action='store_true', help='compare local text and explicit vector frame by frame')
    args = parser.parse_args()
    assert 0 < args.strength <= 1
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    serve.encoder = serve.Semantics()
    serve.director = serve.ActionDirector(serve.encoder)
    entries = json.loads((RECORDINGS / 'phrases.json').read_text(encoding='utf8'))
    if args.replay_router:
        replay_router(entries,args.out)
        return
    # Freeze all six appraisal coordinates, the voice, text, timing and seed. Only one primary changes.
    neutral = [0.] * 8 + [0., .5, .5, .1, .5, 0.]
    rows = []
    for j, entry in enumerate(entries, 1):
        serve.voice = Recording(entry)
        for model, name in MODELS.items():
            for e in ('neutral', *PLUTCHIK_NAMES):
                target = neutral.copy()
                if e != 'neutral':
                    target[PLUTCHIK_NAMES.index(e)] = args.strength
                plan, frames = take(name, entry['text'], target)
                if e == 'neutral':
                    reference = frames
                row = dict(model=model, phrase=j, emotion=e, frames=len(frames),
                           plan=plan, measures=measure(frames, reference))
                if args.samples:
                    poses = [frames[int(len(frames) * t)] for t in PHASES]
                    (args.out/f'{j}-{model}-{e}.json').write_text(json.dumps(poses), encoding='utf8')
                rows.append(row)
            print('measured', j, model, flush=True)
    result = dict(strength=args.strength, neutral=neutral, seed=23, recordings=entries, rows=rows)
    (args.out/'measurements.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
