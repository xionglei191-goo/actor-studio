"""Replay a routed performance against a scheduled browser clock across voice, pauses and silence."""
import argparse
import gzip
import json
import threading
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing

from runtime.bioframe_stream import AudioPlayoutClock, BioFrameBroadcaster
from runtime.v9_performance import PLUTCHIK_NAMES
from tools.check_layered_affect import Recording, RECORDINGS, serve
from tools.measure_emotional_speech import speech_interval


def landmarks_in_audio(pcm, rate):
    onset, offset = speech_interval(pcm, rate)
    size = rate // 100
    rms = np.sqrt((pcm[:len(pcm)//size*size].reshape(-1, size)**2).mean(axis=1))
    active = binary_closing(rms > .045 * np.percentile(rms, 98), structure=np.ones(6))
    quiet = np.flatnonzero(np.diff(np.r_[True, active, True])).reshape(-1, 2)
    inside = [(i*.01, j*.01) for i, j in quiet if i*.01 > onset and j*.01 < offset and j-i >= 15]
    pause = max(inside, key=lambda pair: pair[1]-pair[0])
    return dict(waiting=-.8, preparing=onset-.18, first_voice=onset+.20, pause=sum(pause)*.5, releasing=offset+.20)


def performance(model, text, target, recording, *, history='两人坐在桌边核对日常记录。', seed=23, **intent):
    clock = AudioPlayoutClock()
    stage = BioFrameBroadcaster(fps=60, udp_enabled=False)
    # Replay on a synthetic monotonic clock, including the 1.4 s pre-roll.
    stage._stream_start_mono = 10000. - 84 / 60.
    packets = []
    serve.perform(dict(text=text, history=history, model=model, seed=seed, affect=target, **intent),
                  threading.Event(), packets.append, stage, audio_playout=clock)
    if packets[-1]['type'] != 'end':
        raise RuntimeError(packets[-1])
    seconds = len(recording.pcm) / recording.rate
    # Match an already queued utterance and a device that arms shortly before first PCM.
    # A long wait is intentional: no sound or face should start the utterance clock early.
    times = np.arange(-84, int(np.ceil((seconds + .85)*60)) + 1) / 60.
    frames = []
    for i, t in enumerate(times):
        t = float(t)
        now = 10000. + t
        if t >= -.24 and not clock.finished:
            done = t >= seconds
            sample = min(len(recording.pcm), max(0, round(t*recording.rate)))
            if done or i % 2 == 0:
                clock.update(dict(sample=sample, rate=recording.rate, buffered=len(recording.pcm),
                                  lead_ms=min(0.,t)*1000, moving=not done, finished=done), now=now)
        frame = stage.step_frame(1/60, timestamp_now=now).to_dict()
        if t < -.001 and frame['clock']['sample_index'] != 0:
            raise AssertionError('A pre-voice sample was consumed')
        frames.append(frame)
    return times, frames


def audit(destination, native_jobs=None):
    import torch
    torch.set_num_threads(2)
    serve.encoder = serve.Semantics()
    serve.director = serve.ActionDirector(serve.encoder)
    entries = json.loads((RECORDINGS/'phrases.json').read_text(encoding='utf8'))
    samples, curves = [], {}
    destination.mkdir(parents=True, exist_ok=True)
    for number, entry in enumerate(entries, 1):
        serve.voice = Recording(entry)
        marks = landmarks_in_audio(serve.voice.pcm, serve.voice.rate)
        for label, model in [('h', 'H-dialogue-w128-s23'), ('v', 'V10-DualPath-60Hz')]:
            primary = PLUTCHIK_NAMES if (number, label) in ((1, 'h'), (2, 'v')) else ('fear', 'surprise')
            for emotion in ('neutral', *primary):
                target = [0.]*8 + [0., .5, .5, .1, .5, 0.]
                if emotion != 'neutral':
                    target[PLUTCHIK_NAMES.index(emotion)] = .90
                times, frames = performance(model, entry['text'], target, serve.voice)
                key = f'{label}-{number}-{emotion}'
                curves[key] = dict(times=times.round(5).tolist(), marks=marks,
                    face=np.asarray([f['l2_face'] for f in frames]).round(5).tolist(),
                    stage=[f['clock']['stage'] for f in frames])
                for mark, when in marks.items():
                    idx = int(np.abs(times-when).argmin())
                    samples.append(dict(label=f'front-{key}-{mark}', packet=frames[idx]))
                if (label,number,emotion) in [('h',1,'fear'), ('h',1,'surprise'), ('v',2,'disgust'), ('h',1,'neutral')]:
                    movie = json.dumps(dict(times=times.tolist(), frames=frames), separators=(',', ':')).encode()
                    (destination/(key+'.json.gz')).write_bytes(gzip.compress(movie, mtime=0))
                print(key, len(frames), flush=True)
    (destination/'curves.json.gz').write_bytes(gzip.compress(json.dumps(curves,separators=(',',':')).encode(),mtime=0))
    if native_jobs is not None:
        native_jobs.write_text(json.dumps(dict(name=native_jobs.name.removesuffix('-job.json'), samples=samples,
                                               settings=dict(reload=False, settle=8)),separators=(',',':')),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--native-jobs', type=Path)
    args = parser.parse_args()
    audit(args.output, args.native_jobs)
