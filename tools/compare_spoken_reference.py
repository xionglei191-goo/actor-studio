"""Compare the visible lips of a recorded speaker and a rendered actor on their shared audio clock."""
import argparse
import json
from pathlib import Path

import numpy as np

from runtime.features import FPS
from tools.measure_audiovisual_offset import reference_delay
from tools.measure_spoken_lips import CHANNELS


def surface_metrics(human, actor, audio, shift_seconds):
    n = min(len(human), len(actor), len(audio))
    if n < 12:
        return None
    # Human picture led sound by a positive shift. Never move the actor to optimize the score.
    time = np.arange(n)
    at = time - FPS * shift_seconds
    valid = (time >= 4) & (time < n-4) & (at >= 0) & (at <= n-1) & (audio[:n, 64] > -.72)
    source = np.column_stack([np.interp(at, time, values[:n]) for values in human.T])
    valid &= np.isfinite(source).all(axis=1) & np.isfinite(actor[:n]).all(axis=1)
    if valid.sum() < 12:
        return None
    source, prediction = source[valid], actor[:n][valid]

    def correlation(i):
        a, b = source[:, i], prediction[:, i]
        if min(np.std(a), np.std(b)) < 1e-7:
            return None
        return round(float(np.corrcoef(a, b)[0, 1]), 4)

    gap, width = CHANNELS.index('inner_lip_gap'), CHANNELS.index('mouth_width')
    mae = np.mean(abs(source - prediction), axis=0)
    return dict(frames=int(valid.sum()), aperture_r=correlation(gap), width_r=correlation(width),
                gap_mae=round(float(mae[gap]), 4), width_mae=round(float(mae[width]), 4),
                source_gap_sd=round(float(source[:,gap].std()), 4),
                actor_gap_sd=round(float(prediction[:,gap].std()), 4))


def compare(original, render, measurement):
    delay = reference_delay(measurement)
    with np.load(original, allow_pickle=False) as source, np.load(render, allow_pickle=False) as native:
        actor = native['geometry'] if 'geometry' in native else native['y']
        human, audio = source['geometry'], source['audio']
        raw = surface_metrics(human, actor, audio, 0.)
        result = dict(raw=raw, offset=delay)
        if delay is not None:
            result['aligned'] = surface_metrics(human, actor, audio, delay)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='NPZ from measure_spoken_lips on the original recording')
    parser.add_argument('actor', type=Path, help='Native rendered surface on the audio timeline, sampled at 30 Hz')
    parser.add_argument('measurement', type=Path, help='Original recording result from measure_audiovisual_offset')
    args = parser.parse_args()
    clock = json.loads(args.measurement.read_text(encoding='utf8'))
    print(json.dumps(compare(args.source, args.actor, clock), indent=2))

