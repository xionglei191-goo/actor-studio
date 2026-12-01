"""Use the speaker's own utterance to set the rate of spontaneous speech blinks."""
from functools import lru_cache
import math

import numpy as np

from runtime.rig import ROOT
from runtime.semantics import DIM


@lru_cache(maxsize=1)
def _readout():
    with np.load(ROOT / 'assets/speaking-blink-context.npz', allow_pickle=False) as data:
        weight = data['weight']
        intercept = float(data['intercept'])
        scale = float(data['presentation_scale'])
    if (weight.shape != (DIM,) or not np.isfinite(weight).all() or not math.isfinite(intercept)
            or not 0. < scale <= 1.):
        raise ValueError('Invalid speaking blink readout')
    return weight, intercept, math.log(scale)


def speech_blink_scale(embedding):
    vector = np.asarray(embedding, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if vector.shape != (DIM,) or not math.isfinite(norm) or norm < 1e-6:
        return 1.
    weight, intercept, log_scale = _readout()
    logit = float(weight @ vector) / norm + intercept
    presentation = 1. / (1. + math.exp(-max(-40., min(40., logit))))
    return math.exp(presentation * log_scale)
