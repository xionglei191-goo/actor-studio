"""Estimate a shared smile adjustment from the actor's own speech at 30 Hz."""
import json
from functools import lru_cache

import numpy as np
from scipy.signal import lfilter

from runtime.features import FPS
from runtime.rig import ROOT

# Time constants in seconds cover a syllable and a longer stretch of speech.
FILTERS = 1. - np.exp(-1. / (FPS * np.array([.13, .66])))

def acoustic_features(audio):
    bands = audio[:, :64].reshape(-1, 8, 8).mean(axis=2)
    bands -= bands.mean(axis=1, keepdims=True)
    level, pitch, voicing = audio[:, 64:67].T
    return np.column_stack((np.clip(bands, -2.5, 2.5), np.clip(level, -1.5, 2.),
                            np.clip(pitch, -1.5, 1.5) * voicing, voicing,
                            np.maximum(pitch, 0.) * voicing, np.maximum(level, 0.), level * voicing))

@lru_cache(maxsize=1)
def calibration():
    model = json.loads((ROOT / 'assets/speaking-smile-prosody.json').read_text(encoding='utf8'))
    weights = np.asarray(model['weights'], dtype=float)
    if model['fps'] != FPS or weights.shape != (2, 14):
        raise ValueError('Unexpected speaking-smile acoustic model layout')
    return weights, float(model['center'])

class SmileProsody:
    def __init__(self):
        self.state = np.zeros(4)

    def _filter(self, index, values, rate):
        result, tail = lfilter([rate], [1., rate - 1.], values, zi=self.state[index:index + 1])
        self.state[index] = tail[0]
        return result

    def response(self, audio):
        if not len(audio):
            return np.empty(0)
        weights, center = calibration()
        # Use the same reduction order with short streaming packets and offline audio.
        projection = np.einsum('tf,kf->tk', acoustic_features(audio), weights, optimize=False)
        syllable = self._filter(0, projection[:, 0], FILTERS[0])
        phrase = self._filter(1, projection[:, 1], FILTERS[1])
        voiced = (audio[:, 66] > .32) & (audio[:, 64] > -.76)
        activity = self._filter(2, voiced, .25)
        target = activity * np.clip(syllable + phrase - center, -.18, .18)
        return self._filter(3, target, 1. - np.exp(-1. / (FPS * .38)))

