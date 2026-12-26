"""Coordinate the mandible and lip margins for a variable amount of visible enamel."""

from pathlib import Path

import numpy as np

from runtime.features import AUDIO_DIM
from runtime.phonetics import ORAL_INDEX


def display_evidence(windows, observations):
    """Combine articulatory evidence with five relative spectra and the local energy envelope."""
    w = np.asarray(windows, dtype=np.float32).reshape(-1, 11, AUDIO_DIM)
    bands = w[:, [2, 4, 6, 8, 10], :64].reshape(len(w), 5, 8, 8).mean(axis=3)
    bands -= bands.mean(axis=2, keepdims=True)
    level = w[:, [2, 4, 6, 8, 10], 64]
    return np.column_stack((observations, bands.reshape(len(w), 40), level-level[:, 2:3],
                            level[:, 2], w[:, 6, 66]))


def _smoothstep(value):
    x = np.clip(value, 0., 1.)
    return x*x*(3.-2.*x)


class DentalDisplay:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as arrays:
            if arrays['version'].shape != () or arrays['version'].item() != 1:
                raise ValueError('Unsupported dental visibility calibration')
            self.mean, self.scale, self.weight = [arrays[k].astype('f') for k in ('mean', 'scale', 'w')]
            self.bias, self.onset, self.width, self.gain = [float(arrays[k].item()) for k in ('b', 'onset', 'width', 'gain')]
        if (any(a.shape != (75,) or not np.isfinite(a).all() for a in (self.mean, self.scale, self.weight))
                or np.any(self.scale <= 0.) or not np.isfinite(self.bias) or not 0. < self.onset < 1.
                or not 0. < self.width < 1. or not 0. < self.gain <= 1.):
            raise ValueError('Invalid dental visibility calibration')

    def apply(self, oral, windows, observed, activity, contact, state, initial_gap):
        """Return the envelope state and the unsmoothed per-frame occlusion estimate."""
        frame = windows.reshape(len(oral), 11, AUDIO_DIM)
        z = ((display_evidence(frame, observed)-self.mean)/self.scale).clip(-4., 4.)
        score = np.einsum('nf,f->n', z, self.weight, optimize=False) + self.bias
        coverage = 1. / (1. + np.exp(-score.clip(-30., 30.)))
        target = self.gain * _smoothstep((coverage - self.onset) / self.width)
        smile = np.maximum(oral[:, ORAL_INDEX['mouthSmileLeft']], oral[:, ORAL_INDEX['mouthSmileRight']])
        free = _smoothstep((.35-contact)/.27) * _smoothstep((activity-.25)/.48)
        free *= 1. - .88*_smoothstep((smile-.20)/.40)
        free *= 1. - .86*_smoothstep((observed[:, 4]-.15)/.50)
        free *= _smoothstep((frame[:, :, :64].std(axis=2).max(axis=1)-.035)/.13)
        drive = np.empty(len(oral), dtype='f')
        for i, level in enumerate(target):
            state += (.52 if level > state else .75)*(float(level)-state)
            drive[i] = state*free[i]
        # The static native rig sweep measured this joint motion at nearly equal external aperture.
        # Small apertures need extra mandible travel to avoid covering the following vowel.
        jaw_room = .10 * _smoothstep((.145 - initial_gap) / .095)
        for name, amount in (('jawOpen', .38 + jaw_room), ('mouthClose', .18), ('mouthShrugLower', .36)):
            index = ORAL_INDEX[name]
            oral[:, index] = (oral[:, index] + amount*drive).clip(0., 1.)
        for side in ('Left', 'Right'):
            oral[:, ORAL_INDEX['mouthUpperUp' + side]] *= 1. - .85*drive
            oral[:, ORAL_INDEX['mouthLowerDown' + side]] *= 1. - .85*drive
        return state, coverage
