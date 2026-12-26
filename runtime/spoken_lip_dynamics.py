"""Visible Mandarin lip aperture, predicted from the acoustic window already used by the speech stream."""
import json
from functools import lru_cache

import numpy as np

from runtime.dental_display import DentalDisplay
from runtime.features import AUDIO_DIM, FPS
from runtime.mandarin_kinematics import MandarinLipKinematics
from runtime.phonetics import CENTER_POS, OFFSETS, ORAL_INDEX
from runtime.rig import ROOT


TAPS = (-3, -1, 1, 3)
DECAY = float(np.exp(-1. / (FPS * .22)))
_JAW, _CLOSE, _FUNNEL, _PUCKER = (ORAL_INDEX[name] for name in
                                  ('jawOpen', 'mouthClose', 'mouthFunnel', 'mouthPucker'))
_UPPER = [ORAL_INDEX['mouthUpperUp' + side] for side in ('Left', 'Right')]
_LOWER = [ORAL_INDEX['mouthLowerDown' + side] for side in ('Left', 'Right')]
_STRETCH = [ORAL_INDEX['mouthStretch' + side] for side in ('Left', 'Right')]


def _visible_gap(oral):
    # The same front-camera calibration applies to the current and phonetic poses.
    return (.28 * oral[:, _JAW] - .025 * oral[:, _CLOSE] + .025 * oral[:, _UPPER].mean(1)
            + .096 * oral[:, _LOWER].mean(1) + .139 * oral[:, _FUNNEL])


def acoustic_shape(windows):
    frames = windows.reshape(-1, len(OFFSETS), AUDIO_DIM)[:, CENTER_POS + np.asarray(TAPS)]
    bands = frames[..., :64].reshape(len(frames), len(TAPS), 16, 4).mean(axis=-1)
    shape = np.concatenate((bands, frames[..., 64:65], frames[..., 65:66] * frames[..., 66:67],
                            frames[..., 66:67]), axis=-1)
    return shape.reshape(len(frames), len(TAPS) * 19).clip(-3., 3.)


@lru_cache(maxsize=1)
def _weights():
    data = json.loads((ROOT / 'assets/spoken-lip-dynamics.json').read_text(encoding='utf8'))
    if data['offsets'] != list(TAPS):
        raise ValueError('Incompatible acoustic lip calibration')
    if data.get('format') == 'clock-aligned-v2':
        kinematic_file = data.get('kinematic_tensor_file')
        kinematics = MandarinLipKinematics(ROOT / 'assets' / kinematic_file) if kinematic_file else None
        dental_file = data.get('dental_tensor_file')
        display = DentalDisplay(ROOT / 'assets' / dental_file) if dental_file and kinematics is not None else None
        with np.load(ROOT / 'assets' / data['tensor_file'], allow_pickle=False) as arrays:
            return SurfaceMap({name: arrays[name] for name in arrays.files}, kinematics, display)
    coefficients = np.asarray(data['coefficients'])
    if coefficients.shape != (len(TAPS)*19, 2):
        raise ValueError('Incompatible acoustic lip calibration')
    return coefficients, float(data['intercept'])


class SurfaceMap:
    """Predict opening from the current spectrum and its change relative to recent speech."""
    def __init__(self, arrays, kinematics=None, display=None):
        self.kinematics = kinematics
        self.display = display
        self.mean, self.scale = arrays['mean'], arrays['scale']
        self.direct, self.bias = arrays['direct'], float(arrays['bias'].item())
        self.hidden, self.hidden_bias, self.output = arrays['hidden'], arrays['hidden_bias'], arrays['output']
        width = 2*len(TAPS)*19
        if (self.mean.shape != (width,) or self.scale.shape != (width,) or self.direct.shape != (width,)
                or self.hidden.shape != (width, len(self.output)) or self.hidden_bias.shape != self.output.shape
                or np.any(self.scale <= 0) or not all(np.isfinite(v).all() for v in arrays.values())):
            raise ValueError('Incompatible acoustic surface parameters')

    def predict(self, spectrum, history):
        change = np.empty_like(spectrum)
        for i, frame in enumerate(spectrum):
            if history is None:
                history = frame.astype(np.float64)
            history += (1.-DECAY)*(frame-history)
            change[i] = frame-history
        z = ((np.column_stack((spectrum, change))-self.mean)/self.scale).clip(-4., 4.).astype(np.float32)
        out = np.einsum('nf,f->n', z, self.direct, optimize=False) + self.bias
        if self.output.size:
            h = np.einsum('nf,fh->nh', z, self.hidden, optimize=False) + self.hidden_bias
            h /= 1. + np.exp(-h.clip(-30., 30.))
            out += np.einsum('nh,h->n', h, self.output, optimize=False)
        return out.clip(0., .34), history


class SpokenLipDynamics:
    def __init__(self):
        self.history = None
        self.display_state = 0.
        self.coverage = None

    def opening(self, windows, observed=None):
        """Inner lip distance in units of interocular distance, with an independent dynamic component."""
        model = _weights()
        spectrum = acoustic_shape(windows)
        if isinstance(model, SurfaceMap):
            opening, self.history = model.predict(spectrum, self.history)
            if model.kinematics is not None:
                opening = model.kinematics.opening(windows, opening, observed)
            return opening
        weights, intercept = model
        cue = np.einsum('nf,fc->nc', spectrum, weights, optimize=False)
        out = np.empty(len(cue))
        for index, (level, change) in enumerate(cue):
            if self.history is None:
                self.history = change
            self.history += (1. - DECAY) * (change - self.history)
            out[index] = level + intercept + 1.25 * (change - self.history)
        return out.clip(0., .34)

    def apply(self, oral, windows, pose, activity, contact, rounding):
        """Refine the lip margins and return incisor position and support when calibrated."""
        surface = _weights()
        kin = surface.kinematics if isinstance(surface, SurfaceMap) else None
        observed = kin.observe(windows) if kin is not None else None
        target = self.opening(windows, observed)
        gap = _visible_gap(oral)
        # Spread high vowels expose a central slit even in soft speech. Honor the
        # scheduled aperture in proportion to the actual spread gesture, including glides.
        spread = pose[:, _STRETCH].mean(1) - np.maximum(pose[:, _PUCKER], pose[:, _FUNNEL])
        spread = np.clip((spread - .22) / (.36 - .22), 0., 1.)
        target += spread * np.maximum(0., _visible_gap(pose) - target)
        free = np.clip(1. - contact / .38, 0., 1.)
        # Motion-only inputs may carry loudness and pitch but no spectral envelope.
        # Nearby frames also supply valid evidence at a quiet stop release.
        bands = windows.reshape(-1, len(OFFSETS), AUDIO_DIM)[:, CENTER_POS-1:CENTER_POS+2, :64]
        contrast = np.std(bands, axis=-1).max(axis=1)
        spectral_support = np.clip((contrast - .03) / .10, 0., 1.)
        free *= spectral_support
        shape = np.maximum(rounding, np.maximum(pose[:, _PUCKER], pose[:, _FUNNEL]))
        round_lock = np.clip((shape - .18) / .42, 0., 1.)
        aperture = np.clip((pose[:, _JAW] - pose[:, _CLOSE] - .015) / .29, 0., 1.)
        # A rounded vowel can still open vertically. Leave a narrower travel range
        # for a high vowel and keep its horizontal ring and forward projection.
        room = (.55 + .45 * aperture) * (1. - .52 * round_lock)
        error = (target - gap).clip(-.105, .155) * activity * free * room
        # Most vertical travel in the recorded speakers came from the lower lip and mandible.
        oral[:, _JAW] = np.clip(oral[:, _JAW] + 2.55 * error, 0., 1.)
        for slots, gain in ((_LOWER, 1.75), (_UPPER, 2.2)):
            pair = oral[:, slots]
            shift = np.clip(gain * error, -pair.min(axis=1), 1. - pair.max(axis=1))
            oral[:, slots] = pair + shift[:, None]

        self.coverage = None
        if isinstance(surface, SurfaceMap) and surface.display is not None:
            self.display_state, coverage = surface.display.apply(
                oral, windows, observed, activity, contact, self.display_state, _visible_gap(oral))
            # A motion-only packet has no evidence of tooth visibility.
            self.coverage = coverage * spectral_support
        if kin is not None and kin.has_jaw:
            return kin.jaw_position(windows, observed), activity * spectral_support
        return None
