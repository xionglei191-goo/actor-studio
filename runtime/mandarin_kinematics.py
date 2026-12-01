"""Estimate visible lip opening and independent lower-incisor motion from Mandarin speech."""

from pathlib import Path

import numpy as np

from runtime.features import AUDIO_DIM


# The controller supplies six previous, one current and four future speech frames.
_WINDOW = 11
_PHONE_GROUPS = 16
_ENCODER_SHAPES = {
    'audio_mean': (209,), 'audio_scale': (209,),
    'layer1': (209, 96), 'bias1': (96,), 'layer2': (96, 64), 'bias2': (64,),
    'readout': (64, 28), 'readout_bias': (28,),
    'surface_mean': (53,), 'surface_scale': (53,),
    'surface_weights': (53,), 'surface_bias': (),
}
_JAW_SHAPES = {'jaw_mean': (123,), 'jaw_scale': (123,), 'jaw_weights': (123,), 'jaw_bias': ()}


def jaw_evidence(windows, observations):
    """Frozen phone/contact evidence plus five nearby, level-normalized spectra."""
    frames = np.asarray(windows, dtype=np.float32).reshape(-1, _WINDOW, AUDIO_DIM)[:, [3, 5, 6, 7, 9]]
    bands = frames[..., :64].reshape(len(frames), 5, 16, 4).mean(axis=3)
    acoustic = np.concatenate((bands - bands.mean(axis=2, keepdims=True), frames[..., 64:]), axis=2)
    return np.column_stack((observations, acoustic.reshape(len(frames), 95)))


def acoustic_evidence(windows):
    frames = np.asarray(windows, dtype=np.float32).reshape(-1, _WINDOW, AUDIO_DIM)
    bands = frames[:, :, :64].reshape(len(frames), _WINDOW, 16, 4).mean(axis=3)
    shape = bands - bands.mean(axis=2, keepdims=True)
    level = frames[:, :, 64:65]
    relative = level - level.mean(axis=1, keepdims=True)
    return np.concatenate((shape, level, relative, frames[:, :, 66:67]), axis=2).reshape(len(frames), 209)


def opening_evidence(original, observations):
    # Three horizons each for contact, separation, opening travel and closing travel.
    motion = observations[:, _PHONE_GROUPS:]
    vowels = observations[:, 9:15]
    return np.column_stack((original, observations, original[:, None] * vowels,
                            motion[:, 1:2] * vowels, motion[:, 7:8] * vowels, motion[:, 10:11] * vowels))


class MandarinLipKinematics:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            if data['version'].shape != () or data['version'].item() not in (1, 2):
                raise ValueError('Unsupported Mandarin lip kinematics version')
            self.has_jaw = data['version'].item() == 2
            shapes = {**_ENCODER_SHAPES, **_JAW_SHAPES} if self.has_jaw else _ENCODER_SHAPES
            self.weights = {k: np.ascontiguousarray(data[k], dtype=np.float32) if shape
                            else np.asarray(data[k], dtype=np.float32) for k, shape in shapes.items()}
        if any(v.shape != shapes[k] or not np.isfinite(v).all() for k, v in self.weights.items()):
            raise ValueError('Invalid Mandarin lip kinematics parameters')
        if min(self.weights['audio_scale'].min(), self.weights['surface_scale'].min()) <= 0.:
            raise ValueError('Invalid Mandarin lip kinematics scale')
        if self.has_jaw and self.weights['jaw_scale'].min() <= 0.:
            raise ValueError('Invalid lower-incisor calibration scale')

    def observe(self, windows):
        weights = self.weights
        z = ((acoustic_evidence(windows) - weights['audio_mean']) / weights['audio_scale']).clip(-5., 5.)
        # Fixed reductions give the same pose for a singleton and a larger PCM packet.
        for layer, bias in (('layer1', 'bias1'), ('layer2', 'bias2')):
            z = np.maximum(0., np.einsum('nf,fh->nh', z, weights[layer], optimize=False) + weights[bias])
        logits = np.einsum('nf,fh->nh', z, weights['readout'], optimize=False) + weights['readout_bias']
        phones = logits[:, :_PHONE_GROUPS]
        probability = np.exp(phones - phones.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        travel = 1. / (1. + np.exp(-logits[:, _PHONE_GROUPS:].clip(-35., 35.)))
        return np.column_stack((probability, travel))

    def opening(self, windows, original, observed=None):
        weights = self.weights
        x = opening_evidence(original, self.observe(windows) if observed is None else observed)
        z = ((x - weights['surface_mean']) / weights['surface_scale']).clip(-5., 5.)
        delta = np.einsum('nf,f->n', z, weights['surface_weights'], optimize=False) + weights['surface_bias']
        return (original + delta.clip(-.075, .095)).clip(0., .34)

    def jaw_position(self, windows, observed):
        """Estimate lower-incisor travel independently of the gap between the lips."""
        w = self.weights
        z = ((jaw_evidence(windows, observed) - w['jaw_mean']) / w['jaw_scale']).clip(-5., 5.)
        mm = np.einsum('nf,f->n', z, w['jaw_weights'], optimize=False) + w['jaw_bias']
        # 14.8 mm/unit was measured on the portrait. Rest offset and dynamic gain
        # were selected on two development speakers after streaming their own audio.
        return ((2. + 1.4 * mm) / 14.8).clip(0., 1.)
