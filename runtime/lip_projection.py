"""Estimate upper and lower lip travel from speech and apply it on the actor's two lip controls."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from runtime.rig import FACE, ROOT


STRONG_LIP_CONTACT = .62
_CHANNELS = ('mouthPucker', 'mouthFunnel', 'jawOpen', 'mouthClose', 'mouthStretchLeft',
             'mouthRollLower', 'mouthLowerDownLeft', 'mouthUpperUpLeft')
_RIG = {name: FACE.index(name) for name in FACE}


def gesture_inputs(phon, oral_indices):
    return np.column_stack((phon['oral_target'][:, [oral_indices[k] for k in _CHANNELS]],
                            phon['rounding_stiffness'], phon['bilabial_stiffness'],
                            phon['labiodental_stiffness'], phon['speech_gate'], phon['tongue4']))


def speech_inputs(windows, gesture):
    windows = np.asarray(windows).reshape(len(windows), 11, 67)
    taps = windows[:, [1, 3, 5, 6, 7, 9, 10]]
    bands = taps[:, :, :64].reshape(len(windows), 7, 16, 4).mean(3)
    bands -= bands.mean(2, keepdims=True)
    prosody = taps[:, :, 64:67].copy()
    prosody[:, :, 1] *= prosody[:, :, 2]
    return np.column_stack((bands.reshape(len(windows), -1), prosody.reshape(len(windows), -1),
                            bands[:, 5] - bands[:, 1], bands[:, 4] - bands[:, 2], gesture)).astype('f')


def rig_inputs(face, seal, offsets):
    """Use the two independently saturated quadrants of the studio MetaHuman mapping."""
    def channel(name):
        return face[:, _RIG[name]]

    def bilateral(name):
        return .5 * (channel(name + 'Left') + channel(name + 'Right'))

    purse, funnel = channel('mouthPucker'), channel('mouthFunnel')
    jaw = np.where(seal > .5, np.minimum(channel('jawOpen'), .15), channel('jawOpen'))
    pursed = np.clip((.85*purse + .22*funnel)[:, None] + offsets, 0., .82)
    towards = np.clip((purse + .85*funnel)[:, None] + .72*offsets, 0., .82)
    return np.column_stack((purse, funnel, jaw, channel('jawForward'), channel('mouthClose'), seal,
                            pursed, towards, np.minimum(.82, .95*funnel), jaw*jaw, purse*purse,
                            funnel*funnel, jaw[:, None]*pursed, jaw[:, None]*towards,
                            channel('mouthRollUpper'), channel('mouthRollLower'), channel('mouthShrugUpper'),
                            channel('mouthShrugLower'), bilateral('mouthUpperUp'), bilateral('mouthLowerDown'),
                            bilateral('mouthStretch'), bilateral('mouthSmile'), bilateral('mouthFrown'),
                            bilateral('mouthPress'), bilateral('mouthDimple'), bilateral('noseSneer')))


@lru_cache(maxsize=2)
def calibration(path=ROOT/'assets/mandarin-lip-projection.npz'):
    if not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in raw.files}


class LipProjection:
    def __init__(self, model):
        self.model = model
        self.offset = np.zeros(2)

    def targets(self, windows, phon, oral_indices):
        gesture = gesture_inputs(phon, oral_indices)
        x = speech_inputs(windows, gesture)
        model = self.model
        hidden = np.tanh(np.clip((x-model['mean'])/model['scale'], -6., 6.) @ model['w1'] + model['b1'])
        raw = hidden @ model['w2'] + model['b2']
        position = raw[:, :2]*3. + model['center']
        round_probability = 1. / (1. + np.exp(-np.clip(raw[:, 2], -25., 25.)))
        support = np.maximum(round_probability, .65*phon['rounding_stiffness'])
        support = np.clip((support-.17)/.60, 0., 1.) * phon['speech_gate']
        # Each place of contact has authority over the imposed vowel travel.
        contact = np.maximum(phon['bilabial_stiffness'], phon['labiodental_stiffness'])
        return np.column_stack((position, support, contact))

    def corrections(self, face, seal, targets):
        model = self.model
        zero = np.zeros((len(face), 2))
        def project(offsets):
            return rig_inputs(face, seal, offsets) @ model['rig_weight'] + model['rig_bias']
        base = project(zero)
        error = np.clip(targets[:, :2] - base, -model['limit_mm'], model['limit_mm'])
        # One-sided local slopes stay meaningful near a rig control's travel limit.
        signs = np.where(error >= 0., .17, -.17)
        up = zero.copy()
        up[:, 0] = signs[:, 0]
        low = zero.copy()
        low[:, 1] = signs[:, 1]
        jacobian = np.stack(((project(up)-base) / signs[:, :1], (project(low)-base) / signs[:, 1:]), axis=2)
        transpose = jacobian.transpose(0, 2, 1)
        normal = transpose @ jacobian + np.eye(2)*model['damping']
        drive = np.linalg.solve(normal, transpose @ error[:, :, None])[:, :, 0]
        drive = np.clip(drive*model['gain'], -model['max_control'], model['max_control'])
        requested = drive * targets[:, 2:3]
        contact_room = np.clip(1.-np.maximum(seal, targets[:, 3])/STRONG_LIP_CONTACT, 0., 1.)
        out = np.empty_like(requested, dtype=np.float32)
        for i, target in enumerate(requested):
            self.offset += np.clip((target-self.offset)*model['response'], -.14, .14)
            self.offset *= contact_room[i]
            out[i] = self.offset
        return out
