"""Predict short-term visible lip motion using the articulator's existing window."""
from functools import lru_cache

import numpy as np

from runtime.features import AUDIO_DIM
from runtime.mandarin_kinematics import acoustic_evidence
from runtime.phonetics import CENTER_POS, OFFSETS
from runtime.rig import ROOT


class LandmarkReadout:
    def __init__(self, data, *, names=('upper', 'lower', 'corner', 'width', 'upper_outer')):
        if int(data['version']) != 1 or tuple(data['channels']) != names:
            raise ValueError('Unknown visible speech calibration')
        n = len(data['bias'])
        shapes = dict(mean=(209,), std=(209,), hidden=(209,n), bias=(n,),
                      output=(n,len(names)), offset=(len(names),))
        for name, shape in shapes.items():
            value = np.ascontiguousarray(data[name], dtype='f')
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError('Invalid visible speech '+name)
            setattr(self, name, value)
        if n == 0 or self.std.min() <= 0.:
            raise ValueError('Invalid visible speech normalization')

    def predict(self, features):
        x = np.clip((features-self.mean)/self.std, -4., 4.)
        h = np.tanh(np.einsum('nf,fh->nh', x, self.hidden, optimize=False) + self.bias)
        return np.einsum('nh,ho->no', h, self.output, optimize=False) + self.offset


@lru_cache(maxsize=1)
def landmark_model():
    with np.load(ROOT/'assets/visible-speech.npz', allow_pickle=False) as data:
        return LandmarkReadout(data)


def predict_travel(windows):
    """No extra lookahead. A missing spectrum must not create a viseme."""
    frames = np.asarray(windows).reshape(-1, len(OFFSETS), AUDIO_DIM)
    bands = frames[:, CENTER_POS-1:CENTER_POS+2, :64]
    support = np.clip((np.std(bands, axis=-1).max(axis=1) - .03)/.10, 0., 1.)
    return landmark_model().predict(acoustic_evidence(frames)) * support[:, None]


def smoothstep(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def shift_pair(face, first, amount):
    """Translate a pair inside its available range without changing asymmetry."""
    pair = face[:, first:first+2]
    move = np.clip(amount, -pair.min(1), 1. - pair.max(1))
    pair += move[:, None]


def portrait_aperture(face):
    """Estimated inner opening in eye distances for this UE portrait, away from contact."""
    # Local response measured on the production rig. Close both draws the
    # margins together and reduces how much jaw travel reaches the surface.
    jaw, close = face[:, 24], face[:, 26]
    return (.029 + .208*jaw - (.124 + .121*jaw)*close
            + .047*face[:, 47:49].mean(1) + .122*face[:, 33:35].mean(1)
            - .124*face[:, 41] + .032*face[:, 42] + .209*face[:, 31]
            - .051*face[:, 37] + .036*face[:, 43:45].mean(1))


def portrait_exposure(face):
    """Optical area proxy in squared eye distances, calibrated at the same pose as the gap."""
    jaw, close = face[:, 24], face[:, 26]
    return (.019 - .035*jaw - (.048 - .032*jaw)*close
            + .028*face[:, 47:49].mean(1) + .030*face[:, 33:35].mean(1)
            - .027*face[:, 41] + .026*face[:, 42] + .086*face[:, 31]
            - .018*face[:, 37] + .022*face[:, 43:45].mean(1))


class SpeechCoupling:
    """Responses at 30 Hz. Prediction, recruitment and release are distinct steps."""
    def __init__(self):
        self.travel = np.zeros(5, dtype='f')
        self.rest = None
        self.lid = 0.
        self.cover = 0.
        self.rest_upper = 0.
        self.previous = None
        self.previous_free = 0.

    def _cover_teeth(self, face, movement, coverage, free, rounding, gap):
        # A lowered upper margin can cover incisors while a vowel is still
        # open. Ease the jaw down under the lips, leaving the pursing muscles
        # and the phoneme's contact phase to the articulator.
        up = .70*movement[:, 0] + .30*movement[:, 4]
        # Center the learned trajectory on the ongoing utterance. Otherwise
        # a small speaker offset can leave one voice permanently tucked.
        relative = np.empty_like(up)
        for i, value in enumerate(up):
            self.rest_upper += .085*(value-self.rest_upper)
            relative[i] = value - self.rest_upper
        lowering = 1. - smoothstep((relative+.004)/.009)
        exposure = portrait_exposure(face)
        exposed = smoothstep((exposure-.010)/.014)
        # Only recruit a deep cover when the acoustic model agrees. On
        # ambiguous phonemes retain part of the original tooth band.
        confidence = smoothstep((coverage-.74)/.16)
        target = exposed * (.43 + .45*confidence) * lowering * free
        smile = face[:, 43:45].max(1)
        neutral = 1. - .65*smoothstep((smile-.34)/.32)
        unrounded = 1. - smoothstep((rounding-.30)/.30)
        room = free * neutral * unrounded * smoothstep((gap-.012)/.060)
        cover = np.empty_like(gap)
        for i, level in enumerate(target):
            self.cover += .62*(level-self.cover)
            cover[i] = self.cover * room[i]

        # Split the correction across the two margins. Less lift also
        # reduces the secondary boost applied by the UE facial rig.
        jaw = face[:, 24]
        close = face[:, 26]
        travel = cover * (1. - smoothstep((jaw-.24)/.20))
        # Limit the dose using the estimated decrease of aperture and
        # exposure per unit of travel. Close and jaw interact nonlinearly.
        advance = .265
        compression = .49*(1.-close)
        area_cost = ((.035-.032*close)*advance + (.048-.032*jaw)*compression
                     + .028*.86*face[:, 47:49].mean(1) + .026*.73*face[:, 42])
        reserve = (.52 - .32*confidence) * exposure
        travel = np.minimum(travel, np.maximum(0., exposure-reserve)/np.maximum(.01, area_cost))
        gap_cost = ((.124+.121*(jaw+advance))*compression - (.208-.121*close)*advance
                    + .047*.86*face[:, 47:49].mean(1) + .032*.73*face[:, 42])
        travel = np.minimum(travel, np.maximum(0., portrait_aperture(face)-.035)/np.maximum(.01, gap_cost))
        face[:, 47:49] *= 1. - .86*travel[:, None]
        # Broad lift only when the margin rises, or a wide opening has
        # already hidden most of the upper incisors.
        peak = smoothstep((relative+.0005)/.009)
        reveal = smoothstep((jaw-.27)/.25) * (1. - smoothstep((exposure-.006)/.015))
        rim = face[:, 42]
        rim *= 1. - .73*travel
        rim += np.minimum(.17*peak + .115*reveal, np.maximum(0., .23-rim)) * room
        jaw += advance*travel
        close += compression*travel
        # Dampen short reversals after the incisor prediction. Keep actual
        # contacts and rounded targets exact, including at packet boundaries.
        slots = [24, 26, 33, 34, 41, 42, 47, 48]
        values = face[:, slots]
        available = free * unrounded
        damping = .14 * available * (1. - smoothstep((jaw-.42)/.18))
        for i, current in enumerate(values):
            if self.previous is not None:
                # Do not carry a tucked lip into the first free vowel frame.
                current += damping[i]*self.previous_free*(self.previous-current)
            self.previous = current.copy()
            self.previous_free = available[i]
        face[:, slots] = values

    def apply(self, face, travel, affect, activity, contact, rounding, *, coverage=None):
        # Track actual brow elevation relative to the actor's ongoing posture.
        # A short response to a change leaves sustained brow shape to emotion.
        brow = .4*face[:, 2] + .6*face[:, 3:5].mean(1)
        lids = np.empty_like(brow)
        movement = np.empty_like(travel)
        for i, value in enumerate(brow):
            if self.rest is None:
                self.rest = value
            self.rest += .06*(value - self.rest)
            error = value - self.rest
            self.lid += (.48 if error > self.lid else .24)*(error - self.lid)
            lids[i] = self.lid
            self.travel += .66*(travel[i] - self.travel)
            movement[i] = self.travel

        upper, lower, corner, width, outer = movement.T
        gap = portrait_aperture(face)
        corner_room = smoothstep((face[:, 24]-face[:, 26] + .01)/.10)
        open_room = smoothstep((gap-.012)/.065) if coverage is not None else corner_room
        pressure = np.maximum(contact, face[:, 35:37].max(1))
        free = activity * (1. - smoothstep((pressure-.035)/.24))
        spread = 1. - smoothstep((rounding-.10)/.35)
        room = free * open_room * spread

        # Position relative to the base of the nose is measured in eye
        # distances. Convert back to bounded increments on this portrait.
        # The broad rim tracks the outer lip. The two sides retain their bias.
        rise = np.clip(23.*upper + 7.*outer, -.18, .27) * room
        fall = np.clip(9.*lower, -.115, .145) * room
        # The separate rim control should not sum to an excessive aperture.
        rim = np.clip(11.*outer, -.05, .095) * room
        total = rise + fall + rim
        budget = np.maximum(.10, .38 - .52*np.maximum(0., face[:, 24]-.18))
        scale = np.minimum(1., budget / np.maximum(.01, total))
        shift_pair(face, 47, np.minimum(rise*scale, np.maximum(0., .75-face[:, 47:49].max(1))))
        shift_pair(face, 33, fall*scale)
        face[:, 42] += np.clip(rim*scale, -face[:, 42], np.maximum(0., .21-face[:, 42]))

        if coverage is not None:
            support = smoothstep(coverage/.36)
            self._cover_teeth(face, movement, coverage, free*support, rounding, gap)

        # A speaking corner can retract without recruiting a social smile.
        # Never pull a sealed lip sideways or override a negative appraisal.
        opposing = affect[:, [2, 4, 5, 6]].max(1)
        corner_motion = np.clip(8.*corner + 2.*width, -.105, .105) * (free * corner_room * spread)
        available = np.clip(5.*face[:, 43:45].mean(1), 0., 1.) * (1.-opposing)
        lift = corner_motion * available
        shift_pair(face, 43, lift)
        shift_pair(face, 6, .43*lift)
        # Let eyelid opening follow the changing brow, with a slower release.
        # Keep the blink and ocular direction entirely with the eye subsystem.
        blink = np.clip(face[:, 8:10].max(1), 0., 1.)
        # In a marked appraisal the intent already sets lid tension. In
        # particular a questioning brow on a trusting face is not alarm.
        free_lid = 1. - smoothstep(affect[:, :8].max(1)/.24)
        attention = (1.-blink)*free_lid*(1.-face[:, 18:20].max(1))
        change = np.clip(1.42*lids, -.065, .15) * attention * activity
        shift_pair(face, 20, change)
        shift_pair(face, 18, .16*lift - .35*change)
