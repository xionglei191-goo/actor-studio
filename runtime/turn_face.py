"""Continuity of the visible expression when the speaker opens, pauses or yields a turn."""
import json
from functools import lru_cache

import numpy as np

from runtime.rig import FACE, ROOT
from runtime.v9_performance import affect_vector_from_plan


_ACTIONS = ('InnerBrowRaiser', 'OuterBrowRaiser', 'BrowLowerer', 'UpperLidRaiser', 'CheekRaiser',
            'LidTightener', 'LipCornerPuller', 'LipCornerDepressor')
_REGIONS = ('browInnerUp', 'browOuterUp', 'browDown', 'eyeWide', 'cheekSquint',
            'eyeSquint', 'mouthSmile', 'mouthFrown', 'noseSneer')
_GROUPS = [[FACE.index(name)] if name in FACE else [FACE.index(name+s) for s in ('Left', 'Right')]
           for name in _REGIONS]
SLOTS = np.concatenate(_GROUPS)
# The corpus has no nose channel. Its time course follows the adjacent cheek.
_SOURCE = np.repeat([0, 1, 2, 3, 4, 5, 6, 7, 4], [len(slots) for slots in _GROUPS])
_CORNERS = (_SOURCE == 6) | (_SOURCE == 7)
_WIDE = _SOURCE == 3
_BLINK = [FACE.index('eyeBlinkLeft'), FACE.index('eyeBlinkRight')]
_ROUND = [FACE.index('mouthPucker'), FACE.index('mouthFunnel')]


def ease(ratio):
    u = float(np.clip(ratio, 0., 1.))
    return u*u*(3.-2.*u)


@lru_cache(maxsize=1)
def _curves():
    data = json.loads((ROOT/'assets/speaking-transitions.json').read_text(encoding='utf8'))
    if tuple(data['channels']) != _ACTIONS:
        raise ValueError('Unexpected speaking transition channels')
    times = np.r_[0., np.array(data['offset_frames']) / data['fps']]
    curves = {phase: np.vstack((np.ones(len(_ACTIONS)), values))[:, _SOURCE]
              for phase, values in data['retention'].items()}
    return times, curves


def retention(phase, seconds):
    times, curves = _curves()
    values = curves[phase]
    if seconds >= times[-1]:
        return values[-1] * np.exp(-(seconds-times[-1])/.55)
    i = max(1, int(np.searchsorted(times, seconds)))
    amount = np.clip((seconds-times[i-1])/(times[i]-times[i-1]), 0., 1.)
    return values[i-1] + amount*(values[i]-values[i-1])


def release_after_voice(age, times):
    # Beyond the last sample the same exponential tail applies, irrespective of age.
    age = float(np.clip(age, 0., _curves()[0][-1]))
    initial = retention('after', age)
    return np.stack([retention('after', age+t)/initial for t in times])


# The last phoneme releases quickly. A residual open or laterally tense mouth
# remains visible in the matched fear/surprise speech recordings after offset.
_RELEASE_MOUTH = [FACE.index(k) for k in ('jawOpen', 'mouthLowerDownLeft', 'mouthLowerDownRight',
                  'mouthUpperUpLeft', 'mouthUpperUpRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthPucker')]
_EYE_WIDE = [FACE.index('eyeWide'+side) for side in ('Left', 'Right')]
_BROWS = np.concatenate(_GROUPS[:3])
_MOUTH_LIFETIMES = np.array([.52, .48, .48, .48, .48, .25, .25, .55])
ORAL_DYNAMIC_CHANNELS = [FACE.index(k) for k in (
    'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', 'mouthFunnel',
    'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPucker', 'mouthPressLeft', 'mouthPressRight',
    'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper',
    'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight')]


def mouth_rest_posture(affect):
    affect = affect_vector_from_plan(None, affect=affect)
    primary = affect[:8]
    fear, surprise = primary[2:4] / max(1., primary.sum())
    # Neutral-relative inner-lip opening was calibrated at 200 ms after the
    # final voice on the native rig, using two phrases separate from evaluation.
    jaw = .525 * fear + .51 * surprise
    lower = .20 * fear + .14 * surprise
    upper = .12 * fear + .08 * surprise
    strength = (1. - .75 * affect[11]) * (1. - .45 * affect[13])
    return strength * np.array([jaw, lower, lower, upper, upper, .34*fear, .34*fear, .14*surprise])


def _mouth_envelope(age):
    return -np.expm1(-age/.12) * np.exp(-age/_MOUTH_LIFETIMES)


def release_mouth(face, visible, posture, ages, *, room=1., carried_age=0.):
    if not np.any(posture):
        return
    visible = np.atleast_2d(visible)
    lid = visible[:,_EYE_WIDE].mean(axis=1) / .20
    brow = abs(visible[:,_BROWS]).max(axis=1) / .30
    engagement = np.clip(np.maximum(lid, brow), 0., 1.) * room
    age = np.asarray(ages)[:,None]
    blend = _mouth_envelope(age)
    if carried_age > 0.:
        # The last speech frame already contains this much of the response.
        # The turn handoff carries its oral channels with a 120 ms decay.
        blend -= np.exp(-(age-carried_age)/.12) * _mouth_envelope(carried_age)
    face[:, _RELEASE_MOUTH] += np.minimum(1. - face[:, _RELEASE_MOUTH], engagement[:,None] * posture * blend)


class PauseFace:
    def __init__(self):
        self.anchor = None
        self.quiet = 0.
        self.resume = 0.
        self.last = None
        self.residue = None
        self.last_voiced_mouth = None

    def apply(self, face, active, corner_room=None, phone_room=None):
        voiced_pause = np.zeros(len(face))
        for i, row in enumerate(face):
            raw = row[SLOTS].copy()
            if active[i]:
                if phone_room is not None:
                    self.last_voiced_mouth = row[ORAL_DYNAMIC_CHANNELS].copy()
                if self.quiet >= .10 and self.last is not None:
                    self.resume = 1.
                    self.residue = self.last - raw
                self.quiet = 0.
                if self.anchor is None:
                    self.anchor = raw.copy()
                else:
                    self.anchor += .45 * (raw-self.anchor)
                if self.resume > 0.:
                    addition = self.resume * self.residue
                    self.resume = max(0., self.resume - 1./4)
                else:
                    self.last = raw
                    continue
            else:
                self.quiet += 1./30
                self.resume = 0.
                if self.anchor is None:
                    self.last = raw
                    continue
                voiced_pause[i] = self.quiet
                if phone_room is not None and self.last_voiced_mouth is not None:
                    # A silent PCM block can still elicit a vowel from the motion model.
                    # Relax the last audible phone on the same clock as the turn handoff.
                    target = self.last_voiced_mouth * np.exp(-self.quiet/.12)
                    oral = row[ORAL_DYNAMIC_CHANNELS]
                    row[ORAL_DYNAMIC_CHANNELS] = oral + phone_room[i] * (target-oral)
                floor = self.anchor * retention('pause', self.quiet)
                addition = ease((self.quiet-.045)/.09) * np.maximum(0., floor-raw)
            # The mouth driver reserves the lip corners for an approaching closed or rounded phone.
            if corner_room is not None:
                addition[_CORNERS] *= ease((corner_room[i]-.75)/.20)
            addition[_WIDE] *= 1. - row[_BLINK]
            row[SLOTS] = np.clip(raw+addition, 0., 1.)
            self.last = row[SLOTS].copy()
        return voiced_pause


class TurnOnset:
    """Let a resolved reply show through before the audio clock arms articulation."""
    def __init__(self, origin, expression, *, response=None, attack=1.):
        self.origin = np.asarray(origin)[SLOTS].copy()
        self.expression = expression
        self.sum = np.zeros(len(FACE))
        self.observed_s = 0.
        self.target = None
        self.lead = None
        self.last = self.origin.copy()
        self.reaction = None
        self.elapsed = 0.
        if response is not None and max(response[:8]) >= .28:
            # Never anticipate an actual phoneme, gaze change or lid opening.
            self.reaction = expression.silent_response(response, preparing=True)[SLOTS]
            self.reaction[_WIDE] = 0.
            self.rise = np.where(_CORNERS, .46, .31) * attack

    def observe(self, track, fps):
        # Read at most the first quarter-second; a later audio packet cannot move an armed target.
        if self.lead is not None or self.observed_s >= .25-1.e-8:
            return
        for row in track:
            dt = min(.25-self.observed_s, 1./fps)
            if dt <= 1.e-8:
                break
            self.sum += dt*row[:len(FACE)]
            self.observed_s += dt
        if self.observed_s:
            self.target = self.expression.anticipate(self.sum/self.observed_s)[SLOTS]

    def prepare(self, face, seconds_left, duration, dt):
        base = self.origin
        if self.reaction is not None:
            self.elapsed += dt
            # Start from the intended response, not a prediction of the first audio
            # packet. Let it subside if synthesis stalls. No retrigger on packet arrival.
            u = np.minimum(1., self.elapsed / self.rise)
            envelope = u*u*(3.-2.*u) * (1. - ease((self.elapsed - .85) / 2.2))
            base = np.maximum(base, envelope * self.reaction)
        if self.target is None or not np.isfinite(seconds_left):
            if self.reaction is None:
                return
            desired = base
        else:
            if self.lead is None:
                self.lead = max(1./60, min(duration, seconds_left))
            progress = ease(1. - seconds_left/self.lead)
            amount = progress * retention('before', max(0., seconds_left))
            desired = base + (self.target-base)*amount
        # A late packet or skipped display tick must not turn a gain into a one-frame pose switch.
        self.last += np.clip(desired-self.last, -4.5*dt, 4.5*dt)
        face[SLOTS] = self.last

    def handoff(self, face, elapsed, bilabial=0.):
        if elapsed < .24:
            alpha = ease(elapsed/.24)
            correction = (1.-alpha)*(self.last-face[SLOTS])
            # The first phone can already have a seal or projected lips.
            correction[_CORNERS] *= 1.-ease(max(bilabial, max(face[_ROUND]))/.45)
            correction[_WIDE] *= 1.-face[_BLINK]
            face[SLOTS] += correction

