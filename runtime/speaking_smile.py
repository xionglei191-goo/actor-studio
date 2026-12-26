"""Phrase-conditioned recruitment of the cheek, mouth corner and orbital region at 30 Hz."""
import json
from functools import lru_cache

import numpy as np

from runtime.features import AUDIO_DIM, FPS
from runtime.phonetics import CENTER_POS, OFFSETS
from runtime.rig import FACE, ROOT
from runtime.smile_prosody import SmileProsody


_SMILE = [FACE.index('mouthSmile' + s) for s in ('Left', 'Right')]
_CHEEK = [FACE.index('cheekSquint' + s) for s in ('Left', 'Right')]
_LID = [FACE.index('eyeSquint' + s) for s in ('Left', 'Right')]
_BLINK = [FACE.index('eyeBlink' + s) for s in ('Left', 'Right')]
_SLOTS = [_SMILE, _CHEEK, _LID]


def _joy_weight(warmth):
    # The standalone trust cue reaches .32. Stronger warmth recruits the
    # correction learned from speakers labelled happy.
    return np.clip((warmth - .32) / .58, 0., 1.)


@lru_cache(maxsize=1)
def population_curves():
    asset = json.loads((ROOT/'assets/speaking-smile.json').read_text(encoding='utf8'))
    if asset['fps'] != FPS or asset['channels'] != ['LipCornerPuller', 'CheekRaiser', 'LidTightener']:
        raise ValueError('Unexpected speaking-smile control layout')
    models = asset['templates']
    return (np.array([m['amplitude'] for m in models]),
            np.array([[m['rise_s'], m['release_s']] for m in models]),
            np.array([m['shape'] for m in models]))


class SpeakingSmile:
    def __init__(self):
        self.silent = FPS
        self.first = True
        self.clause = -1
        self.pitch = None
        self.energy = None
        self.native = None
        self.previous_warmth = 0.
        self.armed = True
        self.shape = None
        self.age = 0.
        self.duration = np.ones(2)
        self.envelope = np.zeros(3)
        self.clause_valences = ()
        self.delay_opening = False
        self.follow_local_affect = False
        self.prosody = SmileProsody()

    def set_clause_valences(self, values, *, follow_local_affect=False):
        """Local text evidence has no conversation history baked into each clause."""
        self.follow_local_affect = follow_local_affect
        self.clause_valences = tuple(float(v) for v in values)
        if len(self.clause_valences) > 1:
            first = self.clause_valences[0]
            self.delay_opening = max(self.clause_valences[1:]) > max(.10, first+.09)
        else:
            self.delay_opening = False

    def _recruit(self, valence, arousal, restraint, emphasis):
        levels, times, shapes = population_curves()
        # Choose continuous excursion and timing. More restraint primarily limits
        # the visible mouth displacement. The orbital region keeps its own motion.
        drive = min(1., max(0., (valence-.10)/.76) * (.83+.17*arousal))
        effort = drive * (.72+.28*min(1., emphasis)) * (1.-.44*restraint)
        excursion = min(levels[-1], .12+.50*effort)
        hi = int(np.clip(np.searchsorted(levels, excursion), 1, len(levels)-1))
        mix = (excursion-levels[hi-1])/(levels[hi]-levels[hi-1])
        mix = min(1., max(0., mix))
        self.duration = times[hi-1]*(1.-mix) + times[hi]*mix
        curve = shapes[hi-1]*(1.-mix) + shapes[hi]*mix
        amplitude = 1.02*effort
        if not self.clause_valences:
            # Without an authored clause accent the first voiced frame supplies
            # little evidence for a large excursion. A clear accent keeps its range.
            salience = min(1., max(0., (emphasis - .54) / .80))
            attenuation = (.36 if self.first else .15) * (1. - salience)
            amplitude *= 1. - _joy_weight(valence) * attenuation
        self.shape = curve * [amplitude*(1.-.64*restraint), amplitude, .58*amplitude]
        self.age = 0.

    @classmethod
    def prepare_listener(cls, face, warmth, arousal, restraint, *, recruitment=.5):
        """Partial recruitment for an explicitly directed, non-speaking response."""
        if warmth <= .10:
            return
        smile = cls()
        smile._recruit(warmth, arousal, restraint, .54)
        # Preserve coordination at one point on the measured trajectory.
        apex = smile.shape[np.argmax(smile.shape[:, 0])]
        for slots, amount in zip(_SLOTS, apex, strict=True):
            face[slots] = np.maximum(face[slots], min(.25, recruitment * amount))

    def apply(self, face, windows, valence, arousal, restraint, clauses, corner_room):
        windows = np.asarray(windows).reshape(-1, len(OFFSETS), AUDIO_DIM)
        warmth_track, energy_track, hold_track = (np.broadcast_to(v, (len(face),))
                                                   for v in (valence, arousal, restraint))
        for i, row in enumerate(face):
            now = windows[i, CENTER_POS]
            voiced = now[66] > .32 and now[64] > -.76
            native = float(row[_SMILE].mean())
            if self.native is None:
                self.native = native
            surge = native - self.native
            self.native += .043*surge
            clause = int(clauses[i])
            if clause < 0:
                clause = self.clause
            local = self.clause_valences[max(0, clause)] if self.clause_valences else 0.
            warmth = float(warmth_track[i])
            if self.follow_local_affect:
                shift = 1.7*max(0., local-.06) - 1.4*max(0., -.06-local)
                warmth += min(.36, max(-.36, shift))
            if voiced:
                energy, pitch = float(now[64]), float(now[65])
                if self.pitch is None:
                    self.energy, self.pitch = energy, pitch
                accent = max(0., energy-self.energy) + .65*min(.9, abs(pitch-self.pitch))
                changed = clause >= 0 and clause != self.clause
                opening = self.first and not self.delay_opening
                warm_turn = warmth > .18 and self.previous_warmth <= .18 and not self.first
                acoustic_rise = self.armed and accent > .62 and surge > .09
                if self.clause_valences:
                    previous = self.clause_valences[max(0, self.clause)]
                    new_meaning = changed and local > .09 and local > previous+.075
                    evidence = opening or warm_turn or new_meaning or (local > .14 and acoustic_rise)
                else:
                    fresh_phrase = self.silent >= 8 and (accent > .32 or surge > .035)
                    evidence = opening or warm_turn or fresh_phrase or acoustic_rise
                if self.shape is None and warmth > .18 and evidence:
                    self._recruit(warmth, energy_track[i], hold_track[i], .54+accent+max(0., 2*surge))
                    self.armed = False
                elif accent < .18 and surge < .026:
                    self.armed = True
                self.energy += .055*(energy-self.energy)
                self.pitch += .045*(pitch-self.pitch)
                self.first, self.silent, self.clause = False, 0, clause
                self.previous_warmth = warmth
            else:
                self.silent += 1
                if self.silent >= FPS:
                    self.pitch = None

            target = np.zeros(3)
            if self.shape is not None:
                rise, fall = self.duration
                phase = self.age/rise if self.age < rise else 1.+(self.age-rise)/fall
                if phase < 2. and warmth > .10:
                    index = phase*(len(self.shape)-1)/2
                    low = int(index)
                    target = self.shape[low] + (index-low)*(self.shape[low+1]-self.shape[low])
                    self.age += 1./FPS
                else:
                    self.shape = None
            # Two frames of tissue response also carry a change of L0 across an
            # interrupted gesture; no reset when an acoustic packet ends.
            self.envelope += .55*(target-self.envelope)
            positive, cheek, lid = self.envelope
            # Retain unilateral native motion. The common speech-related stretch
            # at the corners gets less weight when the cheek is at rest.
            corners = row[_SMILE]
            common = min(corners) * (.57 * (1.-min(1., 2.2*float(row[_CHEEK].mean()))))
            row[_SMILE] = np.maximum(0., corners-common)
            for slots, amount in zip(_SLOTS, (positive*corner_room[i], cheek, lid)):
                base = row[slots]
                row[slots] = np.clip(base + (1.-base if amount >= 0. else base)*amount, 0., 1.)

        prosody = self.prosody.response(windows[:, CENTER_POS])
        joy = _joy_weight(warmth_track) * (1. - .64 * hold_track)
        if not np.any(joy) or self.clause_valences or not len(face):
            return
        delta = joy * prosody
        for slots, amount in ((_SMILE, delta * corner_room), (_CHEEK, .44 * delta)):
            base = face[:, slots]
            # Shift the bilateral component while preserving asymmetry at both limits.
            shift = np.clip(amount, -base.min(axis=1), 1. - base.max(axis=1))
            face[:, slots] = base + shift[:, None]
        # A blink on one side only masks the speech correction on that side.
        lid_shift = .19 * delta[:, None] * (1. - face[:, _BLINK])
        face[:, _LID] = np.clip(face[:, _LID] + lid_shift, 0., 1.)
