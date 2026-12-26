"""Temporal facial cues for an already resolved speaking intent (30 Hz)."""
import json
from functools import lru_cache

import numpy as np

from runtime.features import AUDIO_DIM
from runtime.phonetics import CENTER_POS, OFFSETS
from runtime.rig import FACE, ROOT
from runtime.turn_face import PauseFace, mouth_rest_posture, release_mouth


def _pair(name):
    return [FACE.index(name + side) for side in ('Left', 'Right')]


_SMILE, _CHEEK, _BLINK = map(_pair, ('mouthSmile', 'cheekSquint', 'eyeBlink'))
_CUES = ([FACE.index('browInnerUp')], _pair('browOuterUp'), _pair('browDown'),
         _pair('eyeWide'), _pair('eyeSquint'), _pair('noseSneer'), _pair('mouthFrown'), _CHEEK)
# Half-prominence durations in seconds from the speaking participants in the Seamless
# training split. The nose lacks a recorded channel and keeps its original time constants.
# The last channel controls release of a conflicting bilateral smile.
_HALF_RISE = np.array([.182, .241, .259, .276, .130, .16 * np.log(2), .113, .337, .197])
_HALF_FALL = np.array([.276, .377, .349, .200, .134, .33 * np.log(2), .098, .281, .179])
_RISE = 1. - np.exp2(-1. / (30 * _HALF_RISE))
_FALL = 1. - np.exp2(-1. / (30 * _HALF_FALL))
_PREPARED_LEVEL = .65


@lru_cache(maxsize=1)
def _brow_responses():
    asset = json.loads((ROOT/'assets/speaking-brow-coordination.json').read_text(encoding='utf8'))
    if asset['channels'] != ['browInnerUp', 'browOuterUp', 'browDown']:
        raise ValueError('Unexpected speaking brow control order')
    return np.array([asset['signed_excursion'][name] for name in ('fear', 'surprise')])

# Upper lip lift, lower lip descent, lateral tension and additional jaw excursion.
# These are actuator limits for voiced, unrounded speech, calibrated on the rendered rig.
# Trust and anticipation have no matched capture category for an extra oral adjustment.
_ORAL_DISPLAY = np.array([
    [.38, .46, .12, 0.],   # joy
    [0., 0., 0., 0.],      # trust
    [.42, .54, .30, 0.],   # fear
    [.28, .44, .04, 0.],   # surprise
    [.14, .18, .06, 0.],   # sadness
    [.67, .19, .06, 0.],   # disgust
    [.38, .54, .10, .09],  # anger
    [0., 0., 0., 0.],      # anticipation
])


class SpeakingExpression:
    """Supply missing cues, retain asymmetry, and let the oral driver own consonants."""
    def __init__(self, affect, *, prepared=False):
        self.curve = None
        self.recruitment = np.zeros(len(_RISE))
        self.oral_level = np.zeros(4)
        self.corner_tension = 0.
        self.brow_adaptation = 0.
        self.brow_level = np.zeros(3)
        self.pause = PauseFace()
        self.set_affect(affect)
        if prepared:
            self.recruitment = _PREPARED_LEVEL * self.targets
            self.brow_level = _PREPARED_LEVEL * self.brow_target
            self.corner_tension = _PREPARED_LEVEL * self.corner_target

    def set_affect(self, affect):
        joy, trust, fear, surprise, sad, disgust, anger, anticipation = affect[:8]
        restraint, conflict = affect[11], affect[13]
        self.warmth = max(joy, .32 * trust)
        opposition = max(0., max(disgust, anger, fear, sad) - joy) * (1. - conflict)
        cues = np.asarray([
            max(.54 * surprise, .38 * fear, .48 * sad),
            max(.50 * surprise, .22 * fear, .13 * anticipation),
            max(.60 * anger, .22 * sad, .18 * fear, .48 * disgust),
            max(.67 * surprise, .63 * fear),
            max(.33 * anger, .21 * anticipation, .45 * disgust, .10 * trust),
            .67 * disgust,
            .51 * sad,
            .50 * disgust,
        ]) * (1. - .55 * restraint)
        self.targets = np.append(cues, opposition ** 2)
        primary = np.asarray(affect[:8]).clip(0., 1.)
        self.corner_allowance = .10 * primary[2] / max(1., primary.sum())
        self.mouth_rest = mouth_rest_posture(affect)
        self.brow_target = (primary[2:4] @ _brow_responses() / max(1., primary.sum())
                            * (1. - .65 * restraint) * (1. - .45 * conflict))
        self.oral_target = (primary @ _ORAL_DISPLAY / max(1., primary.sum())
                            * (1. - .75 * restraint) * (1. - .45 * conflict))
        # AU20 can retract the corners with a narrow jaw or during a pause.
        self.corner_target = primary[2] / max(1., primary.sum()) * (1. - .75 * restraint) * (1. - .45 * conflict)

    def oral_display(self, activity):
        """Carry muscle recruitment through audio packets and changes of intent."""
        levels = np.empty((len(activity), 4))
        tension = np.empty(len(activity))
        for i, voiced in enumerate(activity):
            if self.curve is not None:
                self.set_affect(self.curve[i])
            # The vowel gesture supplies the fast opening and closing movement.
            self.oral_level += (self.oral_target - self.oral_level) * np.where(
                self.oral_target > self.oral_level, .18, .12)
            levels[i] = self.oral_level
            target = self.corner_target * (.38 + .62 * voiced)
            self.corner_tension += (target - self.corner_tension) * (.27 if target > self.corner_tension else .11)
            tension[i] = self.corner_tension
        return levels.T, tension

    def anticipate(self, incoming):
        """Combine the actual upcoming asymmetry with the resolved, partially recruited intent."""
        face = np.asarray(incoming).reshape(1, -1).copy()
        self._compose(face, (_PREPARED_LEVEL * self.targets)[None])
        return face[0]

    def silent_response(self, affect, *, preparing=False):
        """The same portrait calibration while hearing a cue or formulating an answer."""
        from runtime.speaking_intent import affect_arousal
        from runtime.speaking_smile import SpeakingSmile

        face = self.anticipate(np.zeros(len(FACE)))
        SpeakingSmile.prepare_listener(face, self.warmth, affect_arousal(affect), affect[11],
                                       recruitment=_PREPARED_LEVEL if preparing else .5)
        return face

    def apply(self, face, windows, corner_room=None, release_room=None):
        audio = windows.reshape(-1, len(OFFSETS), AUDIO_DIM)
        sound = audio[:, CENTER_POS, 64]
        levels = np.empty((len(face), len(self.targets)))
        brow_levels = np.empty((len(face), 3))
        allowances = np.empty(len(face))
        postures = np.empty((len(face), len(self.mouth_rest)))
        for i, energy in enumerate(sound):
            if self.curve is not None:
                self.set_affect(self.curve[i])
            allowances[i] = self.corner_allowance
            postures[i] = self.mouth_rest
            drive = .25 + .75 * float(np.clip((energy + .9) / 1.65, 0., 1.))
            delta = self.targets * drive - self.recruitment
            self.recruitment += delta * np.where(delta > 0., _RISE, _FALL)
            levels[i] = self.recruitment
            # Inner and outer brow height adapt during sustained speech. The
            # medial contraction can persist after the initial lift subsides.
            activity = float(np.clip((energy + .75) / .85, 0., 1.))
            self.brow_adaptation += (activity - self.brow_adaptation) * (
                .081 if activity > self.brow_adaptation else .031)
            brow_goal = drive * self.brow_target
            brow_goal[:2] *= 1. - .72 * self.brow_adaptation
            brow_delta = brow_goal - self.brow_level
            engaging = brow_delta * self.brow_target > 0.
            self.brow_level += brow_delta * np.where(engaging, _RISE[:3], _FALL[:3])
            brow_levels[i] = self.brow_level
        self._compose(face, levels, allowances)
        # Move the bilateral component only. The actor's left-right difference
        # and the remaining travel at each side constrain the shared adjustment.
        for slots, amount in zip(_CUES[:3], brow_levels.T):
            base = face[:, slots]
            shift = np.maximum(amount, 0.) * (1. - base.max(axis=1)) + np.minimum(amount, 0.) * base.min(axis=1)
            face[:, slots] = base + shift[:, None]
        active = np.max(audio[:, CENTER_POS-1:CENTER_POS+2, 64], axis=1) > -.80
        if release_room is not None:
            # Fade the pause gesture ahead of the next audible phone on the
            # same four-frame acoustic lookahead used by the tongue and lips.
            future = audio[:, CENTER_POS:, 64] > -.80
            distance = np.where(future.any(axis=1), future.argmax(axis=1), future.shape[1]-1)
            release_room = release_room * (distance / (future.shape[1]-1))
        quiet = self.pause.apply(face, active, corner_room, release_room)
        if release_room is not None and np.any(quiet):
            release_mouth(face, face, postures, quiet, room=release_room)

    def _compose(self, face, levels, allowances=None):
        if allowances is None:
            allowances = self.corner_allowance
        if np.any(levels[:, -1]):
            # Release shared smile tension before recruiting any independent cheek lift.
            removal = np.minimum(1., 1.9 * np.sqrt(levels[:, -1]))
            for slots, weight, allowance in ((_SMILE, 1., allowances), (_CHEEK, .67, 0.)):
                base = face[:, slots]
                shared = np.maximum(0., base.min(axis=1) - allowance)
                face[:, slots] = base - (weight * removal * shared)[:, None]

        for slots, desired in zip(_CUES, levels.T):
            if not np.any(desired):
                continue
            base = face[:, slots]
            mean = base.mean(axis=1)
            if slots == _CUES[3]:
                desired = desired * (1. - face[:, _BLINK].max(axis=1))
            # Only fill the missing excursion; keep the learned motion in both sides.
            missing = np.maximum(0., desired - mean) / np.maximum(1.e-5, 1. - mean)
            face[:, slots] = base + (1. - base) * missing[:, None]

