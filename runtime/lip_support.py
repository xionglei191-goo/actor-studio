"""Lower vermilion support relative to the mandible, after expression and release."""
from functools import lru_cache

import numpy as np

from runtime.mandarin_kinematics import acoustic_evidence
from runtime.rig import FACE, ROOT
from runtime.visible_speech import LandmarkReadout, portrait_aperture, shift_pair, smoothstep

CHANNELS = ("lower_above_jaw", "support_travel")
_JAW = FACE.index("jawOpen")
_CLOSE = FACE.index("mouthClose")
_CHIN = FACE.index("mouthShrugLower")
_DOWN = FACE.index("mouthLowerDownLeft")
_PRESS = FACE.index("mouthPressLeft")
_ROLL = FACE.index("mouthRollLower")
_FUNNEL = FACE.index("mouthFunnel")
_PUCKER = FACE.index("mouthPucker")
_SMILE = FACE.index("mouthSmileLeft")


@lru_cache(maxsize=1)
def support_model():
    with np.load(ROOT / "assets/lip-support.npz", allow_pickle=False) as data:
        return LandmarkReadout(data, names=CHANNELS)


def predict_support(windows):
    return support_model().predict(acoustic_evidence(windows))


class LowerLipSupport:
    """One tissue response per utterance and output clock. No new audio lookahead."""

    def __init__(self, samples):
        if samples not in (1, 2):
            raise ValueError("Lower lip support requires a 30 or 60 Hz track")
        self.samples = samples
        self.rate = 1. - .33 ** (1. / samples)
        self.offset = 0.
        self.position = 0.
        self.retention = .70 ** (1. / samples)
        self.travel = 0.
        self.previous_blocked = False

    def apply(self, face, rows, preview=None):
        n = len(face)
        if not n:
            return

        def expand(key):
            return np.repeat(rows[key], self.samples)

        if rows["lip_support"].shape != (n // self.samples, 2) or n % self.samples:
            raise ValueError("Lower lip targets must match every analysis interval")
        level, velocity = rows["lip_support"].T
        # The speed target spans two analysis intervals.
        desired = np.repeat(level, self.samples)
        velocity = np.repeat(velocity, self.samples)

        jaw, chin = face[:, _JAW], face[:, _CHIN]
        depress = face[:, _DOWN:_DOWN+2].mean(axis=1)
        smile = face[:, _SMILE:_SMILE+2].mean(axis=1)
        funnel, pucker = face[:, _FUNNEL], face[:, _PUCKER]
        pressure = np.maximum.reduce((expand("seal"), expand("bilabial_stiffness"),
                                      face[:, _PRESS:_PRESS+2].max(axis=1)))
        dental = np.maximum(expand("labiodental_stiffness"), face[:, _ROLL])
        aperture = portrait_aperture(face)
        free = smoothstep((expand("speech_gate") - .04) / .45)
        free *= 1. - smoothstep((pressure - .12) / .20)
        free *= 1. - smoothstep((dental - .08) / .26)
        free *= 1. - smoothstep((face[:, _CLOSE] - .22) / .15)
        free *= smoothstep((jaw - .04) / .07) * smoothstep((aperture - .027) / .028)

        # Both directions must be able to reach zero by the next seal,
        # fricative or silence. Use only unmodified 30 Hz columns for this
        # preview so a packet split cannot change its trajectory.
        def future(key):
            pad = np.zeros(2, dtype=np.float32)
            if preview:
                prefix = preview[key][:2]
                pad[:len(prefix)] = prefix
            return np.concatenate((rows[key], pad))

        limit = smoothstep((future("speech_gate") - .04) / .45)
        limit *= 1. - smoothstep((np.maximum(future("seal"), future("bilabial_stiffness")) - .12) / .20)
        limit *= 1. - smoothstep((future("labiodental_stiffness") - .08) / .26)
        # Do not send a new lip gesture into a single free interval
        # between contacts. Rig smoothing would carry it into the next seal.
        count = len(level)
        blocked = limit <= 0.
        before = np.r_[self.previous_blocked, blocked[:count-1]]
        isolated = before & blocked[1:count+1]
        free[np.repeat(isolated, self.samples)] = 0.
        self.previous_blocked = bool(blocked[count-1])

        # Approximate the support already supplied by the final pose in mm.
        # Rounded coefficients from the portrait lip centre relative to the
        # lower dental arch. A higher chin and a released depressor both lift it.
        carried = (3.8 * chin - 4.4 * depress + 3.8 * smile
                   - 5.2 * funnel + 3.1 * pucker - .9 * jaw)
        narrow = 1. - smoothstep((jaw - .16) / .19)
        offsets = np.empty_like(jaw)
        for i in range(n):
            if free[i] <= 0.:
                self.position = self.offset = 0.
                offsets[i] = 0.
                continue
            # Integrate the observed motion but anchor it to the independent
            # position readout, so errors cannot accumulate over a long line.
            self.position = (self.retention * (self.position + .5 * velocity[i] / self.samples)
                             + (1. - self.retention) * desired[i])
            target = 1.20 * self.position + .64 * narrow[i]
            change = target - .64 * carried[i]
            self.offset += self.rate * (change - self.offset)
            offsets[i] = self.offset

        # Limit travel using the predicted inner opening of this portrait.
        room = np.minimum(1.10, np.maximum(0., (aperture - .028) * 12.))
        capacity = np.repeat(1.10 * limit, self.samples)
        step = .46 / self.samples
        reach = capacity[:n].copy()
        for k in range(1, 2 * self.samples + 1):
            reach = np.minimum(reach, capacity[k:n + k] + k * step)
        down = .40 * (1. - narrow) * (1. - .75 * smoothstep((pucker - .19) / .30))
        goal = np.clip(offsets, -down, room) * free
        travel = np.empty_like(goal)
        for i, value in enumerate(goal):
            allowed = min(reach[i], 1.10 * free[i])
            new = min(self.travel + step, max(self.travel - step, value))
            self.travel = min(room[i], allowed, max(-allowed, new))
            travel[i] = self.travel
        # Share the lift while preserving the left/right difference.
        chin[:] = np.clip(chin + .164 * travel, 0., 1.)
        shift_pair(face, _DOWN, -.078 * travel)
