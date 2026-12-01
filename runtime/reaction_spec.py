"""Shared, causal features and physical units for the conversation reaction models."""
import numpy as np

from runtime.rig import FACE

JOINTS = ("Head", "Neck", "Spine2", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm")
BODY_LIMIT = np.repeat([0.43, 0.21, 0.18, 0.16, 0.16, 0.38, 0.38], 3).astype("f")
FACE_NAMES = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
              "browOuterUpRight", "cheekSquintLeft", "cheekSquintRight", "eyeSquintLeft",
              "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "mouthSmileLeft",
              "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight")
FACE_IDS = np.array([FACE.index(k) for k in FACE_NAMES])
BODY_DIM = len(BODY_LIMIT)
FACE_DIM = len(FACE_NAMES)
POSE_DIM = BODY_DIM + 2 * FACE_DIM
INPUT_DIM = 2 * 67 + 9
CONTEXT = 32
STRIDE = 4
MICRO_LIMIT = 0.10
DEFAULT_INTENT = (0.20, 0.10, 0.15)  # arousal, valence, restraint


def energy_voice(level, previous):
    return bool(level > (-0.73 if previous else -0.48))


class Appraisal:
    """A session holds received cues separately from the character's ongoing intent."""
    def __init__(self, intent=DEFAULT_INTENT):
        self.goal = np.asarray(intent, dtype=np.float32).copy()
        self.inner = self.goal.copy()
        self.partner = np.array(DEFAULT_INTENT, dtype=np.float32)
        self.self_speaking = False
        self.other_speaking = False
        self.external = 0.0
        self.gap = 0
        self.previous_level = 0.0

    def step(self, other, own, partner_words=None, own_words=None, voice=None):
        if partner_words is not None:
            self.partner[:] = partner_words
        if own_words is not None:
            self.goal[:] = own_words
        previous = self.other_speaking
        if voice is None:
            self.other_speaking = energy_voice(other[64], previous)
            self.self_speaking = energy_voice(own[64], self.self_speaking)
        else:
            self.other_speaking, self.self_speaking = map(bool, voice)
        level = float(np.clip((other[64] + 0.7) / 1.9, 0, 1)) if self.other_speaking else 0.0
        self.gap = 0 if self.other_speaking else self.gap + 1
        self.external = 0.84 * self.external + 0.16 * level
        novelty = abs(level - self.previous_level)
        self.previous_level = level
        target = self.goal.copy()
        target[0] += 0.42 * self.external + 0.20 * (self.partner[0] - 0.2)
        # A restrained interlocutor can keep a distinct expressed intent.
        target[1] += 0.30 * (1 - self.goal[2]) * self.partner[1] * min(1.0, 2 * self.external)
        self.inner += 0.055 * (np.clip(target, [0,-1,0], [1,1,1]) - self.inner)
        flags = [self.other_speaking, self.self_speaking, self.external, novelty,
                 self.partner[0], self.partner[1], *self.inner]
        return np.concatenate((other, own, np.asarray(flags, dtype="f"))).astype("f")


def bounded_pose(body, face, micro):
    return np.concatenate((np.clip(body, -1, 1), np.clip(face, 0, 1),
                           np.clip(micro, -1, 1)), axis=-1)
