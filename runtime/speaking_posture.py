"""Stabilize the support joints of generated speech while retaining sustained changes of pose."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.rig import JOINTS


class SpeakingPosture:
    joints = [["Head", *JOINTS].index(name) for name in
              ("Spine", "Spine1", "Spine2", "LeftShoulder", "RightShoulder")]

    def __init__(self):
        self.support = None
        self.envelope = 0.0
        self.gain = .43

    def apply(self, quats, audio, restraint, dt=1 / 30, *, arousal=.40):
        """Only the upper trunk and clavicles share weight support; head and limb tracks pass through."""
        result = np.asarray(quats, dtype=np.float32).copy()
        proposed = Rotation.from_quat(result[self.joints])
        if self.support is None:
            self.support = proposed
        energy = float(np.clip((audio[64] + .90) / 1.65, 0, 1))
        accent = np.clip((energy - self.envelope) * 2.4, 0, 1)
        self.envelope += (energy - self.envelope) * -math.expm1(-dt / .55)
        goal = .42 - .13 * restraint + .38 * accent + .16 * (arousal - .40)
        self.gain += (goal - self.gain) * -math.expm1(-dt / (.14 if goal > self.gain else .36))
        delta = (self.support.inv() * proposed).as_rotvec()
        result[self.joints] = (self.support * Rotation.from_rotvec(delta * self.gain)).as_quat()
        self.support = self.support * Rotation.from_rotvec(delta * -math.expm1(-dt / 1.05))
        return result

    def apply_track(self, track, audio, restraint, *, arousal=.40):
        result = track.copy()
        quats = result[:, 51:].reshape(len(result), len(JOINTS) + 1, 4)
        mask = np.broadcast_to(restraint, (len(quats),))
        drive = np.broadcast_to(arousal, (len(quats),))
        for i, row in enumerate(quats):
            row[:] = self.apply(row, audio[i], float(mask[i]), arousal=float(drive[i]))
        return result
