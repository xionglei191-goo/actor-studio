"""Speech-driven movement of the lower vermilion and free tongue body at 30 Hz."""

from functools import lru_cache

import numpy as np

from runtime.features import AUDIO_DIM
from runtime.mandarin_kinematics import acoustic_evidence
from runtime.phonetics import CENTER_POS, OFFSETS
from runtime.rig import ROOT
from runtime.visible_speech import (
    LandmarkReadout,
    portrait_aperture,
    shift_pair,
    smoothstep,
)

LOWER_PROFILE = ROOT / "assets/lower-lip.npz"
CHANNELS = ("relative_chin", "arc", "thickness", "relative_corner", "absolute")


@lru_cache(maxsize=1)
def lower_model():
    with np.load(LOWER_PROFILE, allow_pickle=False) as data:
        return LandmarkReadout(data, names=CHANNELS)


class OralDetail:
    """Keep one state per utterance. All contact decisions belong to the phonetic driver."""

    def __init__(self):
        self.landmarks = lower_model()
        self.tissue = np.zeros(4)
        self.lower_forward = None
        self.retraction = 0.0

    def apply(self, face, windows, phon, tongue, apical, lateral, height):
        if not len(face):
            return
        x = windows.reshape(len(face), len(OFFSETS), AUDIO_DIM)
        contrast = x[:, CENTER_POS - 1 : CENTER_POS + 2, :64].std(axis=2).max(axis=1)
        speech = phon["speech_gate"] * smoothstep((contrast - 0.03) / 0.10)
        pressure = np.maximum.reduce(
            [
                phon["bilabial_stiffness"],
                phon["labiodental_stiffness"],
                face[:, 35:37].max(1),
            ]
        )
        free = speech * (1 - smoothstep((pressure - 0.025) / 0.17))
        gap = portrait_aperture(face)
        open_lip = smoothstep((gap - 0.025) / 0.066)
        rounding = np.maximum.reduce(
            [phon["rounding_stiffness"], face[:, 31], face[:, 37]]
        )
        room = free * open_lip * (1 - smoothstep((rounding - 0.12) / 0.49))

        # The center has already followed the jaw. Add the component measured
        # relative to the chin and the neighboring inner lip, not a second jaw.
        chin, arc, thickness, _, _ = self.landmarks.predict(acoustic_evidence(x)).T
        bend = np.tanh(39 * chin + 114 * arc)
        curl = np.maximum(0, np.tanh(330 * arc))
        # At a fixed jaw, 0.27 depress moved the center down 0.96 mm.
        # Raising the chin moved it back up 0.78 mm per 0.20. Varying roll
        # mainly changed depth. A large downward pull reveals the lower teeth.
        goals = np.column_stack(
            [
                # Coactivate depress and chin raise. The calibrated pair
                # changes curvature without adding their full vertical travel.
                0.134 * bend + 0.22 * curl,
                0.135 * np.maximum(0, -bend) + 0.115 * curl,
                0.074 * np.tanh(-240 * thickness) + 0.038 * np.abs(bend),
                0.098 * curl,
            ]
        )
        delta = np.empty_like(goals)
        rates = np.array([0.58, 0.49, 0.40, 0.52])
        for i, goal in enumerate(goals):
            self.tissue += rates * (goal * room[i] - self.tissue)
            delta[i] = self.tissue * room[i]
        shift_pair(face, 33, delta[:, 0])
        face[:, 41] = np.clip(face[:, 41] + delta[:, 1], 0, 1)
        face[:, 39] = np.clip(face[:, 39] + delta[:, 2], 0, 1)

        self.lower_forward = delta[:, 3]
        if height is None:
            return
        # During low vowels use the measured height below rest to draw back
        # the body. Large downward commands on this rig recruit incisor support
        # and can push the tip forward instead. Leave tip contacts and existing
        # lateral openings to their measured articulation model.
        tip, blade, back, drop = tongue.T
        room = free * smoothstep((gap - 0.044) / 0.079)
        room *= 1 - smoothstep((np.maximum(tip, apical) - 0.07) / 0.30)
        room *= 1 - smoothstep((blade - 0.18) / 0.29)
        room *= 1 - smoothstep(np.abs(lateral) / 0.10)
        low = smoothstep((-height - 0.35) / 2.9)
        amount = np.zeros(len(face))
        for i, goal in enumerate(low * room):
            self.retraction += (0.63 if goal > self.retraction else 0.48) * (
                goal - self.retraction
            )
            amount[i] = self.retraction * room[i]
        # Stay inside the joint arch/retraction and normalized output bounds.
        back += np.minimum(
            0.43 * amount, np.maximum(0.0, np.minimum(0.64, 1.15 - blade) - back)
        )
        drop -= amount * np.maximum(0.0, drop - 0.16)
        lateral += amount * np.maximum(0.0, 0.32 - lateral)
