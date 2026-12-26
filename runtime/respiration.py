"""Causal respiratory drive shared by the speaking body, idle rig and nasal surface."""
from dataclasses import dataclass
import math

import numpy as np

from runtime.rig import FACE


@dataclass(frozen=True)
class Breath:
    phase: float
    hz: float
    volume: float
    nasal: float
    speech_active: bool | None = None

    def between(self, other, t):
        arc = (other.phase - self.phase + math.pi) % math.tau - math.pi
        return Breath((self.phase + t * arc) % math.tau,
                      self.hz + t * (other.hz - self.hz),
                      self.volume + t * (other.volume - self.volume),
                      self.nasal + t * (other.nasal - self.nasal),
                      self.speech_active if t < 1. else other.speech_active)


class Respiration:
    def __init__(self):
        self.volume = 0.50
        self.flow = 0.0
        self.nasal = 0.0
        self.inhaling = True
        self.quiet = 1.0

    def adopt(self, breath, dt):
        if dt > 0:
            rate = max(-1, min(1, (breath.volume - self.volume) / dt))
            self.flow += (rate - self.flow) * -math.expm1(-dt / .09)
        self.volume, self.nasal = breath.volume, breath.nasal
        self.inhaling = breath.phase < math.pi

    def step(self, dt, speech, jaw, hz=0.24, *, observed=False):
        hz = min(0.65, max(0.12, hz))
        speech = min(1.0, max(0.0, speech))
        voiced = speech > 0.18
        self.quiet = 0.0 if voiced else self.quiet + dt
        if voiced:
            self.inhaling = False
        elif self.quiet >= 0.18 and self.volume <= 0.29:
            self.inhaling = True
        elif self.volume >= 0.78:
            self.inhaling = False

        if self.inhaling:
            goal, tau = 0.83, 0.14 / hz
        elif voiced:
            goal, tau = 0.12, 3.7 - 1.7 * speech
        else:
            goal, tau = 0.22, 0.27 / hz
        target_flow = (goal - self.volume) / tau
        self.flow += (target_flow - self.flow) * -math.expm1(-dt / 0.13)
        self.volume = min(0.84, max(0.11, self.volume + self.flow * dt))
        # Open-mouth replenishment recruits the alae less than quiet nasal inspiration.
        target_nasal = min(1.0, max(0.0, self.flow) / 0.72) * math.exp(-5 * max(0, jaw)) * (1 - speech)
        self.nasal += (target_nasal - self.nasal) * -math.expm1(-dt / 0.12)
        fraction = min(1, max(0, (self.volume - 0.12) / 0.70))
        angle = math.acos(1 - 2 * fraction)
        phase = (angle if self.flow >= 0 else math.tau - angle) % math.tau
        return Breath(phase, hz, self.volume, self.nasal, voiced if observed else None)

    def apply(self, track, audio, plan, fps=30, *, arousal=None):
        from runtime.action_director import _apply_joint_rotvec_offsets

        out = np.asarray(track, dtype=np.float32).copy()
        if not len(out):
            return out, []
        hz = float(plan.get("breathing_hz", 0.22 + 0.10 * plan.get("arousal", 0.2)))
        signals = []
        for i, row in enumerate(out):
            drive = 0.0
            observed = audio is not None and i < len(audio)
            if observed:
                feature = audio[i]
                rms = feature[64] if len(feature) > 64 else feature[0]
                drive = float(np.clip((rms + 0.9) / 1.35, 0, 1))
            if arousal is not None:
                hz = .22 + .10*float(arousal[i])
            signals.append(self.step(1 / fps, drive, float(row[FACE.index("jawOpen")]), hz, observed=observed))
        volumes = np.array([b.volume for b in signals], dtype=np.float32)
        out[:, 51:] = _apply_joint_rotvec_offsets(out[:, 51:], thoracic_offsets(volumes))
        return out, signals


def thoracic_offsets(volume, baseline=0.50):
    """Joint-local radians. The head and shoulders get no cyclic rotation."""
    excursion = (np.atleast_1d(volume) - baseline) * 0.009
    zeros = np.zeros_like(excursion)
    return {name: np.column_stack((-weight * excursion, zeros, zeros))
            for name, weight in (("Spine1", 0.42), ("Spine2", 0.58))}
