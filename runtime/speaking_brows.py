"""Phrase-scale brow movement from vocal prominence and the current speaking intention."""
from __future__ import annotations

import math

import numpy as np

from runtime.features import AUDIO_DIM, FPS
from runtime.phonetics import CENTER_POS, OFFSETS
from runtime.rig import FACE


_INNER = FACE.index("browInnerUp")
_OUTER = [FACE.index("browOuterUpLeft"), FACE.index("browOuterUpRight")]
_DOWN = [FACE.index("browDownLeft"), FACE.index("browDownRight")]
# Half-prominence timings from speaking participants in the Seamless training split.
# A half-cosine reaches half height halfway through each side of the gesture.
_RISE = 2 * np.array([.182, .241, .259])
_FALL = 2 * np.array([.276, .377, .349])
_DURATION = float(np.max(_RISE + _FALL))


class SpeakingBrows:
    def __init__(self, question: bool = False, clause_questions=()):
        self.question = question
        self.clause_questions = clause_questions if question and any(clause_questions) else ()
        self.quiet_frames = 0
        self.last_prominence = 0.
        self.pitch = None
        self.energy = None
        self.age = 10.
        self.armed = True
        self.gains = np.zeros(3)

    def apply(self, face, windows, valence, arousal, restraint, clauses=None):
        """Layer a bounded accent on the actor's five existing channels at 30 Hz."""
        windows = np.asarray(windows, dtype=np.float32).reshape(-1, len(OFFSETS), AUDIO_DIM)
        # Reuse the articulator's available lookahead. With live audio the future
        # slots are held at the current sample and accents remain causal.
        near = windows[:, CENTER_POS:CENTER_POS + 4]
        voiced = (near[:, :, 66] > .34) & (near[:, :, 64] > -.65)
        weights = voiced * near[:, :, 66]
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-6)
        energies = (weights * near[:, :, 64]).sum(axis=1)
        pitches = (weights * near[:, :, 65]).sum(axis=1)
        attack = np.maximum(0., energies - windows[:, CENTER_POS - 3:CENTER_POS, 64].mean(axis=1))
        active = voiced.any(axis=1)
        tracks = [np.broadcast_to(v, (len(face),)) for v in (valence, arousal, restraint)]
        for i, (valence, arousal, restraint) in enumerate(zip(*tracks)):
            self.age += 1. / FPS
            if active[i]:
                self.quiet_frames = 0
                energy, pitch = float(energies[i]), float(pitches[i])
                if self.energy is None:
                    self.energy, self.pitch = energy, pitch
                prominence = (max(0., energy - self.energy) * .95
                              + min(.9, abs(pitch - self.pitch)) * .70
                              + min(.8, float(attack[i])) * .62)
                # Consume each rising accent once, including accents arriving during recovery.
                # A fresh, prominent change in the voice can start a new gesture.
                threshold = .55 + .60 * math.exp(-self.age / 2.4)
                onset = self.armed and prominence >= threshold and prominence > self.last_prominence
                self.last_prominence = prominence
                if onset:
                    self.armed = False
                elif prominence < .30:
                    self.armed = True
                if onset and self.age >= 1.85:
                    clause = int(clauses[i]) if clauses is not None else -1
                    question = self.clause_questions[clause] if self.clause_questions and clause >= 0 else self.question
                    strength = min(1., .48 + .63 * prominence) * (1. - .35 * restraint)
                    # A stressed assertion can gather the brows. Inquiry opens the
                    # arch; a tense inquiry can retain a smaller central contraction.
                    gather = np.clip(1.25 * (arousal - .36) + .76 * max(-valence, 0.)
                                     - .60 * question - .38 * max(valence, 0.), 0., 1.)
                    lift = min(1., .14 + .25 * max(arousal, 0.) + .48 * question
                               + .14 * max(valence, 0.)) * (1. - .76 * gather)
                    self.gains[:] = strength * np.array([lift, lift * (.60 + .20 * question),
                                                         .82 * gather])
                    self.age = 0.
                self.energy += .045 * (energy - self.energy)
                self.pitch += .035 * (pitch - self.pitch)
            else:
                self.armed = True
                self.last_prominence = 0.
                self.quiet_frames += 1
                # A brief unvoiced consonant still belongs to the current phrase.
                if self.quiet_frames >= 10:
                    self.energy, self.pitch = None, None

            if self.age >= _DURATION:
                continue
            phase = np.where(self.age <= _RISE, self.age / _RISE,
                             1. + (self.age - _RISE) / _FALL).clip(0., 2.)
            inner, outer, down = self.gains * (.5 - .5 * np.cos(np.pi * phase))
            # Preserve the learned left/right differences and some co-contraction.
            for slots, lift_amount, opposing in ((_INNER, inner, down), (_OUTER, outer, down),
                                                  (_DOWN, down, max(inner, outer))):
                native = face[i, slots]
                face[i, slots] = native * (1. - .65 * opposing) + (1. - native) * lift_amount
