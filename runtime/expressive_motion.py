"""An optional, stateful expression layer for the original studio actor. All learning is offline."""

import numpy as np

from runtime.action_director import _apply_joint_rotvec_offsets
from runtime.expression_intent import Intention
from runtime.expression_state import PAIRS, SLOTS, Predictor, weights
from runtime.performance_motion import ease
from runtime.phrase_intent import PROFILES

# Cue-independent residual ranges. Squint does not substitute for a blink or vertical eye motion.
_TRAVEL = np.array(
    [
        0.081,
        0.081,
        0.075,
        0.075,
        0.115,
        0.092,
        0.092,
        0.05,
        0.05,
        0.058,
        0.058,
        0.050,
        0.050,
        1.43,
        1.13,
        1.47,
    ]
)
# Eight muscle groups relax separately. Time constants in seconds, sampled at 30 Hz.
_RISE = np.array(
    [0.15, 0.17, 0.12, 0.12, 0.105, 0.15, 0.16, 0.15, 0.15, 0.19, 0.20, 0.17, 0.17, 0.23, 0.27]
)
_FALL = np.array(
    [0.35, 0.38, 0.27, 0.27, 0.26, 0.31, 0.31, 0.36, 0.36, 0.24, 0.24, 0.31, 0.31, 0.41, 0.42]
)
_CORNERS = np.array([0, 1, 9, 10, 11, 12])
MOTION_SLOTS = np.r_[SLOTS, [6, 7]]


class Residual:
    """Independent stable speech and quiet processes driven by a shared innovation."""

    def __init__(self, w, seed):
        self.w = w
        self.rng = np.random.default_rng(seed)
        self.past = np.zeros((2, 32))
        self.goal = np.zeros((2, 16))
        self.value = np.zeros(16)
        self.ticks = 0

    def step(self, quiet):
        if self.ticks % 6 == 0:
            innovation = self.rng.standard_normal(16)
            for key, h, g in zip(("speech", "pause"), self.past, self.goal, strict=True):
                v = h @ self.w[key + "_A"] + self.w[key + "_B"] @ innovation
                h[16:] = h[:16]
                h[:16] = v
                g[:] = v * self.w[key + "_scale"]
        self.ticks += 1
        self.value += 0.23 * ((1.0 - quiet) * self.goal[0] + quiet * self.goal[1] - self.value)
        return self.value


class Response:
    """Coordinate muscle recruitment and support. Angles are degrees until final composition."""

    def __init__(self, w, seed, scale):
        self.noise = Residual(w, seed)
        self.skew = w["skew"]
        self.scale = scale
        self.muscles = np.zeros(15)
        self.head = np.zeros(3)
        self.support = np.zeros(3)
        self.rise = 1.0 - np.exp(-1.0 / (30 * _RISE))
        duration = np.clip(w["release"], 0.55, 1.45)
        self.fall = 1.0 - np.exp(
            -1.0
            / (
                30
                * _FALL
                * np.r_[np.repeat(duration, [2, 2, 5]), np.full(4, duration[0]), np.full(2, duration[1])]
            )
        )
        self.lead = 0.0

    def step(self, signal, events, intent, quiet, variation):
        warmth, brow, knit, look, tilt, nod, negative = intent
        activity = 1.0 - quiet
        residual = self.noise.step(quiet)
        # Never let pitch or correlated residuals determine the meaning of a line.
        amount = variation * (0.49 + 0.32 * quiet)
        movement = signal * activity + amount * residual
        drive = _TRAVEL * np.tanh(movement)
        hold, onset, release = events
        # Event scores are weighted training outputs, not calibrated probabilities.
        evidence = ease((hold - 0.35) / 0.6)
        self.lead += 0.14 * (activity * (onset - release) - self.lead)
        drive[:2] *= (0.16 + 0.48 * evidence + 0.32 * warmth) * max(0.0, 1.0 - 1.4 * negative)
        drive[2:4] *= 0.68
        drive[4:7] *= 0.78
        # Fold the detected facial habit into an intention, without an identity-specific neutral pose.
        corner = warmth * (0.42 + 0.075 * self.lead)
        face = np.r_[drive[:13], 0.0, 0.0]
        for (left, right), skew, pull in zip(
            PAIRS,
            self.skew,
            [
                corner,
                0.054 * warmth + 0.022 * knit,
                0.108 * brow,
                0.114 * knit,
                0.054 * warmth,
                -0.048 * warmth,
            ],
            strict=True,
        ):
            face[left] += pull * (1.0 + skew)
            face[right] += pull * (1.0 - skew)
        face[4] += 0.15 * brow - 0.048 * knit
        face[5:7] -= 0.042 * knit
        face[7:9] -= 0.045 * brow
        # cheekSquint was near zero in the source tracker. Calibrate it on the portrait's own controls.
        face[13:] = 0.43 * face[:2] + 0.26 * face[2:4] + 0.012 * knit
        goal = face * self.scale
        rate = np.where(abs(goal) > abs(self.muscles), self.rise, self.fall)
        self.muscles += rate * (goal - self.muscles)
        # Slow trunk support follows the head. No reset at a phone, packet or pause.
        head = self.scale * (
            drive[13:] + np.array([2.5 * look - 0.92 * nod - 0.62 * brow, 0.68 * tilt, 1.75 * tilt])
        )
        self.head += 0.15 * (head - self.head)
        self.support += 0.067 * (self.head - self.support)
        return np.concatenate([self.muscles, self.head, self.support])


def _soft_limit(values, knee, span):
    return np.minimum(values, knee) + span * np.tanh(np.maximum(0.0, values - knee) / span)


class SharedSmile:
    """Allocate one bilateral pull to automatic acting and speech on the 30 Hz clock."""

    def __init__(self, note):
        from runtime.dialogue_intent import delivery_quality

        self.soft = delivery_quality(note) in ("quiet", "reserved")
        self.support = 0.
        self.engaged = 0.

    def step(self, row, affect, quiet):
        # Regression is in units of .16. Hold was fitted above .12 travel.
        # Treat the three event heads as evidence, not probabilities of joy.
        hold, onset, release = map(float, row[32:])
        travel = .08 * float(row[0] + row[1] + row[16] + row[17])
        level = .58 * ease((travel + .02) / .23) + .42 * ease((hold - .20) / .72)
        level = min(1., max(0., level + .16 * (onset - release)))
        target = (1. - quiet) * level
        self.support += (.22 if target > self.support else .10) * (target - self.support)
        # There is nothing to share without a positive intention. Keep an
        # automatically interpreted line distinct from a manually scored one.
        joy = float(affect[0])
        positive = ease((joy - max(.16, *affect[1:8])) / .15)
        self.engaged += .30 * (positive - self.engaged)
        amount = .54 + .46 * self.support
        if self.soft:
            amount *= .87
        return self.engaged * (1. - amount)


def _share(pair, reduction, rest):
    # Keep asymmetry and small movements. Never add an expression, including
    # at a lip seal, or force the mouth to drive the eyes on a rounded vowel.
    shared = np.maximum(0., pair.min(axis=1, keepdims=True) - rest)
    pair -= shared * reduction


def apply_motion(track, delta, seal, scale, phon=None, corner_state=None, *, coordinated=False,
                 overlap=None):
    """Affect only expression slots. The original vowel, lips, contact and tongue remain authoritative."""
    f = track[:, :51]
    active = np.maximum(np.asarray(seal), f[:, 35:37].max(1))
    rounded = np.maximum(f[:, 31], f[:, 37])
    if phon is not None:
        active = np.maximum.reduce([active, phon["bilabial_stiffness"], phon["labiodental_stiffness"]])
        rounded = np.maximum(rounded, phon["rounding_stiffness"])
    free = np.clip((0.25 - active) / 0.19, 0.0, 1.0) * np.clip((0.86 - rounded) / 0.63, 0.0, 1.0)
    free = free**2 * (3.0 - 2.0 * free)
    change = delta[:, :15].copy()
    change[:, 2:4] *= 1.0 - f[:, 8:10]
    change[:, 13:] *= 1.0 - f[:, 8:10]
    base = f[:, MOTION_SLOTS]
    target = base + change
    # Only compress the upper range. At already high cheek tension there is less room to pull.
    pressure = np.clip((base[:, 13:] - 0.15) / 0.22, 0.0, 1.0)
    knee = 0.21 + 0.08 * (scale - 1.0) - 0.036 * pressure
    if overlap is not None:
        awake = 1. - f[:, 8:10].max(axis=1, keepdims=True)
        _share(target[:, 13:], .70 * overlap * awake, .085)
        _share(target[:, 2:4], .55 * overlap * awake, .045)
    target[:, 13:] = _soft_limit(target[:, 13:], 0.155, 0.15 * scale)
    target[:, 2:4] = _soft_limit(target[:, 2:4], 0.16, 0.16 * scale)
    extra = target[:, _CORNERS] - base[:, _CORNERS]
    if corner_state is not None:
        # A vowel may briefly round between two syllables. Carry the cheek response over
        # that gap, and restore the corners gradually. Sealed phones retain a hard veto.
        for i, desired in enumerate(extra):
            corner_state[0] += 0.24 * (float(phon["speech_gate"][i]) - corner_state[0])
            moving = corner_state[0]
            support = 1.0 - 0.49 * moving
            goal = desired * support * free[i]
            velocity = np.clip(0.34 * (goal - corner_state[1:]), -0.044, 0.032)
            corner_state[1:] += velocity
            room = min(1.0, max(0.0, (0.25 - active[i]) / 0.11), max(0.0, (0.9 - rounded[i]) / 0.23))
            corner_state[1:] *= room
            desired[:] = corner_state[1:]
    else:
        extra *= free[:, None]
    target[:, _CORNERS] = base[:, _CORNERS] + extra
    smile = target[:, :2]
    if overlap is not None:
        _share(smile, overlap, .072)
    # Contact blocks *additional* pulling. It must not disable saturation of
    # the underlying smile: a rising seal otherwise reveals the raw peak.
    available = 1.0 if coordinated else free[:, None]
    smile += available * (_soft_limit(smile, knee, 0.17 * scale) - smile)
    f[:, MOTION_SLOTS] = np.clip(target, 0.0, 1.0)
    neck = np.deg2rad(delta[:, 15:18])
    support = np.deg2rad(delta[:, 18:])
    track[:, 51:] = _apply_joint_rotvec_offsets(
        track[:, 51:], {"Head": neck, "Spine2": 0.17 * support, "Spine1": 0.09 * support}
    )


def limit_corners(face, seal, phon, previous, samples, *, coordinated=False):
    """Bound sudden pulls on both clocks. Do not delay a real contact or strong rounding."""
    hard = np.maximum.reduce(
        [np.asarray(seal), phon["bilabial_stiffness"], phon["labiodental_stiffness"]]
    )
    veto = (np.repeat(hard, samples) >= 0.25) | (face[:, 35:37].max(1) >= 0.25)
    veto |= (
        np.maximum(np.repeat(phon["rounding_stiffness"], samples), np.maximum(face[:, 31], face[:, 37]))
        >= 0.65
    )
    # Only the expression blendshapes are smoothed. Keep fast lip and tongue subframes.
    for i, row in enumerate(face[:, 43:45]):
        if previous is not None:
            if not veto[i]:
                row[:] = previous + np.clip(row - previous, -0.068 / samples, 0.054 / samples)
            elif coordinated:
                # Let rounding and contact narrow the mouth immediately, never
                # use that exemption to launch a new sideways smile.
                row[:] = np.minimum(row, previous + 0.054 / samples)
        previous = row.copy()
    return previous


_SMILE_GROUP = MOTION_SLOTS[[0, 1, 2, 3, 13, 14]]


def sample_smile(face, seal, phon, previous):
    """Move to each resolved expression over its two ticks. Leave speech subframes intact."""
    if not len(face):
        return previous
    pairs = face[:, _SMILE_GROUP].reshape(-1, 2, len(_SMILE_GROUP))
    current = pairs.mean(axis=1)
    prior = np.vstack((current[0] if previous is None else previous, current[:-1]))
    half = (prior + current) * 0.5
    # Do not trail a smile into a rounded vowel or a lip closure.
    protect = np.maximum.reduce([seal, phon["bilabial_stiffness"],
                                 phon["labiodental_stiffness"]]) >= 0.25
    protect |= phon["rounding_stiffness"] >= 0.65
    protect |= face[:, [31, 35, 36, 37]].reshape(-1, 2, 4).max(axis=(1, 2)) >= 0.65
    half[protect, :2] = np.minimum(half[protect, :2], current[protect, :2])
    face[::2, _SMILE_GROUP] = half
    face[1::2, _SMILE_GROUP] = current
    return current[-1].copy()


class ExpressionMotion:
    def __init__(self, plan, text, scored=False, variation=1.0, *, coordinated=False):
        self.coordinated = coordinated
        if not 0.0 <= variation <= 1.0:
            raise ValueError("Expected variation within [0,1]")
        self.net = Predictor()
        self.control = Intention(plan, text, scored)
        auto = coordinated and not scored and plan.affect_source in ("text", "delivery")
        note = plan.tts_instruct if plan.affect_source == "delivery" else ""
        self.shared = (SharedSmile(note) if auto and any(a[0] > .16 for _, a in self.control.keys)
                       else None)
        self.overlap = None
        self.scale = PROFILES[plan.expressivity]
        self.response = Response(self.net.w, plan.gaze_seed ^ 0xEA09, self.scale)
        self.variation = variation
        self.last_native = self.last_track = None
        self.corner_state = np.zeros(1 + len(_CORNERS))
        self.quiet = 0.0
        self.rest = 0.0

    def advance(self, features, clock):
        pred = self.net.predict(features)
        if self.shared is not None:
            self.overlap = np.empty((len(pred), 1))
        result = np.empty((len(pred), 21))
        attention = np.empty((len(pred), 3))
        for i, (feature, syllable, phase, row) in enumerate(
            zip(features, clock.last_syllable_indices, clock.last_syllable_phases, pred, strict=True)
        ):
            target = ease((-0.07 - float(feature[64])) / 0.82)
            self.quiet += (0.17 if target > self.quiet else 0.29) * (target - self.quiet)
            self.rest = self.rest + 1 / 30 if target > 0.80 else 0.0
            intent, gaze = self.control.step(syllable, phase, self.rest)
            if self.shared is not None:
                affect = self.control.keys[self.control.index][1]
                self.overlap[i, 0] = self.shared.step(row, affect, self.quiet)
            result[i] = self.response.step(
                row[:16] + row[16:32], row[32:], intent, self.quiet, self.variation
            )
            attention[i] = gaze
        return result, attention

    def apply_native(self, face, seal, phon):
        if self.coordinated:
            self.last_native = sample_smile(face, seal, phon, self.last_native)
        else:
            self.last_native = limit_corners(face, seal, phon, self.last_native, 2)

    def apply(self, track, features, clock, phon, seal, attention):
        delta, gaze = self.advance(features, clock)
        apply_motion(track, delta, seal, self.scale, phon, self.corner_state,
                     coordinated=self.coordinated, overlap=self.overlap)
        self.last_track = limit_corners(track[:, :51], seal, phon, self.last_track, 1,
                                        coordinated=self.coordinated)
        out = np.zeros((len(track), 5), "f") if attention is None else attention.copy()
        # Existing direction, e.g. a scored beat, has priority. Keep all eyelid and blink signals intact.
        room = 1.0 - out[:, 0]
        strength = out[:, 0] + room * gaze[:, 0]
        out[:, 1:3] = (out[:, 0:1] * out[:, 1:3] + room[:, None] * gaze[:, 1:]) / np.maximum(
            strength[:, None], 1.0e-7
        )
        out[:, 0] = strength
        return out


class ListeningMotion:
    """A separate display-time state. It never advances with queued, unplayed speech."""

    def __init__(self, plan=None, *, seed=23):
        self.scale = PROFILES[plan.expressivity if plan is not None else "balanced"]
        self.response = Response(weights(), (plan.gaze_seed if plan is not None else seed) ^ 0xEE71, self.scale)
        self.left = np.zeros(21)
        self.right = np.zeros(21)
        self.phase = 0.0

    def sample(self, dt):
        self.phase += 30 * dt
        while self.phase >= 1.0 - 1.0e-9:
            self.phase -= 1.0
            self.left = self.right
            self.right = self.response.step(np.zeros(16), np.zeros(3), np.zeros(7), 1.0, 1.0)
        delta = self.left + self.phase * (self.right - self.left)
        # The resting rig has zero brow controls. Express downward excursions through
        # the opposing pair instead of clipping one whole half of the learned motion.
        inner = delta[4]
        outer = delta[5:7].copy()
        delta[7:9] += 0.65 * max(0.0, -inner) + 0.42 * np.maximum(0.0, -outer)
        # A soft lower bound leaves room for small releases even at the rest pose.
        floor = 0.026 * self.scale
        mix = ease((self.response.noise.ticks + self.phase) / 15.0)
        delta[4:7] += mix * floor * np.logaddexp(0.0, -delta[4:7] / floor)
        return delta

    def apply(self, motion, dt):
        apply_motion(motion[None], self.sample(dt)[None], np.zeros(1), self.scale)
