"""Quiet listening movements on the displayed conversation clock."""
from functools import lru_cache
import math

import numpy as np
from scipy.fft import idct

from runtime.bioframe import ListenerObservation
from runtime.rig import FACE, ROOT

FILE = ROOT / "assets/reactions/models/listening-coordination.npz"
VERSION = 2
STEPS = 48
BROW_GROUPS = (("browInnerUp",), ("browOuterUpLeft", "browOuterUpRight"),
               ("browDownLeft", "browDownRight"))
BROW_BINS = tuple(range(3, 64, 6))
MUSCLES = ("browInnerUp", "browOuterUpLeft", "browOuterUpRight", "browDownLeft", "browDownRight",
           "eyeSquintLeft", "eyeSquintRight", "mouthPressLeft", "mouthPressRight", "mouthDimpleLeft",
           "mouthDimpleRight", "mouthRollLower", "mouthShrugLower")
SLOTS = [FACE.index(name) for name in MUSCLES]
_SIZE = len(SLOTS)
_TOTAL = _SIZE + 12

# ARKit coefficients have different offsets and sensitivities on this portrait.
# Preserve the relative trajectory within a movement. Do not transfer the
# resting face or infer emotion from the microphone.
_LIMIT = np.array([.192, .145, .145, .148, .148, .088, .088, .209, .209, .154, .154, .145, .228])
_SPAN = np.array([3.8, 1.42, 1.8, 1.8])  # degrees per joint
_WARM = [FACE.index("mouthSmile" + s) for s in ("Left", "Right")]
_CHEEK = [FACE.index("cheekSquint" + s) for s in ("Left", "Right")]
_SMILE_FACE = _WARM + _CHEEK
_CONFLICT = [FACE.index("mouthFrown" + s) for s in ("Left", "Right")]
_JAW = FACE.index("jawOpen")
_CLOSING = [FACE.index(n) for n in ("mouthClose", "mouthPressLeft", "mouthPressRight",
                                   "mouthRollLower", "mouthShrugLower")]


def _ease(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3. - 2.*t)


_TIMES = np.r_[0., np.asarray(BROW_BINS) / 30., 3.]


@lru_cache(maxsize=1)
def _release_curve():
    with np.load(FILE, allow_pickle=False) as data:
        gain = data["brow_release"]
        if (int(data["version"]) != VERSION or gain.shape != (len(BROW_BINS), len(BROW_GROUPS))
                or not np.isfinite(gain).all() or np.any((gain < 0.) | (gain > 1.))
                or np.any(np.diff(gain, axis=0) > 0.)):
            raise ValueError("Invalid paired brow release")
    # Bound the extrapolation. No captured tail can wake a later conversation.
    curve = np.vstack((np.ones(len(BROW_GROUPS)), gain, np.zeros(len(BROW_GROUPS))))
    return np.repeat(curve, [len(group) for group in BROW_GROUPS], axis=1)


def brow_release(age):
    """Remaining excursion in paired handoffs, in the order of BROW_GROUPS."""
    values = _release_curve()
    i = max(1, min(len(_TIMES)-1, int(np.searchsorted(_TIMES, age))))
    mix = np.clip((age - _TIMES[i-1]) / (_TIMES[i] - _TIMES[i-1]), 0., 1.)
    return values[i-1] + mix * (values[i] - values[i-1])


@lru_cache(maxsize=1)
def dictionary():
    _release_curve()
    with np.load(FILE, allow_pickle=False) as f:
        center, modes, codes, scale = [f[k] for k in ("center", "modes", "codes", "scale")]
        if (int(f["version"]) != VERSION or tuple(f["names"]) != MUSCLES
                or center.shape != (7 * _TOTAL,) or modes.shape[1:] != center.shape
                or codes.shape[1:] != (len(modes),) or scale.shape != (_TOTAL,)
                or len(codes) < 8 or not np.all(np.isfinite(scale)) or np.min(scale) <= 0.):
            raise ValueError("Invalid listener movement dictionary")
    coeff = (center + codes @ modes).reshape(len(codes), -1, _TOTAL)
    x = idct(coeff, n=STEPS, axis=1, norm="ortho").astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid listener movement coefficients")
    # A segment begins with the current expression. The neck and shoulders
    # are local additions, never absolute rotations in the recording room.
    x -= x[:, :3].mean(axis=1, keepdims=True)
    t = np.arange(STEPS)
    x *= (_ease(t / 8.) * _ease((STEPS - 1 - t) / 13.))[None, :, None]
    muscles = x[:, :, :_SIZE]
    for left in (1, 3, 5, 7, 9):
        pair = muscles[:, :, left:left+2]
        pair[:] = .38 * pair + .62 * pair.mean(axis=-1, keepdims=True)
    # Chin lift and lower lip inflection are correlated in the captures.
    # Reject an isolated inverted roll on the fitted face.
    chin = .62 * muscles[:, :, 12] + .38 * muscles[:, :, 11]
    muscles[:, :, 11:] = .30 * muscles[:, :, 11:] + .70 * chin[:, :, None]
    muscles[:] = _LIMIT * np.tanh(1.6 * muscles)
    # The portrait starts with relaxed lips. A release can be represented
    # only if there is already some pressure to release.
    muscles[:, :, 7:] = np.maximum(0., muscles[:, :, 7:])
    body = x[:, :, _SIZE:].reshape(len(x), STEPS, 4, 3)
    body *= scale[_SIZE:].reshape(4, 3)
    radius = np.linalg.norm(body, axis=-1, keepdims=True)
    span = _SPAN[:, None]
    body *= span * np.tanh(radius / span) / np.maximum(radius, 1.e-8)
    # Keep the shape of a turn even when limiting rapid motion.
    speed = np.linalg.norm(np.diff(body, axis=1), axis=-1).max(axis=1) * 30.
    body *= np.minimum(1., np.array([15., 6., 8., 8.]) / np.maximum(speed, 1.e-8))[:, None, :, None]
    excursion = (muscles / _LIMIT).max(axis=1)
    brows = excursion[:, :5].max(axis=1)
    lips = excursion[:, 7:].max(axis=1)
    head = np.linalg.norm(body[:, :, 0], axis=-1).max(axis=1) / _SPAN[0]
    descriptors = np.column_stack((brows, lips, head))
    x.setflags(write=False)
    descriptors.setflags(write=False)
    return x, descriptors


class ListenerCadence:
    """Accumulate prosodic changes at 30 Hz, separately from intent recognition.

    A crest, pitch change or a pause after sustained voice can be a moment to
    adjust one's expression. A constant input or a lone loud block cannot.
    """
    def __init__(self):
        self.hop = self.last = 0
        self.level = self.pitch = None
        self.gap = 0
        self.mass = self.peak = 0.
        self.beat = None
        self.cue = self.until = 0
        self.voiced = 0
        self.directed = False
        self.ambient = 0

    def observe(self, x, evidence, cue, *, directed=False, laughter=False):
        self.hop += 1
        self.directed = directed
        if cue is not None:
            self.until = self.hop + 34
            self.cue = -1 if cue[1] < -.20 else 1 if cue[1] > .25 else 0
            # A semantic response has its own motion and timing.
            self.last = self.hop
            self.mass = self.peak = 0.
            self.beat = None
        if self.hop >= self.until:
            self.cue = 0
        if self.hop - self.last > 3:
            self.beat = None
        level, pitch, harmonic = map(float, x[64:67])
        voiced = evidence > 0. and harmonic > .32 and level > -.75
        gap = self.gap
        self.gap = 0 if voiced else gap + 1
        if voiced:
            self.voiced = min(8, self.voiced + 1)
            self.ambient = min(24, self.ambient + 2)
        elif self.gap > 3:
            self.voiced = max(0, self.voiced - 1)
            self.ambient = max(0, self.ambient - 1)
        # A confirmed nonverbal sound is a short opportunity, never a command
        # to mirror it. Discard it if the microphone has been quiet.
        if laughter and self.ambient > 3 and cue is None and not directed and self.cue >= 0:
            self.cue = 2
            self.until = self.hop + 30
        if self.gap >= 21:
            self.mass = self.peak = 0.
            self.level = self.pitch = None
        if voiced:
            if self.pitch is None:
                self.pitch, self.level = pitch, level
            lift = pitch - self.pitch
            accent = min(1., max(0., level - self.level) * 1.4 + min(.42, abs(lift)) * 1.45)
            self.level += .13 * (level - self.level)
            self.pitch += .14 * lift
            self.peak = max(self.peak * .93, accent)
            self.mass += .40 + .60 * evidence
            ready = self.mass >= 12. and (accent >= .62 or gap >= 4)
        else:
            ready = self.gap == 5 and self.mass >= 9.
            lift = 0.
        if ready and self.hop - self.last >= 32:
            self.last = self.hop
            emphasis = min(1., .62 * self.peak + .38 * min(1., self.mass / 26.))
            self.beat = (self.hop, emphasis, float(np.clip(lift, -.45, .45)), int(not voiced))
            self.mass = self.peak = 0.

    @property
    def observation(self):
        activity = float(_ease((self.voiced - 2.) / 6.))
        return ListenerObservation(self.beat, self.cue, activity, self.directed)


class ListeningGesture:
    """Select a joint movement from the pose and the last completed sound.

    Do not advance this state when a microphone packet is enqueued. One input
    can be held for several display ticks or skipped entirely on a stall.
    """
    def __init__(self, seed):
        self.library, self.descriptors = dictionary()
        self.rng = np.random.default_rng(seed)
        self.recent = []
        self.last_beat = self.selected = None
        self.value = np.zeros(_TOTAL)
        self.time = self.warmth = self.support = self.lift = 0.
        self.recent_smile = 0.
        self.engaged = self.age = 0.
        self.speaker_turn = None
        self.residual = np.zeros(4)
        self.balance = np.zeros((4, 3))
        self.settle = np.zeros((4, 3))
        self.settled = False
        self.strength = self.speed = 1.
        self.count = 0

    def _choose(self, emphasis, rise, pause, posture):
        # Fit the strength of the gesture to the voice and the pose *on screen*.
        # Re-use a different coordinated movement instead of adding white noise.
        goal = np.array([.42 + .33 * emphasis + .27 * abs(rise),
                         .46 + .29 * pause, .47 + .34 * emphasis])
        cost = ((self.descriptors - goal)**2).sum(axis=1)
        head = self.library[:, :, _SIZE:_SIZE+3].mean(axis=1)
        cost += .022 * (head @ np.clip(posture, -4., 4.))
        cost[self.recent] = np.inf
        best = np.argpartition(cost, 5)[:5]
        self.selected = int(self.rng.choice(best))
        self.recent = (self.recent + [self.selected])[-3:]
        self.time = 0.
        self.settled = False
        self.strength = .77 + .23 * emphasis
        self.speed = .91 + .22 * emphasis - .08 * pause
        self.count += 1

    def advance(self, dt, observation, posture):
        live = observation is not None
        observation = observation or ListenerObservation()
        beat, cue = observation.beat, observation.cue
        if beat is None:
            self.last_beat = None
        elif self.last_beat != beat[0]:
            self.last_beat = beat[0]
            if self.selected is None or self.time > 1.14:
                self._choose(*beat[1:], posture)
        if cue < 0 or observation.directed:
            self.warmth = self.recent_smile = 0.
            self.residual.fill(0.)
        target = 0.
        active = live and self.selected is not None and not observation.directed
        if active:
            self.time += dt * self.speed
            step = 30. * self.time
            i = int(step)
            if i < STEPS - 1:
                path = self.library[self.selected]
                target = self.strength * (path[i] + (step - i) * (path[i+1] - path[i]))
                if not self.settled and i >= 24:
                    # Keep part of the actual change in weight past the end
                    # of the movement. An oscillation with no net shift fades.
                    resting = path[19:35, _SIZE:].reshape(-1, 4, 3).mean(axis=0)
                    self.settle = .40 * self.balance + .93 * resting
                    self.settled = True
            else:
                active = False
        if not active:
            self.selected = None
        self.value += -math.expm1(-dt / (.060 if active else .102)) * (target - self.value)
        self.settle *= math.exp(-dt / (3.4 if live else .34))
        self.balance += (self.settle - self.balance) * -math.expm1(-dt / .43)
        # Only a smile the actor visibly produced can relax and return as a
        # partner continues. Pitch or a silence alone must never imply assent.
        self.support += (float(active) * self.strength - self.support) * -math.expm1(-dt / .27)
        self.engaged += (observation.activity - self.engaged) * -math.expm1(-dt / .17)
        goal = self.warmth * self.engaged * (.76 + .55 * self.support)
        if cue == 2 and self.recent_smile > 0.:
            # Recognition can arrive after the actor has relaxed. Only a
            # congruent partner laugh can recall an earlier, displayed smile.
            goal = max(goal, .405 * _ease((self.recent_smile - .09) / .14))
        tau = .073 if observation.directed or cue < 0 else (.18 if goal > self.lift else .25)
        self.lift += (goal - self.lift) * -math.expm1(-dt / tau)
        return self.value[_SIZE:].reshape(4, 3) + self.balance

    def commit(self, raw, dt, recorded, *, shown=None):
        if recorded or not 0. <= dt <= .25:
            self.warmth = self.support = self.lift = self.engaged = self.age = 0.
            self.recent_smile = 0.
            self.selected = self.last_beat = None
            self.value.fill(0.)
            self.balance.fill(0.)
            self.settle.fill(0.)
            self.residual.fill(0.)
            return
        self.recent_smile *= math.exp(-dt / 6.5)
        if raw.clock.stage != "speaking":
            self.age += dt
            if raw.clock.stage == "pre_speech" or self.age >= 9.:
                self.recent_smile = 0.
            self.warmth *= math.exp(-dt / (6.5 if raw.clock.stage == "listening" else 4.0))
            if self.age >= 9. or self.warmth < .001:
                self.warmth = 0.
        else:
            if self.age or self.speaker_turn != raw.clock.utterance_id:
                self.recent_smile = 0.
            self.speaker_turn = raw.clock.utterance_id
            self.age = 0.
            face = np.asarray(raw.l2_face)
            smile = face[_WARM].mean() - face[_CONFLICT].mean()
            signed = min(smile, 1.42 * face[_CHEEK].mean())
            aligned = _ease((signed - .085) / .104) * _ease((raw.l0_affect.valence - .008) / .078)
            goal = min(.465, max(0., smile) * 1.82) * float(aligned)
            tau = .158 if goal > self.warmth else .83
            if raw.l0_affect.valence < -.04 or signed < -.055:
                tau = .08
                self.recent_smile = 0.
            self.warmth += (goal - self.warmth) * -math.expm1(-dt / tau)
            if self.warmth < .0001:
                self.warmth = 0.

        # Capture the expression that actually made it through the speech
        # release. Do not keep a peak over a subsequent neutral ending, or
        # let a listening response teach itself to remain indefinitely.
        if raw.clock.stage in ("speaking", "post_speech"):
            last = np.asarray((shown or raw).l2_face)
            net = last[_WARM].mean() - last[_CONFLICT].mean()
            supported = min(net, 1.42 * last[_CHEEK].mean(), self.warmth)
            if raw.clock.stage == "speaking" and aligned > 0.:
                # The fast state rejects one-frame peaks. The slower trace
                # needs both that support and visible corner/cheek motion.
                seen = min(self.warmth, 1.82 * supported) * aligned
                self.recent_smile = max(self.recent_smile, seen)
            self.residual[:] = np.minimum(.32, last[_SMILE_FACE]) * _ease((supported - .055) / .115)
        elif raw.clock.stage == "listening" and self.age < 3.6:
            self.residual *= math.exp(-dt / 2.15)
        else:
            self.residual.fill(0.)

    def release(self, face):
        """Let the cheeks and corners relax together, even after the mic closes."""
        if not self.residual.any():
            return
        effort = max(face[_CLOSING].max(), face[_CONFLICT].mean())
        weight = (1. - _ease((effort - .05) / .105)) * (1. - _ease((self.age - 2.6) / 1.))
        face[_SMILE_FACE] = np.maximum(face[_SMILE_FACE], weight * self.residual)

    def apply(self, face):
        """Live listening only. Tongue and contact remain under speech control."""
        # Opposing cues and actual lip contacts always win. No displacement
        # enters the voice model or the next voiced frame.
        x = self.value[:_SIZE]
        current = face[SLOTS]
        face[SLOTS] = np.clip(current + x * np.clip(1. - current / .32, 0., 1.), 0., 1.)
        if self.lift > .0001:
            strength = min(.415, self.lift) * (1. - _ease(face[_CONFLICT].mean() / .055))
            face[_WARM] = np.maximum(face[_WARM], strength)
            face[_CHEEK] = np.maximum(face[_CHEEK], .665 * strength)
            # At the crest of a returning smile let the jaw rest a little
            # lower, unless the learned gesture is pressing the lips together.
            effort = face[_CLOSING].max()
            release = _ease((strength - .19) / .16) * (1. - _ease(effort / .115))
            face[_JAW] = max(face[_JAW], .078 * release)
