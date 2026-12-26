"""Short, causal overlap at a change of performer input on one output clock."""

import math
import re
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.bioframe import JOINT_NAMES
from runtime.listener_coordination import BROW_GROUPS, brow_release
from runtime.rig import FACE
from runtime.turn_face import SLOTS, ease, retention

SESSION_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9-]{0,63}$"


def valid_session(key):
    return key is None or (isinstance(key, str) and re.fullmatch(SESSION_PATTERN, key) is not None)


_CORNERS = np.array([FACE[i].startswith(("mouthSmile", "mouthFrown")) for i in SLOTS])
_SMILE = np.array([FACE[i].startswith("mouthSmile") for i in SLOTS])
_CHEEK = np.array([FACE[i].startswith("cheekSquint") for i in SLOTS])
_FROWN = _CORNERS & ~_SMILE
_INNER = np.array([FACE[i] == "browInnerUp" for i in SLOTS])
_BROW = [SLOTS.tolist().index(FACE.index(name)) for group in BROW_GROUPS for name in group]
# Carry only the relatively sustained regions. Eye widening and squinting
# may be brief events. They still participate in the short handoff below.
_REST = np.array([FACE[i].startswith(("brow", "cheekSquint", "mouthSmile", "mouthFrown")) for i in SLOTS])
_LIFETIME = np.array(
    [
        1.20 if corner else 2.65 if FACE[i].startswith("cheek") else 1.85
        for i, corner in zip(SLOTS, _CORNERS, strict=True)
    ]
)
_ROUND = [
    FACE.index(name)
    for name in ("mouthRollLower", "mouthFunnel", "mouthPucker", "mouthPressLeft", "mouthPressRight")
]


@dataclass
class Pose:
    ms: float
    face: np.ndarray
    body: Rotation

    @classmethod
    def read(cls, frame):
        return cls(
            frame.timestamp_ms,
            np.asarray(frame.l2_face)[SLOTS],
            Rotation.from_quat([frame.l1_body[j] for j in JOINT_NAMES]),
        )


class TurnContinuity:
    """Store only published poses. A cancelled or unplayed tail never enters this history."""

    def __init__(self, session, dialogue=None):
        if session is None or not valid_session(session):
            raise ValueError("invalid performance_session")
        self.session = session
        self.dialogue = dialogue
        self.previous = self.last = self.origin = None
        self.source = None
        self._speech_mean = None
        self._last_voice_ms = self._first_voice_ms = None
        self._mood = 0.0
        self._carry = None
        self._listening_lift = self._releasing_lift = None
        self.face_rate = self.spin = None

    def _begin(self, source):
        if self._last_voice_ms is not None:
            self._carry = None
            if self._last_voice_ms - self._first_voice_ms >= 120.0:
                self._carry = (self._speech_mean.copy(), self._last_voice_ms, self._mood)
        self._speech_mean = self._last_voice_ms = self._first_voice_ms = None
        self.source = source
        self.origin = self.last
        self._releasing_lift = self._listening_lift
        self.face_rate = self.spin = None
        if self.previous is None:
            return
        dt = (self.last.ms - self.previous.ms) / 1000
        if not 0.006 <= dt <= 0.080:
            return
        # Continue only a little of the observed velocity. Ignore impulses from
        # dropped frames, and take the shortest arc for equivalent +/- quaternions.
        self.face_rate = np.clip((self.last.face - self.previous.face) / dt, -1.2, 1.2)
        spin = (self.previous.body.inv() * self.last.body).as_rotvec() / dt
        self.spin = spin / np.maximum(1.0, np.linalg.norm(spin, axis=1, keepdims=True))

    def _settle(self, frame):
        """Use only previously published evidence. Never queue a phoneme across turns."""
        now = frame.timestamp_ms
        stage = frame.clock.stage
        floor = np.zeros(len(SLOTS))
        if self._last_voice_ms is not None and stage in ("post_speech", "listening"):
            age = max(0.0, (now - self._last_voice_ms) / 1000.0)
            if age >= 5.0:
                self._speech_mean = self._last_voice_ms = self._first_voice_ms = None
            else:
                strength = 0.65 * (1.0 - ease((age - 3.5) / 1.5)) * ease(age / 0.45)
                floor = self._speech_mean * strength * np.exp(-age / _LIFETIME)
        if self._carry is not None:
            prior, ms, mood = self._carry
            age = (now - ms) / 1000.0
            resumed = 0.0 if self._first_voice_ms is None else (now - self._first_voice_ms) / 1000.0
            if not 0.0 <= age < 5.0 or resumed >= 1.0:
                self._carry = None
            else:
                # A contrary intent can change the face at once. Neutral speech
                # can inherit a little of the previous cheek and brow tension.
                oppose = ease((-mood * frame.l0_affect.valence - 0.015) / 0.14)
                weight = 0.60 * (1.0 - oppose) * (1.0 - ease(resumed))
                weight *= 1.0 - ease((age - 3.5) / 1.5)
                residue = np.minimum(prior, 0.30) * weight * np.exp(-age / _LIFETIME)
                floor = np.maximum(floor, residue)
                if (self.dialogue and self.dialogue.contextual and stage == "listening"
                        and 0. <= age < 3. and self._first_voice_ms is None):
                    # Preserve a raised or furrowed brow while awaiting a reply.
                    # Only the turn just spoken contributes, never a predicted
                    # expression, a future word or an outbound microphone buffer.
                    obs = frame.listener_observation
                    if (obs is not None and not obs.directed and obs.cue >= 0
                            and self.dialogue.attending):
                        eyebrows = np.minimum(prior[_BROW], .60) * brow_release(age) * (1. - oppose)
                        floor[_BROW] = np.maximum(floor[_BROW], eyebrows)
                    # Only release a sustained, coordinated expression: a vowel
                    # pulling a corner on its own is not a reason to keep smiling.
                    signed = float(prior[_SMILE].mean() - prior[_FROWN].mean())
                    positive = signed > 0.
                    support = _CHEEK if positive else _INNER
                    corners = _SMILE if positive else _FROWN
                    conflict = _FROWN if positive else _SMILE
                    incoming = np.asarray(frame.l2_face)[SLOTS[conflict]].mean()
                    strength = ease((min(abs(signed), prior[support].mean()) - .065) / .095)
                    strength *= 1. - ease((incoming - .03) / .085)
                    if strength > 0.:
                        # Timings come from the rig's measured post-voice curves.
                        # Use absolute age so changing inputs cannot restart them.
                        tail = retention("after", age / self.dialogue.release)
                        release = np.minimum(prior, .30) * tail * strength
                        floor = np.maximum(floor, release * (corners | support))
        if not np.any(floor):
            return frame
        face = np.array(frame.l2_face, dtype=float)
        contact = max(frame.l3_organs.bilabial_seal, face[_ROUND].max())
        floor[_CORNERS] *= 1.0 - ease(contact / 0.35)
        extra = np.maximum(0.0, floor - face[SLOTS])
        # Leave room for genuine ongoing changes and do not re-trigger a blink.
        face[SLOTS[_REST]] += 0.85 * extra[_REST]
        return replace(frame, l2_face=face.tolist())

    def compose(self, frame, source):
        if source != self.source:
            self._begin(source)
        frame = self._settle(frame)
        if self.origin is None:
            return frame
        age = max(0.0, (frame.timestamp_ms - self.origin.ms) / 1000)
        if age >= 0.32:
            self.origin = None
            return frame
        origin = self.origin
        facial, body = origin.face, origin.body
        if self.spin is not None:
            travel = -0.055 * math.expm1(-age / 0.055)
            facial = np.clip(facial + self.face_rate * travel, 0.0, 1.0)
            body = body * Rotation.from_rotvec(self.spin * travel)
        # Do not copy jaw, seal, tongue, eye rotations, blink or breath. Release
        # the corners immediately where the arriving phone needs that space.
        face = np.asarray(frame.l2_face, dtype=float).copy()
        contact = max(frame.l3_organs.bilabial_seal, face[_ROUND].max())
        amount = 1.0 - ease(age / 0.32)
        change = amount * (facial - face[SLOTS])
        change[_CORNERS] *= 1.0 - ease(contact / 0.35)
        # A new request can interrupt a listening smile at its peak. Release
        # its extra displacement on the silent lead only. The 320 ms carry
        # below continues to use the underlying articulation, even if playback
        # starts immediately or was already late when we received a frame.
        if (self._releasing_lift is not None and frame.clock.stage == "pre_speech" and not frame.clock.sample_index
                and age < .15 and frame.l0_affect.valence >= -.04):
            change[_SMILE] += self._releasing_lift * (1. - ease(age / .15)) * (1. - ease(contact / .22))
        face[SLOTS] += change
        face[SLOTS[_SMILE]] = np.minimum(1., face[SLOTS[_SMILE]])
        target = Rotation.from_quat([frame.l1_body[j] for j in JOINT_NAMES])
        relative = (target.inv() * body).as_rotvec()
        qs = (target * Rotation.from_rotvec(amount * relative)).as_quat()
        joints = dict(zip(JOINT_NAMES, qs.tolist(), strict=True))
        if self.dialogue is not None:
            # The eyes already tracked these joints. The lower spine, arms and
            # hands still need the normal velocity-matched change of source.
            joints.update((name, frame.l1_body[name]) for name in self.dialogue.joints)
        return replace(
            frame,
            l2_face=face.tolist(),
            l1_body=joints,
        )

    def commit(self, frame, *, observed=None, articulation=None):
        self.previous, self.last = self.last, Pose.read(frame)
        self._listening_lift = None
        if articulation is not None:
            # An observed expression can carry across sources. The temporary
            # response to an accent must not enter the next word, even if the
            # speaker takes the floor less than 320 ms after listening.
            source = np.asarray(articulation.l2_face)[SLOTS]
            self._listening_lift = np.maximum(0., self.last.face[_SMILE] - source[_SMILE])
            self.last.face[_CORNERS] = source[_CORNERS]
        if frame.clock.stage != "speaking":
            return
        # The pre-blend expression belongs to this utterance. Learning from
        # the blended pose would feed our own residue into every later turn.
        raw = frame if observed is None else observed
        face = np.asarray(raw.l2_face, dtype=float)
        sample = face[SLOTS].copy()
        contact = max(raw.l3_organs.bilabial_seal, face[_ROUND].max())
        free = 1.0 - ease(contact / 0.35)
        mood = raw.l0_affect.valence
        if self._carry is not None and self._carry[2] * mood <= -0.155:
            self._carry = None
        dt = 0.0 if self._last_voice_ms is None else self.last.ms - self._last_voice_ms
        if self._last_voice_ms is None or not 0.0 <= dt <= 160.0:
            sample[_CORNERS] *= free
            self._speech_mean = sample
            self._first_voice_ms = self.last.ms
            self._mood = mood
        else:
            update = -math.expm1(-dt / 240.0)
            diff = sample - self._speech_mean
            diff[_CORNERS] *= free
            self._speech_mean += update * diff
            self._mood += update * (mood - self._mood)
        self._last_voice_ms = self.last.ms
