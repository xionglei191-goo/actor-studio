"""Display-clock coordination for a live conversation, upstream of the eyes.

The speech model still owns articulation. The listening decoder owns visible
responses. Keep a bounded trace of observed reactions through the quiet gap
between those sources, without advancing on synthesis or ASR work.
"""
import math
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.expressive_motion import ListeningMotion, MOTION_SLOTS
from runtime.facial_response import response_profiles
from runtime.listener_coordination import ListeningGesture
from runtime.rig import FACE
from runtime.turn_face import ease

COORDINATED_JOINTS = ("Head", "Spine2", "Spine1", "LeftShoulder", "RightShoulder")
# The underlying model already generates correlated head and shoulder gestures.
# Let the trunk settle a little later. These limits apply to whole joints, not axes.
_SPEED = np.deg2rad([56., 22., 17., 19., 19.])
_LAG = np.array([.034, .055, .065, .070, .070])
_YIELD = np.array([.37, .42, .43, .45, .45])
# A different time scale for settling posture and for finishing a gesture.
_REST_TIME = np.array([3.4, 5.2, 5.8, 4.5, 4.5])
_REST_LIMIT = np.deg2rad([4.0, 2.6, 2.2, 2.4, 2.4])
_REGION = [i for i, n in enumerate(FACE) if n.startswith(("brow", "cheekSquint", "eyeSquint"))]
_BROWS = np.array([FACE[i].startswith("brow") for i in _REGION])
_SQUINT = np.array([FACE[i].startswith("eyeSquint") for i in _REGION])
_CHEEK = np.array([FACE[i].startswith("cheekSquint") for i in _REGION])
# Only the learned brow, orbital and cheek motion can fill gaps. No eyelid closure,
# widening, lip corner, phoneme or tongue target can enter this layer.
_QUIET_MAP = [list(MOTION_SLOTS).index(i) for i in _REGION]
_SMILE = [FACE.index("mouthSmile" + s) for s in ("Left", "Right")]
_FROWN = [FACE.index("mouthFrown" + s) for s in ("Left", "Right")]


class DialogueMotion:
    joints = COORDINATED_JOINTS

    def __init__(self, profile, seed, *, retain_posture=True):
        from runtime.bioframe import JOINT_NAMES
        from runtime.bioframe_stream import _NEUTRAL_FRAME_219

        neutral = _NEUTRAL_FRAME_219[51:].reshape(-1, 4)
        self.rest = Rotation.from_quat([neutral[JOINT_NAMES.index(j)] for j in self.joints])
        self.retain_posture = retain_posture
        self.contextual = True
        self.orient = np.zeros((3, 2))
        self.spoken = np.zeros((len(self.joints), 3))
        self.last_exchange_ms = None
        self.offset = np.zeros((len(self.joints), 3))
        self.profile = profile
        profiles = response_profiles()
        rise, fall = profiles[profile][:2]
        self.attack, self.release = np.clip(np.array([rise, fall]) / profiles["generic"][:2], .75, 1.4)
        self.quiet = ListeningMotion(seed=seed)
        self.gesture = ListeningGesture(seed)
        self.attending = False
        self.trace = np.zeros(len(_REGION))
        self.tone = 0.
        self.last_ms = self.last_heard_ms = None
        self.previous = self.base = None
        self.stage = self.origin = None
        self.elapsed = 0.
        self.last = None
        self.quiet_level = 0.
        self.waiting_support = None
        self.small = np.zeros(len(_REGION))

    def stance(self):
        """Read a snapshot for synthesis without committing any future action."""
        if not self.contextual or self.previous is None or self.last_exchange_ms is None:
            return None
        age = (self.last_ms - self.last_exchange_ms) / 1000.
        if not 0. <= age < 12.:
            return None
        present = np.degrees((self.rest.inv() * self.previous).as_rotvec())
        return present, self.spoken.copy()

    def prepare_body(self, body, dt, stage, *, lead=None, focus=None, observation=None, live_reply=False):
        """Resolve the actual head pose before one binocular step, never after it."""
        dt = min(max(dt, .0001), .25)
        waiting = stage == "pre_speech" and (lead is None or lead > .24)
        listening = stage == "listening"
        level = float(listening or waiting)
        self.quiet_level += (level - self.quiet_level) * -math.expm1(-dt / (.22 if level else .06))
        # One continuous residual stream across changes of input. Silence is not
        # evidence for a particular attitude or a reason to trigger a gesture.
        delta = self.quiet.sample(dt) * self.quiet_level
        self.small = delta[_QUIET_MAP]
        target = Rotation.from_quat([body[name] for name in self.joints])
        support = np.zeros((len(self.joints), 3))
        support[0] = delta[15:18]
        support[1:3] = np.array([.17, .09])[:, None] * delta[18:]
        # A scripted pickup has its own timing. Use the uninterrupted
        # listening detail only during an open-ended automatic response.
        quiet = np.deg2rad(support[:3]) if waiting and live_reply else None
        if quiet is None:
            self.waiting_support = None
        self.attending = listening and self.contextual and observation is not None
        if self.contextual:
            pose = np.zeros(3)
            if self.attending and self.previous is not None:
                pose = np.degrees((self.rest[0].inv() * self.previous[0]).as_rotvec())
            movement = self.gesture.advance(dt, observation if self.attending else None, pose)
            if self.attending:
                support[[0, 1, 3, 4]] += movement
                support[2] += .35 * movement[1]
            # The eyes can move at once. Only a sustained fixation recruits the
            # neck and then the thorax. Release through the change of speaker.
            x, y = focus or (0., 0.)
            goal = np.degrees(np.arctan2([-y, x], 920.))
            for i, tau in enumerate((.080, .145, .265)):
                self.orient[i] += (goal - self.orient[i]) * -math.expm1(-dt / tau)
                goal = self.orient[i]
            support[0, :2] += .40 * self.orient[1]
            support[1, :2] += .13 * self.orient[2]
            support[2, :2] += .08 * self.orient[2]
        target = target * Rotation.from_rotvec(np.deg2rad(support))
        if self.previous is not None:
            # A change of speaker is not an instruction to sit up straight.
            # Keep a bounded part of the *published* posture. Express new
            # gestures around it and let a long silence release it completely.
            if self.retain_posture:
                if listening and self.stage != stage:
                    residual = (self.rest.inv() * self.previous).as_rotvec()
                    angle = np.linalg.norm(residual, axis=1)
                    scale = np.minimum(.72, _REST_LIMIT / np.maximum(angle, 1.e-8))
                    self.offset = residual * scale[:, None]
                if listening or waiting:
                    self.offset *= np.exp(-dt / (_REST_TIME * self.release))[:, None]
                else:
                    self.offset *= math.exp(-dt / (.18 * self.attack))
                target = target * Rotation.from_rotvec(self.offset)
            # Yield the floor without abruptly turning to the listener's
            # reference pose. Keep both shoulders on the slower return.
            if listening:
                if self.stage != stage:
                    self.origin = self.previous
                    self.elapsed = 0.
                if self.origin is not None:
                    self.elapsed += dt
                    u = np.minimum(1., self.elapsed / (_YIELD * self.release))
                    relative = (self.origin.inv() * target).as_rotvec()
                    target = self.origin * Rotation.from_rotvec(relative * (u*u*(3.-2.*u))[:, None])
                    if u.min() >= 1.:
                        self.origin = None
            # Wait with the listener's head pose. Do not race to neutral and
            # start a second turn towards speech during a device/decoder wait.
            lag = _LAG * (self.release if listening or waiting else self.attack)
            if waiting:
                lag = lag + .62 * self.release
            elif listening or stage == "post_speech":
                lag = lag + .020 * self.release
            d = (self.previous.inv() * target).as_rotvec()
            rate = -np.expm1(-dt / lag)
            if quiet is not None:
                # The long settling time holds the listening posture. Only
                # the change in the learned neck/trunk residual needs its
                # ordinary listening bandwidth. Account for the part already
                # in the target, without adding the same rotation twice.
                if self.waiting_support is None:
                    self.waiting_support = quiet
                else:
                    fast = -np.expm1(-dt / ((_LAG[:3] + .020) * self.release))
                    change = quiet - self.waiting_support
                    self.waiting_support += change * fast[:, None]
                    d[:3] += change * (fast / rate[:3] - 1.)[:, None]
            step = np.minimum(rate, _SPEED * dt / np.maximum(np.linalg.norm(d, axis=1), 1e-8))
            target = self.previous * Rotation.from_rotvec(d * step[:, None])
        self.base = target
        return {**body, **dict(zip(self.joints, target.as_quat().tolist(), strict=True))}

    def compose(self, frame):
        now = frame.timestamp_ms
        dt = (now - self.last_ms) / 1000 if self.last_ms is not None else 0.
        face = np.asarray(frame.l2_face, dtype=float)
        if self.contextual and frame.clock.stage == "listening" and frame.l3_organs.bilabial_seal <= .001:
            if frame.l0_affect.valence >= -.04 and (self.attending or frame.listener_observation is None):
                self.gesture.release(face)
            if self.attending and frame.listener_observation is not None:
                self.gesture.apply(face)
        target = face[_REGION].copy()
        if self.last_heard_ms is not None:
            age = max(0., (now - self.last_heard_ms) / 1000.)
            opposition = ease((-self.tone * frame.l0_affect.valence - .01) / .12)
            retention = math.exp(-age / (1.12 * self.release)) * (1. - ease((age - 2.) / 1.))
            weight = .78 * retention * (1. - opposition)
            target = np.maximum(target, self.trace * weight)
        # High muscular drive crowds out the small resting variations.
        target += self.small * np.clip(1. - target / .10, 0., 1.)
        if self.contextual and frame.clock.stage != "listening":
            # The portrait rig lifts the lower lid again from cheek activation.
            # Ease that overlap during a smile without touching either eyelid,
            # the blink generator, or expressive squints on a concerned face.
            warmth = ease((frame.l0_affect.valence - .01) / .08)
            warmth *= ease((target[_CHEEK].mean() - .115) / .12)
            if warmth:
                target[_SQUINT] -= .64 * warmth * np.maximum(0., target[_SQUINT] - .052)
                target[_CHEEK] -= .52 * warmth * np.maximum(0., target[_CHEEK] - .16)
        # Compress only the extremes of the brows. The trained onset and small
        # movements stay intact. Never low-pass an actual blink or a contact.
        high = target[_BROWS]
        target[_BROWS] = np.minimum(high, .42) + .22 * np.tanh(np.maximum(high - .42, 0.) / .22)
        if self.last is not None and 0. < dt <= .15:
            old = self.last
            rate = np.where(target > old, 3.0 / self.attack, 3.4 / self.release)
            target = old + np.clip(target - old, -dt * rate, dt * rate)
        face[_REGION] = np.clip(target, 0., 1.)
        return replace(frame, l2_face=face.tolist())

    def commit(self, frame, raw, *, live, recorded=False):
        """Only source observations from a successfully published frame enter memory."""
        now = frame.timestamp_ms
        dt = 0. if self.last_ms is None else (now - self.last_ms) / 1000.
        self.last_ms = now
        if self.contextual:
            self.gesture.commit(raw, dt, recorded, shown=frame)
        self.stage = frame.clock.stage
        self.last = np.asarray(frame.l2_face)[_REGION]
        self.previous = (Rotation.from_quat([frame.l1_body[j] for j in self.joints])
                         if recorded else self.base)
        if recorded or not 0. <= dt <= .25:
            self.last_exchange_ms = None
            self.spoken.fill(0.)
            self.orient.fill(0.)
        elif self.contextual and self.previous is not None:
            if self.stage == "speaking":
                pose = np.degrees((self.rest.inv() * self.previous).as_rotvec())
                self.spoken += (pose - self.spoken) * -math.expm1(-dt / .65)
                self.last_exchange_ms = now
            else:
                self.spoken *= math.exp(-dt / 7.)
                if live and frame.listener_focus_mm not in (None, (0., 0.)):
                    self.last_exchange_ms = now
        if self.last_heard_ms is not None and (now - self.last_heard_ms >= 3000. or dt > .25):
            self.trace.fill(0.)
            self.tone = 0.
            self.last_heard_ms = None
        if live and frame.clock.stage == "listening":
            face = np.asarray(raw.l2_face)
            source = np.minimum(face[_REGION], .20)
            # Evidence comes from the actor's own visible response, never from
            # a guess that a listener shares the other person's mood.
            tone = float(np.clip((face[_SMILE].mean() - face[_FROWN].mean()) * 6., -1., 1.))
            if source.max() > .009:
                alpha = -math.expm1(-min(max(dt, 0.), .08) / (.13 * self.attack))
                self.trace += alpha * (source - self.trace)
                self.tone += alpha * (tone - self.tone)
                self.last_heard_ms = now
        elif frame.clock.stage == "speaking":
            if self.tone * frame.l0_affect.valence < -.12:
                self.trace.fill(0.)
                self.last_heard_ms = None
                self.tone = 0.
