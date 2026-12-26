"""Choose a learned H body style by the pose it predicts, before speech starts."""
from functools import lru_cache
import math

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.bioframe import JOINT_NAMES
from runtime.dialogue_motion import COORDINATED_JOINTS
from runtime.features import AudioFrames
from runtime.rig import quaternions

_JOINTS = [JOINT_NAMES.index(name) for name in COORDINATED_JOINTS]


@lru_cache(maxsize=1)
def _probe():
    from runtime.bioframe_stream import _NEUTRAL_FRAME_219

    # H is recurrent. A zero feature vector is *not* silence in its log-mel space.
    signal = AudioFrames(24000).push(np.zeros(9 * 800, dtype="f"))
    rest = Rotation.from_quat(_NEUTRAL_FRAME_219[51:].reshape(-1, 4)[_JOINTS])
    return signal[None], rest.inv()


def posture_cost(poses, stance, reply):
    """Compare neutral-relative rotations in degrees, in the actor's local rig."""
    present, recent = stance
    # Preserve the listener's line of regard. Avoid accumulating the last
    # sustained lean on every turn, even when repeating an identical answer.
    goal = .72 * present - .32 * recent
    goal = np.clip(goal, -3., 3.)
    # Positive local X lowers the chin. This is a preference for an initial
    # resting pose, not a timed nod. H generates the whole moving performance.
    goal[0, 0] += {"loss": 3.6, "relief": -2.5, "joy": -2.0}.get(reply, 0.)
    distance = poses - goal
    # Shoulder excursions are larger and the portrait rig attenuates them.
    weights = np.array([1., .33, .30, .09, .09])
    return (np.square(distance).sum(axis=2) * weights).sum(axis=1)


def select_body_style(runner, seed, state, embedding, stance, reply, *, onset=None, delivery=None):
    """Use already available acoustic centres, with disposable recurrent state."""
    audio, rest_inv = _probe()
    if onset is not None and len(onset):
        audio = np.ascontiguousarray(onset[None, :6], dtype="f")
    # Include the actor's original sample first. All proposals are drawn from
    # the same prior as normal H inference, independently of network chunks.
    proposals = np.random.default_rng(seed).standard_normal((12, 1, 12)).astype("f")
    if delivery is not None:
        # Keep the legacy alternatives and add a small independent sample from
        # the same prior for this utterance. Neither changes the voice seed.
        candidates = np.random.default_rng([seed, delivery.seed]).standard_normal(proposals.shape)
        proposals = np.concatenate((proposals, candidates.astype("f")))
    poses = []
    for noise in proposals:
        out, _ = runner.run(None, dict(audio=audio, state=state, style_noise=noise,
                                       embedding=embedding))
        q = quaternions(out[0, -1, 51:].reshape(-1, 6)[_JOINTS])
        poses.append((rest_inv * Rotation.from_quat(q)).as_rotvec())
    poses = np.degrees(poses)
    if delivery is None:
        return proposals[np.argmin(posture_cost(poses, stance, reply))]
    # Some openings give a common offset (e.g. a downward pitch) to *all*
    # styles. A literal zero would repeatedly pick the same extreme sample.
    relative = poses - .78 * np.median(poses, axis=0)
    relative[:, 0] -= delivery.preference()
    kind = None if delivery.quality is not None else reply
    return proposals[np.argmin(posture_cost(relative, stance, kind))]


class Delivery:
    """An acting intention for a conversational turn. It has no timed poses.

    A note can describe how to address the partner without changing the
    emotion sent to the voice and speech models. The utterance's own sound
    then determines the timing and strength of the physical response.
    """
    def __init__(self, plan, note, reply, stance):
        from runtime.dialogue_intent import delivery_quality

        self.quality = delivery_quality(note or "")
        self.question = bool(plan.discourse_cues.get("question"))
        self.care = reply in ("loss", "concern") or plan.valence < -.13
        self.light = self.quality in ("playful", "amused") and not self.care
        self.soft = self.quality in ("quiet", "reserved")
        self.reserved = self.quality == "reserved"
        self.incident = self.question and not (self.light or self.care)
        from runtime.phrase_intent import PROFILES
        self.scale = PROFILES[plan.expressivity]
        self.seed = plan.gaze_seed
        # Carry the *shown* tilt when comfortable. At a strong lean use the
        # other direction for balance, rather than accumulating rotations.
        lateral = 0. if stance is None else stance[0][0, 2] - .72 * stance[1][0, 2]
        self.side = (math.copysign(1., lateral) if .6 < abs(lateral) < 2.6
                     else -math.copysign(1., lateral) if abs(lateral) >= 2.6
                     else 1. if self.seed & 1 else -1.)
        self.effort = self.pause = self.voiced = self.pitch = 0.
        self.follow = np.zeros(4)
        self.down = 0.
        self.in_phrase = False

    def preference(self):
        # Relative to the median opening predicted by H, in local degrees.
        pitch = (1.65 * self.care + .85 * self.soft - 1.45 * self.light - 1.05 * self.incident)
        tilt = 1.15 * self.light + .66 * self.soft + .48 * self.incident
        return np.array([pitch, -.48 * self.side * tilt, self.side * tilt])

    def _listen_to_self(self, sample):
        level, pitch, harmonic = map(float, sample[64:67])
        sound = min(1., max(0., (level + .52) / 1.42))
        active = level > -.57
        voiced = active and harmonic > .28
        if voiced:
            if self.voiced <= 0.:
                self.pitch = pitch
            self.pitch += .08 * (pitch - self.pitch)
            self.voiced += 1./30
        rise = min(1., max(-1., pitch - self.pitch)) if voiced else 0.
        accent = min(1., max(0., sound - self.effort) + .48 * abs(rise))
        self.effort += .09 * (sound - self.effort)
        self.pause = 0. if active else self.pause + 1./30
        self.in_phrase |= self.voiced >= .14
        # Let the gaze leave first in a considered pause. A single unvoiced
        # consonant and initial silence cannot initiate an aside.
        release = min(1., max(0., (self.pause - .085) / .12)) if self.in_phrase else 0.
        self.down += (.28 if release > self.down else .14) * (release - self.down)
        sustained = min(1., self.voiced / .26)
        target = np.array([sustained * (.66 + .34 * self.effort), accent, rise, self.down])
        self.follow += [.115, .24, .16, .12] * (target - self.follow)
        return self.follow.copy()

    def apply(self, motion, features, attention):
        """Use the available audio at the speech clock, before the binocular solve."""
        if not (self.light or self.soft or self.incident or self.care):
            return attention
        from runtime.action_director import _apply_joint_rotvec_offsets

        body, accent, pitch, pause = np.stack([self._listen_to_self(f) for f in features]).T
        # A private line tends to come closer. A joke yields the space on its
        # accents. The chest supports the head but does not echo each syllable.
        close = (self.soft * 1.05 + self.incident * .6 + self.care * .55) * body
        lift = self.light * (.7 * body + 1.55 * accent)
        tilt = self.side * (.92 * close + 1.12 * lift)
        glance = (self.reserved * .48 * body + (.75 * self.soft + .36 * self.care) * pause)
        lean = close - .48 * lift
        neck = np.column_stack((
            1.9 * glance - .82 * lift - .92 * self.incident * body - 1.4 * pitch,
            -1.54 * tilt + 1.82 * self.side * glance,
            1.56 * tilt + .6 * self.side * pitch))
        trunk = np.column_stack((.92 * lean, -.76 * tilt, .66 * tilt))
        shoulder = np.column_stack((.45 * lean, .64 * lean, 1.10 * tilt))
        base = {"Head": neck, "Spine2": trunk, "Spine1": .53 * trunk,
                "LeftShoulder": shoulder, "RightShoulder": shoulder * (-1., -1., 1.)}
        shifts = {name: np.deg2rad(delta * self.scale) for name, delta in base.items()}
        motion[:, 51:] = _apply_joint_rotvec_offsets(motion[:, 51:], shifts)

        # Small eyebrow movement shares the same accent. No phoneme, blink,
        # tongue, or lip target is passed through this path.
        brow = (.105 * self.incident + .076 * self.light) * (accent + .44 * np.maximum(pitch, 0.))
        brow += self.soft * (.047 * body + .05 * pause)
        motion[:, 2] += (1. - motion[:, 2]) * self.scale * brow
        if self.light or self.incident:
            for j, sign in ((3, 1.), (4, -1.)):
                motion[:, j] += (1. - motion[:, j]) * (.82 + .25 * self.side * sign) * self.scale * brow

        if not self.soft and not self.care:
            return attention
        result = np.zeros((len(features), 5), "f") if attention is None else attention.copy()
        available = (1. - result[:, 0]) * np.minimum(.78, self.scale * glance)
        total = result[:, 0] + available
        prior = result[:, :1] * result[:, 1:3]
        target = np.array([self.side * 8., -11.])
        result[:, 1:3] = (prior + available[:, None] * target) / np.maximum(1.e-7, total[:, None])
        result[:, 0] = total
        return result
