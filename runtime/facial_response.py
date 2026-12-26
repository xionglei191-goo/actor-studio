"""Bounded facial response after acting and before lip-to-enamel projection."""

import json
from functools import lru_cache

import numpy as np

from runtime.lip_support import LowerLipSupport
from runtime.oral_timing import coordinate_release
from runtime.rig import FACE, ROOT

_CORNERS = [FACE.index("mouthSmile" + s) for s in ("Left", "Right")]
_CHEEKS = [FACE.index("cheekSquint" + s) for s in ("Left", "Right")]
_EYES = [FACE.index("eyeSquint" + s) for s in ("Left", "Right")]
_BLINK = [FACE.index("eyeBlink" + s) for s in ("Left", "Right")]
_GROUP = _CORNERS + _CHEEKS + _EYES
_CHANNELS = ("rise_s", "fall_s", "cheek_gain", "lid_gain", "skew", "travel")
# Three 30 Hz frames cover a complete release at the strongest supported pull.
PREVIEW = 3


@lru_cache(maxsize=1)
def response_profiles():
    d = json.loads((ROOT / "assets/facial-response.json").read_bytes())
    if d["version"] != 1 or tuple(d["channels"]) != _CHANNELS:
        raise ValueError("Unsupported facial response profile")
    profiles = {"generic": d["generic"], **d["profiles"]}
    for row in profiles.values():
        if len(row) != len(_CHANNELS) or not np.isfinite(row).all() or min(row[:2]) <= 0:
            raise ValueError("Invalid facial response parameters")
    return profiles


def _compress(x, knee, width):
    return np.minimum(x, knee) + width * np.tanh(np.maximum(x - knee, 0.0) / width)


class Response:
    """One velocity and tension per side for each of the three muscle groups."""

    def __init__(self, profile, samples):
        self.samples = samples
        self.dt = 1.0 / (30 * samples)
        rise, fall, self.cheek, self.lid, self.skew, travel = response_profiles()[profile]
        # Recorded peak widths include preparation and hold. Use their ratios
        # to tune the shorter, critically damped response around the acting target.
        self.rise = np.array([0.044, 0.066, 0.055]).repeat(2) * np.clip(rise / 0.21, 0.7, 1.4)
        self.fall = np.array([0.061, 0.138, 0.105]).repeat(2) * np.clip(fall / 0.23, 0.72, 1.55)
        self.range = float(np.clip(1.0 + 0.5 * (travel - 0.22), 0.91, 1.09))
        self.position = None
        self.velocity = np.zeros(6)

    def _integrate(self, goal):
        if self.position is None:
            self.position = goal.copy()
        # Exact solution for a constant goal over dt. No Euler overshoot at 30 Hz.
        error = self.position - goal
        omega = 2.0 / np.where(error > 0, self.fall, self.rise)
        decay = np.exp(-omega * self.dt)
        b = self.velocity + omega * error
        value = goal + (error + self.dt * b) * decay
        self.velocity = (self.velocity - omega * self.dt * b) * decay
        lo = np.minimum(self.position, goal)
        hi = np.maximum(self.position, goal)
        self.velocity[(value < lo) | (value > hi)] = 0.0
        self.position = np.clip(value, lo, hi)

    def apply(self, face, warmth, count):
        """Future rows constrain release, but do not advance any state."""
        if not count:
            return
        joy = np.repeat(np.clip(warmth, 0.0, 1.0), self.samples)[:, None]
        targets = face[:, _GROUP].astype(float)
        x = targets[:, :2]
        # Compress only high pulls. Preserve the sign and timing of tiny movements.
        x[:] = _compress(x, 0.245 + 0.055 * joy, (0.108 + 0.009 * joy) * self.range)
        x[:] += np.maximum(0.0, x - 0.065) * np.array([1.0, -1.0]) * self.skew * 0.34
        # Limit the reachable amplitude to the travel available in the preview.
        np.clip(x, 0.0, 4.2 * PREVIEW / 30.0, out=x)
        # On the portrait a large bilateral pull with an almost seated jaw
        # pushes the lower lip through the incisors. Restrict the pull only
        # in the last small portion of the hinge travel. Preserve cheek drive.
        jaw = np.clip((face[:, FACE.index("jawOpen")] - 0.003) / 0.024, 0.0, 1.0)
        limit = 0.23 + 0.19 * jaw * jaw * (3.0 - 2.0 * jaw)
        allowed = np.minimum(x, limit[:, None])
        ceiling = allowed.copy()
        # Backward reachability envelope. Apply it only to the expressive
        # corners. A closure/rounding command can never be delayed by a spring.
        step = 4.20 * self.dt
        for lag in range(1, min(len(x), PREVIEW * self.samples + 1)):
            ceiling[:-lag] = np.minimum(ceiling[:-lag], allowed[lag:] + step * lag)
        rows = count * self.samples
        blink = face[:rows, _BLINK]
        for i, goal in enumerate(targets[:rows]):
            prev = self.position
            # Shared sustained recruitment. No feedback from phonetic narrowing
            # into the cheek or the orbital muscles.
            drive = np.maximum(goal[:2] - 0.06, 0.0)
            goal[2:4] = _compress(goal[2:4], 0.20, 0.16)
            goal[4:] = _compress(goal[4:], 0.18, 0.14)
            goal[2:4] += np.maximum(drive * self.cheek - goal[2:4], 0.0) * 0.48
            goal[4:] += np.maximum(drive * self.lid - goal[4:], 0.0) * 0.34
            self._integrate(goal)
            # Keep the onset of an already smooth performance. Only the portion
            # that can reach the next mouth constraint may appear on the rig.
            pull = np.minimum(ceiling[i], 0.48 * self.position[:2] + 0.52 * goal[:2])
            if prev is not None:
                pull = np.minimum(pull, prev[:2] + self.dt * 2.8)
            # Reset stored outward velocity at a contact to avoid a rebound.
            self.velocity[:2][pull < self.position[:2]] = 0.0
            self.position[:2] = pull
            face[i, _CORNERS] = pull
            face[i, _CHEEKS] = 0.78 * self.position[2:4] + 0.22 * goal[2:4]
            room = 1.0 - np.clip(blink[i] * 2.0, 0.0, 1.0)
            face[i, _EYES] += room * (0.72 * self.position[4:] + 0.28 * goal[4:] - face[i, _EYES])


class FacialStream:
    """Hold only the preview tail. All columns use the 30 Hz row clock.

    Native arrays have two samples per row. This keeps tongue, contact, pose,
    breathing and high-rate residuals together through arbitrary chunk boundaries.
    """

    def __init__(self, profile, use_native, *, oral_timing=True):
        self.oral_timing = oral_timing
        self.support = LowerLipSupport(1)
        self.native_support = LowerLipSupport(2) if use_native else None
        self.face = Response(profile, 1)
        self.native = Response(profile, 2) if use_native else None
        self.tail = {}

    def push(self, data, final=False):
        if self.tail:
            if not data:
                data = self.tail
            else:
                data = {
                    k: (
                        None
                        if v is None
                        else self.tail[k] + v
                        if isinstance(v, list)
                        else np.concatenate((self.tail[k], v))
                    )
                    for k, v in data.items()
                }
        if not data:
            return {}
        n = len(data["motion"])
        count = n if final else max(0, n - PREVIEW)
        warmth = data["affect"][:, 0]
        self.face.apply(data["motion"][:, :51], warmth, count)
        if self.native is not None:
            self.native.apply(data["native"].reshape(2 * n, 51), warmth, count)
        if self.oral_timing and count and "speech_gate" in data:
            coordinate_release(data["motion"][:, :51], data, count, 1)
            if self.native is not None:
                coordinate_release(data["native"].reshape(2 * n, 51), data, count, 2)
        self.tail = {} if final else {k: None if v is None else v[count:].copy() for k, v in data.items()}
        if not count:
            return {}
        emitted = {k: None if v is None else v[:count] for k, v in data.items()}
        # Advance tissue state only for samples actually sent to the player.
        if self.oral_timing and "lip_support" in emitted:
            self.support.apply(emitted["motion"][:, :51], emitted, self.tail)
            if self.native_support is not None:
                self.native_support.apply(emitted["native"].reshape(2 * count, 51), emitted, self.tail)
        return emitted
