"""Causal local-portrait expression profile. The articulation and ocular solvers retain authority."""

import hashlib
from functools import lru_cache

import numpy as np

from runtime.performance_motion import Dynamics
from runtime.personal_motion import context_rows
from runtime.rig import FACE, ROOT

PROFILE = ROOT / "assets/expression-state.npz"
SLOTS = np.array([43, 44, 18, 19, 2, 3, 4, 0, 1, 27, 28, 29, 30])
NAMES = tuple(FACE[i] for i in SLOTS) + ("pitch", "yaw", "roll")
SCALE = np.array(
    [0.16, 0.16, 0.14, 0.14, 0.24, 0.24, 0.24, 0.035, 0.035, 0.03, 0.03, 0.025, 0.025, 2.4, 2.6, 2.8],
    dtype="f",
)
WIDTH, MEMORY = 48, 32
PAIRS = ((0, 1), (2, 3), (5, 6), (7, 8), (9, 10), (11, 12))


def fingerprint():
    return hashlib.sha256((ROOT / "assets/expression-dynamics.npz").read_bytes()).hexdigest()


@lru_cache(maxsize=2)
def weights(path=PROFILE):
    with np.load(path, allow_pickle=False) as data:
        w = dict(data)
    sizes = {
        "mean": (15,),
        "std": (15,),
        "slow.weight": (16, MEMORY),
        "slow.bias": (16,),
        "fast.weight": (16, WIDTH),
        "fast.bias": (16,),
        "events.weight": (3, MEMORY + WIDTH),
        "events.bias": (3,),
        "skew": (6,),
        "release": (3,),
    }
    for prefix, n, k in [("detail", 15, WIDTH), ("state", WIDTH, MEMORY)]:
        for tag, size in [("ih", n), ("hh", k)]:
            sizes[f"{prefix}.weight_{tag}_l0"] = (3 * k, size)
            sizes[f"{prefix}.bias_{tag}_l0"] = (3 * k,)
    for key in ("speech", "pause"):
        sizes.update({key + "_A": (32, 16), key + "_B": (16, 16), key + "_scale": (16,)})
    if (
        int(w.get("version", 0)) != 1
        or tuple(w.get("names", ())) != NAMES
        or str(w.get("base_hash", "")) != fingerprint()
        or any(k not in w or w[k].shape != s or not np.isfinite(w[k]).all() for k, s in sizes.items())
        or np.any(w["std"] <= 0)
        or (w["release"] <= 0).any()
    ):
        raise ValueError("Incompatible expression profile")
    for key in ("speech", "pause"):
        companion = np.vstack([w[key + "_A"].T, np.eye(16, 32)])
        if np.max(abs(np.linalg.eigvals(companion))) >= 0.985 or np.any(w[key + "_scale"] <= 0):
            raise ValueError("Unstable expression dynamics")
    for value in w.values():
        value.flags.writeable = False
    return w


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


class SpeakerReference:
    """Causal voiced spectral and prosodic reference, preserved across packet boundaries."""

    def __init__(self):
        self.history = np.zeros((1, 16))

    def apply(self, z, confidence=False):
        from scipy.signal import lfilter

        if not len(z):
            return z.copy()
        # Silent bins must not drag the pitch or spectral reference to the noise floor.
        valid = ((z[:, 6] > 0.35) & (z[:, 4] > -0.45)).astype(float)
        accum, self.history = lfilter(
            [1.0], [1.0, -0.993], np.c_[valid[:, None] * z, valid], axis=0, zi=self.history
        )
        mean = accum[:, :15] / np.maximum(accum[:, 15:], 1.0e-6)
        out = z.copy()
        out[:, :4] -= mean[:, :4]
        out[:, 4] -= mean[:, 4]
        out[:, 5] = np.where(z[:, 6] > 0.22, z[:, 5] - mean[:, 5], 0.0)
        if confidence:
            out[:, 6] -= mean[:, 6]
        out[:, 7:] -= mean[:, 7:]
        return out


class Predictor:
    """30 Hz. Separate slow level, fast detail and evidence for hold/onset/release."""

    def __init__(self, path=PROFILE):
        self.w = weights(path)
        self.base = Dynamics()
        self.reference = SpeakerReference()
        self.detail = np.zeros(WIDTH, "f")
        self.state = np.zeros(MEMORY, "f")

    def _cell(self, x, h, name):
        w = self.w
        r, z, n = (w[name + ".weight_ih_l0"] @ x + w[name + ".bias_ih_l0"]).reshape(3, -1)
        hr, hz, hn = (w[name + ".weight_hh_l0"] @ h + w[name + ".bias_hh_l0"]).reshape(3, -1)
        h += (1.0 - sigmoid(z + hz)) * (np.tanh(n + sigmoid(r + hr) * hn) - h)

    def predict(self, x, base=None):
        x = np.asarray(x, dtype="f")
        if x.ndim != 2 or x.shape[1] != 67 or not np.isfinite(x).all():
            raise ValueError("Expected 30 Hz audio features with 67 finite values")
        z = context_rows(x, self.base.predict(x) if base is None else base)
        w = self.w
        if bool(w.get("relative", False)):
            z = self.reference.apply(z, bool(w.get("augment", False)))
        values = np.clip((z - w["mean"]) / w["std"], -4.0, 4.0)
        result = np.empty((len(x), 35), dtype="f")
        for i, row in enumerate(values):
            self._cell(row, self.detail, "detail")
            self._cell(self.detail, self.state, "state")
            result[i, :16] = w["slow.weight"] @ self.state + w["slow.bias"]
            result[i, 16:32] = w["fast.weight"] @ self.detail + w["fast.bias"]
            result[i, 32:] = sigmoid(
                w["events.weight"] @ np.concatenate([self.detail, self.state]) + w["events.bias"]
            )
        return result
