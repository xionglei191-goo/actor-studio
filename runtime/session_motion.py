"""Optional long-recording motion profile with distinct speech and quiet motion statistics."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from runtime.bioframe import validate_bioframe
from runtime.features import offline
from runtime.personal_motion import PersonalMotion, compose

# Coefficient units for the face, degrees for the head. Limit only the additive profile.
LIMIT = np.array([0.069, 0.038, 0.042, 1.7, 1.15, 1.95])
GAIN = np.array([1.52, 2.65, 1.28, 1.28, 1.06, 1.28])


class SessionMotion(PersonalMotion):
    """Keep one instance across the entire utterance, including periods without speech."""

    def __init__(self, path, seed=23):
        super().__init__(path, seed)
        w = self.w
        if int(w.get("regime_version", 0)) != 1:
            raise ValueError("Missing speech and quiet motion profile")
        for key in ("var", "quiet"):
            if any(
                w[key + s].shape != shape
                for s, shape in [("_A", (10, 5)), ("_B", (5, 5)), ("_scale", (5,))]
            ):
                raise ValueError("Invalid temporal motion parameters")
            mat = np.vstack((w[key + "_A"].T, np.c_[np.eye(5), np.zeros((5, 5))]))
            if np.max(np.abs(np.linalg.eigvals(mat))) >= 0.97 or np.any(w[key + "_scale"] <= 0.0):
                raise ValueError("Unstable temporal motion profile")
        self.quiet_history = np.zeros(10)
        self.quiet = 0.0

    def offsets(self, x, *, variation=0.32):
        if not 0 <= variation <= 1:
            raise ValueError("variation must be within [0,1]")
        x = np.asarray(x, dtype="f")
        moves = self.predict(x) * self.w["scale"]
        out = np.zeros((len(x) * 2, 6))
        w = self.w
        for i, move in enumerate(moves):
            # Cross-fade independently stable processes instead of interpolating their transition matrices.
            # The gate uses only the current RMS feature and previous state.
            level = (float(x[i, 64]) - 2) * 20
            goal = min(1.0, max(0.0, (-31.0 - level) / 14.0))
            self.quiet += (0.11 if goal > self.quiet else 0.22) * (goal - self.quiet)
            if self.elapsed % 6 == 0:
                noise = self.rng.standard_normal(5)
                for key, h in (("var", self.history), ("quiet", self.quiet_history)):
                    nxt = h @ w[key + "_A"] + w[key + "_B"] @ noise
                    h[5:] = h[:5]
                    h[:5] = nxt
            slow = self.history[:5] * w["var_scale"]
            rest = self.quiet_history[:5] * w["quiet_scale"]
            target = (1.0 - self.quiet) * slow + self.quiet * rest
            idx = w["var_ids"]
            self.texture[idx] += 0.24 * (target - self.texture[idx])
            # Avoid holding a speech prediction as a static expression during a long pause.
            aim = (1.0 - 0.83 * self.quiet) * move + variation * self.texture
            if w["weights"][2] == 0:
                aim[2] = 0.0
            self.signal += 0.32 * (aim - self.signal)
            delta = LIMIT * np.tanh(GAIN * self.signal / LIMIT)
            out[2 * i] = 0.5 * (delta + self.previous)
            out[2 * i + 1] = delta
            self.previous = delta
            self.elapsed += 1
        return out


def apply_sample(frame, offset):
    result = compose(frame, offset)
    f = result["l2_face"]
    for j, gain in ((2, 1.0), (3, 0.7), (4, 0.7)):
        if offset[2] != 0:
            f[j] = float(np.clip(f[j] + offset[2] * gain, 0.0, 1.0))
    return result


def replay(frames, features, model, seed=23, variation=0.32):
    if not len(features) or len(frames) != 2 * len(features):
        raise ValueError("Expected two 60 Hz packets per 30 Hz audio feature")
    delta = SessionMotion(model, seed).offsets(features, variation=variation)
    result = []
    for frame, sample in zip(frames, delta, strict=True):
        validate_bioframe(frame)
        q = apply_sample(frame, sample)
        validate_bioframe(q)
        result.append(q)
    return result, delta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "audio", "packets", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--variation", type=float, default=0.32, help="Set to 0 to disable statistical motion")
    args = p.parse_args()
    sound, sr = sf.read(args.audio, dtype="float32")
    if sound.ndim != 1 or not np.isfinite(sound).all():
        raise ValueError("Expected mono audio with finite samples")
    with gzip.open(args.packets, "rt", encoding="utf8") as f:
        frames = json.load(f)
    result, _ = replay(frames, offline(sound, sr), args.model, args.seed, args.variation)
    payload = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    print("BioFrames written", len(result))


if __name__ == "__main__":
    main()
