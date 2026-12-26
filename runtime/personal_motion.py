"""Optional personal motion for a studio portrait. Never loaded by the default speech route."""

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.bioframe import validate_bioframe
from runtime.features import offline
from runtime.performance_motion import Dynamics
from runtime.rig import ROOT


def context_rows(x, base):
    return np.column_stack((base, x[:, 64:67], x[:, :64].reshape(len(x), 8, 8).mean(2))).astype("f")


class PersonalMotion:
    """One state per conversation. Inputs are continuous 30 Hz audio features, including silence."""

    def __init__(self, path, seed=23):
        with np.load(path, allow_pickle=False) as z:
            self.w = dict(z)
        w = self.w
        if (
            int(w["version"]) != 1
            or list(w["names"]) != ["smile", "cheek_eye", "brow", "pitch", "yaw", "roll"]
            or str(w["base_hash"])
            != hashlib.sha256((ROOT / "assets/expression-dynamics.npz").read_bytes()).hexdigest()
        ):
            raise ValueError("Profile and base model do not match")
        if any(v.dtype.kind in "fc" and not np.isfinite(v).all() for v in w.values()):
            raise ValueError("Non-finite profile")
        k = w["out.weight"].shape[1]
        sizes = {
            "xm": (15,),
            "xs": (15,),
            "ys": (6,),
            "weights": (6,),
            "scale": (6,),
            "gain": (3,),
            "bias": (3,),
            "out.weight": (6, k),
            "out.bias": (6,),
            "gru.weight_ih_l0": (3 * k, 15),
            "gru.bias_ih_l0": (3 * k,),
            "gru.weight_hh_l0": (3 * k, k),
            "gru.bias_hh_l0": (3 * k,),
            "var_A": (10, 5),
            "var_B": (5, 5),
            "var_scale": (5,),
            "var_ids": (5,),
        }
        if (
            any(w[name].shape != shape for name, shape in sizes.items())
            or min(w["xs"]) <= 0
            or int(w["tempo_hz"]) != 5
            or list(w["var_ids"]) != [0, 1, 3, 4, 5]
            or not 0.0 <= float(w["var_radius"]) < 1.0
        ):
            raise ValueError("Invalid personal motion parameters")
        self.hidden = np.zeros(k, dtype="f")
        self.base = Dynamics()
        self.history = np.zeros(10)
        self.rng = np.random.default_rng(seed)
        self.elapsed = 0
        self.texture = np.zeros(6)
        self.signal = np.zeros(6)
        self.previous = np.zeros(6)

    def predict(self, x):
        x = np.asarray(x, dtype="f")
        if x.ndim != 2 or x.shape[1] != 67 or not np.isfinite(x).all():
            raise ValueError("Expected N x 67 audio features")
        if not len(x):
            return np.empty((0, 6), dtype="f")
        w = self.w
        base = self.base.predict(x)
        z = context_rows(x, base)
        values = np.clip((z - w["xm"]) / w["xs"], -4.0, 4.0)
        result = np.zeros((len(z), 6), dtype="f")
        result[:, :3] = base[:, :3] * w["gain"] + w["bias"]
        h = self.hidden
        for i, row in enumerate(values):
            r, u, n = np.split(w["gru.weight_ih_l0"] @ row + w["gru.bias_ih_l0"], 3)
            hr, hu, hn = np.split(w["gru.weight_hh_l0"] @ h + w["gru.bias_hh_l0"], 3)
            gate = 1.0 / (1.0 + np.exp(-np.clip(u + hu, -50, 50)))
            reset = 1.0 / (1.0 + np.exp(-np.clip(r + hr, -50, 50)))
            h[:] = gate * h + (1.0 - gate) * np.tanh(n + reset * hn)
            result[i] += (w["out.weight"] @ h + w["out.bias"]) * w["ys"] * w["weights"]
        return result

    def offsets(self, x, *, variation=0.32):
        """Convert predictions and optionally sampled slow motion to bounded 60 Hz offsets."""
        if not 0 <= variation <= 1:
            raise ValueError("variation must be within [0,1]")
        w = self.w
        moves = self.predict(x) * w["scale"]
        out = np.empty((len(moves) * 2, 6))
        for i, move in enumerate(moves):
            if self.elapsed % 6 == 0:
                new = self.history @ w["var_A"] + w["var_B"] @ self.rng.normal(size=5)
                self.history = np.r_[new, self.history[:5]]
            goal = np.zeros(6)
            goal[w["var_ids"]] = self.history[:5] * w["var_scale"]
            self.texture += 0.22 * (goal - self.texture)
            target = move + variation * self.texture
            # Suppress the residual on unsupported channels. Preserve existing brow, blink and gaze control.
            target[w["weights"] == 0.0] = 0.0
            self.signal += 0.30 * (target - self.signal)
            limits = np.array([0.088, 0.045, 0.04, 2.0, 1.5, 2.5])
            gain = np.array([1.55, 3.4, 1.0, 1.35, 1.0, 1.25])
            delta = limits * np.tanh(gain * self.signal / limits)
            out[2 * i] = 0.5 * (self.previous + delta)
            out[2 * i + 1] = delta
            self.previous = delta
            self.elapsed += 1
        return out


def compose(packet, delta):
    """Apply one style sample to an existing 60 Hz packet. Keep oral and ocular authority."""
    q = copy.deepcopy(packet)
    if np.shape(delta) != (6,) or not np.isfinite(delta).all():
        raise ValueError("Expected one finite style vector")
    smile, lid, _, pitch, yaw, roll = delta
    f = q["l2_face"]
    org = q["l3_organs"]
    contact = max(org["bilabial_seal"], f[35], f[36])
    rounded = max(f[31], f[37])
    room = np.clip(1 - 4 * contact, 0, 1) * np.clip(1.0 - 2.6 * rounded, 0, 1)
    for s in [0, 1]:

        def add(slot, amount):
            if amount != 0.0:
                f[slot] = float(np.clip(f[slot] + amount, 0.0, 1.0))

        add(43 + s, smile * room * (1.0 - f[43 + s]))
        open_eye = 1.0 - org["upper_lid_l" if s == 0 else "upper_lid_r"]
        add(6 + s, lid * open_eye)
        add(18 + s, lid * 0.55 * open_eye)
    if pitch or yaw or roll:
        pose = np.deg2rad([pitch, yaw, roll])
        q["l1_body"]["Head"] = (
            (Rotation.from_rotvec(pose) * Rotation.from_quat(q["l1_body"]["Head"])).as_quat().tolist()
        )
    return q


def apply_file(model, audio, packets, output, *, seed=23, variation=0.32):
    """Replay an existing 60 Hz stream with the same 30 Hz audio clock. No model download."""
    import soundfile as sf

    wave, rate = sf.read(audio, dtype="float32")
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Expected a finite mono clip, including the quiet tail")
    with gzip.open(packets, "rt", encoding="utf8") as stream:
        frames = json.load(stream)
    x = offline(wave, rate)
    if not len(x) or len(frames) != 2 * len(x):
        raise ValueError("Need two 60 Hz packets per 30 Hz speech frame")
    offsets = PersonalMotion(model, seed).offsets(x, variation=variation)
    result = []
    for frame, delta in zip(frames, offsets, strict=True):
        validate_bioframe(frame)
        q = compose(frame, delta)
        validate_bioframe(q)
        result.append(q)
    data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(gzip.compress(data, mtime=0))
    return len(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "audio", "packets", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument(
        "--variation", type=float, default=0.32, help="Set to 0 for the deterministic audio path"
    )
    args = parser.parse_args()
    print("BioFrames written", apply_file(**vars(args)))


if __name__ == "__main__":
    main()
