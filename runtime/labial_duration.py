"""Use the sound around an established bilabial gesture to drive its release."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from runtime.rig import ROOT


def release_features(windows, context, eligible, base, contact_probability):
    taps = windows[:, [1, 3, 5, 6, 7, 9, 10]]
    bands = taps[:, :, :64].reshape(len(taps), 7, 8, 8).mean(axis=3)
    spectrum = bands - bands.mean(axis=2, keepdims=True)
    change = np.diff(bands, axis=1)
    flux = np.stack((change.clip(0).mean(axis=2), (-change).clip(0).mean(axis=2)), axis=2)
    energy, pitch, voicing = (taps[:, :, i] for i in (64, 65, 66))
    return np.column_stack(
        (
            spectrum.reshape(len(taps), -1),
            energy - energy[:, 1:2],
            voicing,
            pitch * voicing,
            flux.reshape(len(taps), -1),
            context[:, -16:],
            eligible,
            base,
            contact_probability,
        )
    ).astype(np.float32)


@lru_cache(maxsize=2)
def duration_calibration(path=ROOT / "assets/labial-contact-duration.npz"):
    if not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as raw:
        model = {k: raw[k] for k in raw.files}
    for k, width in (("mean", 111), ("scale", 111), ("w", 111), ("smean", 115), ("sscale", 115), ("sw", 115)):
        if model[k].shape != (width,) or not np.isfinite(model[k]).all():
            raise ValueError(f"Invalid lip contact duration coefficient {k}")
    if (
        model["version"] != 1
        or np.any(model["scale"] <= 0)
        or np.any(model["sscale"] <= 0)
        or not np.isfinite(model["bias"])
        or not np.isfinite(model["sbias"])
        or not 0 < model["seed_threshold"] <= 1
        or not 1 <= model["history"] <= 7
        or not 0 < model["power"] < 10
        or not 0 <= model["carry_frames"] <= model["history"]
        or not 0 <= model["onset"] < 1
        or not 0 < model["span"] <= 1
        or not 0 <= model["gain_limit"] <= 1
    ):
        raise ValueError("Invalid lip contact duration calibration")
    return model


class ContactHistory:
    def __init__(self, threshold=0.67):
        self.threshold = threshold
        self.age = 16
        self.gap = 8
        self.peak = 0.0

    def observe(self, base):
        """Age and peak of the original motor command, independent of the correction."""
        rows = np.empty((len(base), 3), dtype=np.float32)
        for i, strength in enumerate(base):
            self.age = min(16, self.age + 1)
            self.gap = min(8, self.gap + 1)
            if strength >= self.threshold:
                if self.gap > 2:
                    self.age, self.peak = 0, 0.0
                self.gap = 0
                self.peak = max(self.peak, float(strength))
            rows[i] = (self.age / 10.0, self.gap / 6.0, self.peak if self.gap <= 7 else 0.0)
        return rows


def contact_proposal(features, base, model):
    standard = ((features - model["mean"]) / model["scale"]).clip(-4.0, 4.0)
    score = np.einsum("nf,f->n", standard, model["w"], optimize=False) + model["bias"]
    touching = 1.0 / (1.0 + np.exp(-score.clip(-30.0, 30.0)))
    sustain = np.clip((touching - model["onset"]) / model["span"], 0.0, 1.0)
    sustain = sustain * sustain * (3.0 - 2.0 * sustain)
    age, gap, peak = features[:, -3:].T
    sustain *= peak * np.clip(model["history"] + 0.9 - gap * 6.0, 0.0, 1.0)
    opening = np.clip((0.235 - touching) / 0.18, 0.0, 1.0) * (peak > 0.0) * (age > 0.09)
    return touching, np.maximum(sustain, base * (1.0 - model["gain_limit"] * opening))


def transition_features(features, touching, proposal, previous_probability=0.0, previous_proposal=0.0):
    return np.column_stack(
        (
            features,
            touching,
            proposal,
            np.r_[previous_proposal, proposal[:-1]] - proposal,
            np.r_[previous_probability, touching[:-1]] - touching,
        )
    ).astype(np.float32)


class ContactDuration:
    def __init__(self, model):
        self.model = model
        self.history = ContactHistory(float(model["seed_threshold"]))
        self.previous_probability = 0.0
        self.previous_proposal = 0.0
        self.pressure = 0.0

    def refine(self, windows, context, eligible, base, probability, spectral_support):
        recent = self.history.observe(base)
        if not len(base):
            return base
        features = np.column_stack((release_features(windows, context, eligible, base, probability), recent))
        model = self.model
        touching, proposal = contact_proposal(features, base, model)
        # Estimate the fraction of a previously established contact still present
        # on this sound. Learn this transition only from frames following real contact.
        transition = transition_features(
            features, touching, proposal, self.previous_probability, self.previous_proposal
        )
        self.previous_proposal = float(proposal[-1])
        self.previous_probability = float(touching[-1])
        normalized = ((transition - model["smean"]) / model["sscale"]).clip(-4.0, 4.0)
        logit = np.einsum("nf,f->n", normalized, model["sw"], optimize=False) + model["sbias"]
        retention = (1.0 / (1.0 + np.exp(-logit.clip(-30.0, 30.0)))) ** model["power"]
        carry = (recent[:, 1] * 6.0 <= float(model["carry_frames"]) + 0.001) & (recent[:, 2] > 0.0)
        out = np.empty_like(base)
        for i, desired in enumerate(proposal):
            if carry[i]:
                desired = max(desired, self.pressure * retention[i])
            self.pressure = float(base[i] + spectral_support[i] * (desired - base[i]))
            out[i] = self.pressure
        return out
