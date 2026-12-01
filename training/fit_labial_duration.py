"""Fit Mandarin contact duration and release to speaker-disjoint, clock-verified films."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from runtime.features import FPS
from runtime.labial_duration import ContactHistory, contact_proposal, release_features, transition_features
from runtime.labial_timing import ContactContext, calibration, contact_envelope, posterior
from runtime.phonetics import ORAL_INDEX, PhoneticCoarticulator
from runtime.speech_alignment import aligner_recognizer
from tools.check_mandarin_connected_contacts import contact_track
from tools.landmarks import detector
from training.fit_labial_timing import cache_name, read_gap, read_pcm


class DurationObservations(ContactContext):
    def __init__(self, driver):
        super().__init__(driver.syllables, driver._clause_by_syllable)
        self.parameters, self.config = calibration()
        self.history = ContactHistory()
        self.state = 0.0
        self.blocks = []

    def refine(self, windows, first_frame, original, labiodental, rounding):
        context, eligible = self.features(windows, first_frame, original, labiodental, rounding)
        probability = posterior(context, self.parameters)
        spectrum = windows[:, 5:8, :64].std(axis=2).max(axis=1)
        support = np.clip((spectrum - 0.03) / 0.10, 0.0, 1.0)
        baseline, self.state = contact_envelope(
            original, probability, eligible * support, self.config, self.state
        )
        acoustic = release_features(windows, context, eligible, baseline, probability)
        self.blocks.append((np.column_stack((acoustic, self.history.observe(baseline))), baseline))
        return baseline


def measure_recording(row, folder, tracker, recognizer):
    pcm = read_pcm(folder)
    driver = PhoneticCoarticulator(row["text"])
    # The recorded training features predate the separate front-rounded-vowel
    # calibration. Replay that reference gesture locally for a reproducible fit.
    for gestures in driver.gestures:
        for gesture in gestures:
            if gesture.name == "ü_nucleus":
                target = gesture.oral_target.copy()
                target[ORAL_INDEX["mouthPucker"]] *= 0.66 / 0.34
                target[ORAL_INDEX["mouthFunnel"]] *= 0.185 / 0.16
                gesture.oral_target = target
    obs = DurationObservations(driver)
    driver.labial_timing = obs
    contact_track(pcm, row["text"], recognizer, controller=driver)
    features, baseline = map(np.concatenate, zip(*obs.blocks))
    # Match the picture clock first. The noninteger actuator lead is sampled
    # separately below, preserving gaps where the reference face was occluded.
    gap = read_gap(folder, tracker, len(pcm) * FPS // 24000)
    times = np.arange(len(baseline)) - FPS * row["accepted_delay_seconds"]
    visible = np.interp(times, np.arange(len(gap)), gap, left=np.nan, right=np.nan)
    return dict(x=features, base=baseline, gap=visible)


def read_training_takes(selection, cache, tracker, recognizer, root, media_root=None):
    seen, parts, takes = set(), {}, []
    cache.mkdir(parents=True, exist_ok=True)
    for row in selection["records"]:
        if row["id"] in seen or parts.setdefault(row["speaker"], row["part"]) != row["part"]:
            raise ValueError("A recording or speaker was reused across splits")
        seen.add(row["id"])
        if row["part"] != "train" or row["accepted_delay_seconds"] is None:
            continue
        path = cache / ("duration-reference-v1-" + cache_name(row, selection["revision"]))
        if not path.exists():
            folder = media_root / row["id"] if media_root else (root / row["geometry_file"]).parent
            measured = measure_recording(row, folder, tracker, recognizer)
            with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temp:
                np.savez_compressed(temp, **measured)
            Path(temp.name).replace(path)
        with np.load(path, allow_pickle=False) as saved:
            takes.append((row["speaker"], dict(saved)))
    return takes


def examples(takes, lead, first_head=None):
    blocks = []
    for speaker, row in takes:
        x, baseline, gap = (row[k] for k in ("x", "base", "gap"))
        t = np.arange(len(gap))
        future = np.interp(t + lead, t, gap, left=np.nan, right=np.nan)
        contact = np.clip((0.069 - future) / 0.045, 0.0, 1.0)
        use = (
            np.isfinite(gap)
            & np.isfinite(contact)
            & (t >= 3)
            & (t < len(t) - 4)
            & (x[:, -2] <= 7.0 / 6.0 + 0.0001)
        )
        if first_head is None:
            if use.sum() >= 3:
                blocks.append((speaker, x[use], contact[use], np.ones(use.sum())))
        else:
            previous = np.r_[np.nan, contact[:-1]]
            use &= np.isfinite(previous) & (previous > 0.25)
            if use.sum() >= 2:
                touching, proposed = contact_proposal(x, baseline, first_head)
                transition = transition_features(x, touching, proposed)
                remaining = np.clip(contact[use] / previous[use], 0.0, 1.0)
                blocks.append((speaker, transition[use], remaining, previous[use]))
    return blocks


def fit_head(blocks, penalty):
    if not blocks:
        raise ValueError("Training did not yield any eligible contact frames")
    by_speaker = defaultdict(float)
    for speaker, _, _, weight in blocks:
        by_speaker[speaker] += weight.sum()
    x = np.concatenate([b[1] for b in blocks])
    y = np.concatenate([b[2] for b in blocks])
    weights = np.concatenate([w / (len(by_speaker) * by_speaker[s]) for s, _, _, w in blocks])
    weights /= weights.sum()
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights)).clip(0.075, None)
    z = ((x - mean) / scale).clip(-4.0, 4.0).astype(np.float32)

    def loss(beta):
        score = z @ beta[:-1] + beta[-1]
        error = (expit(score) - y) * weights
        value = weights @ (np.logaddexp(0.0, score) - y * score) + 0.5 * penalty * (beta[:-1] @ beta[:-1])
        return value, np.r_[z.T @ error + penalty * beta[:-1], error.sum()]

    result = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return (
        dict(
            mean=mean.astype("f"),
            scale=scale.astype("f"),
            w=result.x[:-1].astype("f"),
            bias=np.float32(result.x[-1]),
        ),
        len(y),
        len(by_speaker),
    )


def fit(takes):
    lead, reg = 1.7, 0.012
    model, frames, people = fit_head(examples(takes, lead), reg)
    model.update(
        training_rows=frames,
        n_speakers=people,
        lead=lead,
        reg=reg,
        onset=0.17,
        span=0.52,
        history=5,
        gain_limit=0.62,
        version=1,
        seed_threshold=0.67,
        geometry_lead=lead,
    )
    lead, reg = 2.35, 0.075
    transition, frames, people = fit_head(examples(takes, lead, model), reg)
    model.update({"s" + name: value for name, value in transition.items()})
    model.update(
        transition_rows=frames,
        transition_people=people,
        transition_lead=lead,
        transition_reg=reg,
        power=2.1,
        carry_frames=3,
    )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--landmarker", type=Path, required=True)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf8"))
    recognizer = aligner_recognizer()
    if recognizer is None:
        raise ValueError("The studio Mandarin streaming recognizer is required")
    with detector(args.landmarker) as tracker:
        takes = read_training_takes(selection, args.cache, tracker, recognizer, args.root, args.media_root)
    model = fit(takes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".npz", delete=False) as temp:
        np.savez_compressed(temp, **model)
    Path(temp.name).replace(args.output)
    print(
        "Training speakers",
        model["n_speakers"],
        "frames",
        model["training_rows"],
        "conditional continuation frames",
        model["transition_rows"],
    )
