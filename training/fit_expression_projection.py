"""Refit the deployed smile and cheek transfer using the prepared train split.

Run as python -m training.fit_expression_projection from actor-studio. The validated
hyperparameters are fixed here. The command prints fitted weights and sample counts.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import LinearConstraint, minimize

from physics.inverse_muscle_fit import InverseMuscleEncoder
from physics.muscle_atlas import MUSCLE_INDEX
from runtime.action_director import ActionDirector
from runtime.expression_projection import EXPRESSION_CHANNELS, expression_features
from runtime.rig import ROOT
from runtime.semantics import Semantics
from runtime.v9_performance import V9PerformanceEngine, V10PerformanceEngine, affect_vector_from_plan


def digest(text):
    return hashlib.sha256(text.encode("utf8")).digest()


def velocity(values):
    result = np.zeros_like(values)
    result[1:] = 30.0 * np.diff(values, axis=0)
    return result


def balanced_moments(observations):
    """Give equal weight to each corpus, then speaker, then recording."""
    speakers = defaultdict(list)
    frames = 0
    recordings = 0
    for row, x, y in observations:
        frames += len(x)
        recordings += 1
        x = x.reshape(-1, x.shape[-1]).astype(np.float64)
        residual = y.reshape(-1, 2).astype(np.float64) - x[:, :2]
        moment = np.column_stack((x.T @ x, x.T @ residual)) / len(x)
        speakers[row["source"], row["speaker"]].append(moment)
    if not speakers:
        raise ValueError("No usable expression targets in the prepared training data")
    corpora = defaultdict(list)
    for (source, _), items in speakers.items():
        corpora[source].append(np.mean(items, axis=0))
    result = np.mean([np.mean(items, axis=0) for items in corpora.values()], axis=0)
    return result, {"recordings": recordings, "frames_or_utterance_means": frames}


def capture_observations(prepared, rows, engine, device):
    checkpoint = torch.load(ROOT / "assets/v9/models/v9-inverse-muscle-encoder.pt",
                            weights_only=True, map_location="cpu")
    inverse = InverseMuscleEncoder(checkpoint["arkit_dim"], checkpoint["width"], checkpoint["depth"])
    inverse.load_state_dict(checkpoint["state_dict"])
    inverse.to(device).eval()
    for row in rows:
        with np.load(prepared / row["file"]) as source:
            if not source["mask"][..., EXPRESSION_CHANNELS.ravel()].all():
                continue
            face = source["y"][:, :51].astype(np.float32)
        with torch.inference_mode():
            muscles, jaw = inverse(torch.from_numpy(face).to(device), torch.from_numpy(velocity(face)).to(device))
        muscles = np.clip(muscles.cpu().numpy(), 0, 1)
        jaw = jaw.cpu().numpy()
        jaw[:, 0] = np.clip(jaw[:, 0], 0, 0.46)
        jaw[:, 1:] = np.clip(jaw[:, 1:], -3.5, 3.5)
        phase = int.from_bytes(digest(row["file"])[:2], "little") % 4
        every_fourth = slice(phase, None, 4)
        baseline = engine._project_uncalibrated(muscles[every_fourth], jaw[every_fourth],
                                                velocity(muscles)[every_fourth], velocity(jaw)[every_fourth])
        yield row, expression_features(baseline, muscles[every_fourth]), face[every_fourth][:, EXPRESSION_CHANNELS]


def native_observations(prepared, rows, engine, director, fps):
    # An isolated engine must supply the original projection to fit a residual.
    engine.project_to_arkit51 = engine._project_uncalibrated
    suffix = "_60" if fps == 60 else ""
    by_speaker = defaultdict(list)
    selected = []
    for row in rows:
        if row["source"] == "CAVFA":
            by_speaker[row["speaker"]].append(row)
        elif row["source"] == "BEAT" and row["language"] == "en":
            selected.append(row)
    for speaker_rows in by_speaker.values():
        selected.extend(sorted(speaker_rows, key=lambda r: digest(r["file"]))[:6])
    for row in selected:
        segments = row.get("segments") or [row]
        index = int.from_bytes(digest(row["file"])[:4], "little") % len(segments)
        seg = segments[index]
        offset = seg.get("offset", 0)
        window = slice(offset, offset + seg["frames"])
        with np.load(prepared / row["file"]) as source:
            if not source["mask"][..., EXPRESSION_CHANNELS.ravel()].all():
                continue
            audio = source["audio"][window].astype(np.float32)
            truth = source["y"][window].astype(np.float32)[:, EXPRESSION_CHANNELS]
        text, history = seg["text"], seg["history"]
        key = digest(json.dumps([text, history], ensure_ascii=False)).hex()
        cache = prepared.parent / "text-vectors" / (key + ".npy")
        embedding = np.load(cache).astype(np.float32) if cache.is_file() else None
        plan = director.direct(text, history, embedding=embedding)
        stream = engine.create_streamer(affect_vector_from_plan(plan), lookback=32, fps=fps)
        features = []
        for start in range(0, len(audio), 16):
            packet = stream.push(audio[start:start + 16])
            features.append(expression_features(packet["face_51" + suffix], packet["v9_muscles" + suffix][:, :43]))
        yield row, np.concatenate(features).mean(axis=0, keepdims=True, dtype=np.float64), truth.mean(axis=0, keepdims=True, dtype=np.float64)


def canonical_constraints(engine):
    constraints = []
    for column, muscles in enumerate((("zygomaticus_major", "zygomaticus_minor", "levator_anguli_oris"),
                                      ("orbicularis_oculi_orbital",))):
        rows, lower = [], []
        for muscle in muscles:
            for i, side in enumerate(("L", "R")):
                activation = np.zeros((5, 43), dtype=np.float32)
                activation[:, MUSCLE_INDEX[muscle + "_" + side]] = np.linspace(0, 1, 5)
                jaw = np.zeros((5, 3), dtype=np.float32)
                raw = engine._project_uncalibrated(activation, jaw, np.zeros_like(activation), jaw)
                x = expression_features(raw, activation)[:, i].astype(np.float64)
                steps = np.diff(x, axis=0)
                rows.extend(steps)
                lower.extend(-steps[:, column])
                # At full contraction retain the original peak on the driven side.
                rows.append(x[-1])
                lower.append(0.0)
        constraints.append(LinearConstraint(np.stack(rows), lower, np.inf))
    return constraints


def fit(prepared):
    rows = [r for r in json.loads((prepared / "manifest.json").read_text("utf8"))["recordings"]
            if r["split"] == "train"]
    director = ActionDirector(Semantics())
    v9, v10 = V9PerformanceEngine(), V10PerformanceEngine()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    captures, capture_count = balanced_moments(capture_observations(prepared, rows, v9, device))
    mean_v9, count_v9 = balanced_moments(native_observations(prepared, rows, v9, director, 30))
    mean_v10, count_v10 = balanced_moments(native_observations(prepared, rows, v10, director, 60))
    moments = captures + 4.0 * (mean_v9 + mean_v10) / 2
    size = moments.shape[0]
    quadratic = moments[:, :size] + 0.0005 * np.eye(size)
    weights = []
    for col, constraint in enumerate(canonical_constraints(v9)):
        linear = moments[:, size + col]
        solved = minimize(lambda w: 0.5 * w @ quadratic @ w - linear @ w, np.zeros(size),
                          jac=lambda w: quadratic @ w - linear, constraints=constraint,
                          method="SLSQP", options={"ftol": 1e-13, "maxiter": 240})
        if not solved.success:
            raise RuntimeError(solved.message)
        weights.append(solved.x)
    return {"capture": capture_count, "native_v9": count_v9, "native_v10": count_v10,
            "residual_weights": np.stack(weights, axis=-1).round(8).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / ".cache/prepared")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(fit(args.prepared), indent=2))
