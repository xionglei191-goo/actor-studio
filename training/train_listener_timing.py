"""Fit and validate the listener's event clock on paired real motion, with actor-disjoint splits."""
import argparse
from dataclasses import dataclass
import hashlib
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import soundfile as sf

from runtime.features import offline
from runtime.reaction_spec import FACE_IDS, FACE_NAMES, STRIDE
from runtime.reaction_timing import RATE, TimingFeatures, duplex_activity
from runtime.rig import ROOT
from training.fetch_reactions import CACHE
from training.reaction_events import face_events
from training.train_reactions import write_json

PREPARED = ROOT / ".cache/reaction-prepared"
WORK = ROOT / ".cache/listener-timing"
EVIDENCE = ROOT / "evidence/reactions"
BASE_MODEL = ROOT / "assets/reactions/models/small.pt"


@dataclass
class Track:
    name: str
    role: int
    features: np.ndarray
    eligible: np.ndarray
    flags: np.ndarray
    quiet: np.ndarray
    events: np.ndarray  # onset, peak, offset, channel, signed excursion at 30 Hz

    @property
    def targets(self):
        # A completed acoustic hop can first affect the next displayed frame.
        t = 1 + STRIDE * np.arange(len(self.features))
        return np.searchsorted(self.events[:, 0], t + STRIDE) > np.searchsorted(self.events[:, 0], t)


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PREPARED / "manifest.json").read_bytes())
    selection = json.loads((CACHE / "selection.json").read_bytes())
    if manifest["revision"] != selection["revision"]:
        raise ValueError("Paired feature and source revisions differ")
    actors, scenes = {}, {}
    annotations = []
    for row in manifest["records"]:
        for key, mapping in [(row["scenario"], scenes), *((actor, actors) for actor in row["actors"])]:
            if mapping.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Split leaks actor or scenario {key}")
        audio, faces = [], []
        for actor in row["actors"]:
            stem = f"{row['day']}_{actor}_{row['scenario']}"
            names = [f"wav/{stem}.wav", f"face_arkit/{stem}.npy"]
            for name in names:
                expected = selection["files"][name]["sha256"]
                if expected and hashlib.sha256((CACHE / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Source changed: {name}")
            pcm, rate = sf.read(CACHE / names[0], dtype="float32")
            if pcm.ndim != 1 or rate != RATE:
                raise ValueError(f"Expected 16 kHz mono capture in {stem}")
            audio.append(pcm)
            faces.append(np.load(CACHE / names[1], allow_pickle=False)[:, FACE_IDS])
        end = min(map(len, audio))
        flags = duplex_activity(audio[0][:end], audio[1][:end])
        acoustic = [offline(a[:end], RATE) for a in audio]
        n = min(row["frames30"], len(flags), *map(len, faces), *map(len, acoustic))
        output = {}
        for role in (0, 1):
            observed = flags[:n, [1-role, role]]
            motion, quiet = face_events(faces[role][:n])
            # The listener owns these events. Short facial changes during their own speech
            # are left with the speaking system, which already drives mouth and expression.
            motion = [e for e in motion if not observed[e.onset, 1] and not observed[e.peak, 1]]
            events = np.array([[e.onset, e.peak, e.offset, e.channel, e.displacement]
                               for e in motion], dtype="f").reshape(-1, 5)
            state = TimingFeatures()
            rows, eligible = [], []
            for i, voice in enumerate(observed):
                x = state.observe(acoustic[1-role][i], acoustic[role][i], voice)
                if i % STRIDE == 0:
                    rows.append(x)
                    eligible.append(state.eligible)
            for name, values in (("features", rows), ("eligible", eligible), ("flags", observed),
                                 ("quiet", quiet), ("events", events)):
                output[f"{name}{role}"] = np.asarray(values)
            annotations.append(dict(scene=row["id"], actor=row["actors"][role], role=role,
                                    split=row["split"], frames=n, events=events.tolist(),
                                    quiet_ranges=intervals(quiet & ~observed[:, 1])))
        np.savez_compressed(WORK / row["file"], **output)
    write_json(WORK / "manifest.json", manifest)
    write_json(EVIDENCE / "listener-event-labels.json",
               dict(source=manifest["source"], revision=manifest["revision"], fps=30,
                    columns=["onset", "peak", "offset_exclusive", "channel", "signed_prominence"],
                    channels=FACE_NAMES, annotation="Automatic from motion capture, no human emotion labels",
                    tracks=annotations))


def intervals(mask):
    padded = np.r_[False, mask, False].astype(np.int8)
    return np.flatnonzero(np.diff(padded)).reshape(-1, 2).tolist()


def read_tracks():
    manifest = json.loads((WORK / "manifest.json").read_bytes())
    parts = {"train": [], "val": [], "test": []}
    for row in manifest["records"]:
        with np.load(WORK / row["file"], allow_pickle=False) as data:
            for role in (0, 1):
                parts[row["split"]].append(Track(row["id"], role, *(data[f"{k}{role}"] for k in
                    ("features", "eligible", "flags", "quiet", "events"))))
    return parts


def fit(tracks):
    active = [t.eligible for t in tracks]
    x = np.concatenate([t.features[mask] for t, mask in zip(tracks, active)]).astype("d")
    y = np.concatenate([t.targets[mask] for t, mask in zip(tracks, active)]).astype("d")
    quiet = np.concatenate([t.quiet[np.minimum(1 + STRIDE*np.arange(len(mask)), len(t.quiet)-1)][mask]
                            for t, mask in zip(tracks, active)])
    sample_weight = np.where(quiet & (y == 0), 2., 1.)
    sample_weight /= sample_weight.mean()
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.04)
    x = (x - mean) / scale
    def objective(coef):
        z = x @ coef[:-1] + coef[-1]
        err = (expit(z) - y) * sample_weight
        penalty = 0.002
        value = ((np.logaddexp(0, z) - y*z) * sample_weight).mean() + .5 * penalty * np.dot(coef[:-1], coef[:-1])
        grad = np.r_[x.T @ err / len(x) + penalty * coef[:-1], err.mean()]
        return value, grad
    solution = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B",
                        options={"maxiter": 180})
    if not solution.success:
        raise RuntimeError(solution.message)
    events = np.concatenate([t.events for t in tracks])
    lengths = events[:, 2] - events[:, 0]
    event_x, event_lengths = [], []
    for track in tracks:
        for onset, _, offset, _, _ in track.events:
            idx = max(0, (int(onset) - 1) // STRIDE)
            if track.eligible[idx]:
                event_x.append((track.features[idx] - mean) / scale)
                event_lengths.append(offset - onset)
    event_x, event_lengths = np.asarray(event_x), np.asarray(event_lengths)
    duration_mean = event_lengths.mean()
    duration_x_mean = event_x.mean(axis=0)
    centered = event_x - duration_x_mean
    lengths_w = np.linalg.solve(centered.T @ centered + 30 * np.eye(x.shape[1]),
                                centered.T @ (event_lengths - duration_mean)) / scale
    # Store weights directly in the original feature scale so the online path is a dot product.
    w = solution.x[:-1] / scale
    return dict(format=1, weights=w.tolist(), bias=float(solution.x[-1] - mean @ w),
                length_weights=lengths_w.tolist(),
                length_bias=float(duration_mean - (duration_x_mean * scale + mean) @ lengths_w),
                peak_fraction=float(np.median((events[:, 1]-events[:, 0]) / lengths)),
                amplitude=float(np.clip(np.median(abs(events[:, 4])) * .65, .03, .085)),
                train_positive_fraction=float(y.mean()), split_scenes=len(set(t.name for t in tracks)),
                small_sha256=hashlib.sha256(BASE_MODEL.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    parts = read_tracks()
    config = fit(parts["train"])
    write_json(WORK / "fit.json", config)
    for part, tracks in parts.items():
        print(part, len(tracks), sum(len(t.events) for t in tracks),
              "eligible", round(np.concatenate([t.eligible for t in tracks]).mean(), 3),
              "quiet", round(np.concatenate([t.quiet for t in tracks]).mean(), 3), flush=True)
