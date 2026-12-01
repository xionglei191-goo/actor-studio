"""Measure the frozen speech driver's response to small, paired facial-control changes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


LABELS = ("neutral", "anger", "sadness")
GROUPS = ("browDown", "eyeSquint", "browInnerUp", "mouthFrown")
DRIVER = "8e0d88db293f837caeb2b636f0dfc7edceaccd118917ac1f8f1e680eb08f21ee"
MANIFEST = "b824ef8c20c9aaa483540693a2a63228def5a5e8623c94c7fc6df81f3d722d04"
PUBLISHED = "b0f26bd16e462aaf1e18fe8cb3d4656bc67aaafef138152aac50cca184112a4c"
PLAN = "646c47542f195e4b4d30d5f87b5d3393ad80883b0a3127fb907348e80205f679"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


class Driver:
    def __init__(self, experiment, model):
        frozen = experiment.parent / "round2/animated/organizer/replay-runtime"
        sys.path.insert(0, str(frozen))
        from training.v10_capture_affect import replay as rp
        self.rp = rp
        if hashlib.sha256(json.dumps(rp.driver_files(), sort_keys=True).encode()).hexdigest() != DRIVER:
            raise IOError("Frozen speech driver changed")
        torch.set_num_threads(2)
        rp.serve.encoder = rp.serve.Semantics()
        rp.serve.director = rp.serve.ActionDirector(rp.serve.encoder)
        self.choices = rp.primary_choices()
        self.model = model or rp.V10_PERF_ONNX
        self.engine = rp.V10PerformanceEngine(perf_onnx=self.model)
        self.original = self.engine.project_to_arkit51
        self.columns = [[i for i, name in enumerate(rp.FACE) if name.startswith(g)] for g in GROUPS]
        if list(map(len, self.columns)) != [2, 2, 1, 2]:
            raise ValueError("Unexpected shape of facial controls")
        rp.serve.get_v10_engine = lambda: self.engine

    def measure(self, voice_dir, voice, label, requested):
        rp = self.rp
        wav = rp.PCM(voice_dir / voice["file"])
        rp.serve.voice = wav
        totals = np.zeros(4)
        samples = 0

        def perturb(*args):
            nonlocal samples
            raw = self.original(*args)
            changed = raw.copy()
            for j, cols in enumerate(self.columns):
                if requested[j]:
                    changed[:, cols] = np.clip(raw[:, cols] + requested[j], 0, 1)
                    totals[j] += (changed[:, cols] - raw[:, cols]).mean(axis=1).sum(dtype=float)
            samples += len(raw)
            return changed

        self.engine.project_to_arkit51 = perturb
        try:
            clock, poses = rp.performance(rp.serve.V10_MODEL_NAME, voice["text"], self.choices[label]["affect"], wav)
        finally:
            self.engine.project_to_arkit51 = self.original
        width = wav.rate // 30
        signal = wav.pcm[: len(wav.pcm) // width * width].reshape(-1, width)
        ticks = np.flatnonzero(np.sqrt(np.mean(signal ** 2, axis=1)) > .01) / 30
        ix = np.rint((ticks - clock[0]) * 60).astype(int)
        if len(ix) < 10 or not samples or not np.allclose(clock[ix], ticks, atol=1e-6):
            raise ValueError("Insufficient or unaligned voiced observations")
        faces = np.array([poses[i]["l2_face"] for i in ix])
        return dict(final=[float(faces[:, c].mean()) for c in self.columns], raw_delta=(totals / samples).tolist(),
                    voiced_frames=len(ix), raw_frames=samples)


def experiment(root, assessment=False):
    folder = root / "driver-calibration/voices"
    if sha(folder / "voices.json") != MANIFEST:
        raise IOError("Calibration manifest changed")
    voices = json.loads((folder / "voices.json").read_bytes())["voices"]
    if [v["role"] for v in voices] != ["fit"] * 4 + ["check"] * 2 or len({v["speaker"] for v in voices}) != 6:
        raise ValueError("Calibration grouping changed")
    if any(sha(folder / v["file"]) != v["sha256"] for v in voices):
        raise IOError("Calibration recording changed")
    if assessment:
        return evaluate_models(root, folder, voices[4:])
    runner = Driver(root, None)
    if sha(runner.model) != PUBLISHED:
        raise IOError("Published reference changed")
    cache = root / "driver-calibration/runs"
    signature = dict(plan=PLAN, driver=DRIVER, source=sha(Path(__file__)), model=PUBLISHED, voices=MANIFEST)
    joint = np.array([.04, -.03, .04, -.03])
    jacobians, neutral_levels, validation = [], [], []
    for voice in voices:
        matrices = []
        for label in LABELS:
            levels = [np.zeros(4)] + ([sign * col for col in .05 * np.eye(4) for sign in (1, -1)]
                                      if voice["role"] == "fit" else [joint, -joint])
            rows = []
            for i, level in enumerate(levels):
                path = cache / f"{voice['source_id']}-{label}-{i:02d}.json"
                if not path.is_file():
                    save(path, dict(signature=signature, offset=level.tolist(),
                                    observation=runner.measure(folder, voice, label, level)))
                seen = json.loads(path.read_bytes())
                if seen["signature"] != signature or seen["offset"] != level.tolist():
                    raise ValueError("Existing perturbation observation has a different definition")
                rows.append(seen["observation"])
            finals = np.array([r["final"] for r in rows])
            inputs = np.array([r["raw_delta"] for r in rows])
            if len({r["voiced_frames"] for r in rows}) != 1:
                raise ValueError("Matched observations cover different frames")
            if voice["role"] == "fit":
                denom = np.diag(inputs[1::2] - inputs[2::2])
                if (denom <= .005).any():
                    raise ValueError("Insufficient applied perturbation")
                matrices.append(((finals[1::2] - finals[2::2]) / denom[:, None]).T)
                if label == "neutral":
                    neutral_levels.append(finals[0])
            else:
                for i in (1, 2):
                    validation.append(dict(speaker=voice["speaker"], condition=label, raw=inputs[i].tolist(),
                                           actual=(finals[i] - finals[0]).tolist()))
        if matrices:
            jacobians.append(np.stack(matrices))
        print("Completed calibration speaker", voice["speaker"], voice["role"], flush=True)
    J = np.mean(jacobians, axis=0)
    for row in validation:
        truth = np.array(row["actual"])
        row["camera_mae"] = float(np.abs(J[LABELS.index(row["condition"])] @ row["raw"] - truth).mean())
        row["identity_mae"] = float(np.abs(np.array(row["raw"]) - truth).mean())
    save(root / "round5-driver-response.json", dict(signature=signature, labels=LABELS, groups=GROUPS,
         matrix=J.tolist(), neutral_fit_mean=np.mean(neutral_levels, axis=0).tolist(), check=validation,
         holdout_mae={arm: float(np.mean([r[arm + "_mae"] for r in validation])) for arm in ("camera", "identity")},
         runs=4*3*9+2*3*3, matrix_rank=[int(np.linalg.matrix_rank(m)) for m in J]))


def evaluate_models(root, folder, voices):
    learned = json.loads((root / "trained.json").read_bytes())
    models = {"published": None, **{k: root / "models" / (k + ".onnx") for k in learned["trials"]}}
    outputs = {}
    for key, path in models.items():
        runner = Driver(root, path)
        expected = PUBLISHED if path is None else learned["exports"][key]["export"]["onnx_sha256"]
        if sha(runner.model) != expected:
            raise IOError("Wrong held-out model " + key)
        outputs[key] = np.asarray([[runner.measure(folder, v, label, np.zeros(4))["final"] for label in LABELS] for v in voices])
    scores = {}
    for key in learned["trials"]:
        diff = outputs[key] - outputs["published"]
        contrasts = diff[:, 1:] - diff[:, :1]
        achieved = np.concatenate((contrasts[:, 0, :2], contrasts[:, 1, 2:]), axis=1)
        neutral = float(np.abs(diff[:, 0]).mean())
        target = float(np.abs(achieved - [.010, .030, .040, .015]).mean())
        scores[key] = dict(neutral_mae=neutral, target_mae=target, score=(neutral+target)/2,
                           mean_achieved=achieved.mean(axis=0).tolist())
    save(root / "heldout-driver.json", dict(voices=[v["source_id"] for v in voices], scores=scores,
                                            output={k: a.tolist() for k,a in outputs.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assess", action="store_true")
    args = parser.parse_args()
    experiment(args.root.resolve(), args.assess)
