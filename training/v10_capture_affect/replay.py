"""Replay both V10 weights on identical PCM, with the normal 60 Hz speech clock and no network output."""

import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

from runtime.rig import FACE, ROOT
from runtime.speaking_intent import primary_choices
from runtime.v9_performance import V10PerformanceEngine, V10_PERF_ONNX
from tools.check_speech_transitions import Recording, performance, serve
from tools.measure_mandarin_ema import phone_intervals
from training.datasets_dialogue import parse_textgrid_words
from training.v10_capture_affect.data import CACHE, REPORT, digest, read, write


STAGE = CACHE / "review"
ESD_REV = "dc57273e5872666a110e68dd9e0eee11d5efad60"
ESD_ROWS = (713, 4224, 7739)


def external():
    root = CACHE / "external"
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "esd.json"
    if manifest.is_file():
        rows = read(manifest)
        if all(digest(ROOT / r["file"]) == r["sha256"] for r in rows):
            return rows
    rows = []
    for i in ESD_ROWS:
        query = dict(dataset="jspaulsen/esd", config="default", split="train", offset=i, length=1)
        response = requests.get("https://datasets-server.huggingface.co/rows", params=query, timeout=45)
        response.raise_for_status()
        r = response.json()["rows"][0]["row"]
        url = r["audio"][0]["src"]
        assert ESD_REV in url and r["emotion"] == "neutral" and r["language"] == "zh"
        audio = requests.get(url, timeout=45)
        audio.raise_for_status()
        path = root / f"esd-{i}.wav"
        path.write_bytes(audio.content)
        info = sf.info(path)
        rows.append(
            dict(
                id=f"esd-{i}",
                speaker=r["speaker_id"],
                text=r["transcript"],
                audio_label=r["emotion"],
                file=path.relative_to(ROOT).as_posix(),
                sha256=digest(path),
                row=i,
                revision=ESD_REV,
                seconds=info.frames / info.samplerate,
            )
        )
    write(manifest, rows)
    return rows


class PCM(Recording):
    def __init__(self, path, bounds=None):
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        if bounds:
            data = data[round(rate * bounds[0]) : round(rate * bounds[1])]
        divisor = math.gcd(rate, 24000)
        self.pcm = resample_poly(data.mean(1), 24000 // divisor, rate // divisor).astype("f")
        self.rate = 24000


def driver_files():
    files = list((ROOT / "runtime").glob("*.py")) + list((ROOT / "physics").glob("*.py"))
    for pattern in ("*.json", "*.npz", "*.onnx"):
        files.extend((ROOT / "assets").glob(pattern))
    files.extend((ROOT / "assets/v9/models").glob("*.npz"))
    files += [V10_PERF_ONNX, ROOT / "assets/v9/models/v9-soft-tissue-field.onnx"]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files if p.is_file()}


def phone_cases():
    rows = []
    archive = ROOT / ".cache/labial-release/ema/TextGrids.zip"
    for speaker, ident, text, phone in [
        ("F004", "0781", "龙龙去海边晒过太阳了", "p"),
        ("F004", "0593", "雨衣", "y"),
        ("M005", "0593", "雨衣", "y"),
    ]:
        folder = CACHE / "phonetics" / speaker
        folder.mkdir(parents=True, exist_ok=True)
        grid, path = folder / (ident + ".TextGrid"), folder / (ident + ".wav")
        if not grid.is_file():
            with zipfile.ZipFile(archive) as grids:
                grid.write_bytes(grids.read(f"TextGrids/{speaker}/{ident}.TextGrid"))
        if not path.is_file():
            shutil.copyfile(ROOT / f".cache/lip-trajectory/media/{speaker}/{ident}.wav", path)
        phones = phone_intervals(grid.read_text(encoding="utf-8-sig"))
        start, end, _ = next((a, b, n) for a, b, n in phones if n.startswith(phone))
        bounds = (max(0.0, phones[0][0] - 0.22), phones[-1][1] + 0.22)
        rows.append(
            dict(
                id=f"{speaker}-{ident}",
                text=text,
                phone=phone,
                bounds=bounds,
                window=[start - bounds[0], end - bounds[0]],
                file=path.relative_to(ROOT).as_posix(),
                grid_sha256=digest(grid),
                sha256=digest(path),
                speaker=speaker,
            )
        )
    return rows


def measure_phone(frames, times, row):
    face = np.array([p["l2_face"] for p in frames])
    organs = [p["l3_organs"] for p in frames]
    seal = np.array([p["bilabial_seal"] > 0.5 for p in organs])
    a, b = row["window"]
    ix = (times >= a) & (times < b)
    vicinity = (times >= a - 0.13) & (times <= b + 0.20)
    jaw, close = face[:, FACE.index("jawOpen")], face[:, FACE.index("mouthClose")]
    exact = dict(
        window_frames=int(ix.sum()),
        sealed_frames=int(seal[ix].sum()),
        jaw_mean=float(jaw[ix].mean()),
        closed_mean=float(close[ix].mean()),
        pucker=float(face[ix, FACE.index("mouthPucker")].mean()),
        funnel=float(face[ix, FACE.index("mouthFunnel")].mean()),
        upper_forward=float(np.mean([p.get("upper_lip_forward", 0.0) for p, keep in zip(organs, ix) if keep])),
        lower_forward=float(np.mean([p.get("lower_lip_forward", 0.0) for p, keep in zip(organs, ix) if keep])),
    )
    if row["phone"] == "p":
        exact["contact_ms_relative_to_b"] = np.round(1000 * (times[vicinity & seal] - a), 2).tolist()
        exact["seal_rule_errors"] = int(np.sum(vicinity & seal & ((jaw > 0.15001) | (close + 0.00001 < jaw))))
    return exact


def collect():
    import torch

    torch.set_num_threads(2)
    STAGE.mkdir(parents=True, exist_ok=True)
    run_id = driver_files()
    for rel in run_id:
        if rel.startswith(("runtime/", "physics/")) or (ROOT / rel).stat().st_size < 2_000_000:
            dest = CACHE / "driver" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dest)
    names = read(REPORT / "fit.json")["channels"]
    channels = [FACE.index(n) for n in names]
    variants = {"original": V10_PERF_ONNX, "candidate": REPORT / "candidate" / V10_PERF_ONNX.name}
    engines = {k: V10PerformanceEngine(perf_onnx=p) for k, p in variants.items()}
    model_digests = {k: digest(p) for k, p in variants.items()}
    driver_id = hashlib.sha256(json.dumps(run_id, sort_keys=True).encode()).hexdigest()
    serve.encoder = serve.Semantics()
    serve.director = serve.ActionDirector(serve.encoder)
    choices = primary_choices()
    clips, stage, suite, mouth = [], [], [], []

    def animate(edition, label, wav, text):
        identity = "|".join(
            (
                driver_id,
                model_digests[edition],
                label,
                text,
                str(wav.rate),
                hashlib.sha256(wav.pcm.tobytes()).hexdigest(),
                digest(Path(__file__)),
                digest(ROOT / "tools/check_speech_transitions.py"),
            )
        )
        cache = CACHE / "playouts" / (hashlib.sha256(identity.encode()).hexdigest() + ".json.gz")
        cache.parent.mkdir(parents=True, exist_ok=True)
        if cache.is_file():
            with gzip.open(cache, "rt", encoding="utf8") as f:
                clock, poses = json.load(f)
            return np.asarray(clock), poses
        serve.get_v10_engine = lambda: engines[edition]
        serve.voice = wav
        clock, poses = performance(serve.V10_MODEL_NAME, text, choices[label]["affect"], wav)
        partial = cache.with_suffix(".part")
        with gzip.open(partial, "wt", encoding="utf8", compresslevel=2) as f:
            json.dump((clock.tolist(), poses), f, separators=(",", ":"))
        partial.replace(cache)
        return clock, poses

    def add_clip(key, times, frames, start, end, meta):
        times30 = np.arange(math.ceil(start * 30), math.floor(end * 30)) / 30
        indices = np.rint((times30 - times[0]) * 60).astype(int)
        if not len(indices) or max(abs(times[indices] - times30)) > 1e-4:
            raise ValueError("Unexpected audio-to-packet clock")
        # Each take arrives from the same initial pose and camera. Omit the warmup from the movie.
        for _ in range(12):
            stage.append(dict(label="front-warm-" + str(len(stage)), packet=frames[indices[0]]))
        for i, ix in enumerate(indices):
            stage.append(dict(label=f"front-{key}-{i:04d}", packet=frames[ix]))
        clips.append(dict(key=key, frames=len(indices), fps=30, start=float(times30[0]), **meta))

    examples = external()
    data = read(REPORT / "prepared.json")

    def norm(s):
        return re.sub(r"[^\u3400-\u9fff\w]", "", s)

    for r in examples:
        assert not any(norm(r["text"]) in norm(z["text"]) for z in data)
        wav = PCM(ROOT / r["file"])
        secs = len(wav.pcm) / wav.rate
        audible = np.flatnonzero(np.abs(wav.pcm) > 0.018) / wav.rate
        start, end = max(0.0, audible[0] - 0.10), min(secs, audible[-1] + 0.12)
        for edition in variants:
            means = {}
            for label in ("neutral", "fear", "surprise"):
                ts, frames = animate(edition, label, wav, r["text"])
                ix = (ts >= start) & (ts < end)
                face = np.asarray([p["l2_face"] for p in frames])[ix][:, channels]
                means[label] = face
                key = hashlib.sha256(f"view-11/{edition}/{r['id']}/{label}".encode()).hexdigest()[:10]
                add_clip(
                    key,
                    ts,
                    frames,
                    start,
                    end,
                    dict(kind="blind", edition=edition, emotion=label, source=r["id"]),
                )
            delta = means["fear"] - means["surprise"]
            suite.append(
                dict(
                    source=r["id"],
                    edition=edition,
                    mean_abs_fear_surprise=float(np.abs(delta).mean()),
                    mean_abs_fear_neutral=float(np.abs(means["fear"] - means["neutral"]).mean()),
                    mean_abs_surprise_neutral=float(np.abs(means["surprise"] - means["neutral"]).mean()),
                )
            )
        print("New voice", r["id"], flush=True)
    for row in phone_cases():
        wav = PCM(ROOT / row["file"], row["bounds"])
        for label in ("neutral", "fear", "surprise"):
            pair = {}
            for edition in variants:
                ts, frames = animate(edition, label, wav, row["text"])
                pair[edition] = measure_phone(frames, ts, row)
                if label == "neutral" and row["id"] in ("F004-0781", "F004-0593"):
                    a, b = row["window"]
                    add_clip(
                        f"{row['id']}-{edition}",
                        ts,
                        frames,
                        max(0.0, a - 0.23),
                        min(ts[-1], b + 0.28),
                        dict(kind="speech", emotion=label, edition=edition, source=row["id"]),
                    )
            mouth.append(
                dict(
                    recording=row["id"],
                    text=row["text"],
                    phone=row["phone"],
                    emotion=label,
                    measured_window=row["window"],
                    **pair,
                )
            )
        print("Pronunciation", row["id"], flush=True)
    sources = {r["id"]: r for r in read(REPORT / "sources.json")}
    for label in ("fear", "surprise"):
        r = next(z for z in data if z["part"] == "test" and z["label"] == label)
        files = sources[r["id"]]["files"]
        words = [
            (a, b, w)
            for a, b, w in parse_textgrid_words(ROOT / files["grid"]["local"])
            if w.strip().lower() not in ("", "sp", "spn", "sil", "<unk>")
        ]
        ix = len(words) // 2
        start = max(0, words[ix][0] - 0.10)
        chunk = [q for q in words[ix:] if q[1] <= start + 2.95]
        end = chunk[-1][1] + 0.08 if chunk else start + 2.0
        wav = PCM(ROOT / files["wav"]["local"], (start, end))
        ts, frames = animate("original", "neutral", wav, "".join(w for a, b, w in chunk))
        with np.load(CACHE / "prepared" / r["file"]) as p:
            observed = p["face"]
        for t, frame in zip(ts, frames):
            sample = int(np.clip(round((t + start) * 30), 0, len(observed) - 1))
            for idx in channels:
                frame["l2_face"][idx] = float(observed[sample, idx])
        add_clip(
            "capture-" + label,
            ts,
            frames,
            0.0,
            len(wav.pcm) / wav.rate,
            dict(kind="capture", emotion=label, source=r["id"], source_start=start),
        )
    changes = [k for k, v in run_id.items() if digest(ROOT / k) != v]
    if changes:
        raise RuntimeError(f"Active drivers changed during replay: {changes}")
    images = [r["label"] for r in stage if not r["label"].startswith("front-warm-")]
    write(
        REPORT / "replay.json",
        dict(
            independent_voices=examples,
            phone_sources=phone_cases(),
            phonetics=mouth,
            expression=suite,
            clips=clips,
            driver_sha256=run_id,
            models=model_digests,
        ),
    )
    write(
        STAGE / "stage-job.json",
        dict(
            name="frames",
            samples=stage,
            settings=dict(timeline=True, framing="brow_portrait", measure_brows=True, images=images),
        ),
    )
    print("Prepared native comparison", len(clips), "clips", len(images), "render frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    external() if args.fetch_only else collect()
