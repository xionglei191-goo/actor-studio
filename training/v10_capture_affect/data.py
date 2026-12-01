"""Prepare a versioned, actor- and script-disjoint BEAT pilot with explicit observation masks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from runtime.features import offline
from runtime.rig import FACE, ROOT
from tools.measure_mandarin_brow_motion import expression_track
from tools.measure_mandarin_jaw import SCRIPT_ENDS
from training import fetch_captures as upstream
from training.datasets_dialogue import parse_textgrid_words


CACHE = ROOT / ".cache/v10-capture-affect"
REPORT = ROOT / "evidence/v10-capture-affect-20261129"
SOURCES = CACHE / "recordings"
LABELS = ("neutral", "joy", "anger", "sadness", "surprise", "fear", "disgust")
ZH_PART = {22: "train", 23: "train", 24: "train", 13: "dev", 12: "test"}
REGIONS = (
    "browInnerUp",
    "browOuterUp",
    "browDown",
    "cheekSquint",
    "eyeSquint",
    "eyeWide",
    "noseSneer",
    "mouthSmile",
    "mouthFrown",
    "mouthStretch",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(value):
    return hashlib.sha256(("capture-affect-v1/" + str(value)).encode()).digest()


def category(number):
    return next(name for end, name in SCRIPT_ENDS if number <= end)


def script_split():
    parts = {}
    for label in LABELS:
        numbers = sorted((n for n in range(1, 119) if category(n) == label), key=rank)
        # Each number identifies the same script in both languages. Reserve within each class.
        n = len(numbers)
        for ix, number in enumerate(numbers):
            parts[number] = "test" if ix < max(1, n // 4) else "dev" if ix < max(2, n // 2) else "train"
    # The released validation actor has precisely script 74 for anger and 103 for fear.
    # Reserve those using file availability alone. Keep 73 and 104 for the short-recording actors.
    parts.update({73: "train", 74: "dev", 103: "dev", 104: "train", 105: "test", 106: "train"})
    return parts


def actor_part(person):
    if person in ZH_PART:
        return ZH_PART[person]
    if person in (4, 6, 20, 26):
        return "dev"
    if person in (5, 16, 19, 28):
        return "test"
    return "train"


def fetch_sources():
    source_file = REPORT / "sources.json"
    if source_file.exists():
        rows = read(source_file)
        partition = script_split()
        if all(partition[r["script"]] == r["part"] for r in rows) and all(
            (ROOT / f["local"]).is_file() and digest(ROOT / f["local"]) == f["sha256"]
            for row in rows
            for f in row["files"].values()
        ):
            return rows
    release = upstream.collect("BEAT2", upstream.BEAT2)
    prefix = "beat_chinese_v2.0.0"
    splits = script_split()
    buckets = defaultdict(list)
    for name in release:
        p = Path(name)
        if not name.startswith(prefix + "/smplxflame_30/") or p.suffix != ".npz":
            continue
        person, _, kind, start, end = p.stem.split("_")
        if kind != "2" or start != end or int(start) not in splits or int(person) not in ZH_PART:
            continue
        part = ZH_PART[int(person)]
        if splits[int(start)] != part:
            continue
        remotes = dict(
            pose=name, wav=f"{prefix}/wave16k/{p.stem}.wav", grid=f"{prefix}/textgrid/{p.stem}.TextGrid"
        )
        if all(f in release for f in remotes.values()):
            buckets[(int(person), category(int(start)))].append((p.stem, int(start), remotes))
    upstream.CACHE = SOURCES
    jobs, records = [], []
    for (person, label), entries in sorted(buckets.items()):
        limit = 8 if label == "neutral" else 5
        for ident, script, files in sorted(entries, key=lambda item: rank(item[0]))[:limit]:
            row = dict(id=ident, speaker=person, script=script, label=label, part=ZH_PART[person], files={})
            for key, remote in files.items():
                fname = {"pose": "pose.npz", "wav": "wav.wav", "grid": "alignment.TextGrid"}[key]
                existing = (
                    ROOT / ".cache/captures/zh" / ident / fname,
                    ROOT / ".cache/affect-motion-reference/mandarin" / ident / fname,
                )
                meta = release[remote]
                expected = meta.get("lfs", {}).get("sha256")
                path = next(
                    (
                        f
                        for f in existing
                        if f.is_file()
                        and f.stat().st_size == meta["size"]
                        and (not expected or digest(f) == expected)
                    ),
                    SOURCES / ident / fname,
                )
                if path == SOURCES / ident / fname:
                    jobs.append(("BEAT2", upstream.BEAT2, remote, f"{ident}/{fname}", meta))
                row["files"][key] = dict(
                    local=path.relative_to(ROOT).as_posix(),
                    remote=remote,
                    revision=upstream.BEAT2,
                    bytes=meta["size"],
                    blob=meta["blobId"],
                )
            records.append(row)
    print("Selected recordings", len(records), "remote files to verify/download", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for n, _ in enumerate(pool.map(upstream.fetch, jobs), 1):
            if n % 30 == 0:
                print("Retrieved", n, "/", len(jobs), flush=True)
    for row in records:
        for ref in row["files"].values():
            path = ROOT / ref["local"]
            raw = path.read_bytes()
            meta = release[ref["remote"]]
            sha = hashlib.sha256(raw).hexdigest()
            published = meta.get("lfs", {}).get("sha256")
            verified = (
                sha == published
                if published
                else hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == meta["blobId"]
            )
            if not verified:
                raise ValueError(f"Upstream hash mismatch: {path}")
            ref["sha256"] = sha
    write(source_file, records)
    return records


def mapping_files():
    root = ROOT / ".cache/captures"
    splits = script_split()
    eligible = {}
    bootstrap = root / "manifest.json"
    for row in read(bootstrap)["recordings"] if bootstrap.is_file() else ():
        if row["language"] != "en":
            continue
        person = int(row["speaker"])
        if person in ZH_PART:
            continue
        part = actor_part(person)
        _, _, kind, lo, hi = row["id"].split("_")
        if kind == "0" and (lo != hi or splits.get(int(lo)) != part):
            continue
        # The mapping may learn from unlabelled English conversation, only on the fit side.
        if kind != "0" and part != "train":
            continue
        eligible[row["id"]] = (root / row["pose"], root / row["face"])
    index = CACHE / "english-pairs.json"
    if index.is_file():
        saved = read(index)
        if all(
            n.split("_")[2] != "0" or splits.get(int(n.split("_")[-1])) == actor_part(int(n.split("_")[0]))
            for n in saved
        ) and all((ROOT / p).is_file() for paths in saved.values() for p in paths):
            return {name: tuple(ROOT / p for p in paths) for name, paths in saved.items()}
    old = upstream.collect("BEAT", upstream.BEAT)
    modern = upstream.collect("BEAT2", upstream.BEAT2)
    # Recover the published study's exact pairs when the original capture cache is absent.
    frozen = REPORT / "mapping.json"
    if frozen.exists():
        rows = read(frozen)["english"]
        if all(
            r["part"] == actor_part(r["speaker"])
            and (r["id"].split("_")[2] != "0" or splits.get(int(r["id"].split("_")[-1])) == r["part"])
            for r in rows
        ):
            upstream.CACHE = CACHE / "english"
            jobs, pairs = [], {}
            for r in rows:
                name, person = r["id"], r["speaker"]
                files = [
                    (
                        modern,
                        "BEAT2",
                        upstream.BEAT2,
                        f"beat_english_v2.0.0/smplxflame_30/{name}.npz",
                        "pose.npz",
                    ),
                    (
                        old,
                        "BEAT",
                        upstream.BEAT,
                        f"beat_english_v0.2.1/beat_english_v0.2.1/{person}/{name}.json",
                        "face.json",
                    ),
                ]
                paths = []
                for catalog, repo, rev, remote, filename in files:
                    local = f"{name}/{filename}"
                    jobs.append((repo, rev, remote, local, catalog[remote]))
                    paths.append(upstream.CACHE / local)
                pairs[name] = tuple(paths)
            with ThreadPoolExecutor(max_workers=6) as pool:
                for _ in pool.map(upstream.fetch, jobs):
                    pass
            write(index, {k: [p.relative_to(ROOT).as_posix() for p in paths] for k, paths in pairs.items()})
            return pairs
    buckets = defaultdict(list)
    for remote in old:
        p = Path(remote)
        fields = p.stem.split("_")
        if p.suffix != ".json" or len(fields) != 5 or fields[2] != "0" or fields[3] != fields[4]:
            continue
        person, script = int(fields[0]), int(fields[3])
        part = actor_part(person)
        pose = f"beat_english_v2.0.0/smplxflame_30/{p.stem}.npz"
        if person not in ZH_PART and splits.get(script) == part and pose in modern:
            buckets[person].append((p.stem, remote, pose))
    jobs = []
    upstream.CACHE = CACHE / "english"
    for person, options in sorted(buckets.items()):
        count = sum(key.startswith(str(person) + "_") for key in eligible)
        for ident, face, pose in sorted(options, key=lambda t: rank(t[0])):
            if count >= 5:
                break
            if ident in eligible:
                continue
            pair = []
            for remote, repo, rev, catalog, filename in (
                (pose, "BEAT2", upstream.BEAT2, modern, "pose.npz"),
                (face, "BEAT", upstream.BEAT, old, "face.json"),
            ):
                nearby = (
                    root / "en" / ident / filename,
                    ROOT / ".cache/turn-expression/beat-pauses" / ident / filename,
                )
                path = next(
                    (p for p in nearby if p.is_file() and p.stat().st_size == catalog[remote]["size"]),
                    upstream.CACHE / ident / filename,
                )
                if path == upstream.CACHE / ident / filename:
                    jobs.append((repo, rev, remote, f"{ident}/{filename}", catalog[remote]))
                pair.append(path)
            eligible[ident] = tuple(pair)
            count += 1
    print("Mapping pairs", len(eligible), "files to fetch", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(upstream.fetch, jobs):
            pass
    write(index, {k: [p.relative_to(ROOT).as_posix() for p in v] for k, v in eligible.items()})
    return eligible


def english_pairs():
    grouped = defaultdict(list)
    provenance = []
    for ident, (pose_path, face_path) in mapping_files().items():
        person = int(ident.split("_")[0])
        part = actor_part(person)
        x, hz = expression_track(pose_path)
        face = read(face_path)
        times = np.asarray([r["time"] for r in face["frames"]])
        if abs(len(x) / hz - times[-1]) > 0.30 or np.diff(times).min() <= 0:
            continue
        names = face["names"]
        if set(names) != set(FACE) or np.ptp(x[:, :100], axis=0).max() < 1e-5:
            continue
        values = np.asarray([r["weights"] for r in face["frames"]])[:, [names.index(k) for k in FACE]]
        idx = np.linspace(5, len(x) - 6, min(500, len(x) - 10), dtype=int)
        y = np.column_stack([np.interp(idx / hz, times, c) for c in values.T])
        grouped[part].append((person, x[idx], y))
        provenance.append(
            dict(
                id=ident,
                speaker=person,
                part=part,
                pose_sha256=digest(pose_path),
                face_sha256=digest(face_path),
            )
        )
    return grouped, provenance


def fit_map():
    groups, provenance = english_pairs()
    x = np.concatenate([r[1] for r in groups["train"]])
    y = np.concatenate([r[2] for r in groups["train"]])
    center, scale, bias = x.mean(0), x.std(0).clip(0.02), y.mean(0)
    x = (x - center) / scale
    coef = np.linalg.solve(x.T @ x + 4 * np.eye(x.shape[1]), x.T @ (y - bias))

    def predict(raw):
        return np.clip((raw - center) / scale @ coef + bias, 0, 1)

    quality = {}
    for part in ("dev", "test"):
        samples = groups[part]
        if not samples:
            raise ValueError(f"No English {part} pairs")
        by_person = defaultdict(list)
        for person, raw, obs in samples:
            estimate = predict(raw)
            correlations = np.full(len(FACE), np.nan)
            for i in range(len(FACE)):
                if obs[:, i].std() > 0.008 and estimate[:, i].std() > 1e-5:
                    correlations[i] = np.corrcoef(obs[:, i], estimate[:, i])[0, 1]
            by_person[person].append(
                np.stack([correlations, np.abs(estimate - obs).mean(0), np.abs(obs - bias).mean(0)])
            )
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            metrics = np.nanmedian([np.nanmedian(arr, axis=0) for arr in by_person.values()], axis=0)
        quality[part] = {
            name: dict(
                r=round(float(np.nan_to_num(metrics[0, i])), 4),
                mae=round(float(metrics[1, i]), 5),
                mean_baseline=round(float(metrics[2, i]), 5),
            )
            for i, name in enumerate(FACE)
        }
    # Development data alone determine which estimated channels may supervise the candidate.
    mask = np.array([m["r"] >= 0.45 and m["mae"] < m["mean_baseline"] for m in quality["dev"].values()])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(REPORT / "flame-to-arkit.npz", center=center, scale=scale, bias=bias, coef=coef, mask=mask)
    write(
        REPORT / "mapping.json",
        dict(english=provenance, metrics=quality, retained=[n for n, b in zip(FACE, mask) if b]),
    )
    return predict, mask


def prepare():
    rows = fetch_sources()
    predict, mask = fit_map()
    dest = CACHE / "prepared"
    dest.mkdir(parents=True, exist_ok=True)
    result, rejected = [], []
    for row in rows:
        files = {k: ROOT / v["local"] for k, v in row["files"].items()}
        x, hz = expression_track(files["pose"])
        pcm, rate = sf.read(files["wav"], dtype="float32", always_2d=True)
        audio = offline(pcm.mean(axis=1), rate)
        if hz != 30 or abs(len(audio) - len(x)) > 10:
            rejected.append(
                dict(
                    id=row["id"], reason="duration mismatch", hz=hz, audio_frames=len(audio), face_frames=len(x)
                )
            )
            continue
        length = min(len(audio), len(x))
        grid = parse_textgrid_words(files["grid"])
        words = [(a, b, w) for a, b, w in grid if w.strip().lower() not in ("", "sp", "sil", "spn", "<unk>")]
        speech = np.zeros(length, bool)
        for start, end, _ in words:
            speech[max(0, round(start * 30)) : min(length, round(end * 30))] = True
        if speech.sum() < 30:
            rejected.append(dict(id=row["id"], reason="less than one second of aligned speech"))
            continue
        path = dest / (row["id"] + ".npz")
        np.savez_compressed(
            path,
            audio=audio[:length].astype("f4"),
            flame=x[:length, :100].astype("f4"),
            face=predict(x[:length]).astype("f4"),
            mask=mask,
            speech=speech,
        )
        result.append(
            {k: row[k] for k in ("id", "part", "speaker", "script", "label")}
            | dict(
                file=path.name, frames=length, voiced=int(speech.sum()), text="".join(w for _, _, w in words)
            )
        )
    write(REPORT / "rejected.json", rejected)
    for field in ("speaker", "script", "text"):
        sets = [{r[field] for r in result if r["part"] == part} for part in ("train", "dev", "test")]
        if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError(f"Partition overlap in {field}")
    # Prior project exposure is reported separately from this pilot's partitions.
    past = set(read(ROOT / "evidence/emotional-speech-review/复核数据.json")["mandarin_jaw"]["recording_ids"])
    base = {
        Path(r["file"]).stem.removeprefix("beat_")
        for r in read(ROOT / ".cache/prepared/manifest.json")["recordings"]
        if r["split"] == "train"
    }
    for r in result:
        r["prior_jaw_study"] = r["id"] in past
        r["original_v10_training_recording"] = r["id"] in base
    write(REPORT / "prepared.json", result)
    for part in ("train", "dev", "test"):
        print(part, Counter(r["label"] for r in result if r["part"] == part))
    print(
        "Retained expression channels",
        [n for n, b in zip(FACE, mask) if b and n.startswith(REGIONS)],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    fetch_sources() if args.fetch_only else prepare()
