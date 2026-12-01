"""Extract real, QC-checked trajectories for the complete EmotionTalk manifest in restartable shards."""

from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
import traceback
import zipfile

from bootstrap import HOME, LOCAL, MANIFEST_SHA, ROOT, RUN, SOURCE_SHA, digest, stage_file

sys.path.insert(0, str(ROOT))
import numpy as np
from training.v10_capture_affect import emotiontalk as et
from runtime.rig import FACE


ARCHIVE = LOCAL / "Multimodal.tar"
MANIFEST = "emotiontalk-full-manifest.csv"
PILOT = HOME / "cache/v1-f4404c6b36-64184e22/prepared"
SHARDS = RUN / "shards"
SIZE = 64
RECIPE = "full-v1-original-30hz-384"
_tar_fd = None
_pilot_ids = set()


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def indexed_media():
    index = {}
    with tarfile.open(ARCHIVE, mode="r:") as archive:
        for item in archive:
            if not item.isfile() or not item.size:
                continue
            name = Path(item.name)
            if name.suffix.lower() not in et.VIDEO:
                continue
            uid = et.clip_id(name)
            if not uid:
                continue
            rank = int("subvideo-tgt" in item.name.lower() or "subvideo_tgt" in item.name.lower())
            if uid in index:
                if index[uid][0] == rank:
                    raise ValueError("Two target streams have the same priority: " + uid)
                if index[uid][0] > rank:
                    continue
            index[uid] = (rank, item.offset_data, item.size, name.suffix.lower())
    return index


def shard_order(rows, media):
    # File-size quartiles approximate duration before full media QC. Round-robin sampling
    # gives the initial throughput benchmark all seven classes and a range of clip lengths.
    buckets = defaultdict(list)
    train = [r for r in rows if r["role"] == "train_full"]
    by_label = defaultdict(list)
    for row in train:
        by_label[row["visual_label"]].append(row)
    for label, names in by_label.items():
        ordered = sorted(names, key=lambda r: (media.get(r["id"], (0, 0, 0, ""))[2], r["id"]))
        for i, row in enumerate(ordered):
            buckets[label, i * 4 // len(ordered)].append(row)
    def rank(row):
        return hashlib.sha256(("emotiontalk-full-v1/" + row["id"]).encode()).digest()
    queues = [deque(sorted(buckets[k], key=rank)) for k in sorted(buckets)]
    first = []
    while len(first) < min(256, len(train)):
        for q in queues:
            if q and len(first) < 256:
                first.append(q.popleft())
    used = {r["id"] for r in first}
    return first + sorted((r for r in rows if r["id"] not in used), key=rank)


def validate_track(path, meta):
    with np.load(path, allow_pickle=False) as data:
        audio, face, speech = data["audio"], data["face"], data["speech"]
        n = len(speech)
        if (audio.shape != (n, 67) or face.shape != (n, len(FACE)) or speech.dtype != bool or
                n != meta["frames"] or speech.sum() != meta["voiced"] or speech[32:].sum() < 12 or
                not np.isfinite(audio).all() or not np.isfinite(face).all()):
            raise ValueError("Invalid cached trajectory")
        # Exact two-second acoustic feature windows detect recoded clips sharing a track.
        stamps = []
        for start in range(0, n - 60 + 1, 15):
            segment = audio[start:start + 60]
            if np.std(segment[:, 64]) > 0.04:
                stamps.append(hashlib.sha256(np.round(segment[:, :65], 3).astype("<f4").tobytes()).hexdigest()[:32])
    return stamps


def observe(item):
    global _tar_fd
    row, entry = item
    uid = row["id"]
    record = {"id": uid, "role": row["role"], "label": row["visual_label"]}
    if entry is None:
        return dict(record, reason="missing target video"), None
    if _tar_fd is None:
        _tar_fd = os.open(ARCHIVE, os.O_RDONLY)
    _, offset, size, suffix = entry
    raw = os.pread(_tar_fd, size, offset)
    if len(raw) != size:
        raise IOError("Short source read: " + uid)
    record["media_sha256"] = hashlib.sha256(raw).hexdigest()
    dest = LOCAL / "work" / (uid + ".npz")
    if uid in _pilot_ids:
        old = PILOT / (uid + ".npz")
        meta = load_json(old.with_suffix(".json"))
        shutil.copyfile(old, dest)
        stamps = validate_track(dest, meta)
        return dict(record, **meta, audio_fingerprints=stamps, reused=True), dest
    video = dest.with_suffix(suffix)
    video.write_bytes(raw)
    del raw
    try:
        try:
            meta = et.track(video, None, ROOT / "assets/face_landmarker.task", dest)
        except ValueError as exc:
            message = str(exc)
            if not message.startswith(("Less than one second", "Fewer than 12 usable", "Target face ambiguous",
                                       "Audio/video duration mismatch", "No audio stream", "Audio decode failed",
                                       "Video decode failed", "Incomplete video frame")):
                raise
            if any(w in message.lower() for w in ("resource temporarily unavailable", "cannot allocate memory", "no space left")):
                raise RuntimeError(message) from exc
            return dict(record, reason=message), None
        stamps = validate_track(dest, meta)
        return dict(record, **meta, audio_fingerprints=stamps, reused=False), dest
    finally:
        video.unlink(missing_ok=True)


def finish(data, receipts):
    # Prefer training when the same bytes occur across partitions, and report any excluded holdout.
    canonical = {}
    audio_split = defaultdict(set)
    priority = {"train_full": 0, "dev_select": 1, "test_primary": 2}
    ordered = sorted(data, key=lambda r: (priority.get(r["role"], 3), r["id"]))
    for r in ordered:
        if r.get("reason"):
            continue
        sha = r["media_sha256"]
        if sha in canonical:
            r["reason"] = "duplicate target video of " + canonical[sha]
        else:
            overlap = set().union(*(audio_split[f] for f in r["audio_fingerprints"]))
            if r["role"] in ("dev_select", "test_primary") and any(priority.get(s, 3) < priority[r["role"]] for s in overlap):
                r["reason"] = "overlapping acoustic content in earlier split"
            else:
                canonical[sha] = r["id"]
                for stamp in r["audio_fingerprints"]:
                    audio_split[stamp].add(r["role"])
    totals = Counter(r["role"] for r in data)
    accepted = Counter(r["role"] for r in data if not r.get("reason"))
    assert len(data) == len({r["id"] for r in data}) == 19250 and totals["train_full"] == 15413
    classes = {r["label"] for r in data if r["role"] == "train_full" and not r.get("reason")}
    assert len(classes) == 7
    result = {"recipe": RECIPE, "manifest_sha256": MANIFEST_SHA, "source_sha256": SOURCE_SHA,
              "total": dict(totals), "accepted": dict(accepted), "shards": receipts,
              "records": [{k: v for k, v in r.items() if k != "audio_fingerprints"} for r in data]}
    put_json(RUN / "prepared.json", result)
    return accepted


def main():
    global _pilot_ids
    stage_file(RUN / MANIFEST, LOCAL / MANIFEST, MANIFEST_SHA)
    with (LOCAL / MANIFEST).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r["id"] for r in rows}) == 19250
    assert sum(r["role"] == "train_full" for r in rows) == 15413
    SHARDS.mkdir(parents=True, exist_ok=True)
    (LOCAL / "work").mkdir(exist_ok=True)
    start = time.monotonic()
    put_json(RUN / "prepare-progress.json", {"state": "indexing_archive", "total": len(rows)})
    media = indexed_media()
    order = shard_order(rows, media)
    _pilot_ids = {p.stem for p in PILOT.glob("*.npz") if p.with_suffix(".json").is_file()}
    workers = min(8, len(os.sched_getaffinity(0)))
    results, receipts = [], []
    def mark(state, ongoing=0, **kwargs):
        used = sum(not r.get("reason") for r in results)
        info = dict(state=state, updated=time.time(), processed=len(results), valid_before_dedup=used,
                    total=len(rows), visible_media=len(media), in_current_shard=ongoing, committed_shards=len(receipts),
                    workers=workers, wall_seconds=round(time.monotonic()-start,1), **kwargs)
        put_json(RUN / "prepare-progress.json", info)
        print(state, len(results), "+", ongoing, "/", len(rows), flush=True)
    mark("tracking")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i in range(0, len(order), SIZE):
            group = order[i:i+SIZE]
            name = f"shard-{i//SIZE:04d}"
            final = SHARDS / (name + ".zip")
            receipt_path = final.with_suffix(".json")
            ids = [r["id"] for r in group]
            if receipt_path.is_file() and final.is_file():
                prior = load_json(receipt_path)
                if (prior.get("recipe") == RECIPE and prior["ids"] == ids and
                        final.stat().st_size == prior["bytes"] and digest(final) == prior["sha256"]):
                    with zipfile.ZipFile(final) as z:
                        results.extend(json.loads(z.read("records.json")))
                    receipts.append(prior)
                    continue
            pending = [pool.submit(observe, (r, media.get(r["id"]))) for r in group]
            local = LOCAL / (name + ".zip")
            records = {}
            with zipfile.ZipFile(local, "w", zipfile.ZIP_STORED) as z:
                for future in as_completed(pending):
                    record, track = future.result()
                    records[record["id"]] = record
                    if track is not None:
                        z.write(track, track.name)
                        track.unlink()
                    if len(records) % 16 == 0:
                        mark("tracking", len(records), current_shard=name)
                completed = [records[uid] for uid in ids]
                z.writestr("records.json", json.dumps(completed))
            receipt = {"name": final.name, "recipe": RECIPE, "ids": ids, "bytes": local.stat().st_size, "sha256": digest(local)}
            tmp = final.with_suffix(".partial")
            shutil.copyfile(local, tmp)
            if digest(tmp) != receipt["sha256"]:
                raise IOError("Shard checksum mismatch: " + name)
            tmp.replace(final)
            put_json(receipt_path, receipt)
            local.unlink()
            results.extend(completed)
            receipts.append(receipt)
            mark("tracking")
    accepted = finish(results, receipts)
    mark("complete", accepted=dict(accepted))


if __name__ == "__main__":
    try:
        main()
    except BaseException as ex:
        put_json(RUN / "prepare-error.json", {"time": time.time(), "error": repr(ex), "traceback": traceback.format_exc()[-6000:]})
        raise
