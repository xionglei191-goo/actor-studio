"""Count usable real frames in short, previously excluded surprise clips without changing the training cohort."""

from collections import Counter
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile

import numpy as np

import bootstrap
import prepare


ORIGINAL_SHA = "f4404c6b36ba9cf334ce23594d8e11681e8fb7adc163249c8002e474b3dc6b87"
HERE = Path(__file__).resolve().parent
STAGE = bootstrap.RUN / "round3-supervised/short-window-audit"
LOCAL = bootstrap.LOCAL / "round3/short-window-audit"


def extractor():
    original = Path(prepare.et.__file__)
    if bootstrap.digest(original) != ORIGINAL_SHA:
        raise IOError("The extractor differs from the one used for the frozen training tracks")
    copy = LOCAL / "short_audit_extractor.py"
    shutil.copyfile(original, copy)
    subprocess.run(["patch", "--batch", "--silent", "--fuzz=0", "--no-backup-if-mismatch", str(copy),
                    str(HERE / "short-window-audit.patch")], check=True)
    spec = importlib.util.spec_from_file_location("short_audit_extractor", copy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.track


def prior_reason(row):
    reason = row.get("reason", "")
    if reason.startswith("Less than one second"):
        return "under_one_second"
    if reason.startswith("Fewer than 12 usable"):
        return "fewer_than_12_after_warmup"
    return None


def reference_track(uid, shards):
    available = bootstrap.LOCAL / "tracks" / (uid + ".npz")
    if available.is_file():
        return available
    shard = next(item for item in shards if uid in item["ids"])
    packed = bootstrap.stage_file(bootstrap.RUN / "shards" / shard["name"], LOCAL / "control-shards" / shard["name"], shard["sha256"])
    available = LOCAL / (uid + ".npz")
    with zipfile.ZipFile(packed) as archive:
        available.write_bytes(archive.read(uid + ".npz"))
    return available


def measure(row, archive, index, track, scratch, control=None):
    uid = row["id"]
    _, offset, length, suffix = index[uid]
    archive.seek(offset)
    raw = archive.read(length)
    if hashlib.sha256(raw).hexdigest() != row["media_sha256"]:
        raise IOError("The training video differs from its quality-control receipt")
    video, arrays = scratch / ("input" + suffix), scratch / "measurement.npz"
    video.write_bytes(raw)
    try:
        try:
            observed = track(video, None, bootstrap.ROOT / "assets/face_landmarker.task", arrays)
        except ValueError as exc:
            why = str(exc)
            reasons = ("Fewer than 12 usable", "Target face ambiguous", "Audio/video duration mismatch", "Less than one second",
                       "No audio stream", "Audio decode failed", "Video decode failed", "Incomplete video frame")
            category = next((key for key in reasons if why.startswith(key)), None)
            if control or category is None or any(word in why.lower() for word in ("cannot allocate memory", "no space left", "resource temporarily unavailable")):
                raise
            return dict(qualified=False, reason=category)
        with np.load(arrays, allow_pickle=False) as data:
            mask = data["speech"]
            if not np.isfinite(data["face"]).all() or len(mask) != observed["frames"] or int(mask.sum()) != observed["voiced"]:
                raise ValueError("Invalid measured face or voiced-frame mask")
            if control:
                with np.load(control, allow_pickle=False) as prior:
                    if not np.array_equal(mask, prior["speech"]) or not np.array_equal(data["audio"], prior["audio"]):
                        raise ValueError("Existing control audio or voiced-frame mask did not reproduce")
                if (observed["frames"], observed["voiced"], observed["single_face_fraction"]) != (
                        row["frames"], row["voiced"], row["single_face_fraction"]):
                    raise ValueError("Control visibility differs from the original extraction")
            after = int(mask[32:].sum())
            if not control and after >= 12:
                raise ValueError("A supposedly short excluded clip already satisfies the original frame requirement")
            return dict(qualified=True, frames=len(mask), usable=int(mask.sum()), after_32=after,
                        adjacent=int(np.count_nonzero(mask[1:] & mask[:-1])), single_face_fraction=observed["single_face_fraction"])
    finally:
        video.unlink(missing_ok=True)
        arrays.unlink(missing_ok=True)


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    guard = (LOCAL / "audit.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = prepare.load_json(bootstrap.RUN / "round2-contrast/batch-complete.json")
    if previous["silent_ratings"] != 168 or not previous["audio_review_finished"]:
        raise ValueError("The preceding experiment is still in review")
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cores[-2:])
    os.nice(8)
    prepared = bootstrap.RUN / "prepared.json"
    support = prepare.load_json(bootstrap.RUN / "v10-round3-training-support.json")
    if support["qc_sha256"] != bootstrap.digest(prepared):
        raise IOError("The audited training cohort changed")
    dataset = prepare.load_json(prepared)
    sample = [r for r in dataset["records"] if r["role"] == "train_full" and r["label"] == "surprise"]
    excluded = sorted((r for r in sample if prior_reason(r)), key=lambda r: r["id"])
    if Counter(prior_reason(r) for r in excluded) != {"under_one_second":154, "fewer_than_12_after_warmup":238}:
        raise ValueError("Unexpected surprise exclusions")
    people = {}
    accepted = (r for r in sample if not r.get("reason"))
    for row in sorted(accepted, key=lambda r: (bool(r.get("reused")), hashlib.sha256(("short-audit/" + r["id"]).encode()).digest())):
        people.setdefault(row["id"].split("_")[2], row)
    signature = dict(qc_sha256=support["qc_sha256"], extraction_sha256=ORIGINAL_SHA,
                     patch_sha256=bootstrap.digest(HERE / "short-window-audit.patch"), program_sha256=bootstrap.digest(Path(__file__)),
                     excluded_ids_sha256=hashlib.sha256("\n".join(r["id"] for r in excluded).encode()).hexdigest())
    final, checkpoint = STAGE / "result.json", STAGE / "progress.json"
    if final.is_file():
        if prepare.load_json(final)["signature"] != signature:
            raise IOError("The completed audit belongs to another release")
        return
    partial = prepare.load_json(checkpoint) if checkpoint.is_file() else dict(signature=signature, controls={}, measured={})
    if partial["signature"] != signature:
        raise IOError("Short-clip audit checkpoint belongs to a different release")
    track = extractor()
    bootstrap.stage_file(bootstrap.HOME / "archives/Multimodal.tar", prepare.ARCHIVE, bootstrap.SOURCE_SHA)
    locations = prepare.indexed_media()
    with prepare.ARCHIVE.open("rb") as archive, tempfile.TemporaryDirectory(dir=LOCAL) as directory:
        scratch = Path(directory)
        for speaker, row in sorted(people.items()):
            if speaker not in partial["controls"]:
                reference = reference_track(row["id"], dataset["shards"])
                counts = measure(row, archive, locations, track, scratch, reference)
                partial["controls"][speaker] = dict(source_id=row["id"], media_sha256=row["media_sha256"], **counts)
        if len(partial["controls"]) != 13:
            raise ValueError("Expected an independent extraction control for each of the 13 training actors")
        prepare.put_json(checkpoint, partial)
        for i, row in enumerate(excluded, 1):
            if row["id"] not in partial["measured"]:
                partial["measured"][row["id"]] = dict(original_reason=prior_reason(row), **measure(row, archive, locations, track, scratch))
            if i % 20 == 0 or i == len(excluded):
                prepare.put_json(checkpoint, partial)
                print("Audited short training clips", i, "/", len(excluded), flush=True)
    results = partial["measured"]
    if set(results) != {r["id"] for r in excluded}:
        raise ValueError("Incomplete short-clip audit")
    groups = {}
    for name in ("under_one_second", "fewer_than_12_after_warmup"):
        group = [v for v in results.values() if v["original_reason"] == name]
        good = [v for v in group if v["qualified"]]
        groups[name] = dict(examined=len(group), qualified=len(good), with_adjacent=sum(v["adjacent"] > 0 for v in good),
                            observed_voiced_frames=sum(v["usable"] for v in good), reasons=dict(Counter(v["reason"] for v in group if not v["qualified"])))
    prepare.put_json(final, dict(signature=signature, reference_actors=len(people), observed=len(results), groups=groups,
        clips_with_at_least_12_real_frames=sum(v["qualified"] for v in results.values()), finished=time.time(),
        scope="Train-side feasibility only. All accepted faces and voiced frames were decoded from the original clips. "
              "No preceding context was synthesized, no source was added to the training split, and no training benefit is inferred."))


if __name__ == "__main__":
    main()
