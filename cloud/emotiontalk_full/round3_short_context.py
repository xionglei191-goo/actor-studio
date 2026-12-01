"""Measure how much real audio context the audited short surprise recordings can supply."""

from collections import Counter
import csv
import fcntl
import os
from pathlib import Path
import tempfile

import numpy as np

import bootstrap
import prepare
import round3_short_clips as audit


CONTEXTS = (0, 8, 16, 24, 32)


def main():
    if os.environ.get("NPY_DISABLE_CPU_FEATURES") != "X86_V4":
        raise ValueError("Use the CPU dispatch that reproduces the archived features")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
    os.nice(8)
    lock = (audit.LOCAL / "context.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = prepare.load_json(audit.STAGE / "result.json")
    measured = prepare.load_json(audit.STAGE / "progress.json")
    if prior["signature"] != measured["signature"] or (prior["reference_actors"], prior["observed"]) != (13, 392):
        raise ValueError("The completed source audit is required")
    quality = bootstrap.RUN / "prepared.json"
    manifest = bootstrap.LOCAL / "full.csv"
    if bootstrap.digest(quality) != prior["signature"]["qc_sha256"] or bootstrap.digest(manifest) != bootstrap.MANIFEST_SHA:
        raise IOError("Frozen source or split changed")
    signature = dict(program_sha256=bootstrap.digest(Path(__file__)), source_sha256=bootstrap.digest(audit.STAGE / "result.json"),
                     source_program_sha256=bootstrap.digest(Path(audit.__file__)), contexts=list(CONTEXTS), minimum_voiced=12)
    if signature["source_program_sha256"] != prior["signature"]["program_sha256"]:
        raise IOError("Source extractor differs from the original short-clip audit")
    stage = audit.STAGE / "context-lengths"
    final, checkpoint = stage / "result.json", stage / "progress.json"
    if final.exists():
        if prepare.load_json(final)["signature"] != signature:
            raise ValueError("A different context study already exists")
        return
    state = prepare.load_json(checkpoint) if checkpoint.exists() else dict(signature=signature, counts={})
    if state["signature"] != signature:
        raise ValueError("Existing context checkpoint belongs to another study")
    qc = prepare.load_json(quality)["records"]
    rows = {r["id"]: r for r in qc}
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        metadata = {r["id"]: r for r in csv.DictReader(file)}
    if set(rows) != set(metadata):
        raise ValueError("Coverage of the manifest and QC report differs")
    index = prepare.indexed_media()
    track = audit.extractor()
    with prepare.ARCHIVE.open("rb") as archive, tempfile.TemporaryDirectory(dir=audit.LOCAL) as temp:
        for i, (uid, original) in enumerate(sorted(measured["measured"].items()), 1):
            if uid not in state["counts"]:
                counts = {}

                def count_mask(video, audio, landmarker, arrays):
                    result = track(video, audio, landmarker, arrays)
                    with np.load(arrays, allow_pickle=False) as data:
                        mask = data["speech"]
                        counts.update({str(k): int(mask[k:].sum()) for k in CONTEXTS})
                    return result

                replay = audit.measure(rows[uid], archive, index, count_mask, Path(temp))
                if replay != {k: v for k, v in original.items() if k != "original_reason"}:
                    raise IOError("Re-extraction differs from the sealed source audit: " + uid)
                if replay["qualified"] and (counts["0"], counts["32"]) != (replay["usable"], replay["after_32"]):
                    raise ValueError("Endpoint frame counts do not reproduce")
                state["counts"][uid] = counts if replay["qualified"] else None
            if i % 20 == 0 or i == len(measured["measured"]):
                prepare.put_json(checkpoint, state)
    if set(state["counts"]) != set(measured["measured"]):
        raise ValueError("Context study has missing or unrelated videos")
    accepted = [r for r in qc if not r.get("reason") and r["role"] in ("train_full", "dev_select", "test_primary")]
    used_media = {r["media_sha256"] for r in accepted}
    held_out = [metadata[r["id"]] for r in accepted if r["role"] != "train_full"]
    held_out_values = {key: {r[key] for r in held_out if r[key]} for key in ("speaker", "group", "script_sha256")}
    table = []
    for k in CONTEXTS:
        ids = [uid for uid, counts in state["counts"].items() if counts and counts[str(k)] >= 12]
        hashes = {rows[uid]["media_sha256"] for uid in ids}
        table.append(dict(context_frames=k, count=len(ids), actors=len({metadata[u]["speaker"] for u in ids}),
                          agrees=sum(metadata[u]["labels_agree"] == "1" for u in ids),
                          under_one_second=sum(measured["measured"][u]["original_reason"] == "under_one_second" for u in ids),
                          unique_media=len(hashes), unique_media_absent_from_frozen_splits=len(hashes - used_media),
                          clips_overlapping_holdout={key: sum(metadata[u][key] in values for u in ids) for key, values in held_out_values.items()},
                          actor_support=dict(Counter(metadata[u]["speaker"] for u in ids))))
    if table[0]["count"] != prior["clips_with_at_least_12_real_frames"] or table[-1]["count"] != 0:
        raise ValueError("Zero- and full-context totals disagree with the source audit")
    prepare.put_json(final, dict(signature=signature, fps=30, examined=len(state["counts"]), coverage=table,
        method="Count target frames that follow k real frames of audio and have both speech and one visible face. "
               "The preceding k frames may include genuine silence. Each clip qualifies with at least 12 target frames. "
               "Exact source hashes and recorded split keys are checked; training has not used these clips."))


if __name__ == "__main__":
    main()
