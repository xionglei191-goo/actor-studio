"""Recover checksummed short surprise tracks directly on the Colab runtime."""

import csv
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import time
import zipfile

import numpy as np

import bootstrap as b
import prepare
import round3_short_clips as audit


LOCAL = b.LOCAL / "round4/short"
STAGE = b.RUN / "round4-expression/short-tracks"
QC_SHA = "5477eaafae94c40a9d41023133f8046eabd90413dd2f88bc0e6dae7ca9b5b55c"


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir(parents=True, exist_ok=True)
    guard = (LOCAL / "extract.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if os.environ.get("NPY_DISABLE_CPU_FEATURES") != "X86_V4":
        raise RuntimeError("Bit-exact acoustic controls require the archived NumPy CPU dispatch")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
    os.nice(8)
    audit.LOCAL = LOCAL
    quality = b.RUN / "prepared.json"
    if b.digest(quality) != QC_SHA or b.digest(b.LOCAL / "full.csv") != b.MANIFEST_SHA:
        raise IOError("Frozen data release changed")
    qc = prepare.load_json(quality)
    rows = {r["id"]: r for r in qc["records"]}
    with (b.LOCAL / "full.csv").open(encoding="utf-8-sig", newline="") as handle:
        meta = {r["id"]: r for r in csv.DictReader(handle)}
    previous = prepare.load_json(audit.STAGE / "progress.json")
    context_path = audit.STAGE / "context-lengths/progress.json"
    counts = prepare.load_json(context_path)["counts"]
    ids = sorted(i for i, x in counts.items() if x and x["16"] >= 12)
    selected = [meta[i] for i in ids]
    if (len(ids), len({r["speaker"] for r in selected}), sum(r["labels_agree"] == "1" for r in selected)) != (227, 13, 141):
        raise ValueError("Short cohort differs from the sealed context audit")
    if any(rows[i]["role"] != "train_full" or rows[i]["label"] != "surprise" or not audit.prior_reason(rows[i]) for i in ids):
        raise ValueError("Unexpected split, label or exclusion")
    used = [r for r in rows.values() if not r.get("reason") and r["role"] in ("train_full", "dev_select", "test_primary")]
    source_hashes = {rows[i]["media_sha256"] for i in ids}
    if len(source_hashes) != len(ids) or source_hashes & {r["media_sha256"] for r in used}:
        raise ValueError("Duplicate media across cohorts")
    for key in ("speaker", "group", "script_sha256"):
        reserved = {meta[r["id"]][key] for r in used if r["role"] != "train_full" and meta[r["id"]][key]}
        if any(r[key] in reserved for r in selected):
            raise ValueError("Held-out overlap in " + key)
    signature = dict(source=b.SOURCE_SHA, quality=QC_SHA, context=b.digest(context_path),
                     extractor=audit.ORIGINAL_SHA, patch=b.digest(Path(audit.__file__).with_name("short-window-audit.patch")),
                     program=b.digest(Path(__file__)), ordered_ids=hashlib.sha256("\n".join(ids).encode()).hexdigest())
    cache = LOCAL / "tracks"
    cache.mkdir(exist_ok=True)
    track = audit.extractor()
    index = prepare.indexed_media()
    receipts = []
    with prepare.ARCHIVE.open("rb") as archive, tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        scratch = Path(tmp)
        controls = previous["controls"]
        if len(controls) != 13:
            raise ValueError("Missing control actors")
        for control in controls.values():
            i = control["source_id"]
            reference = audit.reference_track(i, qc["shards"])
            actual = audit.measure(rows[i], archive, index, track, scratch, reference)
            if actual != {k: v for k, v in control.items() if k not in ("source_id", "media_sha256")}:
                raise ValueError("An extraction control changed: " + i)
        for offset in range(0, len(ids), 24):
            part_ids = ids[offset:offset + 24]
            name = f"tracks-{offset // 24:02d}"
            receipt = STAGE / (name + ".json")
            bundle = STAGE / (name + ".zip")
            packed = LOCAL / bundle.name
            if receipt.is_file():
                info = prepare.load_json(receipt)
                if info["signature"] != signature or list(info["features"]) != part_ids:
                    raise IOError("Short shard does not match the extraction plan")
                b.stage_file(bundle, packed, info["sha256"])
            else:
                info = dict(signature=signature, features={})
                with zipfile.ZipFile(packed, "w", compression=zipfile.ZIP_STORED) as z:
                    for uid in part_ids:
                        dest = cache / (uid + ".npz")
                        def capture(video, audio, landmarker, arrays):
                            observation = track(video, audio, landmarker, arrays)
                            with np.load(arrays, allow_pickle=False) as data:
                                mask, au, face = data["speech"], data["audio"], data["face"]
                                if (mask.dtype != bool or not np.isfinite(au).all() or not np.isfinite(face).all()
                                        or au.shape != (len(mask), 67) or face.shape != (len(mask), len(prepare.FACE))
                                        or int(mask[16:].sum()) != counts[uid]["16"]):
                                    raise ValueError("Invalid short track " + uid)
                            shutil.copyfile(arrays, dest)
                            return observation
                        actual = audit.measure(rows[uid], archive, index, capture, scratch)
                        if actual != {k: v for k, v in previous["measured"][uid].items() if k != "original_reason"}:
                            raise ValueError("Sealed source observation changed: " + uid)
                        info["features"][uid] = dict(sha256=b.digest(dest), media_sha256=rows[uid]["media_sha256"],
                                                     frames=actual["frames"], valid=counts[uid]["16"])
                        z.write(dest, uid + ".npz")
                info["sha256"] = b.digest(packed)
                b.stage_file(packed, bundle, info["sha256"])
                prepare.put_json(receipt, info)
            with zipfile.ZipFile(packed) as z:
                for uid, entry in info["features"].items():
                    dest = cache / (uid + ".npz")
                    if not dest.is_file() or b.digest(dest) != entry["sha256"]:
                        dest.write_bytes(z.read(uid + ".npz"))
                    if b.digest(dest) != entry["sha256"]:
                        raise IOError("Corrupt restored short features")
            receipts.append(dict(name=bundle.name, sha256=info["sha256"], features=info["features"]))
            completed = sum(len(r["features"]) for r in receipts)
            prepare.put_json(STAGE / "progress.json", dict(controls=13, restored=completed, updated=time.time()))
            print("Verified real short tracks", completed, "/", len(ids), flush=True)
    prepare.put_json(STAGE / "result.json", dict(signature=signature, short_clips=len(ids), shards=receipts,
                                                  actors=13, agree=141, controls=13, finished=time.time()))
    (LOCAL / "ready").write_text(signature["ordered_ids"])


if __name__ == "__main__":
    main()
