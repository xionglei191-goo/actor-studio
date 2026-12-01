"""Verify both sides of the retained conversion pairs against the authors' release manifests."""

from collections import Counter, defaultdict
import hashlib
from pathlib import PurePosixPath

from training import fetch_captures as source
from training.v10_capture_affect.data import CACHE, LABELS, REPORT, ROOT, category, read, write


def run():
    old = source.collect("BEAT", source.BEAT)
    modern = source.collect("BEAT2", source.BEAT2)
    mapping = read(REPORT / "mapping.json")
    locations = read(CACHE / "english-pairs.json")
    verified = 0
    for row in mapping["english"]:
        ident = row["id"]
        names = (
            f"beat_english_v2.0.0/smplxflame_30/{ident}.npz",
            f"beat_english_v0.2.1/beat_english_v0.2.1/{row['speaker']}/{ident}.json",
        )
        for name, key, catalog, local in zip(
            names, ("pose_sha256", "face_sha256"), (modern, old), locations[ident], strict=True
        ):
            blob = (ROOT / local).read_bytes()
            sha = hashlib.sha256(blob).hexdigest()
            meta = catalog[name]
            lfs = meta.get("lfs", {}).get("sha256")
            upstream_ok = (
                sha == lfs
                if lfs
                else hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() == meta["blobId"]
            )
            if len(blob) != meta["size"] or sha != row[key] or not upstream_ok:
                raise ValueError(f"Pair failed release verification: {ident}/{key}")
            verified += 1
    available = defaultdict(Counter)
    for name in modern:
        path = PurePosixPath(name)
        if not name.startswith("beat_chinese_v2.0.0/smplxflame_30/") or path.suffix != ".npz":
            continue
        person, _, kind, a, b = path.stem.split("_")
        if kind == "2" and a == b and category(int(a)) in LABELS:
            available[person][category(int(a))] += 1
    zh = read(REPORT / "prepared.json")
    previous = {}
    for part in ("train", "dev", "test"):
        group = [r for r in zh if r["part"] == part]
        previous[part] = dict(
            total=len(group),
            prior_jaw_study=sum(r["prior_jaw_study"] for r in group),
            original_v10_training=sum(r["original_v10_training_recording"] for r in group),
            subjects=sorted({r["speaker"] for r in group}),
            seconds=round(sum(r["frames"] for r in group) / 30, 1),
            per_class=dict(Counter(r["label"] for r in group)),
        )
    write(
        REPORT / "source-check.json",
        dict(
            english_files_reverified=verified,
            modern_revision=source.BEAT2,
            earlier_revision=source.BEAT,
            mandarin_catalog=dict(available),
            pilot=previous,
            old_mirror_roots=sorted({k.split("/")[0] for k in old if "/" in k}),
        ),
    )
    print(
        verified,
        "English source files verified. Prepared minutes:",
        {p: round(v["seconds"] / 60, 1) for p, v in previous.items()},
    )


if __name__ == "__main__":
    run()
