"""Prepare the private, silent 140-clip label audit from the frozen training set on Colab."""

from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time
import zipfile

import bootstrap
import trainer as t


STAGE = bootstrap.RUN / "round2-contrast" / "label-audit"
LOCAL = bootstrap.LOCAL / "round2/audit"
OPTIONS = "中性、喜悦、愤怒、悲伤、惊讶、恐惧、厌恶、看不出"


def rank(purpose, uid):
    return hashlib.sha256(f"round2-audit/{purpose}/{uid}".encode()).hexdigest()


def choose(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["visual_label"], r["labels_agree"]].append(r)
    selected = []
    for label in t.LABELS:
        chosen = []
        for agreement in ("0", "1"):
            strat = sorted(groups[label, agreement], key=lambda r: rank("choose", r["id"]))
            chosen.extend(strat[:10])
        used = {r["id"] for r in chosen}
        extra = sorted((r for r in rows if r["visual_label"] == label and r["id"] not in used),
                       key=lambda r: rank("balance", r["id"]))
        chosen.extend(extra[:20 - len(chosen)])
        if len(chosen) != 20:
            raise ValueError("Not enough training clips for " + label)
        selected.extend(chosen)
    return sorted(selected, key=lambda r: rank("review-id", r["id"]))


def csv_bytes(columns, records):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(columns)
    writer.writerows(records)
    return buf.getvalue().encode("utf-8-sig")


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    lock = (LOCAL / "audit.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (STAGE / "ready.json").is_file():
        return
    prepared = bootstrap.RUN / "prepared.json"
    locked = t.read_json(bootstrap.RUN / "training/locked-selection.json")
    if bootstrap.digest(prepared) != locked["qc_sha256"]:
        raise ValueError("QC version changed")
    accepted = {r["id"]: r for r in t.read_json(prepared)["records"] if r["role"] == "train_full" and not r.get("reason")}
    with (bootstrap.LOCAL / "full.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["id"] in accepted]
    selected = choose(rows)
    if len(rows) != 11640 or len({r["id"] for r in selected}) != 140:
        raise ValueError("Incorrect training-side audit selection")
    t.write_json(STAGE / "progress.json", {"state": "staging_source_on_colab", "clips": 0, "updated": time.time()})
    archive = bootstrap.stage_file(bootstrap.HOME / "archives/Multimodal.tar",
                                   bootstrap.LOCAL / "Multimodal.tar", bootstrap.SOURCE_SHA)
    # Reuse the original extractor's target-stream choice, then check each chosen clip against its QC digest.
    import prepare
    media = prepare.indexed_media()
    keys = []
    paths = []
    package = LOCAL / "silent-review.zip"
    with archive.open("rb") as source, zipfile.ZipFile(package, "w", compression=zipfile.ZIP_STORED) as out:
        for number, row in enumerate(selected, start=1):
            uid = row["id"]
            code = f"V{number:03d}"
            _, offset, size, suffix = media[uid]
            source.seek(offset)
            data = source.read(size)
            if hashlib.sha256(data).hexdigest() != accepted[uid]["media_sha256"]:
                raise ValueError("Original target differs from training QC")
            clip = LOCAL / ("input" + suffix)
            clip.write_bytes(data)
            silent = LOCAL / (code + ".mp4")
            command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(clip),
                       "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
                       "-c:v", "copy", "-movflags", "+faststart", str(silent)]
            result = subprocess.run(command, capture_output=True)
            if result.returncode:
                i = command.index("copy")
                command[i:i + 1] = ["libx264", "-threads", "2", "-crf", "18"]
                subprocess.run(command, check=True)
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                                     "-of", "json", str(silent)], check=True, capture_output=True)
            if [x["codec_type"] for x in json.loads(probe.stdout)["streams"]] != ["video"]:
                raise ValueError("Reviewer material must contain one silent video stream")
            out.write(silent, "videos/" + silent.name)
            keys.append([code, uid, row["speaker"], row["visual_label"], row["multimodal_label"], row["labels_agree"]])
            paths.append(code)
            if number % 20 == 0:
                t.write_json(STAGE / "progress.json", {"state": "packing_silent_clips", "clips": number, "updated": time.time()})
        for rater in ("A", "B"):
            order = sorted(paths, key=lambda code: rank(rater, code))
            rows_for_rater = [(i, code, "", "") for i, code in enumerate(order, start=1)]
            out.writestr(f"评分表-{rater}.csv", csv_bytes(["顺序", "视频编号", "目测情绪", "观察备注"], rows_for_rater))
        out.writestr("说明.txt", ("请两位评分者各用一份表，按各自顺序独立观看 videos 中的静音视频。"
                                f"每段从{OPTIONS}中选一项。只按可见表情选择，无法分辨就填“看不出”。"
                                "保留各自原表，完成后有分歧的片段交第三人独立复核。").encode("utf-8-sig"))
    with zipfile.ZipFile(package) as check:
        if check.testzip() is not None or len([p for p in check.namelist() if p.startswith("videos/")]) != 140:
            raise IOError("Review package verification failed")
    actual = bootstrap.digest(package)
    bootstrap.stage_file(package, STAGE / package.name, actual)
    keyname = STAGE / "organizer-key.csv"
    key_tmp = LOCAL / keyname.name
    key_tmp.write_bytes(csv_bytes(["review_id", "source_id", "actor", "visual", "multimodal", "agreement"], keys))
    bootstrap.stage_file(key_tmp, keyname, bootstrap.digest(key_tmp))
    counts = Counter((r["visual_label"], r["labels_agree"]) for r in selected)
    t.write_json(STAGE / "ready.json", {"state": "awaiting_independent_ratings", "clips": len(keys),
                 "source_sha256": bootstrap.SOURCE_SHA, "archive_sha256": actual, "archive_bytes": package.stat().st_size,
                 "training_qc_sha256": locked["qc_sha256"], "clips_by_visual_and_agreement": {"/".join(k): v for k,v in counts.items()},
                 "package": package.name, "organizer_key": keyname.name, "finished": time.time()})


if __name__ == "__main__":
    main()
