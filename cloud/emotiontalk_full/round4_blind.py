"""Prepare, seal and score the paired silent fourth-round native-animation panel."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import msvcrt
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np

import round2_movie_review as review
from round2_replay_queue import verified_records
from round4_replay import PUBLISHED, VOICES_SHA


def media(root):
    round_number = review.read(root / "review-ready.json")["candidate_round"]
    target = root / f"v10-round{round_number}-anonymous-animations.zip"
    names = [uid + ".mp4" for uid in review.IDS]
    if not target.is_file():
        tmp = target.with_suffix(".partial")
        with zipfile.ZipFile(tmp, "w") as z:
            for name in names:
                z.writestr(zipfile.ZipInfo(name), (root / "blind-movies" / name).read_bytes())
            z.writestr(zipfile.ZipInfo("SOURCES.txt"),
                       "Speech from AISHELL-1, Beijing Shell Shell Technology Co., Ltd., Apache License 2.0. "
                       "https://www.openslr.org/33/ . Native renders from ActorStudio.")
        tmp.replace(target)
    with zipfile.ZipFile(target) as z:
        if z.namelist() != names + ["SOURCES.txt"] or any(hashlib.sha256(z.read(n)).hexdigest() !=
                                                           review.checksum(root / "blind-movies" / n) for n in names):
            raise IOError("The blind archive differs from the native renders")
    return target


def prepare(root, round_number=4, voices_sha=VOICES_SHA):
    review.ready(root)
    rec = review.read(root / "review-ready.json")
    if (rec["candidate_round"], rec["control_sha256"], rec["voices_sha256"]) != (round_number, PUBLISHED, voices_sha):
        raise ValueError("Wrong external panel")
    for edition in ("published", "candidate"):
        verified_records(root, edition)
    review.prepare_ballot_ids(root)
    media(root)
    output = root / "ballots"
    output.mkdir(exist_ok=True)
    plates = root / "blind-sheets"
    plates.mkdir(exist_ok=True)
    for start in range(0, len(review.IDS), 6):
        ids = review.IDS[start:start + 6]
        file = plates / f"{ids[0]}-{ids[-1]}.jpg"
        if not file.exists():
            review.sheets(root, ids, 9, file)
    print("Blinded native clips and 28 nine-frame review sheets verified", flush=True)


def seal(root):
    out = root / "ballots"
    file = out / "silent.csv"
    receipt = out / "silent.lock.json"
    if receipt.is_file():
        review.locked(root, "silent")
        return
    rows = [row for part in sorted(out.glob("silent-part-*.json")) for row in review.read(part)]
    if sorted(r["id"] for r in rows) != review.IDS:
        raise ValueError("One observation per anonymous film is required")
    for r in rows:
        if (r["label"] not in (*review.LABELS.values(), "看不出") or r["confidence"] not in ("高", "中", "低")
                or not r["observation"].strip()):
            raise ValueError("Incomplete blind ballot")
    buff = io.StringIO(newline="")
    writer = csv.DictWriter(buff, fieldnames=("id", "label", "confidence", "observation"))
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda x: x["id"]))
    tmp = file.with_suffix(".partial")
    tmp.write_text(buff.getvalue(), encoding="utf-8-sig", newline="")
    tmp.replace(file)
    review.write(receipt, dict(count=len(rows), reviewer="Codex", sha256=review.checksum(file), archive_sha256=review.checksum(media(root)),
                               blind_order_sha256=review.checksum(root / "review-order.json"), locked=time.time()))


def analyze(root):
    votes = review.locked(root, "silent")
    key = root / "organizer/ballot-key.json"
    order = review.read(root / "review-order.json")
    seal = review.read(root / "ballots/silent.lock.json")
    if review.checksum(key) != order["scoring_key_sha256"] or review.checksum(root / "review-order.json") != seal["blind_order_sha256"]:
        raise IOError("The scoring key changed")
    voices = {r["source_id"]: r["speaker"] for r in review.read(root / "voices/voices.json")["voices"]}
    scores = []
    for r in review.read(key):
        vote = votes[r["anonymous"]]
        target = review.LABELS[r["emotion"]]
        scores.append(dict(id=r["anonymous"], edition=r["edition"], recording=r["voice"], speaker=voices[r["voice"]],
                           target=target, predicted=vote["label"], correct=target == vote["label"]))
    summary = {}
    for edition in ("published", "candidate"):
        own = [r for r in scores if r["edition"] == edition]
        if len(own) != 84 or set(Counter(r["target"] for r in own).values()) != {12}:
            raise ValueError("Unbalanced paired holdout")
        focus = [x for x in own if x["target"] in ("愤怒", "悲伤")]
        summary[edition] = dict(correct=sum(r["correct"] for r in own), focused_correct=sum(r["correct"] for r in focus),
                                focused_called_neutral=sum(r["predicted"] == "中性" for r in focus),
                                by_label={label: dict(Counter(r["predicted"] for r in own if r["target"] == label))
                                          for label in review.LABELS.values()})
    gains = []
    for speaker in sorted(set(voices.values())):
        subset = [r for r in scores if r["speaker"] == speaker]
        counts = [sum(r["correct"] for r in subset if r["edition"] == e) for e in ("published", "candidate")]
        if len(subset) != 28:
            raise ValueError("Missing speaker pairs")
        gains.append((counts[1] - counts[0]) / 14)
    rng = np.random.default_rng(8173)
    boot = np.asarray(gains)[rng.integers(0, 6, size=(20000, 6))].mean(1)
    ci = np.percentile(boot, [2.5, 97.5])
    a, b = summary["published"], summary["candidate"]
    passed = b["focused_correct"] > a["focused_correct"] and b["focused_called_neutral"] < a["focused_called_neutral"] and np.mean(gains) >= .05 and ci[0] > 0
    review.write(root / "ballots/decoded.json", scores)
    review.write(root / "ballots/summary.json", dict(editions=summary, paired_gain=float(np.mean(gains)), ci95=ci.tolist(),
                 speaker_differences=gains, passes=bool(passed), plausible_outcomes="single AI reviewer; six paired speakers",
                 archive_sha256=seal["archive_sha256"], votes_sha256=seal["sha256"], voices_sha256=review.checksum(root / "voices/voices.json")))


def follow(root):
    (root / "ballots").mkdir(exist_ok=True, parents=True)
    with (root / "ballots/review.lock").open("a+b") as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        while not (root / "review-ready.json").is_file():
            time.sleep(15)
        prepare(root)
        while sum(len(review.read(p)) for p in (root / "ballots").glob("silent-part-*.json")) < 168:
            time.sleep(15)
        seal(root)
        analyze(root)
        subprocess.run([sys.executable, str(Path(__file__).with_name("round4_replay_checks.py")), str(root)], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "seal", "analyze", "follow"))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    {"prepare": prepare, "seal": seal, "analyze": analyze, "follow": follow}[args.action](args.root.resolve())
