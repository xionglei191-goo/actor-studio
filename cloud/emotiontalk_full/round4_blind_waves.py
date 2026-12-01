"""Release anonymous, edition-balanced views as each set of four matched recordings finishes."""

import argparse
from collections import Counter
import msvcrt
import os
from pathlib import Path
import secrets
import shutil
import time

import round2_movie_review as review
from round4_replay import PUBLISHED, VOICES_SHA


def prepare(root, wave, voices_sha=VOICES_SHA, receipt_name="cue-export.json", arm="cue"):
    organizer = root / "organizer"
    with (organizer / "wave-preparation.lock").open("a+b") as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(), msvcrt.LK_LOCK, 1)
        voice_file = root / "voices/voices.json"
        if review.checksum(voice_file) != voices_sha:
            raise IOError("Reserved speech release changed")
        voices = review.read(voice_file)["voices"][(wave - 1) * 4:wave * 4]
        key = review.read(organizer / "key.json")
        expected = {("published", tag) for tag in review.LABELS} | {("candidate", tag) for tag in review.LABELS}
        if (sorted(r["anonymous"] for r in key) != review.IDS or len(voices) != 4 or
                any({(r["edition"], r["emotion"]) for r in key if r["voice"] == v["source_id"]} != expected for v in voices)):
            raise ValueError("Incorrect original panel design")
        permutation = organizer / "ballot-permutation.json"
        if not permutation.is_file():
            labels = review.IDS.copy()
            rng = secrets.SystemRandom()
            while any(a == b for a, b in zip(labels, review.IDS)):
                rng.shuffle(labels)
            review.write(permutation, dict(zip(review.IDS, labels)))
        mapping = review.read(permutation)
        if sorted(mapping) != review.IDS or sorted(mapping.values()) != review.IDS or any(k == v for k, v in mapping.items()):
            raise ValueError("Invalid independent ballot permutation")
        candidate = review.read(root.parent / receipt_name)
        if (candidate["registered_arm"], candidate["seed"]) != (arm, 8173):
            raise ValueError("Wrong candidate")
        model_hashes = {"published": PUBLISHED, "candidate": candidate["export"]["onnx_sha256"]}
        driver = review.read(organizer / "driver.json")["sha256"]
        selected = []
        for voice in voices:
            uid = voice["source_id"]
            for edition, sha in model_hashes.items():
                batch = organizer / edition / uid / "movies.json"
                if not batch.is_file():
                    return False
                records = review.read(batch)
                original = {r["anonymous"] for r in key if (r["voice"], r["edition"]) == (uid, edition)}
                if len(records) != 7 or {r["anonymous"] for r in records} != original:
                    raise ValueError("Missing or duplicate movies in a paired recording")
                for row in records:
                    if (row["driver_sha256"], row["model_sha256"], row["recording_sha256"], row["fps"]) != (driver, sha, voice["sha256"], 30):
                        raise IOError("Mixed speech, driver or model edition")
                    selected.append(row)
        dest = root / "blind-movies"
        dest.mkdir(exist_ok=True)
        ids = []
        for row in selected:
            orig = row["anonymous"]
            uid = mapping[orig]
            source, target = root / "movies" / (orig + ".mp4"), dest / (uid + ".mp4")
            if not target.is_file():
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copyfile(source, target)
            if review.checksum(target) != row["sha256"]:
                raise IOError("A reblinded movie changed")
            ids.append(uid)
        if len(set(ids)) != 56:
            raise ValueError("Each wave must contain 28 movies from each edition")
        folder = root / "blind-waves" / f"wave-{wave}"
        folder.mkdir(exist_ok=True, parents=True)
        ids.sort()
        groups = [ids[i:i + 4] for i in range(0, len(ids), 4)]
        for j, group in enumerate(groups, 1):
            file = folder / f"sheet-{j:02d}.jpg"
            if not file.is_file():
                temp = folder / f"sheet-{j:02d}.partial.jpg"
                review.sheets(root, group, 9, temp)
                temp.replace(file)
        review.write(folder / "index.json", dict(wave=wave, groups=groups, movies=len(ids),
            frames_per_movie=9, grades_before_decoding=True, permutation_sha256=review.checksum(permutation)))
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for wave in (1, 2, 3):
        while not prepare(args.root.resolve(), wave):
            time.sleep(30)
        print("Anonymous matched wave ready", wave, "56 movies", flush=True)
