"""Fetch a speaker- and scenario-disjoint paired InterAct pilot from its pinned release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import time

import requests

from runtime.rig import ROOT

REPO = "leohocs/interact"
REVISION = "152ba832f379c465f5b1e10c67166d646014d675"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
CACHE = ROOT / ".cache/reaction-data"
# The fifth session connects validation and test actors and is excluded.
SESSIONS = {"20231119": "test", "20231126": "val", "20231208": "train", "20240126": "train"}


def retrieve(entry, out):
    rel = entry["rfilename"]
    path = out / rel
    checksum = (entry.get("lfs") or {}).get("sha256")
    def valid(candidate):
        if not candidate.is_file() or candidate.stat().st_size != entry["size"]:
            return False
        if not checksum:
            return True
        with candidate.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == checksum
    if valid(path):
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        try:
            with requests.get(BASE + rel, params={"download": "true", "attempt": attempt},
                              stream=True, timeout=(12, 60)) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for block in response.iter_content(2**19):
                        f.write(block)
            if not valid(tmp):
                raise OSError(f"Incomplete or mismatched {rel}")
            tmp.replace(path)
            return
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


def fetch(per_train, per_val, per_test, jobs):
    CACHE.mkdir(parents=True, exist_ok=True)
    response = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}",
                            params={"blobs": "true"}, timeout=30)
    response.raise_for_status()
    files = {f["rfilename"]: f for f in response.json()["siblings"]}
    for name in ("actors.db", "scenarios.db"):
        retrieve(files[name], CACHE)
    with sqlite3.connect(CACHE / "actors.db") as db:
        sessions = {str(day): (str(a).zfill(3), str(b).zfill(3))
                    for day, a, b in db.execute("SELECT * FROM sessions")}
    roles = {"face_arkit": "npy", "bvhs": "bvh", "wav": "wav"}
    records, needed, used = [], set(), set()
    for day, split in SESSIONS.items():
        a, b = sessions[day]
        common = []
        for f in files:
            if not f.startswith(f"wav/{day}_{a}_") or not f.endswith(".wav"):
                continue
            scene = Path(f).stem.rsplit("_", 1)[1]
            keys = [f"{dir_name}/{day}_{actor}_{scene}.{ext}"
                    for actor in (a, b) for dir_name, ext in roles.items()]
            if scene not in used and all(k in files for k in keys):
                common.append((scene, keys))
        common.sort()
        random.Random(20261128 + int(day)).shuffle(common)
        limit = {"train": per_train, "val": per_val, "test": per_test}[split]
        # Both BVHs for this take are 35 frames shorter than its two sound/face tracks.
        eligible = [(s, keys) for s, keys in common if (day, s) != ("20231119", "062")]
        for scene, keys in eligible[:limit]:
            needed.update(keys)
            used.add(scene)
            records.append({"id": day + "_" + scene, "day": day, "actors": [a,b],
                            "scenario": scene, "split": split})
    if not all(any(r["split"] == s for r in records) for s in ("train", "val", "test")):
        raise ValueError("Missing an independent split")
    manifest = {"source": REPO, "revision": REVISION, "license": "CC BY-NC-SA 4.0",
                "records": records, "files": {k: {"bytes": files[k]["size"], "sha256": (files[k].get("lfs") or {}).get("sha256")} for k in sorted(needed)}}
    (CACHE / "selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Selected", len(records), "pairs,", round(sum(files[k]["size"] for k in needed) / 1e6), "MB", flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        for idx, _ in enumerate(pool.map(lambda k: retrieve(files[k], CACHE), sorted(needed)), 1):
            if idx % 20 == 0:
                print(idx, "/", len(needed), flush=True)
    print("Verified all paired media", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-train", type=int, default=16)
    parser.add_argument("--val", type=int, default=8)
    parser.add_argument("--test", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    fetch(args.per_train, args.val, args.test, args.jobs)
