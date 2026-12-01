"""Stage only eligible real training/development trajectories on Colab's local disk."""

from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
from pathlib import Path
import shutil
import zipfile

from cloud.emotiontalk_full.bootstrap import MANIFEST_SHA, RUN, digest, stage_file


LOCAL = Path("/content/h3-affect-corpus")
QC = "5477eaafae94c40a9d41023133f8046eabd90413dd2f88bc0e6dae7ca9b5b55c"


def stage():
    LOCAL.mkdir(exist_ok=True)
    with (LOCAL / "restore.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        table = stage_file(RUN/"emotiontalk-full-manifest.csv", LOCAL/"manifest.csv", MANIFEST_SHA)
        qc = json.loads(stage_file(RUN/"prepared.json", LOCAL/"prepared.json", QC).read_bytes())
        with table.open(encoding="utf-8-sig", newline="") as handle:
            manifest = {r["id"]: r for r in csv.DictReader(handle)}
        eligible = {r["id"] for r in qc["records"] if not r.get("reason")}
        rows = [manifest[i] for i in sorted(eligible) if manifest[i]["role"] in ("train_full", "dev_select")]
        wanted = {r["id"] for r in rows}
        train = [r for r in rows if r["role"] == "train_full"]
        dev = [r for r in rows if r["role"] == "dev_select"]
        if (len(train), len(dev)) != (11640, 598) or len(wanted) != len(rows):
            raise ValueError("Full corpus membership differs from the signed QC")
        for field in ("speaker", "group", "script_sha256"):
            if {r[field] for r in train if r[field]} & {r[field] for r in dev if r[field]}:
                raise ValueError("Train/development overlap in " + field)
        tracks = LOCAL / "tracks"
        tracks.mkdir(exist_ok=True)
        def unpack(part):
            ids = wanted.intersection(part["ids"])
            if not ids:
                return set()
            archive = LOCAL / "shards" / part["name"]
            mark = archive.with_suffix(".restored")
            if mark.is_file() and mark.read_text() == part["sha256"] and all((tracks/(i+".npz")).is_file() for i in ids):
                return ids
            stage_file(RUN/"shards"/part["name"], archive, part["sha256"])
            with zipfile.ZipFile(archive) as z:
                for ident in ids:
                    out = tracks / (ident + ".npz")
                    tmp = out.with_suffix(".part")
                    with z.open(ident+".npz") as src, tmp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    tmp.replace(out)
            mark.write_text(part["sha256"])
            return ids
        seen = set()
        with ThreadPoolExecutor(max_workers=3) as pool:
            for ids in pool.map(unpack, qc["shards"]):
                if ids & seen:
                    raise ValueError("Duplicate clip across shards")
                seen.update(ids)
        if seen != wanted:
            raise ValueError("Incomplete signed trajectory restore")
        print(f"Restored {len(train)} real train and {len(dev)} development tracks", flush=True)
        return rows


if __name__ == "__main__":
    stage()
