"""Keep a half-hour ledger of the current training job and fetch its experimental outputs."""

from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

import health
from round3_watch import fetch, live_json, save


RUN = health.HOME / "round4"
SESSION = "et-round4-20261130"
ARMS = ("cue", "timing", "context-control", "context-new")


def probe():
    cmd = ["bash", "/mnt/f/colab/colab.sh", "exec", "-s", SESSION, "-f", str(Path(__file__).with_name("round4_status.py")), "--timeout", "60"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=100)
    for line in result.stdout.splitlines():
        if "R4STATUS={" in line:
            return json.loads(line.split("R4STATUS=", 1)[-1])
    raise RuntimeError("Colab did not return the runtime status")


def synchronize(fallback):
    with health.drive.session() as c:
        health.drive.check_account(c)
        root = health.contents(c, health.FOLDER)
        if "round4-expression" not in root:
            return {}
        stage = root["round4-expression"]
        items = health.contents(c, stage["id"])
        links = {"folder": stage["id"]}
        if fallback is not None and "queue.json" in items:
            queue = live_json(c, items["queue.json"])
            arm = queue.get("arm")
            progress = {}
            if arm in items:
                files = health.contents(c, items[arm]["id"])
                if "train-progress.json" in files:
                    progress = live_json(c, files["train-progress.json"])
            if "short-tracks" in items:
                short = health.contents(c, items["short-tracks"]["id"])
                if "progress.json" in short:
                    fallback["short"] = live_json(c, short["progress.json"])
            if "assessment-progress.json" in items:
                fallback["evaluation"] = live_json(c, items["assessment-progress.json"])
            fallback.update(queue=queue, progress=progress, source="private_drive", workers={},
                            finished={n:n in items for n in ("cue-export.json", "trained.json", "assessment.json")})
        for name in ("plan.json", "cue-export.json", "trained.json", "assessment.json", "pairs.json"):
            if name in items:
                fetch(c, items[name], RUN / name)
                links[name] = items[name]["id"]
        if "cue-export.json" in items:
            receipt = json.loads((RUN / "cue-export.json").read_bytes())
            if receipt["registered_arm"] != "cue" or receipt["seed"] != 8173:
                raise ValueError("Wrong blind candidate")
            exports = health.contents(c, items["candidate"]["id"])
            for ext in ("onnx", "pt"):
                item = exports["v10-dualpath-60hz." + ext]
                if item["sha256Checksum"] != receipt["export"][ext + "_sha256"]:
                    raise IOError("Export differs from the candidate receipt: " + ext)
                links[ext] = item["id"]
                if ext == "onnx":
                    fetch(c, item, RUN / "candidate.onnx")
        if "trained.json" in items:
            for arm in ARMS:
                detail = health.contents(c, items[arm]["id"])
                fetch(c, detail["coverage.json"], RUN / arm / "coverage.json")
        return links


def main():
    RUN.mkdir(exist_ok=True, parents=True)
    lock = (RUN / "watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ledger = RUN / "half-hour-checks.jsonl"
    previous = json.loads(ledger.read_text().strip().splitlines()[-1]) if ledger.is_file() and ledger.stat().st_size else {}
    next_due = previous.get("time", 0) + (1800 if previous else 0)
    while not (RUN / "runtime-released.json").is_file():
        now = time.time()
        state = dict(time=now, shanghai=datetime.fromtimestamp(now, ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), session=SESSION)
        try:
            state["runtime"] = probe()
            save(RUN / "last-runtime.json", state["runtime"])
        except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError) as err:
            state["probe_error"] = str(err)[-260:]
            cached = RUN / "last-runtime.json"
            state["runtime"] = json.loads(cached.read_bytes()) if cached.is_file() else {}
            state["runtime"].update(source="last_observed", workers={})
        try:
            state["drive"] = synchronize(state["runtime"] if "probe_error" in state else None)
        except Exception as err:
            state["sync_error"] = f"{type(err).__name__} {str(err)[-240:]}"
        ext = RUN / "external"
        state["native_movies"] = {k: 7 * len(list((ext / "organizer" / k).glob("*/movies.json"))) for k in ("published", "candidate")}
        state["ballots"] = sum(len(json.loads(p.read_bytes())) for p in (ext / "ballots").glob("silent-part-*.json"))
        save(RUN / "latest.json", state)
        if now >= next_due:
            with ledger.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(state, ensure_ascii=False) + "\n")
            next_due = next_due + 1800 if next_due and now - next_due < 1800 else now + 1800
        if (RUN / "assessment.json").is_file() and (ext / "review-ready.json").is_file() and state["ballots"] == 168:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
