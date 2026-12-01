"""Supervise this L4 job and record verified, half-hourly health checks until its artifacts are safe."""

from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import health


HOME = health.HOME / "round2"
HERE = Path(__file__).resolve().parent
LEDGER = HOME / "half-hour-checks.jsonl"


def save(name, value):
    path = HOME / name
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def dispatch(start):
    names = ("bootstrap.py", "trainer.py", "prepare.py", "round2_contrast.py", "round2_evaluate.py", "round2_audit.py")
    hashes = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in names}
    cmd = ["bash", "/mnt/f/colab/colab.sh", "exec", "-s", "et-user-l4-20261129", "-f", str(HERE / "round2_remote.py"),
           "--env", "ET_ROUND2_HASHES=" + json.dumps(hashes), "--env", "ET_ROUND2_START=" + str(int(start)), "--timeout", "60"]
    output = subprocess.run(cmd, capture_output=True, text=True, timeout=95)
    for line in output.stdout.splitlines():
        if "ROUND2_REMOTE=" in line:
            return json.loads(line.split("ROUND2_REMOTE=", 1)[1])
    raise RuntimeError("Colab inspection failed: " + (output.stdout + output.stderr).strip().splitlines()[-1][:240])


def cloud():
    with health.drive.session() as c:
        health.drive.check_account(c)
        stage = health.contents(c, health.FOLDER)["round2-contrast"]
        files = health.contents(c, stage["id"])
        q = health.small_json(c, files["queue.json"])
        result = {"queue": q, "url": "https://drive.google.com/drive/folders/" + stage["id"]}
        if q["state"] == "training" and q["arm"] in files:
            items = health.contents(c, files[q["arm"]]["id"])
            if "train-progress.json" in items:
                result["progress"] = health.small_json(c, items["train-progress.json"])
        if "evaluation-progress.json" in files:
            result["evaluation"] = health.small_json(c, files["evaluation-progress.json"])
        audit = health.contents(c, files["label-audit"]["id"]) if "label-audit" in files else {}
        if "ready.json" in audit:
            ready = health.small_json(c, audit["ready.json"])
            material = audit[ready["package"]]
            if material["sha256Checksum"] != ready["archive_sha256"] or int(material["size"]) != ready["archive_bytes"]:
                raise IOError("Silent review archive differs from the audit receipt")
            result["audit"] = {"state": ready["state"], "clips": ready["clips"], "id": material["id"]}
        elif "progress.json" in audit:
            result["audit"] = health.small_json(c, audit["progress.json"])
        result["complete"] = all(k in files for k in ("trained.json", "evaluation.json")) and "ready.json" in audit
        if result["complete"]:
            train = health.small_json(c, files["trained.json"])
            evaluation = health.small_json(c, files["evaluation.json"])
            if len(train["pairs"]) != 3 or any(t["steps"] != 4368 for t in train["trials"].values()):
                raise ValueError("Incomplete paired training trials")
            if evaluation["advance_to_blind_review"]:
                exports = health.contents(c, files["review-candidate"]["id"])
                for ext in ("pt", "onnx"):
                    if exports["v10-dualpath-60hz." + ext]["sha256Checksum"] != evaluation["export"][ext + "_sha256"]:
                        raise IOError("Candidate export differs from verified receipt")
            save("trained.json", train)
            save("evaluation.json", evaluation)
            save("audit.json", ready)
            result["receipt_ids"] = {k: files[k]["id"] for k in ("trained.json", "evaluation.json")}
        return result


def fetch_selected_model():
    """Transfer only a gate-qualified ONNX export to the private offline replay directory."""
    with health.drive.session() as c:
        health.drive.check_account(c)
        stage = health.contents(c, health.FOLDER)["round2-contrast"]
        items = health.contents(c, stage["id"])
        result = health.small_json(c, items["evaluation.json"])
        required = result["score_gate"] and result["condition_gate"] and result["movement_gate"]
        if not result["advance_to_blind_review"] or not required:
            raise ValueError("The second-round candidate did not qualify for this replay")
        file = health.contents(c, items["review-candidate"]["id"])["v10-dualpath-60hz.onnx"]
        expected = result["export"]["onnx_sha256"]
        if file["sha256Checksum"] != expected:
            raise IOError("Drive export and evaluation receipt differ")
        dest = HOME / "phonetics/second-round.onnx"
        if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
            body = health.drive.get(c, health.drive.API + "/" + file["id"], alt="media").content
            if len(body) != int(file["size"]) or hashlib.sha256(body).hexdigest() != expected:
                raise IOError("Downloaded review model differs from the locked export")
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(body)
            tmp.replace(dest)
        print(expected, file["id"], flush=True)


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    lock = (HOME / "watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = json.loads((HOME / "latest.json").read_text()) if (HOME / "latest.json").exists() else {}
    last_probe = 0.0
    next_slot = 0
    if LEDGER.is_file() and LEDGER.stat().st_size:
        last_record = json.loads(LEDGER.read_text().strip().splitlines()[-1])
        next_slot = last_record["timestamp"] + 1800
    while True:
        now = time.time()
        entry = {"timestamp": now, "shanghai": datetime.fromtimestamp(now, ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")}
        try:
            state = cloud()
            entry.update(state)
            q = state["queue"]
            newest = max(q.get("updated", 0), state.get("progress", {}).get("updated", 0),
                         state.get("evaluation", {}).get("updated", 0), state.get("audit", {}).get("updated", 0))
            due = now >= next_slot
            if not state["complete"] and (due or now - last_probe >= 600 or now - newest >= 360):
                try:
                    entry["runtime"] = dispatch(True)
                    last_probe = now
                except Exception as err:
                    entry["runtime_inspection_error"] = str(err)[-290:]
            signature = lambda x: (x.get("queue", {}).get("arm"), x.get("queue", {}).get("seed"),
                                   x.get("progress", {}).get("epoch"), x.get("progress", {}).get("step"),
                                   x.get("evaluation", {}).get("state"), x.get("audit", {}).get("state"))
            if previous.get("queue"):
                entry["changed_since_last_poll"] = signature(entry) != signature(previous)
            entry["seconds_since_progress"] = max(0, round(now - newest))
            if entry["seconds_since_progress"] >= 600 and not entry["complete"]:
                print(entry["shanghai"], "progress stale", entry["seconds_since_progress"], flush=True)
            if due or state["complete"]:
                with LEDGER.open("a", encoding="utf8") as out:
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                next_slot = (next_slot + 1800 if next_slot and 0 <= now - next_slot < 1800 else now + 1800)
            save("latest.json", entry)
            previous = entry
            if state["complete"]:
                return
        except Exception as err:
            print(entry["shanghai"], type(err).__name__, str(err)[-330:], flush=True)
        time.sleep(75)


if __name__ == "__main__":
    fetch_selected_model() if sys.argv[1:] == ["--fetch-selected-model"] else main()
