"""Follow the handover from animation review to the next experiments on the existing L4."""

import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import health
import publish


HERE = Path(__file__).resolve().parent
HOME = health.HOME / "round3"
BALLOTS = health.HOME / "round2/animated/ballots"
PROGRAMS = ("bootstrap.py", "prepare.py", "trainer.py", "round2_contrast.py", "round2_evaluate.py", "round3_supervised.py",
            "round2_audiovisual.py", "round2_audio_worker.py")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def fetch(client, item, dest):
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == item["sha256Checksum"]:
        return
    body = health.drive.get(client, health.drive.API + "/" + item["id"], alt="media").content
    if len(body) != int(item["size"]) or hashlib.sha256(body).hexdigest() != item["sha256Checksum"]:
        raise IOError("Drive content changed: " + item["name"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".partial")
    temp.write_bytes(body)
    temp.replace(dest)


def live_json(client, item):
    """Allow a new progress revision between the folder listing and the media read."""
    url = health.drive.API + "/" + item["id"]
    expected = item["sha256Checksum"]
    for _ in range(3):
        body = health.drive.get(client, url, alt="media").content
        actual = hashlib.sha256(body).hexdigest()
        if actual == expected:
            return json.loads(body)
        expected = health.drive.get(client, url, fields="sha256Checksum").json()["sha256Checksum"]
        if actual == expected:
            return json.loads(body)
    raise IOError("Progress changed during three reads: " + item["name"])


def probe():
    hashes = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in PROGRAMS}
    args = ["bash", "/mnt/f/colab/colab.sh", "exec", "-s", "et-user-l4-20261129", "-f", str(HERE / "round3_remote.py"),
            "--env", "ET_NEXT_HASHES=" + json.dumps(hashes), "--timeout", "60"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=100)
    for line in result.stdout.splitlines():
        if "NEXT_REVIEW=" in line:
            return json.loads(line.split("NEXT_REVIEW=", 1)[1])
    raise RuntimeError("Colab probe failed: " + (result.stdout + result.stderr).strip().splitlines()[-1][:200])


def send_movie_progress():
    root = BALLOTS.parent
    counts = {}
    for edition in ("published","candidate"):
        receipts = (root / "organizer" / edition).glob("*/movies.json")
        counts[edition] = sum(len(json.loads(p.read_bytes())) for p in receipts)
    for phase in ("silent", "sound"):
        seal = BALLOTS / (phase + ".lock.json")
        if seal.is_file():
            counts[phase] = json.loads(seal.read_bytes())["count"]
        else:
            counts[phase] = len({r["id"] for p in BALLOTS.glob(phase+"-part-*.json") for r in json.loads(p.read_bytes())})
    path = HOME / "v10-workstation-review-progress.json"
    stamp = HOME / "movie-progress-published.json"
    if stamp.is_file() and json.loads(stamp.read_bytes()) == counts:
        return
    save(path, dict(counts, updated=time.time()))
    publish.publish([path])
    save(stamp, counts)


def cloud():
    with health.drive.session() as client:
        health.drive.check_account(client)
        releases = health.contents(client, health.FOLDER)
        r2 = health.contents(client, releases["round2-contrast"]["id"])
        state = dict(round2_evaluated="evaluation.json" in r2, round2_closed="batch-complete.json" in r2, complete=False)
        if "audio-review" in r2:
            audio = health.contents(client, r2["audio-review"]["id"])
            if "progress.json" in audio:
                state["audio"] = live_json(client, audio["progress.json"])
            for name in ("calibration.json", "scores.json", "sync-controls.json", "sync-movies.json"):
                if name in audio:
                    fetch(client, audio[name], BALLOTS / name)
        if "round3-supervised" not in releases:
            return state
        stage = releases["round3-supervised"]
        files = health.contents(client, stage["id"])
        state["url"] = "https://drive.google.com/drive/folders/" + stage["id"]
        if "queue.json" in files:
            q = state["queue"] = live_json(client, files["queue.json"])
            if q["arm"] in files:
                arm = health.contents(client, files[q["arm"]]["id"])
                if "train-progress.json" in arm:
                    state["progress"] = live_json(client, arm["train-progress.json"])
        if "short-window-audit" in files:
            checks = health.contents(client, files["short-window-audit"]["id"])
            if "progress.json" in checks:
                audit = live_json(client, checks["progress.json"])
                state["short_clip_audit"] = dict(controls=len(audit["controls"]), measured=len(audit["measured"]),
                                                 complete="result.json" in checks)
        for name in ("implementation-check.json", "plan.json", "result.json"):
            if name in files:
                fetch(client, files[name], HOME / name)
        if "result.json" in files:
            result = json.loads((HOME / "result.json").read_bytes())
            if any(len(rows) not in (1, 3) for rows in result["evaluations"].values()):
                raise ValueError("A third-round arm is incomplete")
            if result["selected"]:
                for ext, artifact in (("pt", "v10-dualpath-60hz.pt"), ("onnx", "v10-dualpath-60hz.onnx")):
                    item = health.contents(client, files["candidate"]["id"])[artifact]
                    if item["sha256Checksum"] != result["export"][ext + "_sha256"]:
                        raise IOError("Candidate differs from its export receipt")
                    if ext == "onnx":
                        fetch(client, item, HOME / "candidate.onnx")
            state.update(complete=True, selected=result["selected"], result_id=files["result.json"]["id"])
        return state


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    lock = (HOME / "watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    snapshot = HOME / "latest.json"
    ledger = HOME / "half-hour-checks.jsonl"
    prior = json.loads(snapshot.read_bytes()) if snapshot.is_file() else {}
    last_probe, runtime = prior.get("runtime_checked", 0), prior.get("runtime")
    last_check = json.loads(ledger.read_bytes().splitlines()[-1])["timestamp"] if ledger.is_file() and ledger.stat().st_size else 0
    while True:
        now = time.time()
        try:
            state = cloud()
            due = now - last_check >= 1800
            state.update(timestamp=now, shanghai=health.timestamp(now))
            if runtime:
                state.update(runtime=runtime, runtime_checked=last_probe)
            save(snapshot, state)
            # The existing round-2 watcher owns the runtime until its final evaluation is stored.
            if state["round2_evaluated"] and (due or now - last_probe >= 300):
                try:
                    runtime = probe()
                    last_probe = now
                    state.update(runtime=runtime, runtime_checked=last_probe)
                except Exception as exc:
                    state["runtime_error"] = str(exc)[-250:]
                save(snapshot, state)
            if state["round2_evaluated"] and (due or state["complete"]):
                with ledger.open("a", encoding="utf8") as out:
                    out.write(json.dumps(state, ensure_ascii=False) + "\n")
                last_check = now
            if state["complete"]:
                return
            send_movie_progress()
        except Exception as exc:
            print(health.timestamp(now), type(exc).__name__, str(exc)[-260:], flush=True)
        time.sleep(65)


if __name__ == "__main__":
    main()
