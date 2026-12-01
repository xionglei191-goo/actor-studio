"""Record the live experiment's half-hour checks against persisted Drive artifacts."""

from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, "/mnt/f/colab/drive-colab-move-20261119")
import drive_access as drive


HOME = Path("/mnt/f/colab/emotiontalk-full-20261129")
FOLDER = "1dfL6_U8m85nUTnSYDxshEbVU7rwPqnmO"
INTERVAL = 30 * 60
SHANGHAI = timezone(timedelta(hours=8))
LEDGER = HOME / "half-hour-checks.jsonl"


def timestamp(value):
    return datetime.fromtimestamp(value, SHANGHAI).isoformat(timespec="seconds")


def contents(client, directory):
    """Use one paginated listing, including persisted sizes, hashes and timestamps."""
    params = {"q": f"'{directory}' in parents and trashed=false", "pageSize": 1000,
              "fields": "nextPageToken,files(id,name,size,sha256Checksum,modifiedTime)"}
    result = {}
    while True:
        page = drive.get(client, drive.API, **params).json()
        for item in page.get("files", []):
            if item["name"] in result:
                raise ValueError("Duplicate Drive path " + item["name"])
            result[item["name"]] = item
        if not page.get("nextPageToken"):
            return result
        params["pageToken"] = page["nextPageToken"]


def small_json(client, entry):
    raw = drive.get(client, drive.API + "/" + entry["id"], alt="media").content
    if entry.get("sha256Checksum") != hashlib.sha256(raw).hexdigest():
        raise IOError("Drive file changed during check: " + entry["name"])
    return json.loads(raw)


def cloud_check(client, phase, report):
    items = contents(client, FOLDER)
    extension = phase == "extend"
    if extension:
        if "extensions" not in items:
            report["issues"].append("Continuation folder not yet published")
            return
        items = contents(client, items["extensions"]["id"])
    key = "prepare-progress.json" if phase == "prepare" else "train-progress.json"
    if key not in items:
        report["issues"].append("Cloud progress not yet published")
        return
    progress = small_json(client, items[key])
    report["cloud"] = {k: progress[k] for k in ("state","updated","processed","total","valid_before_dedup",
                        "committed_shards","in_current_shard","trial","epoch","step","covered","training_clips",
                        "full_trials") if k in progress}
    if phase == "prepare":
        shards = contents(client, items["shards"]["id"]) if "shards" in items else {}
        names = sorted(n for n in shards if n.endswith(".zip") and n[:-4]+".json" in shards)
        report["verified_pairs"] = len(names)
        if names:
            name = names[-1]
            receipt = small_json(client, shards[name[:-4]+".json"])
            final = shards[name]
            if final.get("sha256Checksum") != receipt["sha256"] or int(final.get("size",0)) != receipt["bytes"]:
                report["issues"].append("Shard checksum or length mismatch: "+name)
            else:
                report["verified_shard"] = name
        if len(names) < progress.get("committed_shards",0):
            report["issues"].append("Drive is still synchronizing committed shards")
        return
    trial_dir = "trials" if extension else "training"
    if trial_dir not in items:
        return
    trials = contents(client, items[trial_dir]["id"])
    completed = []
    for name, entry in trials.items():
        parts = name.split("-")
        if len(parts) != 3 or parts[0] not in ("full","strict","quarter") or parts[1] not in ("head","last_block","full"):
            continue
        files = contents(client, entry["id"])
        if parts[0]=="full" and "complete.json" in files:
            completed.append(name)
        if name == progress.get("trial") and "resume.pt" in files:
            checkpoint = files["resume.pt"]
            report["checkpoint"] = {"bytes": int(checkpoint.get("size",0)), "utc": checkpoint["modifiedTime"],
                                    "sha256": checkpoint.get("sha256Checksum")}
    report["completed_trials"] = sorted(completed)


def check_if_due(snapshot, *, first_due=None, now=None):
    now = time.time() if now is None else now
    with (HOME/"health.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        past = [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()] if LEDGER.exists() else []
        anchor = past[0]["anchor_epoch"] if past else (first_due if first_due is not None else now)
        slot = max(0, int((now-anchor)//INTERVAL))
        previous = past[-1] if past else {}
        terminal = snapshot.get("state") == "failed" or (
            snapshot.get("phase") == "extend" and snapshot.get("state") == "complete"
            and (HOME/"extension-receipt.json").is_file())
        if previous.get("slot") == slot:
            if terminal and previous.get("controller_state") != snapshot.get("state"):
                pass
            elif not previous.get("issues") or now - previous["checked_epoch"] < 120 or terminal:
                return previous
        phase = snapshot.get("phase","prepare")
        record = {"anchor_epoch":anchor,"slot":slot,"scheduled_at":timestamp(anchor+slot*INTERVAL),
                  "checked_epoch":now,"checked_at":timestamp(now),"phase":phase,
                  "controller_state":snapshot.get("state"),"session":snapshot.get("session"),
                  "worker_pid":snapshot.get("worker_pid"),"alive":snapshot.get("alive"),"issues":[]}
        heartbeat = datetime.fromisoformat(snapshot["utc"].replace("Z","+00:00")).timestamp() if snapshot.get("utc") else 0
        if not terminal and (now-heartbeat > 360 or snapshot.get("state")=="recovering"):
            record["issues"].append("Stale or recovering controller")
        if not terminal and not snapshot.get("alive") and snapshot.get("state")!="complete":
            record["issues"].append("Worker liveness not confirmed")
        if snapshot.get("state")=="failed":
            record["issues"].append(str(snapshot.get("detail","Worker failed"))[-350:])
        try:
            with drive.session() as client:
                drive.check_account(client)
                cloud_check(client,phase,record)
        except Exception as err:
            record["issues"].append(f"Cloud check: {type(err).__name__}: {str(err)[-280:]}")
        cloud = record.get("cloud",{})
        if not terminal and cloud.get("state") not in ("complete",None) and cloud.get("updated") and now-cloud["updated"]>INTERVAL:
            record["issues"].append("No new stage heartbeat in 30 minutes; inspect the active worker")
        earlier = next((r for r in reversed(past) if r["slot"] < slot and r.get("phase")==phase and r.get("cloud")),{})
        before = earlier.get("cloud",{})
        if "processed" in cloud and "processed" in before:
            record["newly_saved_clips"] = cloud["processed"]-before["processed"]
            if record["newly_saved_clips"]<=0 and cloud.get("state")=="tracking" and now-earlier["checked_epoch"]>=INTERVAL-120:
                record["issues"].append("No new shard since prior half-hour check")
        if phase=="train" and "step" in cloud and before.get("trial")==cloud.get("trial") and "step" in before:
            record["new_optimizer_steps"] = cloud["step"]-before["step"]
        record["result"] = "inspect" if record["issues"] else ("complete" if terminal else "healthy")
        with LEDGER.open("a",encoding="utf-8") as out:
            out.write(json.dumps(record,ensure_ascii=False)+"\n")
        return record


if __name__=="__main__":
    initial = datetime.fromisoformat(sys.argv[1]).timestamp() if len(sys.argv)>1 else None
    with (HOME/"controller.json").open(encoding="utf-8") as stream:
        print(json.dumps(check_if_due(json.load(stream),first_due=initial),ensure_ascii=False))
