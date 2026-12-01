"""Publish verified anonymous review inputs, then seal the completed second-round evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

import health
import publish


RUN = health.HOME / "round2"
ANIMATED = RUN / "animated"
BALLOTS = ANIMATED / "ballots"
SUBMIT = RUN / "handover"


def read(file):
    return json.loads(file.read_bytes())


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def named(file, suffix, submit=SUBMIT, prefix="v10-round2-"):
    dest = submit / (prefix + suffix)
    if dest.is_file() and digest(file) != digest(dest):
        raise IOError("A local sealed review document changed: " + suffix)
    if not dest.exists():
        shutil.copyfile(file, dest)
    return dest


def sealed_ballot(mode, ballots=BALLOTS):
    file = ballots / (mode + ".csv")
    seal = read(ballots / (mode + ".lock.json"))
    with file.open(encoding="utf-8-sig", newline="") as f:
        ids = sorted(r["id"] for r in csv.DictReader(f))
    if seal["count"] != 168 or ids != [f"A{i:03d}" for i in range(1,169)] or digest(file) != seal["sha256"]:
        raise IOError("Incomplete or altered blind ballot")
    return seal


def receipt(client, folder, body):
    items = health.contents(client, folder)
    if "batch-complete.json" in items:
        item = items["batch-complete.json"]
        prev = health.small_json(client, item)
        if {k:v for k,v in prev.items() if k != "finished"} != body:
            raise IOError("A different completion receipt already exists")
        return item["id"]
    data = json.dumps(dict(body, finished=time.time()), ensure_ascii=False, sort_keys=True, indent=2).encode()
    upload = client.post(health.drive.UPLOAD, params={"uploadType":"resumable","fields":"id"},
                         json={"parents":[folder],"name":"batch-complete.json","mimeType":"application/json"},
                         headers={"X-Upload-Content-Type":"application/json","X-Upload-Content-Length":str(len(data))}, timeout=45)
    upload.raise_for_status()
    end = client.put(upload.headers["Location"], headers={"Content-Type":"application/json"}, data=data, timeout=60)
    end.raise_for_status()
    item = health.contents(client, folder)["batch-complete.json"]
    if item["sha256Checksum"] != hashlib.sha256(data).hexdigest():
        raise IOError("Completion receipt failed readback")
    return item["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("archive", "silent", "finish"))
    action = parser.parse_args().action
    SUBMIT.mkdir(exist_ok=True)
    ready = read(ANIMATED / "review-ready.json")
    if (ready["movies"], ready["speakers"], ready["recordings"]) != (168,6,12):
        raise ValueError("Unexpected animation cohort")
    archive = ANIMATED / "v10-round2-anonymous-animations.zip"
    if action == "archive":
        publish.publish([archive])
        return
    silent = sealed_ballot("silent")
    order = ANIMATED / "review-order.json"
    if (silent["reviewer"] != "Codex" or digest(archive) != silent["archive_sha256"] or
            digest(order) != silent["blind_order_sha256"] or not read(order)["independent_of_render_ids"]):
        raise ValueError("Silent ballot and archive do not match")
    if action == "silent":
        publish.publish([named(BALLOTS/"silent.csv","silent.csv"), named(BALLOTS/"silent.lock.json","silent-lock.json")])
        return
    sound = sealed_ballot("sound")
    summary = read(BALLOTS / "summary.json")
    if summary["audio_judge_qualified"] != sound["calibration_qualified"] or sum(x["total"] for x in summary["by_edition"].values()) != 168:
        raise ValueError("The final analysis does not cover the claimed ratings")
    frozen = ANIMATED / "organizer/stage-check/comparison.json"
    if not read(frozen)["passed"]:
        raise ValueError("Frozen-stage comparison is outstanding")
    driver = ANIMATED / "organizer/replay-runtime/verified.json"
    if not read(driver)["identical_pose_and_speech_clock"]:
        raise ValueError("Frozen inference driver failed to reproduce the original packets")
    local_eval = read(RUN / "evaluation.json")
    edition = "second" if local_eval["advance_to_blind_review"] else "first"
    if ready["candidate_round"] != (2 if edition=="second" else 1):
        raise ValueError("Rendered edition differs from the evaluation decision")
    files = [named(BALLOTS/"sound.csv","sound.csv"), named(BALLOTS/"sound.lock.json","sound-lock.json"),
             named(BALLOTS/"decoded.csv","decoded.csv"), named(BALLOTS/"summary.json","animation-summary.json"),
             named(frozen,"private-stage-comparison.json"), named(driver,"private-driver-comparison.json"), named(order,"blind-order.json"),
             named(ANIMATED/"review-ready.json","movie-verification.json")]
    for model in (("first","second") if edition == "second" else ("first",)):
        replay = RUN / ("phonetics/" + model + "-round.json")
        visible = RUN / ("phonetics/" + model + "-visible.json")
        a, b = read(replay), read(visible)
        if not a["conditions"] or not b["clips"] or b["images"] <= 0 or a["candidate_sha256"] != b["candidate_sha256"]:
            raise ValueError("Phonetic replay or native camera evidence is incomplete")
        files.extend([named(replay, model+"-phonetics.json"),named(visible,model+"-visible.json")])
    publish.publish(files)
    with health.drive.session() as client:
        health.drive.check_account(client)
        root = health.contents(client, health.FOLDER)
        stage = root["round2-contrast"]["id"]
        records = health.contents(client, stage)
        ev = records["evaluation.json"]
        if local_eval != health.small_json(client, ev):
            raise IOError("The local and Drive evaluations do not match")
        audio = health.contents(client, records["audio-review"]["id"])
        if any(digest(BALLOTS/f) != audio[f]["sha256Checksum"] for f in
               ("scores.json","calibration.json","sync-controls.json","sync-movies.json")):
            raise IOError("Audiovisual receipts differ from their cloud origin")
        included = files + [archive, SUBMIT/"v10-round2-silent.csv", SUBMIT/"v10-round2-silent-lock.json"]
        for file in included:
            if root[file.name]["sha256Checksum"] != digest(file):
                raise IOError("Review output failed remote verification: " + file.name)
        body = dict(silent_ratings=168, sound_ratings=168, audio_review_finished=True, phonetics_finished=True,
                    audio_judge_qualified=summary["audio_judge_qualified"], animation_gate=summary["passes_animation_gate"],
                    evaluation_sha256=ev["sha256Checksum"], candidate_round=ready["candidate_round"], archive_sha256=silent["archive_sha256"],
                    silent_sha256=silent["sha256"], sound_sha256=sound["sha256"],
                    outputs={f.name:root[f.name]["id"] for f in included}, audio_scores=audio["scores.json"]["id"],
                    calibration=audio["calibration.json"]["id"], sync_controls=audio["sync-controls.json"]["id"],
                    sync_movies=audio["sync-movies.json"]["id"])
        result = receipt(client, stage, body)
        print("Second-round closure https://drive.google.com/file/d/" + result + "/view")


if __name__ == "__main__":
    main()
