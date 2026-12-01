"""Run the blind audiovisual calibration and scoring after the corresponding experiment gates."""

import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
import re
import time
import zipfile

import round2_audiovisual as av


DRIVE = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129")
STAGE = DRIVE / "round2-contrast"
OUT = STAGE / "audio-review"


def read(path):
    return json.loads(path.read_bytes())


def wait(path):
    while not path.is_file():
        time.sleep(20)
    return path


def calibrate():
    media = av.LOCAL / "calibration"
    votes = av.LOCAL / "calibration-votes"
    av.score(media, votes)
    keyed = read(av.LOCAL / "controls-key.json")
    if len(keyed) != 12 or len({r["id"] for r in keyed}) != 12:
        raise ValueError("Incomplete audiovisual controls")
    groups = {}
    for row in keyed:
        vote = read(votes / (row["id"] + ".json"))
        if vote["media_sha256"] != row["sha256"] or vote["revision"] != av.REV:
            raise IOError("The blind control does not match its recorded source")
        group = groups.setdefault(row["original"], {})
        group[row["mode"]] = {"id": row["id"], "offset_seconds": row["offset_seconds"], **vote["answer"]}
    if len(groups) != 4 or any(set(g) != {"aligned", "offset", "frozen"} for g in groups.values()):
        raise ValueError("Unpaired audiovisual controls")
    higher = {bad: sum(g["aligned"]["score"] > g[bad]["score"] for g in groups.values()) for bad in ("offset", "frozen")}
    result = dict(model=av.REPO, revision=av.REV, groups=groups, aligned_scored_higher=higher,
                  actors=4, required_per_condition=3, ties_count_as_success=False, qualified=min(higher.values()) >= 3,
                  prompt_sha256=hashlib.sha256(av.PROMPT.encode()).hexdigest(), finished=time.time())
    av.save(OUT / "calibration.json", result)
    return result


def unpack():
    archive = wait(DRIVE / "v10-round2-anonymous-animations.zip")
    seal = read(wait(DRIVE / "v10-round2-silent-lock.json"))
    csv_bytes = wait(DRIVE / "v10-round2-silent.csv").read_bytes()
    if (av.digest(archive) != seal["archive_sha256"] or hashlib.sha256(csv_bytes).hexdigest() != seal["sha256"] or
            seal["count"] != 168 or seal["reviewer"] != "Codex"):
        raise IOError("The anonymous media or visual ballot did not pass its recorded seal")
    ids = {f"A{i:03d}" for i in range(1, 169)}
    visual_ids = [r["id"] for r in csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig")))]
    if set(visual_ids) != ids or len(visual_ids) != 168:
        raise ValueError("Incomplete silent ballot")
    media = av.LOCAL / "animated"
    media.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        files = [i for i in z.infolist() if re.fullmatch(r"A\d{3}\.mp4", i.filename)]
        if len(files) != 168 or {Path(i.filename).stem for i in files} != ids:
            raise ValueError("Incomplete blind animation package")
        for item in files:
            if not 0 < item.file_size < 50_000_000:
                raise ValueError("Unexpected animation size")
            (media / item.filename).write_bytes(z.read(item))
    return media, seal


def main():
    lock = (av.LOCAL / "scoring.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    wait(STAGE / "evaluation.json")
    if (OUT / "scores.json").is_file():
        return
    av.save(OUT / "progress.json", dict(state="calibration", updated=time.time()))
    calibration = calibrate() if not (OUT / "calibration.json").is_file() else read(OUT / "calibration.json")
    av.save(OUT / "progress.json", dict(state="awaiting_locked_visual_review", calibration_qualified=calibration["qualified"],
                                        updated=time.time()))
    media, seal = unpack()
    av.save(OUT / "progress.json", dict(state="scoring_animations", updated=time.time()))
    votes = av.LOCAL / "animation-votes"
    av.score(media, votes)
    results = [read(votes / (p.stem + ".json")) for p in sorted(media.glob("A*.mp4"))]
    if len(results) != 168 or any(r["revision"] != av.REV for r in results):
        raise ValueError("Incomplete audiovisual scoring")
    av.save(OUT / "scores.json", dict(model=av.REPO, revision=av.REV, calibration_qualified=calibration["qualified"],
                                     silent_sha256=seal["sha256"], archive_sha256=seal["archive_sha256"], scores=results))
    av.save(OUT / "progress.json", dict(state="complete", count=168, updated=time.time()))


if __name__ == "__main__":
    main()
