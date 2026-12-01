"""Combine the registered sixth-round tests and verify paired audio and visible lip measurements."""

import hashlib
import json
from pathlib import Path
import sys

from round4_replay import PUBLISHED
from round6_review import PANEL


def read(path):
    return json.loads(path.read_bytes())


def assess(root):
    ext = root/"external"
    verified = read(root/"verified-training.json")
    ballot = read(ext/"ballots/summary.json")
    seal = read(ext/"ballots/silent.lock.json")
    ready = read(ext/"review-ready.json")
    controls = read(ext/"ballots/camera-controls.json")
    geometry = read(ext/"ballots/visible-geometry.json")
    views = read(root/"phonetics/visible.json")
    photos = {(r["case"],r["emotion"],r["edition"]):r for r in views["clips"]}
    phones = read(root/"phonetics/replay.json")
    candidate = verified["trials"]["trace-8173"]["onnx_sha256"]
    if (any(r["candidate_sha256"]!=candidate for r in (ready,views,phones))
            or (ready["control_sha256"],phones["published_sha256"])!=(PUBLISHED,PUBLISHED)
            or ballot["voices_sha256"]!=PANEL or ready["voices_sha256"]!=PANEL or ready["movies"]!=168
            or seal["count"]!=168 or hashlib.sha256((ext/"ballots/silent.csv").read_bytes()).hexdigest()!=ballot["votes_sha256"]
            or controls["matched_recordings"]!=12 or not controls["paired_pcm"] or ready["fps"]!=30
            or sum(controls["frames"].values())!=ready["verified_frames"] or views["images"]!=378 or len(photos)!=18
            or len(phones["conditions"])!=9 or geometry["requested_frames"]!=648):
        raise ValueError("Edition, speaker panel, ballot or paired camera controls differ")
    measured = []
    for row in phones["conditions"]:
        a,b = (photos[row["recording"],row["emotion"],e] for e in ("published","candidate"))
        opening = [a["first_open_after_end_ms"],b["first_open_after_end_ms"]]
        measured.append(dict(recording=row["recording"],emotion=row["emotion"],phone=row["phone"],opening_ms=opening,
                             opening_delta_ms=opening[1]-opening[0] if None not in opening else None,
                             seal_errors=[row["models"][e].get("seal_rule_errors") for e in ("published","candidate")],
                             gaze_max_deg=row["gaze_direction_difference"]["max_degrees"],
                             seal_start_delta_frames=row["difference"].get("seal_start_delta_frames"),
                             seal_end_delta_frames=row["difference"].get("seal_end_delta_frames"),
                             pucker_delta=row["difference"]["pucker"],gap_delta=b["visible_gap_mean"]-a["visible_gap_mean"]))
    dev_ok = all(v["passes"] for v in verified["comparisons"].values())
    external_ok = ballot["registered_endpoints"]["passes"]
    out = dict(development_pass=dev_ok,external_pass=external_ok,advances=dev_ok and external_ok,
               terms=ballot["registered_endpoints"],editions=ballot["editions"],ci95=ballot["ci95"],
               speaker_differences=ballot["speaker_differences"],comparisons=verified["comparisons"],
               visible_frames=geometry["measured_paired_frames"],geometry=geometry["scores"],phonetics=measured,
               camera_frames=controls["frames"],paired_audio=controls["paired_pcm"],verified_steps=verified["steps"])
    dest = root/"assessment.json"
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(dest)
    print("Development, external, both",dev_ok,external_ok,out["advances"],flush=True)


if __name__=="__main__":
    assess(Path(sys.argv[1]).resolve())
