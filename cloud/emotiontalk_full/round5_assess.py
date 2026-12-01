"""Combine the preregistered development, native-packet, visual and Mandarin measurements."""

import json
from pathlib import Path
import subprocess
import sys
import time

from round5_calibration import save


def read(path):
    return json.loads(path.read_bytes())


def main(root):
    measured = read(root / "round5-driver-response.json")
    verified = read(root / "verified-training.json")
    native = read(root / "heldout-driver.json")
    ballot = read(root / "external/ballots/summary.json")
    control = read(root / "external/ballots/camera-controls.json")
    geometry = read(root / "external/ballots/visible-geometry.json")
    phonetics = read(root / "phonetics/replay.json")
    visible = read(root / "phonetics/visible.json")
    public = read(root / "external/review-ready.json")
    candidate = verified["trials"]["camera-8173"]["onnx_sha256"]
    if (len(phonetics["conditions"]) != 9 or visible["images"] != 378 or public["movies"] != 168
            or any(x["candidate_sha256"] != candidate for x in (public, visible, phonetics))
            or ballot["voices_sha256"] != public["voices_sha256"] or not control["paired_pcm"]):
        raise ValueError("External measurements do not refer to the fixed model and panel")
    checks = {}
    for seed in (8173,8174):
        keys = [f"{arm}-{seed}" for arm in ("camera","identity")]
        scores = [native["scores"][k]["score"] for k in keys]
        dev = [verified["trials"][k]["best"]["score"] for k in keys]
        checks[str(seed)] = dict(camera_score=scores[0], identity_score=scores[1], difference=scores[0]-scores[1],
                                 dev_difference=dev[0]-dev[1], improved=scores[0]<scores[1] and dev[0]-dev[1]>=-.01)
    lips = {(r["case"],r["emotion"],r["edition"]):r for r in visible["clips"]}
    pairs = []
    for r in phonetics["conditions"]:
        cmp = [lips[r["recording"],r["emotion"],e] for e in ("published","candidate")]
        release = [p["first_open_after_end_ms"] for p in cmp]
        pairs.append(dict(recording=r["recording"], emotion=r["emotion"], phone=r["phone"],
            gaze_max_deg=r["gaze_direction_difference"]["max_degrees"],
            opening_ms=release, opening_difference_ms=(release[1]-release[0]) if None not in release else None,
            jaw_seal_errors=[r["models"][e].get("seal_rule_errors") for e in ("published","candidate")],
            gap_difference=cmp[1]["visible_gap_mean"]-cmp[0]["visible_gap_mean"],
            pucker_difference=r["difference"]["pucker"],
            seal_start_delta_frames=r["difference"].get("seal_start_delta_frames"),
            seal_end_delta_frames=r["difference"].get("seal_end_delta_frames")))
    # Retain every observation, including an unobserved opening or contact when present.
    report = dict(skill_gate=all(x["improved"] for x in checks.values()), comparisons=checks,
                  measured_response=measured["holdout_mae"], external_gate=ballot["passes"],
                  geometry=geometry["scores"], visible_geometry_frames=geometry["measured_paired_frames"],
                  geometry_requested=geometry["requested_frames"], spoken_conditions=pairs, validation=verified["curves"],
                  reference_scores=ballot["editions"], gain=ballot["paired_gain"], ci=ballot["ci95"],
                  same_audio=control["paired_pcm"], camera_frames=control["frames"], clock_fps=public["fps"])
    save(root / "assessment.json", report)
    print("Paired-objective gate", report["skill_gate"], "blinded primary gate", report["external_gate"], flush=True)


def follow(root):
    scripts = Path(__file__).resolve().parent
    heldout = root / "heldout-driver.json"
    geometry = root / "external/ballots/visible-geometry.json"
    while not (heldout.exists() and geometry.exists() and (root / "verified-training.json").exists()
               and (root / "external/ballots/camera-controls.json").exists()):
        if not heldout.exists() and (root / "trained.json").exists() and len(list((root / "models").glob("*.onnx"))) == 4:
            subprocess.run([sys.executable, str(scripts / "round5_calibration.py"), str(root), "--assess"], check=True)
        if not geometry.exists() and (root / "external/ballots/decoded.json").exists():
            subprocess.run([sys.executable, str(scripts / "round5_geometry.py"), str(root / "external")], check=True)
        time.sleep(15)
    main(root)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if "--follow" in sys.argv[2:]:
        follow(root)
    else:
        main(root)
