"""Prepare signed blind waves, then decode and evaluate the preregistered sixth-round endpoint."""

import json
from pathlib import Path
import sys
import time

import round4_blind as blind
import round4_blind_waves as waves
import round4_replay_checks as checks
import round5_geometry as geometry


PANEL = "de9c697aff675cad37ff7110b57497cee9fb1c3ced2a91c5212eb54d7a8a80f8"


def run(exp):
    root = exp/"external"
    folder = root/"ballots"
    folder.mkdir(exist_ok=True)
    rubric = exp.parent/"round5/external/ballots/rubric.json"
    if (folder/"rubric.json").is_file() and (folder/"rubric.json").read_bytes() != rubric.read_bytes():
        raise ValueError("The silent scoring rubric changed")
    (folder/"rubric.json").write_bytes(rubric.read_bytes())
    while not (exp/"candidate-export.json").is_file() or not (root/"organizer/driver.json").is_file():
        time.sleep(12)
    for wave in (1,2,3):
        while not waves.prepare(root,wave,PANEL,"candidate-export.json","trace"):
            time.sleep(12)
        print("Anonymous panel ready",wave,flush=True)
    while not (root/"review-ready.json").is_file():
        time.sleep(12)
    blind.prepare(root,6,PANEL)
    for wave in (1,2,3):
        signed = exp/"handover"/f"v10-round6-blind-wave{wave}.json"
        while not signed.is_file():
            time.sleep(10)
        groups = [json.loads((folder/f"silent-part-w{wave}-s{n:02d}.json").read_bytes()) for n in range(1,15)]
        if [row for group in groups for row in group] != json.loads(signed.read_bytes())["votes"]:
            raise ValueError("A signed wave differs from the ballot")
    blind.seal(root)
    blind.analyze(root)
    summary = blind.review.read(folder/"summary.json")
    a,b = [summary["editions"][key]["by_label"] for key in ("published","candidate")]
    outcomes = {name: b[label].get(target,0)-a[label].get(target,0)
                for name,label,target in (("sadness_gain","悲伤","悲伤"),("sadness_to_neutral_change","悲伤","中性"),
                                          ("anger_gain","愤怒","愤怒"))}
    outcomes.update(overall_gain=summary["paired_gain"],ci_lower=summary["ci95"][0])
    outcomes["passes"] = (outcomes["sadness_gain"] >= 2 and outcomes["sadness_to_neutral_change"] < 0
                          and outcomes["anger_gain"] >= -1 and outcomes["overall_gain"] >= .05 and outcomes["ci_lower"] > 0)
    summary.update(passes=outcomes["passes"],registered_endpoints=outcomes)
    blind.review.write(folder/"summary.json",summary)
    checks.main(root,6)
    geometry.main(root)
    print("Paired speech, clocks and visible geometry verified",flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
