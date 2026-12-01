"""Measure the frozen animation controls against the same recording's neutral take after scoring."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from round2_movie_review import LABELS, checksum, locked, read, write
from round2_replay_queue import verified_records


def controls(private):
    frozen = private / "replay-runtime"
    face = read(frozen / "assets/rig.json")["face"]
    source = frozen / "training/v10_capture_affect/data.py"
    assignments = [s for s in ast.parse(source.read_bytes()).body if isinstance(s, ast.Assign)]
    regions, = [ast.literal_eval(s.value) for s in assignments if any(isinstance(n, ast.Name) and n.id == "REGIONS" for n in s.targets)]
    groups = {region: [i for i, channel in enumerate(face) if channel.startswith(region)] for region in regions}
    if len(set(i for group in groups.values() for i in group)) != 19 or not all(groups.values()):
        raise ValueError("The frozen rig and supervised channels differ")
    return face, groups


def recordings(root, edition, scored, keyed, face):
    private = root / "organizer"
    records = {r["anonymous"]: r for r in verified_records(root, edition)}
    for folder in sorted((private / edition).glob("*/camera-job.json")):
        source = folder.parent.name
        job_hash = checksum(folder)
        job = read(folder)
        rendered = read(folder.parent / ("frames-" + job_hash[:16]) / "result.json")
        frames = job["settings"]["images"]
        if rendered["error"] or rendered["images"] != len(frames) or len(set(frames)) != len(frames):
            raise ValueError("Captured frames differ from the registered camera job")
        images = set(frames)
        poses = {x["label"]: x["packet"] for x in job["samples"] if x["label"] in images}
        if set(poses) != images:
            raise ValueError("A rendered frame lacks its pose")
        curves, clock = {}, None
        for emotion in LABELS:
            ident = keyed[edition, source, emotion]
            item = records[ident]
            ballot_id = scored[edition, source, LABELS[emotion]]
            if checksum(root / "blind-movies" / (ballot_id + ".mp4")) != item["sha256"]:
                raise IOError("The decoded ballot and original camera job refer to different movies")
            sequence = [poses[f"{ident}-{i:04d}"] for i in range(item["frames"])]
            times = [(p["clock"]["sample_index"], p["clock"]["sample_rate"]) for p in sequence]
            if clock is not None and times != clock:
                raise ValueError("Emotion conditions do not share an exact speech clock")
            clock = times
            values = np.asarray([p["l2_face"] for p in sequence], dtype=np.float64)
            if values.shape != (len(times), len(face)) or not np.isfinite(values).all():
                raise ValueError("Invalid facial-control values")
            curves[emotion] = values
        if len(frames) != len(clock) * len(curves):
            raise ValueError("The control comparison must include every displayed frame")
        yield source, job_hash, clock, curves


def analyze(root):
    private = root / "organizer"
    for mode in ("silent", "sound"):
        locked(root, mode)
    with (root / "ballots/decoded.csv").open(encoding="utf-8-sig", newline="") as file:
        scored = {(r["edition"], r["recording"], r["target"]): r["id"] for r in csv.DictReader(file)}
    keyed = {(r["edition"], r["voice"], r["emotion"]): r["anonymous"] for r in read(private / "key.json")}
    if len(scored) != 168 or len(keyed) != 168:
        raise ValueError("Incomplete unblinded panel")
    face, groups = controls(private)
    clock_by_source, jobs, totals = {}, {}, Counter()
    measurements = defaultdict(dict)
    for edition in ("published", "candidate"):
        jobs[edition] = {}
        for source, job_hash, clock, curves in recordings(root, edition, scored, keyed, face):
            if source in clock_by_source and clock != clock_by_source[source]:
                raise ValueError("The two model editions have different speech clocks")
            clock_by_source[source] = clock
            jobs[edition][source] = job_hash
            totals[edition] += sum(len(curve) for curve in curves.values())
            for emotion, curve in curves.items():
                for region, channels in groups.items():
                    level = curve[:, channels]
                    delta = level - curves["neutral"][:, channels]
                    measurements[edition, emotion, region][source] = [level.mean(), delta.mean(), np.abs(delta).mean()]
    ready = read(root / "review-ready.json")
    if len(clock_by_source) != 12 or len(set(totals.values())) != 1 or sum(totals.values()) != ready["verified_frames"]:
        raise ValueError("The paired recordings or frame counts differ from the sealed movies")
    output = {emotion: {} for emotion in LABELS}
    for emotion, regional in output.items():
        for region in groups:
            editions, samples = {}, {}
            for edition in jobs:
                measured = measurements[edition, emotion, region]
                if set(measured) != set(clock_by_source):
                    raise ValueError("Missing a paired control sequence")
                samples[edition] = np.array([measured[s] for s in sorted(measured)])
                level, signed, absolute = samples[edition].mean(axis=0)
                editions[edition] = dict(mean_level=level, signed_from_neutral=signed, absolute_from_neutral=absolute)
            weaker = samples["candidate"][:, 2] < samples["published"][:, 2]
            regional[region] = dict(**editions, recordings_with_smaller_absolute_difference=int(weaker.sum()))
    write(root / "ballots/replay-controls.json", dict(archive_sha256=read(root / "ballots/silent.lock.json")["archive_sha256"],
          recordings=len(clock_by_source), frames=dict(totals), program_sha256=checksum(Path(__file__)), jobs_sha256=jobs,
          channels={g: [face[i] for i in indices] for g, indices in groups.items()}, emotions=output,
          method="Post-review descriptive audit. The unit is the final L2 facial control sent to the native camera. "
                 "Compare each displayed frame with the same recording, time and edition under neutral instructions. "
                 "Average over sides and frames within each recording, then equally across 12 recordings. "
                 "These are input controls, not a second perceptual rating. No evaluation examples enter training."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    analyze(parser.parse_args().review.resolve())
