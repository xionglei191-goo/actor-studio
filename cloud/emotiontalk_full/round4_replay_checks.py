"""Check decoded speech and compare the actual camera inputs after sealing the silent votes."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np

import round2_movie_review as review
import round2_replay_expression as prior


def main(root, round_number=4):
    review.locked(root, "silent")
    scores = review.read(root / "ballots/decoded.json")
    rec = review.read(root / "review-ready.json")
    if len(scores) != rec["movies"] or rec["candidate_round"] != round_number:
        raise ValueError("Incomplete paired panel")
    frozen = root.parents[1] / "round2/animated/organizer"
    face, groups = prior.controls(frozen)
    key = {(r["edition"], r["voice"], r["emotion"]): r["anonymous"] for r in review.read(root / "organizer/key.json")}
    scored = {(r["edition"], r["recording"], r["target"]): r["id"] for r in scores}
    clocks, cues, counts = {}, defaultdict(list), defaultdict(int)
    for edition in ("published", "candidate"):
        for source, _, clock, curves in prior.recordings(root, edition, scored, key, face):
            if source in clocks and clocks[source] != clock:
                raise ValueError("Paired source clocks differ")
            clocks[source] = clock
            counts[edition] += sum(len(v) for v in curves.values())
            for emotion, curve in curves.items():
                for cue in ("eyeSquint", "browDown", "browInnerUp", "mouthFrown", "mouthSmile"):
                    ix = groups[cue]
                    cues[edition, emotion, cue].append([curve[:, ix].mean(), (curve[:, ix] - curves["neutral"][:, ix]).mean()])
    if len(clocks) != 12 or len(set(counts.values())) != 1 or sum(counts.values()) != rec["verified_frames"]:
        raise ValueError("Paired camera frame counts differ")
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    audio = defaultdict(set)
    for row in scores:
        pcm = subprocess.check_output([ff, "-v", "error", "-i", str(root / "blind-movies" / (row["id"] + ".mp4")),
                                       "-map", "0:a:0", "-vn", "-ar", "16000", "-ac", "1", "-f", "s16le", "-"])
        if len(pcm) < 16000 or len(pcm) % 2:
            raise ValueError("Incomplete decoded speech")
        audio[row["recording"]].add(hashlib.sha256(pcm).hexdigest())
    if not all(len(group) == 1 for group in audio.values()) or len(set.union(*audio.values())) != 12:
        raise ValueError("The 14 conditions per recording do not share the same audio")
    metrics = {edition: {label: {cue: np.mean(cues[edition, label, cue], axis=0).tolist()
                 for cue in ("eyeSquint", "browDown", "browInnerUp", "mouthFrown", "mouthSmile")} for label in review.LABELS}
               for edition in ("published", "candidate")}
    review.write(root / "ballots/camera-controls.json", dict(frames=dict(counts), matched_recordings=len(audio),
                 paired_pcm=True, columns=["absolute_mean", "signed_from_same_audio_neutral"], emotions=metrics))
    print("Verified playback clocks, final camera controls and identical decoded PCM for all 168 movies", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    main(parser.parse_args().review.resolve())
