"""Measure the decoded mouth/voice clock on both sides of the transfer, keeping ratings blind."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from h3.affect_replay import IMPORT, ROOT, WORK, read, roster, write
from tools.landmarks import detector
from tools.measure_audiovisual_offset import ClockExpert, offset_curve, read_audio, reference_delay, video_tiles


def measure(phase, clock_dir):
    sys.path.insert(0, str(clock_dir / "deps"))
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    expert = ClockExpert(clock_dir)
    dest = WORK / "clock" / phase
    dest.mkdir(parents=True, exist_ok=True)
    # Keep the original sound for both evaluations. The scoring outputs contain only phase-specific review IDs.
    with detector(ROOT / ".cache/face_landmarker.task") as tracker:
        for take in sorted(roster(), key=lambda x: x[phase + "_code"]):
            code = take[phase + "_code"]
            output = dest / (code + ".json")
            if output.is_file():
                continue
            movie = WORK / "blind" / phase / (code + ".mp4")
            wav = IMPORT / "records" / take["id"] / "audio.wav"
            try:
                result = offset_curve(*expert.features(video_tiles(movie, tracker), read_audio(wav)))
                result["reliable_delay_s"] = reference_delay(result)
            except ValueError as exc:
                result = {"reliable_delay_s": None, "error": str(exc)}
            write(output, result)
    results = [read(p) for p in sorted(dest.glob("*.json"))]
    if len(results) != 24:
        raise ValueError("Missing native paired clock measurements")
    reliable = [r["reliable_delay_s"] for r in results if r["reliable_delay_s"] is not None]
    summary = dict(total=len(results), reliable=len(reliable),
                   median_absolute_delay_ms=float(1000 * np.median(np.abs(reliable))) if reliable else None,
                   within_80ms=sum(abs(d) <= .080001 for d in reliable))
    write(WORK / "clock" / (phase + "-summary.json"), summary)
    print(phase, summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("source", "ue"))
    cli.add_argument("--clock-dir", type=Path,
                     default=Path("F:/colab/emotiontalk-full-20261129/round2/clock-reference"))
    args = cli.parse_args()
    measure(args.phase, args.clock_dir)
