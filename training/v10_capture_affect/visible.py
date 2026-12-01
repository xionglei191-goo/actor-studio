"""Measure the photographed lip surface separately from the rig's contact flag."""

from pathlib import Path

import cv2
import numpy as np

from tools.check_mandarin_visible_contacts import CHANNELS, face_measurements
from tools.landmarks import detector
from training.v10_capture_affect.data import CACHE, REPORT, ROOT, read, write


def check():
    data = read(REPORT / "replay.json")
    native = Path((CACHE / "review/last-render.txt").read_text(encoding="utf8"))
    records = {r["id"]: r for r in data["phone_sources"]}
    results = []
    with detector(ROOT / ".cache/face_landmarker.task") as tracker:
        for clip in data["clips"]:
            if clip["kind"] != "speech":
                continue
            row = records[clip["source"]]
            curve = []
            for i in range(clip["frames"]):
                path = native / f"front-{clip['key']}-{i:04d}.png"
                curve.append(face_measurements(cv2.imread(str(path)), tracker))
            values = np.stack(curve)
            if not np.isfinite(values).all():
                raise ValueError("Could not locate landmarks in " + clip["key"])
            a, b = row["window"]
            times = clip["start"] + np.arange(len(values)) / 30
            window = (times >= a) & (times < b)
            after = np.flatnonzero((times >= b) & (values[:, 0] > 0.065))
            results.append(
                dict(
                    source=row["id"],
                    edition=clip["edition"],
                    frames=int(window.sum()),
                    mean_visible_gap=float(values[window, 0].mean()),
                    mean_bright_inner=float(values[window, 1].mean()),
                    first_open_after_end_ms=float((times[after[0]] - b) * 1000) if len(after) else None,
                    times=times.tolist(),
                    optical_channels=list(CHANNELS[:2]),
                    trace=values[:, :2].tolist(),
                )
            )
    write(
        REPORT / "visible-speech.json",
        dict(results=results, scale="gap / eye distance; bright area / squared eye distance"),
    )
    print(
        [
            (r["source"], r["edition"], round(r["mean_bright_inner"], 5), r["first_open_after_end_ms"])
            for r in results
        ]
    )


if __name__ == "__main__":
    check()
