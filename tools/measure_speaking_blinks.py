"""Measure visible bilateral blinks on a single-speaker video with lid landmarks and blendshape scores."""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import find_peaks, peak_widths

from tools.landmarks import detector


# Outer/inner canthi and three opposing upper/lower lid pairs for each eye.
EYE_RIMS = (
    ((33, 133), ((160, 144), (159, 145), (158, 153))),
    ((362, 263), ((385, 380), (386, 374), (387, 373))),
)


def lid_gaps(landmarks, width, height):
    points = np.array([(p.x * width, p.y * height) for p in landmarks])
    gaps = []
    for (outer, inner), opposing in EYE_RIMS:
        axis = points[inner] - points[outer]
        normal = np.array([-axis[1], axis[0]])
        gaps.append(np.mean([abs((points[top] - points[bottom]) @ normal)
                             for top, bottom in opposing]) / max(axis @ axis, 1e-9))
    return gaps


def bilateral_events(closure, fps=30, minimum=.45, margin=.20):
    """A blink has a visible closing and reopening of both eyes, away from the cut."""
    level = closure.mean(axis=1)
    peaks, props = find_peaks(level, height=minimum, prominence=.30, distance=max(1, round(.22 * fps)))
    if not len(peaks):
        return []
    prominence = (props["prominences"], props["left_bases"], props["right_bases"])
    _, _, starts, ends = peak_widths(level, peaks, .5, prominence_data=prominence)
    events = []
    for k, start, end in zip(peaks, starts, ends):
        if k < round(margin * fps) or k >= len(level) - round(margin * fps):
            continue
        before = level[max(0, k - round(.26 * fps)):k]
        after = level[k + 1:k + 1 + round(.40 * fps)]
        width = (end - start) / fps
        if (not len(before) or not len(after) or closure[k].min() < minimum - .15
                or level[k] - max(before.min(), after.min()) < .25 or not .034 <= width <= .45):
            continue
        events.append(dict(peak_s=float(k / fps), half_close_s=float(start / fps),
                           half_reopen_s=float(end / fps), width_s=float(width), peak_closure=float(level[k])))
    return events


def measure(video: Path, task: Path):
    capture = cv2.VideoCapture(str(video))
    times, gaps, coefficients = [], [], []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video timing from {video}")
        with detector(task, video=True) as model:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                t = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if times and round(t * 1000) <= round(times[-1] * 1000):
                    raise ValueError(f"Non-increasing presentation time at frame {len(times)}")
                times.append(t)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = model.detect_for_video(image, round(t * 1000))
                if not result.face_landmarks or not result.face_blendshapes:
                    gaps.append([np.nan, np.nan])
                    coefficients.append([np.nan, np.nan])
                    continue
                gaps.append(lid_gaps(result.face_landmarks[0], frame.shape[1], frame.shape[0]))
                scores = {s.category_name: s.score for s in result.face_blendshapes[0]}
                coefficients.append([scores["eyeBlinkLeft"], scores["eyeBlinkRight"]])
    finally:
        capture.release()
    if not times:
        raise ValueError(f"No decoded frames in {video}")
    valid = np.isfinite(np.asarray(gaps)).all(axis=1)
    if valid.mean() < .98:
        raise ValueError(f"Face tracked in only {valid.mean():.1%} of frames")
    # Timestamps returned by this tool are relative to the first decoded frame.
    seconds = np.array(times) - times[0]
    grid = np.arange(round((seconds[-1] + 1 / fps) * 30)) / 30

    def resample(values):
        return np.column_stack([np.interp(grid, seconds[valid], side[valid]) for side in np.asarray(values).T])

    gap = resample(gaps)
    closure = np.clip(1 - gap / np.maximum(.03, np.quantile(gap, .85, axis=0)), 0, 1)
    tracked = resample(coefficients)
    return dict(video=video.name, fps=float(fps), frames=len(times), coverage=float(valid.mean()),
                measurement_fps=30, geometric_aperture=bilateral_events(closure),
                tracked_blink=bilateral_events(tracked))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--task", type=Path, default=root / ".cache/face_landmarker.task")
    args = parser.parse_args()
    print(json.dumps(measure(args.video, args.task), ensure_ascii=False, indent=2))
