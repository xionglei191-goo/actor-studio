"""Measure filmed Mandarin lip contact and release from two aligned studio camera runs."""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from tools.landmarks import detector


INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
CHANNELS = (
    "central_gap",
    "bright_inner_area",
    "upper_vermilion",
    "lower_vermilion",
    "outer_width",
    "inner_width",
    "left_gaze",
    "right_gaze",
    "left_eye_aperture",
    "right_eye_aperture",
    "brow_height",
    "cheek_height",
)


def face_measurements(image, tracker):
    h, w = image.shape[:2]
    rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    faces = tracker.detect(rgb).face_landmarks
    if len(faces) != 1:
        return np.full(len(CHANNELS), np.nan)
    points = np.array([(p.x * w, p.y * h) for p in faces[0]])
    eyes = points[[362, 263]].mean(axis=0) - points[[33, 133]].mean(axis=0)
    distance = np.linalg.norm(eyes)
    if distance < 15:
        return np.full(len(CHANNELS), np.nan)
    x = points @ (eyes / distance) / distance
    y = points @ np.array([-eyes[1], eyes[0]]) / distance**2
    poly = np.rint(points[INNER]).astype(np.int32)
    l, t, bw, bh = cv2.boundingRect(poly)
    right, bottom = min(w, l + bw), min(h, t + bh)
    l, t = max(0, l), max(0, t)
    bright = 0.0
    if l < right and t < bottom:
        crop = image[t:bottom, l:right]
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(mask, [(poly - [l, t]).astype(np.int32)], 255)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        light = (hsv[:, :, 1] < 93) & (hsv[:, :, 2] > 110) & (mask > 0)
        _, _, stats, _ = cv2.connectedComponentsWithStats(light.astype("uint8"), connectivity=8)
        # A bright area can include a reflection. This is an optical proxy for exposed teeth.
        bright = (
            sum(area for area in stats[1:, cv2.CC_STAT_AREA] if area > max(2, distance**2 * 0.00012))
            / distance**2
        )
    w1, w2 = max(0.05, x[133] - x[33]), max(0.05, x[263] - x[362])
    return np.array(
        [
            y[14] - y[13],
            bright,
            y[13] - y[0],
            y[17] - y[14],
            x[291] - x[61],
            x[308] - x[78],
            (x[468] - 0.5 * (x[33] + x[133])) / w1,
            (x[473] - 0.5 * (x[362] + x[263])) / w2,
            (y[145] - y[159]) / w1,
            (y[374] - y[386]) / w2,
            0.5 * (y[159] + y[386] - y[105] - y[334]),
            y[2] - 0.5 * (y[117] + y[346]),
        ]
    )


def read_track(file):
    with np.load(file, allow_pickle=False) as data:
        return {int(t): v for t, v in zip(data["j"], data["face"])}


def lip_contact_with_bright_area(case, human, actor, source_ids, *, area_limit=0.003):
    """Require a small central gap and a small connected bright region inside the lips."""
    events = []
    for event in case["events"]:
        window = range(event["start"], event["last"] + 1)
        valid = [
            j
            for j in window
            if j in human
            and j in actor
            and np.isfinite(actor[j][:2]).all()
            and np.isfinite(human[j][:2]).all()
            and human[j][0] < 0.025
            and human[j][1] < 0.003
        ]
        if not valid:
            continue
        surface = np.array([actor[j][:2] for j in valid])
        following = [
            j
            for j in range(event["release"], min(case["n"], event["release"] + 7))
            if j in human and j in actor and np.isfinite(actor[j][:2]).all() and human[j][0] > 0.075
        ]
        events.append(
            dict(
                start=event["start"],
                frames=len(valid),
                source_pictures=len({source_ids[j] for j in valid}),
                tight=int(((surface[:, 0] < 0.025) & (surface[:, 1] < area_limit)).sum()),
                clear_bright_band=int((surface[:, 1] >= 0.006).sum()),
                following_open=len(following),
                following_misclosed=sum(
                    int(actor[j][0] < 0.025 and actor[j][1] < area_limit) for j in following
                ),
            )
        )
    return events


def visible_lip_thinning(case, human, actor, *, minimum_change=0.006):
    """Compare each lip's visible height during closure and the subsequent open vowel."""

    def visible(j):
        return j in human and j in actor and np.isfinite(human[j][:4]).all() and np.isfinite(actor[j][:4]).all()

    out = []
    for event in case["events"]:
        closed = [
            j
            for j in range(event["start"], event["last"] + 1)
            if visible(j) and human[j][0] < 0.025 and human[j][1] < 0.003
        ]
        opened = [
            j
            for j in range(event["release"], min(case["n"], event["release"] + 7))
            if visible(j) and human[j][0] > 0.075
        ]
        if not closed or not opened:
            continue

        def change(track):
            return np.median([track[j][2:4] for j in opened], axis=0) - np.median(
                [track[j][2:4] for j in closed], axis=0
            )

        ref, seen = change(human), change(actor)
        out.append(
            dict(
                start=event["start"],
                phoneme=event["phoneme"],
                human=ref.tolist(),
                actor=seen.tolist(),
                informative=(np.abs(ref) > minimum_change).tolist(),
            )
        )
    return out


def measure_events(case, human, actor, source_ids):
    events, negatives = [], []
    for e in case["events"]:
        start, last, release = e["start"], e["last"], e["release"]
        close = [
            j
            for j in range(start, last + 1)
            if j in human
            and j in actor
            and np.isfinite(human[j]).all()
            and np.isfinite(actor[j]).all()
            and human[j][0] < 0.04
        ]
        if not close:
            continue
        domain = [
            j
            for j in range(max(0, start - 5), min(case["n"], release + 10))
            if j in actor and np.isfinite(actor[j]).all()
        ]
        candidates = [j for j in domain if start - 2 <= j <= last + 1 and actor[j][0] < 0.04]
        delay = None
        if candidates:
            middle = min(candidates, key=lambda j: abs(j - (start + last) / 2))
            opened = next((j for j in domain if j > middle and actor[j][0] > 0.065), None)
            if opened is not None:
                delay = opened - release
        h, a = np.array([human[j] for j in close]), np.array([actor[j] for j in close])
        following = [
            j
            for j in range(release, min(case["n"], release + 7))
            if j in human and j in actor and np.isfinite(human[j][0] + actor[j][0]) and human[j][0] > 0.075
        ]
        events.append(
            dict(
                id=case["id"],
                speaker=case["speaker"],
                word=e["word"],
                phoneme=e["phoneme"],
                start=start,
                last=last,
                release=release,
                frames=len(close),
                indices=close,
                distinct_source_frames=len({source_ids[j] for j in close}),
                contact_frames=int((a[:, 0] < 0.04).sum()),
                mean_human_gap=float(h[:, 0].mean()),
                mean_actor_gap=float(a[:, 0].mean()),
                contact_gap_mae=float(abs(a[:, 0] - h[:, 0]).mean()),
                mean_actor_bright=float(a[:, 1].mean()),
                mean_human_bright=float(h[:, 1].mean()),
                peak_bright=float(a[:, 1].max()),
                release_error_frames=delay,
                following_open_frames=len(following),
                following_misclosed=sum(int(actor[j][0] < 0.04) for j in following),
                visible_surface_mae=np.mean(abs(a[:, 2:4] - h[:, 2:4]), axis=0).round(5).tolist(),
            )
        )
    for j in case["other"]:
        if (
            j in human
            and j in actor
            and np.isfinite(human[j]).all()
            and np.isfinite(actor[j]).all()
            and human[j][0] > 0.075
        ):
            negatives.append([j, float(human[j][0]), float(actor[j][0])])
    return events, negatives


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "index", type=Path, help="List of cases with frame numbers, image labels and reference events"
    )
    parser.add_argument("rendered", type=Path, help="UE camera folder with label.png images")
    parser.add_argument(
        "reference", type=Path, help="One tracked reference NPZ per recording, with j, face and source_frame"
    )
    parser.add_argument("landmarker", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.index.read_text(encoding="utf8"))
    out = []
    with detector(args.landmarker) as tracker:
        for case in cases:
            labels = dict(case["names"])
            predicted = {}
            for j in case["images"]:
                path = args.rendered / (labels[j] + ".png")
                img = cv2.imread(str(path))
                if img is None:
                    raise FileNotFoundError(path)
                predicted[j] = face_measurements(img, tracker)
            ref = args.reference / (case["id"] + ".npz")
            reference = read_track(ref)
            with np.load(ref, allow_pickle=False) as data:
                ids = dict(zip(data["j"], data["source_frame"]))
            events, negatives = measure_events(case, reference, predicted, ids)
            contact = lip_contact_with_bright_area(case, reference, predicted, ids)
            out.append(
                dict(
                    id=case["id"],
                    speaker=case["speaker"],
                    part=case["part"],
                    events=events,
                    small_gap_and_dark_inner_mouth=contact,
                    visible_lip_thinning=visible_lip_thinning(case, reference, predicted),
                    other=negatives,
                )
            )
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
