"""Measure paired visible brow, eye and mouth geometry after the silent ballot is locked."""

from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np

import round2_movie_review as review
from round2_visible import PROJECT, detector


NAMES = ("inner_brow_height", "eye_aperture", "outer_brow_height", "mouth_corner_drop")


def measure(frame, tracker):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
    if len(faces) != 1:
        return np.full(4, np.nan)
    p = np.array([(z.x*w, z.y*h) for z in faces[0]])
    left, right = p[[33,133]].mean(0), p[[362,263]].mean(0)
    axis = right - left
    d2 = axis @ axis
    if d2 < 225:
        return np.full(4, np.nan)
    # Scale by interocular distance and rotate the eye-corner axis to horizontal.
    y = (p - (left+right)/2) @ np.array([-axis[1], axis[0]]) / d2
    return np.array([-y[[107,336]].mean(), y[[145,374]].mean()-y[[159,386]].mean(),
                     -y[[70,300]].mean(), y[[61,291]].mean()-y[[13,14]].mean()])


def main(root):
    review.locked(root, "silent")
    src = review.read(root / "ballots/decoded.json")
    records = sorted({r["recording"] for r in src})
    label = {"neutral":"中性", "anger":"愤怒", "sadness":"悲伤"}
    ids = {(r["recording"], r["edition"], r["target"]): r["id"] for r in src}
    details = []
    with detector(PROJECT / ".cache/face_landmarker.task") as tracker:
        for voice in records:
            curves = {}
            lengths = set()
            for arm in ("published", "candidate"):
                for key, tag in label.items():
                    cap = cv2.VideoCapture(str(root / "blind-movies" / (ids[voice,arm,tag]+".mp4")))
                    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    lengths.add(length)
                    frames = []
                    for i in np.rint(np.linspace(0, length-1, 9)).astype(int):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                        ok, pixels = cap.read()
                        if not ok:
                            raise IOError("Cannot decode a paired camera frame")
                        frames.append(measure(pixels, tracker))
                    cap.release()
                    curves[arm,key] = np.stack(frames)
            paired = np.stack(list(curves.values()))
            mask = np.all(np.isfinite(paired), axis=(0,2))
            if len(lengths) != 1 or mask.sum() < 7:
                raise ValueError("Insufficient matched visible geometry")
            details.append(dict(recording=voice, matched_frames=int(mask.sum()), means={
                arm: {key: curves[arm,key][mask].mean(0).tolist() for key in label} for arm in ("published", "candidate")}))
    out = {}
    for arm in ("published","candidate"):
        absolute = {key: np.mean([row["means"][arm][key] for row in details],axis=0) for key in label}
        out[arm] = {key: dict(absolute=dict(zip(NAMES, val)), from_neutral=dict(zip(NAMES, val-absolute["neutral"])))
                    for key,val in absolute.items()}
    review.write(root / "ballots/visible-geometry.json", dict(cues=NAMES, units="fraction of interocular distance",
                 requested_frames=12*2*3*9, measured_paired_frames=6*sum(x["matched_frames"] for x in details),
                 sample="nine evenly spaced frames per movie, same timestamps across all six conditions per utterance",
                 scores=out, recordings=details))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
