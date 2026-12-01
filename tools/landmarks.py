"""Measure the supplied portrait in its original pixel coordinate system."""
import argparse
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image
from mediapipe.tasks.python import BaseOptions, vision


def detector(path, video=False, *, num_faces=1):
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_faces=num_faces, output_face_blendshapes=True,
        output_facial_transformation_matrixes=True))


def measure(image_path, task_path):
    pixels = np.asarray(Image.open(image_path).convert("RGB")).copy()
    with detector(task_path) as model:
        result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
    if len(result.face_landmarks) != 1:
        raise ValueError("Expected one visible face in the portrait.")
    return {"width": pixels.shape[1], "height": pixels.shape[0],
            "landmarks": [[p.x,p.y,p.z] for p in result.face_landmarks[0]],
            "faceMatrix": result.facial_transformation_matrixes[0].tolist()}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=root/"reference/model.png")
    parser.add_argument("--task", type=Path, default=root/".cache/face_landmarker.task")
    args = parser.parse_args()
    report = measure(args.image, args.task)
    (root/".cache/portrait-landmarks.json").write_text(json.dumps(report), encoding="utf8")
    print(f"{len(report['landmarks'])} landmarks at {report['width']} x {report['height']}")
