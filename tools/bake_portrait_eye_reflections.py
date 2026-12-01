"""Bake the portrait host's corneal reflection environment in linear RGB."""
import argparse
from pathlib import Path

import cv2
import numpy as np


STAGING = Path(__file__).resolve().parents[1] / "ue5/ActorStudioUE/Staging"
SOURCE = STAGING / "StudioRoom/HDRI/brown_photostudio_02_2k.hdr"
OUTPUT = STAGING / "PortraitEyes/T_StudioPortraitReflections.hdr"


def projection(rays, azimuth, elevation):
    yaw, pitch = np.deg2rad([azimuth, elevation])
    normal = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    right = np.array([-np.sin(yaw), np.cos(yaw), 0])
    return rays @ normal, rays @ right, rays @ np.cross(normal, right)


def bounce(rays, azimuth, elevation, width, height, power, color):
    front, across, up = projection(rays, azimuth, elevation)
    x = np.rad2deg(np.arctan2(across, front)) / width
    y = np.rad2deg(np.arctan2(up, front)) / height
    falloff = np.exp(-.5 * (x*x + y*y)) * (front > 0)
    return (falloff[:, :, None] * power * np.array(color)).astype(np.float32)


def strip_light(rays, azimuth, elevation, width, height, power, color, seam):
    front, across, up = projection(rays, azimuth, elevation)
    x = across / np.maximum(.2, front) / np.tan(np.deg2rad(width * .5))
    y = up / np.maximum(.2, front) / np.tan(np.deg2rad(height * .5))
    edge = (abs(x)**6 + abs(y)**6)**(1/6)
    mask = np.clip((1.05 - edge) / .10, 0, 1)
    mask = mask * mask * (3 - 2 * mask)
    mask *= np.clip(1 - .13 * (x*x + y*y) / 2, .65, 1)
    mask *= 1 - seam * np.exp(-((x + .10)/.075)**2)
    mask *= front > 0
    return (mask[:, :, None] * np.array(color) * power).astype(np.float32)


def bake(source, output):
    room = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if room is None or room.dtype != np.float32 or room.ndim != 3 or room.shape[2] != 3:
        raise ValueError(f"Expected a linear RGB environment at {source}")
    room = room[:, :, ::-1].copy()
    height, width = room.shape[:2]
    row, col = np.mgrid[:height, :width]
    lon = 2*np.pi*((col + .5)/width - .5)
    colat = np.pi*((row + .5)/height)
    # Unreal's long-latitude import maps the panorama center toward -Y.
    rays = np.stack((np.sin(lon)*np.sin(colat), -np.cos(lon)*np.sin(colat), np.cos(colat)), axis=2).astype(np.float32)
    light = room*.09 + bounce(rays, 0, -6, 25, 18, 1.47, (.39, .60, 1))
    light += bounce(rays, -4, -41, 31, 13, 1.05, (.96, .89, .91))
    light += strip_light(rays, -32, 22, 23, 5.7, 35, (.88, .95, 1), .18)
    light += strip_light(rays, 25, 20, 23, 6.1, 39, (.88, .94, 1), .16)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.ascontiguousarray(light[:, :, ::-1])):
        raise OSError(f"Could not write {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    bake(args.source, args.output)
