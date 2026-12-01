"""Bake tongue-only color, roughness and relief onto the studio's assembled oral atlases."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def smooth(start, end, value):
    t = np.clip((value - start) / (end - start), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blur(values, radius):
    return cv2.GaussianBlur(values, (0, 0), radius)


def resize(values, size):
    return cv2.resize(values, size, interpolation=cv2.INTER_LINEAR)


def to_byte(values):
    return np.rint(values).clip(0, 255).astype(np.uint8)


def coordinates(field, size):
    # The UV island is padded inside the gap to its neighbours. Smooth the
    # quantized centimetre coordinates before differentiating the groove.
    mask = cv2.resize(field[..., 0], size, interpolation=cv2.INTER_NEAREST) > 0
    data = resize(field[..., 1:].astype(np.float32) / 255, size)
    data = blur(data, 2.4 * size[0] / 1024)
    x = data[..., 0] * 4.2 - 2.1
    y = 3.0 + data[..., 1] * 6.6
    dorsal = smooth(0.13, 0.78, 1 - 2 * data[..., 2])
    tip = smooth(7.48, 9.30, y)
    side = smooth(0.58, 1.63, np.abs(x))
    middle = dorsal * (1 - 0.78 * tip) * (1 - 0.80 * side)
    wet = np.clip(0.73 * side + 0.75 * tip, 0, 1)
    # The shallow median groove tapers before the contact surface of the tip.
    width = 0.135 + 0.035 * (1 - tip)
    groove = (
        np.exp(-0.5 * (x / width) ** 2)
        * dorsal
        * smooth(3.66, 5.18, y)
        * (1 - smooth(8.22, 9.05, y))
    )
    return mask, middle, wet, groove


def bake(source, coordinates_path, output):
    with Image.open(coordinates_path) as im:
        field = np.asarray(im.convert("RGBA"))

    def read(name):
        with Image.open(source / (name + ".tga")) as im:
            return np.asarray(im.convert("RGB"))

    base, packed, normal = (read(key) for key in ("base", "srm", "normal"))
    if packed.shape != normal.shape or packed.shape[1] != 2 * base.shape[1]:
        raise ValueError("Unexpected oral atlas dimensions")
    output.mkdir(parents=True, exist_ok=True)

    def write(name, original, edited, mask):
        result = original.copy()
        result[mask] = to_byte(edited[mask])
        Image.fromarray(result).save(output / (name + ".png"), optimize=True)

    color_size = (base.shape[1], base.shape[0])
    size = (packed.shape[1], packed.shape[0])
    mask, middle, wet, groove = coordinates(field, color_size)
    lab = cv2.cvtColor(base.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    luminance = lab[..., 0].copy()
    fine = luminance - blur(luminance, 1.3)
    mottling = np.clip(luminance - blur(luminance, 5.0), -4, 4)
    lab[..., 0] += (
        1.85 * middle + 0.55 * wet + 0.22 * fine + 0.12 * mottling - 0.72 * groove
    )
    lab[..., 1] += 2.75 + 1.95 * wet - 2.05 * middle
    lab[..., 2] -= 7.7 + 1.8 * middle + 0.35 * wet
    write("T_StudioTongue_BC", base, cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255, mask)

    mask, middle, wet, groove = coordinates(field, size)
    raw = normal.astype(np.float32) / 127.5 - 1
    # Use the host's papillae and diffuse variation to break up the saliva
    # reflection. More film gathers along the margins and the front surface.
    fine_normals = raw[..., :2] - blur(raw[..., :2], 1.8)
    relief = np.sqrt(np.sum(fine_normals**2, axis=2))
    papillae = np.clip((relief - blur(relief, 6.0)) / 0.17, -1.6, 1.6)
    flecks = np.clip(resize(mottling, size) / 3, -1, 1)
    srm = packed.astype(np.float32) / 255
    srm[..., 0] = np.clip(srm[..., 0] + 0.032 + 0.075 * wet - 0.012 * middle, 0, 1)
    srm[..., 1] = np.clip(
        srm[..., 1]
        + 0.077 * middle
        - 0.073 * wet
        + 0.026 * papillae
        + 0.016 * flecks
        - 0.018 * groove,
        0.19,
        0.53,
    )
    write("T_StudioTongue_SRM", packed, srm * 255, mask)
    # Height in texture-texel units. The LOD0 tongue island samples roughly
    # 170 texels/cm in the 2K normal map. Keep the tip and border normals.
    height = -0.046 * (170 * size[0] / 2048) * groove
    dy, dx = np.gradient(height)
    detail = raw.copy()
    detail[..., 0] -= dx * raw[..., 2]
    detail[..., 1] += dy * raw[..., 2]
    detail /= np.maximum(np.linalg.norm(detail, axis=2, keepdims=True), 1e-6)
    write(
        "T_StudioTongue_N",
        normal,
        (detail * 0.5 + 0.5) * 255,
        mask & (np.abs(dx) + np.abs(dy) > 0.004),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Original oral color, SRM and normal TGAs"
    )
    parser.add_argument(
        "coordinates",
        type=Path,
        help="Host LOD0 tongue island and anatomical coordinates",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bake(args.source, args.coordinates, args.output)
