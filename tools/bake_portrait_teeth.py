"""Bake the host's porcelain enamel with contact shading measured in its rest mesh."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def smooth(low, high, value):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def bake(inputs, distances, output):
    with Image.open(inputs / "base.tga") as image:
        base = np.asarray(image.convert("RGB"))
    height, width = base.shape[:2]
    with Image.open(inputs / "masks1.tga") as image:
        enamel = np.asarray(image.getchannel("R"), dtype=np.float32) / 255
    with Image.open(inputs / "masks2.tga") as image:
        outline = np.asarray(image.getchannel("B"), dtype=np.float32) / 255
    with Image.open(distances) as image:
        # The authoring map stores micrometres to the closest adjacent crown on the same arch.
        if image.size != (width, height) or image.mode not in ("I;16", "I;16L", "I"):
            raise ValueError("Expected a 16-bit contact-distance map aligned with the baked color")
        distance_mm = np.asarray(image, dtype=np.float32) / 1000

    enamel = cv2.resize(enamel, (width, height), interpolation=cv2.INTER_AREA)
    coverage = smooth(.04, .96, enamel)
    outline = cv2.resize(outline, (width, height), interpolation=cv2.INTER_LINEAR)
    boundary = cv2.GaussianBlur(outline, (0, 0), 1.2)
    dx = cv2.Sobel(boundary, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(boundary, cv2.CV_32F, 0, 1)
    xx = cv2.GaussianBlur(dx * dx, (0, 0), 3.)
    yy = cv2.GaussianBlur(dy * dy, (0, 0), 3.)
    vertical = smooth(.42, .84, xx / (xx + yy + .002))
    reach = max(2, round(width * .009))
    pad = np.pad(coverage, ((0, 0), (reach, reach)), mode="edge")
    neighboring_enamel = np.minimum(pad[:, :width], pad[:, 2 * reach:2 * reach + width])
    wall = smooth(.035, .72, boundary) * vertical * neighboring_enamel
    contact = np.exp(-.5 * (distance_mm / .75) ** 2)

    lab = cv2.cvtColor(base.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    light, red, yellow = cv2.split(lab)
    texture = light - cv2.GaussianBlur(light, (0, 0), 2.1)
    lab[..., 0] = np.clip(light + (96 - light) * .64 + .22 * texture - 15.5 * wall - 21 * contact, 0, 100)
    lab[..., 1] = red * .15 + .18
    lab[..., 2] = yellow * .13 + 1.05 - 1.1 * wall - .70 * contact
    enamel_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255
    result = np.rint(base + (enamel_rgb - base) * coverage[..., None]).clip(0, 255).astype(np.uint8)
    if not np.array_equal(result[coverage == 0], base[coverage == 0]):
        raise RuntimeError("Color changed outside the enamel mask")
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Base color and mask TGAs from studio_portrait_teeth.export_inputs")
    parser.add_argument("distances", type=Path, help="The host's EnamelContactDistance.png")
    parser.add_argument("output", type=Path, help="Output sRGB PNG")
    args = parser.parse_args()
    bake(args.inputs, args.distances, args.output)

