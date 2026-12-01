"""Generate sparse conjunctival vessels for the studio host's two scleral atlases."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


PORTRAIT_STRENGTH = .95


def vessel_coverage(size, seed):
    width, height = size
    rng = np.random.default_rng(seed)
    core = np.zeros((height, width), np.float32)
    halo = np.zeros_like(core)
    globe_radius, limbus = 12., 5.8

    def deposit(mask, angle, radial, sigma_mm, opacity):
        radius = limbus + radial * (globe_radius - limbus)
        x = (angle / math.tau) * width - .5
        y = radial * height - .5
        sx = sigma_mm * width / (math.tau * radius)
        sy = sigma_mm * height * math.sqrt(max(.015, 1. - (radius / globe_radius) ** 2)) / (globe_radius - limbus)
        ix = np.arange(math.floor(x - 3 * sx), math.ceil(x + 3 * sx) + 1)
        iy = np.arange(max(0, math.floor(y - 3 * sy)), min(height, math.ceil(y + 3 * sy) + 1))
        d2 = ((ix[None, :] - x) / sx) ** 2 + ((iy[:, None] - y) / sy) ** 2
        at = np.ix_(iy, ix % width)
        mask[at] = np.maximum(mask[at], opacity * np.exp(-.5 * d2))

    def trace(angle, radial, thickness, opacity):
        times = np.linspace(0., 1., len(radial))
        for t, a, r in zip(times, angle, radial):
            # Both ends taper. The distal end also loses optical contrast.
            taper = (1. - .56 * t) * min(1., .45 + 14. * t, (1. - t) * 10.)
            depth = opacity * (1. - .36 * t) * min(1., (1. - t) * 12., .35 + 10. * t)
            if taper <= .025:
                continue
            sigma = max(.020, thickness * taper)
            deposit(core, a, r, sigma, depth)
            deposit(halo, a, r, sigma * 2.4, depth)

    segments = 190
    t = np.linspace(0., 1., segments)
    # Only the two exposed canthal sectors. Each eye gets its own roots and forks.
    for angle0, offsets in ((0., (-.235, .006, .265)), (math.pi, (-.205, .080))):
        for i, offset in enumerate(offsets):
            root = angle0 + offset + rng.uniform(-.043, .043)
            start = rng.uniform(.83, .985)
            end = rng.uniform(.16, .35)
            bend = rng.uniform(-.145, .145)
            phase = rng.uniform(0., math.tau)
            amplitude = rng.uniform(.016, .038)
            radial = start + (end - start) * t
            angle = root + bend * t + amplitude * (np.sin(6.2*t + phase) - math.sin(phase))
            angle += .010 * (np.sin(15.1*t + phase) - math.sin(phase))
            thickness = rng.uniform(.063, .092)
            opacity = rng.uniform(.68, .93)
            trace(angle, radial, thickness, opacity)
            for branch in range(1 + (i == 1)):
                joint = int(rng.uniform(.30, .46) * segments) + branch * 24
                fraction = rng.uniform(.47, .78)
                rt = np.linspace(0., 1., int(segments * .57))
                travel = (radial[joint] - end) * fraction
                radial_branch = radial[joint] - travel * rt
                drift = (1. if (i + branch) % 2 == 0 else -1.) * rng.uniform(.085, .185)
                tangent = (angle[joint+1] - angle[joint-1]) / (radial[joint+1] - radial[joint-1])
                angle_branch = angle[joint] - tangent * travel * rt * np.exp(-3.*rt)
                angle_branch += drift * rt ** 1.35 + .011 * np.sin(9.*rt) * rt
                trace(angle_branch, radial_branch, thickness * .62, opacity * .70)
    coverage = .76 * core + .24 * halo
    return coverage


def add_capillaries(base, seed, strength=PORTRAIT_STRENGTH):
    coverage = vessel_coverage(base.size, seed)
    original = np.array(base.convert("RGBA"))
    rgb = original[:, :, :3].astype(np.float32)
    # Selective attenuation gives the vessels a muted rose tint beneath the tear film.
    attenuation = np.array([.010, .195, .155], dtype=np.float32)
    rgb *= np.exp(-strength * coverage[:, :, None] * attenuation)
    original[:, :, :3] = np.rint(rgb).astype(np.uint8)
    return Image.fromarray(original), coverage


def build(base_file, output, strength=PORTRAIT_STRENGTH):
    base = Image.open(base_file).convert("RGBA")
    output.mkdir(parents=True, exist_ok=True)
    for side, seed in (("Left", 73691), ("Right", 19867)):
        texture, _ = add_capillaries(base, seed, strength)
        texture.save(output / ("T_StudioSclera_" + side + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.base, args.output)

