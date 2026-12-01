"""Comb the lifted crest and the returning lock on the parted side of the studio groom."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comb_studio_front_wave import fit_skin
from dress_studio_crown import Scalp, read_editable_scene, save_editable_scene
from dress_studio_forelock import COLUMNS, PHOTO_EDGE, Forehead, portrait
from dress_studio_shoulder_curls import in_portrait
from finish_studio_loose_locks import (
    curved_trace,
    projected_depth,
    sample_depth,
    section,
)
from fit_studio_lob import stations
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry

PARENT = "StudioEarSweep65"
COLUMNS_AT = [874, 895, 918, 940, 965, 990, 1025, 1050, 1080, 1110, 1140, 1166]
# Cross sections run from the raised crest down to the hair returning under it.
# Ordinates were traced on the studio's registered frontal reference.
COURSES = [
    (80, 20, [112, 92, 76, 66, 68, 73, 80, 92, 106, 123, 147, 174]),
    (104, 14, [143, 121, 106, 96, 92, 93, 104, 111, 124, 143, 166, 196]),
    (135, 16, [207, 183, 159, 143, 133, 129, 135, 142, 157, 179, 206, 237]),
    (152, 13, [223, 207, 185, 171, 159, 149, 152, 160, 172, 194, 222, 250]),
    (183, 24, [238, 227, 211, 197, 181, 174, 183, 191, 206, 228, 253, 276]),
]
DETAIL_COLUMNS = [945, 960, 976, 991, 1008, 1022, 1036, 1050, 1064, 1078, 1092, 1110]
DETAIL_LOCKS = [
    (1012, 4.7, [157, 135, 122, 120, 120, 114, 111, 112, 118, 128, 140, 156]),
    (1022, 5.5, [176, 153, 137, 131, 133, 136, 135, 137, 140, 145, 157, 178]),
    (1030, 4.3, [190, 174, 158, 149, 150, 151, 157, 159, 160, 166, 184, 203]),
]


def support(points):
    grid, left, top = projected_depth(points, (857, 24, 1189, 284))
    cells = np.arange(-7, 8)
    kernel = np.exp(-0.5 * (cells / 2.75) ** 2)
    filled = np.nan_to_num(grid)
    valid = np.isfinite(grid).astype(float)
    for axis in (0, 1):
        filled = np.apply_along_axis(
            lambda a: np.convolve(a, kernel, mode="same"), axis, filled
        )
        valid = np.apply_along_axis(
            lambda a: np.convolve(a, kernel, mode="same"), axis, valid
        )
    return np.where(valid > 0.65, filled / np.maximum(valid, 1.0e-7), np.nan), left, top


def comb(rows, rest, strength, relief, feather, weave):
    start, end, owner, arc, length, _ = stations(rows, rest)
    u, v, _ = portrait(*rest[:, :3].T)
    subset = (
        (rest[:, 2] > 162)
        & (u > 848)
        & (u < 1197)
        & (v > 17)
        & (v < 292)
        & (rows[owner, 2] == 0)
    )
    surface = support(rest[subset, :3])
    hairs, q, depth, outer = section(rest, owner, u, v, 1025, (45, 218))
    lookup = np.full(len(rows), -1, np.int32)
    lookup[hairs] = np.arange(len(hairs))
    ids = np.flatnonzero(
        (lookup[owner] >= 0)
        & (rest[:, 2] > 162.15)
        & (u > 876)
        & (u < 1165)
        & (v > 37)
        & (v < 264)
    )
    x, y, shaft = u[ids], v[ids], owner[ids]
    r = lookup[shaft]
    root = rest[start[shaft]]
    measured = sample_depth(surface, x, y)
    residual = rest[ids, 1] - measured
    local = np.isfinite(residual)
    # The silhouette and roots stay fixed. Include subsurface members so a
    # neighbouring shaft cannot poke through a dressed surface in profile.
    envelope = (
        smooth(879, 940, x)
        * (1 - smooth(1114, 1165, x))
        * smooth(38, 61, y)
        * (
            1
            - smooth(
                np.interp(x, COLUMNS, PHOTO_EDGE) - 30,
                np.interp(x, COLUMNS, PHOTO_EDGE) - 12,
                y,
            )
        )
        * smooth(162.15, 163.4, rest[ids, 2])
        * smooth(0.12, 1.24, arc[ids])
        * smooth(0.18, 1.28, length[shaft] - arc[ids])
        * smooth(-3.25, -0.62, np.where(local, residual, -10))
        * smooth(-3.5, -0.70, depth[r] - outer[r])
    )
    centers = np.array([item[0] for item in COURSES])
    widths = np.array([item[1] for item in COURSES])
    section_root = rest[start[hairs]]
    family = (
        0.72 * section_root[:, 1] + 0.45 * section_root[:, 0] + 0.47 * depth + 0.12 * q
    )
    cross_section = q + feather * (
        4.8 * np.sin(family) + 2.9 * np.sin(0.68 * family + 1.9)
    )
    assignment = (abs(cross_section[:, None] - centers) / widths).argmin(axis=1)
    out = rest.copy()
    counts = []
    for index, (centre, width, trace) in enumerate(COURSES):
        j = np.flatnonzero((assignment[r] == index) & (envelope > 0.00001))
        ref = r[j]
        spread = q[ref] - centre
        section_offset = cross_section[ref] - centre
        bank = 1 - smooth(0.76, 1.43, abs(section_offset) / width)
        # Keep nearby root families coherent, while varying their spacing,
        # curvature and roll gradually over the length of each physical shaft.
        unit = (x[j] - 1025) / 31
        phase = (
            0.59 * root[j, 1] + 0.39 * root[j, 0] + 0.34 * depth[ref] + 0.133 * spread
        )
        fan = np.sin(phase + 0.49 * unit + 0.25 * np.sin(0.76 * unit - 1.2 * phase))
        shoulder = np.sin(0.83 * phase - 0.57 * unit)
        desired_y = (
            curved_trace(x[j], COLUMNS_AT, trace)
            + spread * (0.86 + 0.16 * np.cos(0.68 * unit + 0.41 * index))
            + 2.7 * fan
            + 1.75 * shoulder
        )
        desired_y += feather * (3.3 * fan + 2.0 * np.sin(0.7 * phase - 0.91 * unit))
        blend = np.clip(strength * envelope[j] * bank, 0, 0.98)
        if weave:
            # Adjacent small locks leave the crest at different stations. Keep
            # the close neighbours together as they descend into the dark fold.
            family = 0.43 * q[ref] + 0.76 * depth[ref] + 0.21 * root[j, 0]
            crossing = np.sin(
                family + 0.64 * unit + 0.48 * np.sin(0.42 * unit + 0.38 * family)
            )
            split = (0.5 + 0.5 * crossing) ** 1.5
            blend *= 1 - weave * (0.10 + 0.69 * split)
            desired_y += weave * (
                4.6 * np.sin(0.81 * family - 0.76 * unit) + 3.6 * crossing
            )
        row = y[j] + blend * np.clip(desired_y - y[j], -49, 49)
        base = sample_depth(surface, x[j], row)
        base = np.where(np.isfinite(base), base, measured[j])
        turn = np.exp(-0.5 * (unit / 2.1) ** 2)
        # The lower lock rolls towards the camera, then back as it descends.
        # The hair behind it returns in the opposite direction.
        roll = (
            0.32 + 0.17 * unit,
            -0.15 - 0.065 * unit,
            1.06 - 0.40 * unit,
            0.47 - 0.51 * unit,
            -1.04 + 0.62 * unit,
        )[index] * turn
        roll += (0.19 + 0.09 * np.sin(0.43 * unit)) * fan + 0.15 * shoulder
        if weave:
            roll += weave * (
                0.37 * crossing + 0.16 * np.sin(0.54 * family - 1.13 * unit)
            )
        convex = np.exp(-0.9 * (section_offset / width) ** 2)
        if index < 2:
            crest = (x[j] - (938 if index == 0 else 964) - 7.5 * np.sin(phase)) / 28
            roll += feather * (0.48 * np.exp(-0.5 * crest**2) + 0.19 * fan)
        elif index < 4:
            roll += feather * ((0.95 * convex - 0.44 - 0.22 * unit) * turn + 0.26 * fan)
            # A few outer fibres travel over the lip into the next lock.
            roll -= (
                feather * 0.47 * smooth(0.35, 0.95, fan) * smooth(0.3, 1.45, abs(unit))
            )
        else:
            roll += feather * (-0.44 + 0.33 * unit) * turn
        rank = np.clip(depth[ref] - outer[ref], -2.5, 0.5)
        layer = 0.60 * rank + 0.22 * residual[j]
        target = base + layer + relief * roll
        depth_shift = blend * np.clip(target - rest[ids[j], 1], -2.25, 2.15)
        out[ids[j], :3] = in_portrait(x[j], row, rest[ids[j], 1] + depth_shift)
        counts.append(
            int(len(np.unique(shaft[j][(blend > 0.23) & (rows[shaft[j], 2] == 0)])))
        )
    out[start], out[end] = rest[start], rest[end]
    return out, counts


def comb_glancing_locks(rows, work, amount):
    roots, ends, owner, arc, length, _ = stations(rows, work)
    u, v, _ = portrait(*work[:, :3].T)
    inside = (u > 871) & (u < 1179) & (v > 32) & (v < 268) & (rows[owner, 2] == 0)
    surface = support(work[inside, :3])
    camera = np.array([0.0, 231.5, 155.75])
    # A natural glancing reflection persists where the tangent varies slowly
    # relative to the light and the eye. Use a partial constant optical-path
    # arc for each small lock, retaining the measured support and member depth.
    light = np.array([15.0, 14.0, 164.95])
    jobs = []
    for group, (col, width, trace) in enumerate(DETAIL_LOCKS):
        mid = float(curved_trace(np.array([col]), DETAIL_COLUMNS, trace)[0])
        hairs, q, depth, outer = section(
            work, owner, u, v, col, (mid - width * 2, mid + width * 2)
        )
        lookup = np.full(len(rows), -1, np.int32)
        lookup[hairs] = np.arange(len(hairs))
        ids = np.flatnonzero(
            (lookup[owner] >= 0)
            & (u > 944)
            & (u < 1109)
            & (v > 73)
            & (v < 232)
            & (work[:, 2] > 162.4)
        )
        x, y, shaft = u[ids], v[ids], owner[ids]
        j = lookup[shaft]
        dist = q[j] - mid
        root = work[roots[shaft]]
        phase = 0.57 * root[:, 1] + 0.74 * root[:, 0] + 0.31 * depth[j] + 0.30 * group
        rank = smooth(-1.55, -0.10, depth[j] - outer[j])
        fan = np.sin(phase + 0.032 * (x - col))
        begin = 946 + 13 * np.sin(phase * 0.8 + group)
        stop = 1105 + 12 * np.sin(0.72 * phase + 2.1 * group)
        w = amount * (1 - smooth(0.36, 1.45, abs(dist) / width)) * rank
        w *= smooth(begin, begin + 32, x) * (1 - smooth(stop - 36, stop, x))
        w *= smooth(0.17, 1.25, arc[ids]) * smooth(0.17, 1.07, length[shaft] - arc[ids])
        if not np.any(w > 0.08):
            raise ValueError("No facing fibres cross the traced accent")
        spread = 0.77 + 0.18 * np.cos(0.041 * (x - col) + 0.52 * group)
        row = curved_trace(x, DETAIL_COLUMNS, trace) + spread * dist + 1.8 * fan
        shape = sample_depth(surface, x, row)
        centre_surface = sample_depth(surface, np.full_like(q, col), q)
        height = 0.24 + 0.27 * rank + 0.12 * np.sin(0.79 * phase)
        centre_depth = (
            centre_surface[j] + height + 0.46 * np.clip(depth[j] - outer[j], -1.6, 0.35)
        )
        knot = in_portrait(np.full_like(x, col), q[j], centre_depth)
        constant = np.linalg.norm(knot - camera, axis=1) + np.linalg.norm(
            knot - light, axis=1
        )
        ray = in_portrait(x, row, np.zeros_like(x)) - camera
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        difference = camera - light
        distance = (constant**2 - np.dot(difference, difference)) / (
            2 * (constant + ray @ difference)
        )
        glancing_depth = camera[1] + distance * ray[:, 1]
        relative = 0.43 * np.clip(depth[j] - outer[j], -1.6, 0.35)
        original = shape + height + relative
        target = (
            original
            + 0.79 * np.clip(glancing_depth - original, -0.90, 1.0)
            + 0.10 * fan
        )
        valid = np.isfinite(target) & (w > 0.0001)
        i = ids[valid]
        blend = np.minimum(0.97, w[valid])
        position = in_portrait(
            x[valid],
            y[valid] + blend * np.clip(row[valid] - y[valid], -28, 28),
            work[i, 1] + blend * np.clip(target[valid] - work[i, 1], -1.23, 1.65),
        )
        jobs.append(
            (i, position, len(np.unique(shaft[(w > 0.26) & (rows[shaft, 2] == 0)])))
        )
    for ids, position, _ in jobs:
        work[ids, :3] = position
    return [n for _, _, n in jobs]


def fair_shafts(rows, rest, work, amount):
    """Smooth the spline in centimetres along each individual fibre."""
    start, end, owner, arc, length, _ = stations(rows, work)
    u, v, _ = portrait(*work[:, :3].T)
    visible = (u > 855) & (u < 1190) & (v > 20) & (v < 282) & (rows[owner, 2] == 0)
    surface = support(work[visible, :3])
    ids = np.flatnonzero(
        (rest[:, 2] > 162.15) & (u > 877) & (u < 1166) & (v > 37) & (v < 256)
    )
    x, y, h = u[ids], v[ids], owner[ids]
    residual = work[ids, 1] - sample_depth(surface, x, y)
    edge = np.interp(x, COLUMNS, PHOTO_EDGE)
    weight = (
        amount
        * smooth(878, 925, x)
        * (1 - smooth(1117, 1166, x))
        * smooth(38, 65, y)
        * (1 - smooth(edge - 32, edge - 13, y))
        * smooth(162.15, 163.3, rest[ids, 2])
        * smooth(-2.15, -0.40, np.nan_to_num(residual, nan=-10.0))
        * smooth(0.12, 1.1, arc[ids])
        * smooth(0.12, 1.1, length[h] - arc[ids])
    )
    active = weight > 0.0001
    ids, h, weight = ids[active], h[active], weight[active]
    stride = np.ceil(length.max()) + 2.0
    axis = owner.astype(float) * stride + arc
    total = work[ids, :3].astype(float) * 1.3
    mass = 1.3
    for distance, strength in ((0.38, 1.0), (0.77, 0.77), (1.27, 0.39), (1.85, 0.13)):
        for sign in (-1, 1):
            at = np.clip(arc[ids] + sign * distance, 0.0, length[h])
            k = np.searchsorted(axis, h * stride + at, side="right") - 1
            k = np.clip(k, start[h], end[h] - 1)
            frac = np.clip(
                (at - arc[k]) / np.maximum(arc[k + 1] - arc[k], 1.0e-7), 0, 1
            )
            total += strength * (
                work[k, :3] + frac[:, None] * (work[k + 1, :3] - work[k, :3])
            )
            mass += strength
    move = total / mass - work[ids, :3]
    size = np.linalg.norm(move, axis=1)
    step = weight * np.minimum(1, 0.57 / np.maximum(size, 1.0e-7))
    work[ids, :3] += step[:, None] * move
    return int(len(np.unique(h[(size * step > 0.02) & (rows[h, 2] == 0)])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--strength", type=float, default=0.88)
    parser.add_argument("--relief", type=float, default=0.88)
    parser.add_argument("--feather", type=float, default=0.0)
    parser.add_argument("--accents", type=float, default=0.0)
    parser.add_argument("--weave", type=float, default=0.0)
    parser.add_argument("--settle", type=float, default=0.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if (
        Path(bpy.data.filepath).stem != PARENT
        or not args.name.isidentifier()
        or args.name == PARENT
        or not (
            0 < args.strength <= 1.25
            and 0 < args.relief <= 1.7
            and 0 <= args.feather <= 1.2
            and 0 <= args.accents <= 1.25
            and 0 <= args.weave <= 1
            and 0 <= args.settle <= 1
        )
    ):
        raise ValueError(
            "Supply the editable v65 groom, a distinct name and bounded comb settings"
        )
    rows, rest = load_strands(STAGING / "Sources" / ("GA_" + PARENT + ".curves"))
    editable, pos = read_editable_scene()
    if (
        not np.array_equal(rows, editable)
        or not np.allclose(rest[:, :3], pos[:, :3], atol=2.5e-5, rtol=0)
        or not np.allclose(rest[:, 3], pos[:, 3], atol=2e-8, rtol=0)
    ):
        rows, rest = editable, pos
    work, counts = comb(
        rows, rest, args.strength, args.relief, args.feather, args.weave
    )
    accents = comb_glancing_locks(rows, work, args.accents) if args.accents else []
    faired = fair_shafts(rows, rest, work, args.settle) if args.settle else 0
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    envelope = Forehead(Scalp(face))
    contacts = fit_skin(rows, rest, work, envelope)
    roots = np.r_[0, np.cumsum(rows[:, 0])[:-1]]
    fixed = rest[:, 2] <= 162.15
    assert (
        not contacts["controls_new_depth_over_0_35mm"]
        and not contacts["midpoints_new_depth_over_0_35mm"]
        and np.array_equal(work[roots], rest[roots])
        and np.array_equal(work[roots + rows[:, 0] - 1], rest[roots + rows[:, 0] - 1])
        and np.array_equal(work[fixed], rest[fixed])
        and np.array_equal(work[:, 3], rest[:, 3])
        and np.isfinite(work).all()
    )
    dest = STAGING / args.name
    dest.mkdir(exist_ok=True)
    report = {
        "source": PARENT,
        "settings": vars(args),
        "render_strands_per_course_above_0_23_weight": counts,
        "render_strands_per_accent_above_0_26_weight": accents,
        "render_shafts_faired_over_0_2mm": faired,
        "scalp": contacts,
        "alembic": stage_geometry(dest, args.name, rows, work),
    }
    (dest / "crest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    save_editable_scene(args.name, dest, rows, work)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
