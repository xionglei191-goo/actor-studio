"""Sweep the upright root shafts into the returning hair and round its underside."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comb_studio_crest import support
from comb_studio_front_wave import fit_skin
from dress_studio_crown import Scalp, read_editable_scene, save_editable_scene
from dress_studio_forelock import Forehead, portrait, COLUMNS, PHOTO_EDGE
from dress_studio_shoulder_curls import in_portrait
from finish_studio_loose_locks import curved_trace, section, sample_depth
from fit_studio_lob import stations
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry

PARENT = "StudioCrest69"
X = [878, 899, 920, 940, 958, 978, 998, 1016, 1036, 1056, 1078, 1100, 1125, 1150]
UNDER = [228, 213, 192, 176, 166, 162, 172, 180, 187, 194, 203, 219, 244, 267]


def local_surface(points, u, v, owner, rows):
    inside = (u > 852) & (u < 1197) & (v > 28) & (v < 287) & (rows[owner, 2] == 0)
    return support(points[inside, :3])


def sweep_roots(rows, rest, work, amount, bury):
    start, end, owner, arc, length, _ = stations(rows, rest)
    u, v, _ = portrait(*rest[:, :3].T)
    surface = local_surface(rest, u, v, owner, rows)
    possible = (
        (u[:-1] > 884)
        & (u[:-1] < 1088)
        & (v[:-1] > 125)
        & (v[:-1] < 234)
        & (rest[:-1, 2] > 160.7)
    )
    i = np.flatnonzero(possible & (owner[:-1] == owner[1:]) & (arc[:-1] < 7.1))
    hair = owner[i]
    x, y = (u[i] + u[i + 1]) * 0.5, (v[i] + v[i + 1]) * 0.5
    dx, dy = u[i + 1] - u[i], v[i + 1] - v[i]
    facing = (rest[i, 1] + rest[i + 1, 1]) * 0.5 - sample_depth(surface, x, y)
    arch = curved_trace(x, X, UNDER)
    score = (
        smooth(899, 925, x)
        * (1 - smooth(1030, 1072, x))
        * smooth(arch - 34, arch - 7, y)
        * (1 - smooth(arch + 18, arch + 40, y))
        * smooth(0.58, 0.91, abs(dy) / np.maximum(np.hypot(dx, dy), 1.0e-5))
        * smooth(-1.55, -0.10, np.nan_to_num(facing, nan=-10.0))
    )
    weight = np.zeros(len(rows), np.float32)
    np.maximum.at(weight, hair, score)
    root = rest[start, :3]
    col, row = u[start], v[start]
    weight *= (
        smooth(891, 920, col)
        * (1 - smooth(1008, 1049, col))
        * smooth(184, 208, row)
        * (1 - smooth(244, 265, row))
    )
    h = np.flatnonzero(weight > 0.004)
    phase = 0.69 * root[h, 0] + 0.96 * root[h, 1] + 0.08 * col[h]
    stop = np.minimum(
        length[h] - 0.35, 6.8 + 0.79 * np.sin(phase) + 0.48 * np.sin(1.7 * phase)
    )
    stride = np.ceil(length.max()) + 2
    axis = owner.astype(float) * stride + arc

    def at(distance):
        station = np.clip(distance, 0, length[h])
        k = np.clip(
            np.searchsorted(axis, h * stride + station, side="right") - 1,
            start[h],
            end[h] - 1,
        )
        fraction = (station - arc[k]) / np.maximum(arc[k + 1] - arc[k], 1.0e-6)
        return np.column_stack(
            (u[k] + fraction * (u[k + 1] - u[k]), v[k] + fraction * (v[k + 1] - v[k]))
        )

    first = np.column_stack((col[h], row[h]))
    last = at(stop)
    chord = np.linalg.norm(last - first, axis=1)
    distal = at(stop + 0.44) - at(stop - 0.44)
    distal /= np.maximum(np.linalg.norm(distal, axis=1, keepdims=True), 1.0e-6)
    # Follow the actual eventual side of each root, preserving a few members
    # that curl back over the part. The first tangent fans within the family.
    side = np.where(
        last[:, 0] - first[:, 0] + 0.26 * chord * distal[:, 0] > -9, 1.0, -1.0
    )
    angle = np.deg2rad(39.0 + 10.0 * np.sin(0.73 * phase) + 5.0 * np.cos(1.46 * phase))
    rise = np.column_stack((side * np.cos(angle), -np.sin(angle)))
    a = first + rise * np.clip(chord * 0.47, 22, 70)[:, None]
    b = last - distal * np.clip(chord * 0.32, 16, 57)[:, None]
    lookup = np.full(len(rows), -1, np.int32)
    lookup[h] = np.arange(len(h))
    ids = np.flatnonzero((lookup[owner] >= 0) & (arc > 0.01) & (rest[:, 2] > 159.4))
    j = lookup[owner[ids]]
    keep = arc[ids] < stop[j]
    ids, j = ids[keep], j[keep]
    t = arc[ids] / stop[j]
    s = 1 - t
    curve = (
        (s**3)[:, None] * first[j]
        + (3 * s * s * t)[:, None] * a[j]
        + (3 * s * t * t)[:, None] * b[j]
        + (t**3)[:, None] * last[j]
    )
    local = weight[owner[ids]] * amount * smooth(159.4, 161.0, rest[ids, 2])
    local *= smooth(0.005, 0.27, arc[ids]) * smooth(0.01, 0.59, stop[j] - arc[ids])
    x = u[ids] + local * np.clip(curve[:, 0] - u[ids], -49, 58)
    y = v[ids] + local * np.clip(curve[:, 1] - v[ids], -42, 40)
    original = sample_depth(surface, u[ids], v[ids])
    outer = sample_depth(surface, x, y)
    hump = np.sin(np.pi * t) ** 1.35
    tuck = bury * hump * (0.45 + 0.18 * np.sin(phase[j] + 1.2 * t))
    depth = rest[ids, 1] + np.nan_to_num(outer - original) * 0.78 - local * tuck
    work[ids, :3] = in_portrait(x, y, depth)
    return int(((weight > 0.25) & (rows[:, 2] == 0)).sum())


def round_under(rows, work, amount):
    start, end, owner, arc, length, _ = stations(rows, work)
    u, v, _ = portrait(*work[:, :3].T)
    surface = local_surface(work, u, v, owner, rows)
    hairs, q, depth, outer = section(work, owner, u, v, 1009, (156, 224))
    lookup = np.full(len(rows), -1, np.int32)
    lookup[hairs] = np.arange(len(hairs))
    ids = np.flatnonzero(
        (lookup[owner] >= 0)
        & (u > 882)
        & (u < 1135)
        & (v > 113)
        & (v < 252)
        & (work[:, 2] > 160.9)
    )
    h = owner[ids]
    j = lookup[h]
    x, y = u[ids], v[ids]
    z = sample_depth(surface, x, y)
    d = np.nan_to_num(work[ids, 1] - z, nan=-10.0)
    centre = curved_trace(x, X, UNDER)
    middle = float(curved_trace(np.array([1009]), X, UNDER)[0])
    phase = 0.19 * q[j] + 0.68 * depth[j] + 0.71 * work[start[h], 0]
    along = (x - 1009) / 55
    # A continuous cross-section removes the horizontal ledge, but preserves
    # the different depths at which individual long hairs cross the roots.
    span = q[j] - middle
    swing = np.sin(0.78 * phase + 0.84 * along)
    line = centre + span * (0.80 + 0.15 * np.cos(along - 0.32 * phase)) + 4.1 * swing
    line += 3.7 * np.sin(0.57 * phase - 1.17 * along)
    edge = np.interp(x, COLUMNS, PHOTO_EDGE)
    w = (
        amount
        * smooth(885, 932, x)
        * (1 - smooth(1087, 1134, x))
        * smooth(centre - 24, centre - 3, y)
        * (1 - smooth(edge - 18, edge - 6, y))
        * smooth(0.10, 1.25, arc[ids])
        * smooth(0.15, 1.15, length[h] - arc[ids])
        * smooth(-2.35, -0.39, d)
        * smooth(-2.4, -0.31, depth[j] - outer[j])
        * smooth(160.9, 162.25, work[ids, 2])
    )
    dest = y + w * np.clip(line - y, -29, 34)
    new = sample_depth(surface, x, dest)
    # Rounded support and a gradual turn away from the viewer down the fold.
    rank = 0.63 * np.clip(depth[j] - outer[j], -1.9, 0.38)
    roll = (
        -0.22
        - 0.36 * np.exp(-0.5 * (along / 0.86) ** 2)
        + 0.13 * np.sin(0.77 * phase + 0.47 * along)
    )
    target = np.where(np.isfinite(new), new, z) + rank + roll
    update = w * np.clip(np.nan_to_num(target - work[ids, 1]), -1.35, 0.76)
    active = w > 0.00001
    work[ids[active], :3] = in_portrait(
        x[active], dest[active], (work[ids, 1] + update)[active]
    )
    return len(np.unique(h[(w > 0.24) & (rows[h, 2] == 0)]))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--sweep", type=float, default=1.0)
    cli.add_argument("--bury", type=float, default=1.0)
    cli.add_argument("--under", type=float, default=0.0)
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if (
        Path(bpy.data.filepath).stem != PARENT
        or not args.name.isidentifier()
        or args.name == PARENT
        or not (
            0 < args.sweep <= 1.3 and 0 <= args.bury <= 2 and 0 <= args.under <= 1.2
        )
    ):
        raise ValueError(
            "Supply the editable crest, a new name, and bounded comb settings"
        )
    rows, rest = load_strands(STAGING / "Sources" / ("GA_" + PARENT + ".curves"))
    editable, coords = read_editable_scene()
    if (
        not np.array_equal(editable, rows)
        or not np.allclose(rest[:, :3], coords[:, :3], atol=2.5e-5, rtol=0)
        or not np.allclose(rest[:, 3], coords[:, 3], atol=2e-8, rtol=0)
    ):
        rows, rest = editable, coords
    work = rest.copy()
    uprights = sweep_roots(rows, rest, work, args.sweep, args.bury)
    under = round_under(rows, work, args.under) if args.under else 0
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    contact = fit_skin(rows, rest, work, Forehead(Scalp(face)))
    start = np.r_[0, np.cumsum(rows[:, 0])[:-1]]
    end = start + rows[:, 0] - 1
    assert (
        np.array_equal(work[start], rest[start])
        and np.array_equal(work[end], rest[end])
        and np.array_equal(work[:, 3], rest[:, 3])
    )
    assert (
        np.isfinite(work).all()
        and not contact["controls_new_depth_over_0_35mm"]
        and not contact["midpoints_new_depth_over_0_35mm"]
    )
    dest = STAGING / args.name
    dest.mkdir(exist_ok=True)
    report = {
        "settings": vars(args),
        "source": PARENT,
        "swept_roots_over_25_percent": uprights,
        "draped_strands_over_24_percent": under,
        "scalp": contact,
        "alembic": stage_geometry(dest, args.name, rows, work),
    }
    (dest / "underlock.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    save_editable_scene(args.name, dest, rows, work)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
