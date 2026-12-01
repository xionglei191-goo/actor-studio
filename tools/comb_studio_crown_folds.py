"""Dress the two overlapping crown locks on the host's editable strand groom."""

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
from finish_studio_loose_locks import curved_trace, sample_depth, section, visible_depth
from fit_studio_lob import stations
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry

PARENT = "StudioWisps59"
COLUMNS_AT = [688, 714, 742, 768, 792, 814, 835, 856, 880, 900, 921]
# Section ordinate, half-width and traced course across the reference portrait.
# The first two locks reverse their order around column 790.
FOLDS = [
    (111, 21, [254, 222, 190, 162, 137, 119, 107, 102, 111, 131, 149]),
    (145, 17, [210, 183, 162, 148, 140, 139, 139, 135, 132, 141, 155]),
    (184, 23, [288, 253, 224, 201, 185, 173, 168, 166, 161, 167, 181]),
]


def crown_surface(rest):
    raw, left, top = visible_depth(rest, True)
    # Hair with a few protruding members should still have a continuous
    # support surface. Average local upper quantiles over about half a cm.
    cells = np.arange(-6, 7)
    weights = np.exp(-0.5 * (cells / 2.45) ** 2)
    valid = np.isfinite(raw)
    value = np.where(valid, raw, 0)
    weight = valid.astype(float)
    for axis in (0, 1):
        value = np.apply_along_axis(
            lambda a: np.convolve(a, weights, mode="same"), axis, value
        )
        weight = np.apply_along_axis(
            lambda a: np.convolve(a, weights, mode="same"), axis, weight
        )
    return np.where(weight > 0.35, value / np.maximum(weight, 1e-8), np.nan), left, top


def dress(rows, rest, settle, folds, feather):
    starts, ends, owner, arc, lengths, _ = stations(rows, rest)
    u, v, _ = portrait(*rest[:, :3].T)
    surface = crown_surface(rest)
    region = np.flatnonzero(
        (u > 653) & (u < 946) & (v > 35) & (v < 290) & (rest[:, 2] > 157.0)
    )
    residual = np.full(len(rest), np.nan, np.float32)
    residual[region] = rest[region, 1] - sample_depth(surface, u[region], v[region])
    ids = region[np.isfinite(residual[region]) & (residual[region] > -3.2)]
    x, y, hair = u[ids], v[ids], owner[ids]
    edge = np.interp(x, COLUMNS, PHOTO_EDGE)
    weight = (
        smooth(693, 755, x)
        * (1 - smooth(880, 916, x))
        * smooth(59, 90, y)
        * (1 - smooth(edge - 32, edge - 11, y))
        * smooth(0.18, 1.4, arc[ids])
        * (1 - smooth(15, 19, arc[ids]))
        * smooth(157.1, 159.5, rest[ids, 2])
    )
    root_weight = np.clip((lengths[hair] - arc[ids]) / 0.65, 0, 1)
    weight *= root_weight
    depth = rest[ids, 1].copy()
    if settle:
        # Smooth depth excursions along each physical shaft relative to its
        # curved support, rather than drawing a flat cap across the image.
        stride = np.ceil(lengths.max()) + 2
        axis = owner.astype(np.float64) * stride + arc
        total = 1.45 * residual[ids]
        mass = np.full(len(ids), 1.45)
        for distance, strength in (
            (0.45, 1.0),
            (1.05, 0.80),
            (1.75, 0.55),
            (2.6, 0.22),
        ):
            for sign in (-1, 1):
                at = np.clip(arc[ids] + sign * distance, 0, lengths[hair])
                k = np.searchsorted(axis, hair * stride + at, side="right") - 1
                k = np.clip(k, starts[hair], ends[hair] - 1)
                f = np.clip((at - arc[k]) / np.maximum(arc[k + 1] - arc[k], 1e-6), 0, 1)
                sample = residual[k] + f * (residual[k + 1] - residual[k])
                keep = np.isfinite(sample)
                total[keep] += strength * sample[keep]
                mass[keep] += strength
        difference = (
            total / mass - residual[ids] - 0.34 * np.maximum(0, residual[ids] - 0.38)
        )
        depth += (
            settle
            * weight
            * smooth(-2.2, -0.30, residual[ids])
            * np.clip(difference, -1.18, 0.90)
        )

    target_row = y.copy()
    groups = []
    hairs, q, outer_depth, surface_depth = section(
        rest, owner, u, v, 835, (65, 232), True
    )
    reference = np.full(len(rows), -1, np.int32)
    reference[hairs] = np.arange(len(hairs))
    chosen = reference[hair]
    ref = np.maximum(0, chosen)
    centers = np.array([f[0] for f in FOLDS])
    widths = np.array([f[1] for f in FOLDS])
    distance = np.abs(q[:, None] - centers) / widths
    assignment = distance.argmin(axis=1)
    facing = smooth(-2.5, -0.18, outer_depth - surface_depth)
    for n, (at, width, trace) in enumerate(FOLDS):
        pick = (chosen >= 0) & (assignment[ref] == n) & (weight > 0)
        j = np.flatnonzero(pick)
        r = ref[j]
        spread = q[r] - at
        blend = (
            folds
            * weight[j]
            * facing[r]
            * (1 - smooth(0.54, 1.28, abs(spread) / width))
            * smooth(-2.9, -0.38, residual[ids[j]])
        )
        f = np.clip((x[j] - 700) / 215, 0, 1)
        phase = 0.55 * rest[starts[hair[j]], 0] + 0.87 * outer_depth[r]
        # Preserve a broad, slightly fanning cross-section. Different depths
        # are retained within the lock when it crosses the neighbouring one.
        line = (
            curved_trace(x[j], COLUMNS_AT, trace)
            + spread * (0.91 + 0.21 * np.sin(4.6 * f + 0.9 * n))
            + 2.1 * np.sin(5.2 * f + phase) * np.sin(np.pi * f)
        )
        family = 0.33 * spread + 1.28 * outer_depth[r] + 0.49 * phase
        fans = np.sin(family + 3.7 * f + 0.75 * np.sin(7.0 * f - 0.3 * family))
        blend *= 1 - feather * (0.20 + 0.50 * (0.5 + 0.5 * fans))
        line += feather * (3.3 * fans + 2.9 * np.sin(0.68 * family - 5.3 * f))
        shift = blend * np.clip(line - y[j], -39, 39)
        target_row[j] += shift
        support = sample_depth(surface, x[j], target_row[j])
        original_support = rest[ids[j], 1] - residual[ids[j]]
        cross = np.exp(-0.5 * ((x[j] - 787) / 24) ** 2)
        lift = (
            0.32 - 0.79 * cross,
            -0.16 + 0.83 * cross,
            -0.37 + 0.21 * np.sin(3.4 * f),
        )[n]
        offset = 0.71 * np.clip(outer_depth[r] - surface_depth[r], -2.0, 0.40)
        offset += feather * (0.43 * fans + 0.26 * (residual[ids[j]] - offset))
        desired = (
            np.where(np.isfinite(support), support, original_support) + offset + lift
        )
        depth[j] += blend * np.clip(desired - depth[j], -1.38, 1.18)
        groups.append(
            int(len(np.unique(hair[j][(blend > 0.20) & (rows[hair[j], 2] == 0)])))
        )
    work = rest.copy()
    moved = (abs(target_row - y) > 0.002) | (abs(depth - rest[ids, 1]) > 0.00005)
    work[ids[moved], :3] = in_portrait(x[moved], target_row[moved], depth[moved])
    return work, {
        "render_strands_per_fold_above_0_2_weight": groups,
        "repositioned_controls": int(moved.sum()),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--settle", type=float, default=0.85)
    cli.add_argument("--folds", type=float, default=0.95)
    cli.add_argument("--feather", type=float, default=0.0)
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if (
        not args.name.isidentifier()
        or args.name == PARENT
        or Path(bpy.data.filepath).stem != PARENT
        or not (
            0 <= args.settle <= 1.25
            and 0 <= args.folds <= 1.25
            and 0 <= args.feather <= 1.0
        )
        or not (args.settle or args.folds)
    ):
        raise ValueError(
            "Supply the editable v59 groom, a distinct name, and a positive dressing strength"
        )
    rows, rest = load_strands(STAGING / "Sources" / ("GA_" + PARENT + ".curves"))
    editable, xyz = read_editable_scene()
    if (
        not np.array_equal(rows, editable)
        or not np.allclose(rest[:, :3], xyz[:, :3], atol=2.5e-5, rtol=0)
        or not np.allclose(rest[:, 3], xyz[:, 3], atol=2e-8, rtol=0)
    ):
        rows, rest = editable, xyz
    work, result = dress(rows, rest, args.settle, args.folds, args.feather)
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    contacts = fit_skin(rows, rest, work, Forehead(Scalp(face)))
    roots = np.r_[0, np.cumsum(rows[:, 0])[:-1]]
    ends = roots + rows[:, 0] - 1
    assert np.array_equal(rest[roots], work[roots]) and np.array_equal(
        rest[ends], work[ends]
    )
    assert (
        not contacts["controls_new_depth_over_0_35mm"]
        and not contacts["midpoints_new_depth_over_0_35mm"]
    )
    assert np.isfinite(work).all()
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    result.update(
        source=PARENT,
        settings=vars(args),
        scalp=contacts,
        alembic=stage_geometry(out, args.name, rows, work),
    )
    (out / "folds.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    save_editable_scene(args.name, out, rows, work)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
