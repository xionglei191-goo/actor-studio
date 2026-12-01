"""Open the frontal hairline on its bound scalp and dress a few short marginal hairs."""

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
from fit_studio_lob import stations
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry

PARENT = "StudioUnderlock70"


def root_support(roots):
    col, row, _ = portrait(*roots.T)
    behind = np.interp(col, COLUMNS, PHOTO_EDGE) - row
    weight = (
        smooth(853, 915, col)
        * (1 - smooth(1043, 1117, col))
        * smooth(-34, -8, behind)
        * (1 - smooth(13, 55, behind))
        * smooth(157.8, 160.6, roots[:, 2])
        * smooth(1.0, 3.1, roots[:, 1])
    )
    return col, row, behind, weight


def short_hairs(rows, rest, work, start, end, length, root, rng, envelope, amount):
    col, row, behind, weight = root_support(root)
    min_z = np.minimum.reduceat(rest[:, 2], start)
    chance = amount * weight * (1 - smooth(6, 32, behind))
    choose = (rng[:, 3] < chance) & (length > 2.6) & (length < 11.8) & (min_z > 158.0)
    selected = []
    diameters = []
    camera = np.array([0.0, 231.5, 155.75])
    for h in np.flatnonzero(choose):
        segment = slice(start[h], end[h] + 1)
        t = np.linspace(0, 1, rows[h, 0])
        side = 1 if work[min(start[h] + 6, end[h]), 0] >= root[h, 0] else -1
        if rng[h, 4] < 0.16:
            side = -side
        span = (22 + 56 * rng[h, 1]) * (0.76 + 0.24 * weight[h])
        x = col[h] + side * span * (0.82 * t + 0.18 * t**2)
        natural_edge = np.interp(x, COLUMNS, PHOTO_EDGE) - np.interp(
            col[h], COLUMNS, PHOTO_EDGE
        )
        arch = (4 + 7 * rng[h, 2]) * np.sin(np.pi * t) - (3 + 18 * rng[h, 5]) * t
        y = row[h] + natural_edge * (0.35 + 0.49 * rng[h, 6]) + arch
        rays = in_portrait(x, y, np.zeros_like(t)) - camera
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        hits = [
            envelope.scalp.tree.ray_cast(tuple(camera), tuple(direction), 270)[0]
            for direction in rays
        ]
        if any(hit is None for hit in hits):
            continue
        depth = np.array([hit.y for hit in hits])
        arc = np.sin(np.pi * t)
        depth += (root[h, 1] - depth[0]) * (1 - smooth(0, 0.20, t))
        depth += (0.024 + 0.095 * rng[h, 5]) * arc + (0.012 + 0.08 * rng[h, 4]) * t
        work[segment, :3] = in_portrait(x, y, depth)
        work[start[h], :3] = root[h]
        diameter = np.clip(
            rest[start[h], 3] * (0.36 + 0.27 * rng[h, 6]), 0.0016, 0.0045
        )
        widths = (
            diameter
            * (0.81 + 0.19 * smooth(0, 0.12, t))
            * (1 - 0.94 * smooth(0.26, 1, t))
        )
        selected.append(h)
        diameters.append((segment, widths))
    return np.asarray(selected, int), diameters


def sweep_part_roots(rows, rest, work, start, end, line, arc, length, rng, amount):
    """Grow some rooted shafts up the far side of the part before their longer sweep."""
    from comb_studio_underlock import local_surface
    from finish_studio_loose_locks import sample_depth

    root = rest[start, :3]
    u, v, _ = portrait(*work[:, :3].T)
    col, row = u[start], v[start]
    edge = np.interp(col, COLUMNS, PHOTO_EDGE)
    weight = (
        smooth(926, 946, col)
        * (1 - smooth(978, 1009, col))
        * smooth(-16, -1, edge - row)
        * (1 - smooth(17, 42, edge - row))
        * smooth(3.65, 6.9, length)
        * smooth(2.0, 4.3, root[:, 1])
        * smooth(159.0, 161.0, root[:, 2])
    )
    h = np.flatnonzero(weight > 0.003)
    axis_step = np.ceil(length.max()) + 2
    axis = line.astype(float) * axis_step + arc

    def at(distance):
        target = np.clip(distance, 0, length[h])
        k = np.clip(
            np.searchsorted(axis, h * axis_step + target, side="right") - 1,
            start[h],
            end[h] - 1,
        )
        f = (target - arc[k]) / np.maximum(arc[k + 1] - arc[k], 1.0e-6)
        return np.column_stack(
            (u[k] + f * (u[k + 1] - u[k]), v[k] + f * (v[k + 1] - v[k]))
        )

    stop = np.minimum(length[h] - 0.22, 5.2 + 1.05 * rng[h, 0])
    root_uv = np.column_stack((col[h], row[h]))
    last = at(stop)
    end_tangent = at(stop + 0.20) - at(stop - 0.30)
    end_tangent /= np.maximum(
        np.linalg.norm(end_tangent, axis=1, keepdims=True), 1.0e-6
    )
    left_angle = np.interp(col[h], [928, 946, 965, 989, 1008], [54, 53, 42, 23, 18])
    angle = np.deg2rad(left_angle + 15 * (rng[h, 6] - 0.5))
    tangent = np.column_stack((-np.cos(angle), -np.sin(angle)))
    span = 22 + 11 * rng[h, 1]
    joint = root_uv + tangent * span[:, None]
    turn = tangent.copy()
    turn[:, 0] *= np.where(last[:, 0] > joint[:, 0], 0.35, 0.93)
    turn[:, 1] -= 0.24
    turn /= np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1.0e-6)
    distance = np.maximum(np.linalg.norm(last - joint, axis=1), 1)
    joint_length = 1.17 + 0.32 * rng[h, 1]
    selected = np.full(len(rows), -1, np.int32)
    selected[h] = np.arange(len(h))
    ids = np.flatnonzero((selected[line] >= 0) & (arc > 0) & (work[:, 2] > 159.0))
    j = selected[line[ids]]
    keep = arc[ids] < stop[j]
    ids, j = ids[keep], j[keep]
    t = arc[ids]
    first = t < joint_length[j]
    f = np.where(
        first, t / joint_length[j], (t - joint_length[j]) / (stop[j] - joint_length[j])
    )
    f = f[:, None]
    s = 1 - f
    a = np.where(first[:, None], root_uv[j], joint[j])
    b = np.where(
        first[:, None],
        root_uv[j] + 0.35 * span[j, None] * tangent[j],
        joint[j] + np.clip(0.36 * distance[j], 13, 38)[:, None] * turn[j],
    )
    c = np.where(
        first[:, None],
        joint[j] - 0.30 * span[j, None] * turn[j],
        last[j] - np.clip(0.29 * distance[j], 10, 40)[:, None] * end_tangent[j],
    )
    d = np.where(first[:, None], joint[j], last[j])
    curve = s**3 * a + 3 * s * s * f * b + 3 * s * f * f * c + f**3 * d
    gain = np.clip(amount * weight[line[ids]] * (0.60 + 0.52 * rng[line[ids], 3]), 0, 1)
    gain *= (
        smooth(0.015, 0.23, t)
        * smooth(0.015, 0.37, stop[j] - t)
        * smooth(159.0, 160.5, work[ids, 2])
    )
    uv = np.column_stack((u[ids], v[ids]))
    dest = uv + gain[:, None] * np.clip(curve - uv, [-74, -65], [62, 47])
    support = local_surface(work, u, v, line, rows)
    old = sample_depth(support, u[ids], v[ids])
    outer = sample_depth(support, dest[:, 0], dest[:, 1])
    depth = work[ids, 1] + 0.83 * np.nan_to_num(outer - old)
    use = gain > 0.0001
    work[ids[use], :3] = in_portrait(dest[use, 0], dest[use, 1], depth[use])
    return support, int(np.sum((weight > 0.20) & (rows[:, 2] == 0)))


def lay_short_layer(
    rows, rest, work, start, end, length, root, rng, envelope, support, excluded, amount
):
    """Lay a sparse layer forward over the part, then return each tapered tip toward skin."""
    from finish_studio_loose_locks import sample_depth

    x0, y0, behind, _ = root_support(root)
    chance = (
        smooth(874, 903, x0)
        * (1 - smooth(952, 982, x0))
        * smooth(14, 29, behind)
        * (1 - smooth(50, 75, behind))
        * smooth(2.3, 4.1, root[:, 1])
        * 0.69
        * amount
    )
    eligible = (
        (rng[:, 4] < chance)
        & (length > 3.2)
        & (length < 15.5)
        & (np.minimum.reduceat(rest[:, 2], start) > 158.4)
    )
    eligible[excluded] = False
    camera = np.array([0.0, 231.5, 155.75])
    selected = []
    widths = []
    for h in np.flatnonzero(eligible):
        segment = slice(start[h], end[h] + 1)
        t = np.linspace(0, 1, rows[h, 0])
        span = 47.0 + 66 * rng[h, 5]
        x = x0[h] + span * t
        angles = np.interp(
            x,
            [875, 907, 929, 948, 964, 978, 1005, 1031, 1065],
            [39, 53, 55, 50, 36, 18, 12, 26, 35],
        )
        slope = np.tan(np.deg2rad(angles + 13 * (rng[h, 0] - 0.5)))
        trace = y0[h] + np.r_[0, np.cumsum(0.5 * (slope[:-1] + slope[1:]) * np.diff(x))]
        edge = np.interp(x, COLUMNS, PHOTO_EDGE) - (5 + 8 * rng[h, 1])
        y = edge - np.logaddexp(0, (edge - trace) / 4.8) * 4.8
        y += (y0[h] - y[0]) * (1 - smooth(0, 0.22, t)) + (rng[h, 3] - 0.5) * 4 * np.sin(
            np.pi * t
        )
        rays = in_portrait(x, y, np.zeros_like(t)) - camera
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        hits = [
            envelope.scalp.tree.ray_cast(tuple(camera), tuple(direction), 270)[0]
            for direction in rays
        ]
        if any(hit is None for hit in hits):
            continue
        skin = np.array([hit.y for hit in hits])
        outer = sample_depth(support, x, y)
        arch = smooth(0.015, 0.29, t) * (
            1 - smooth(0.68, 1.0, t) * (0.33 + 0.42 * rng[h, 2])
        )
        lift = np.clip(np.nan_to_num(outer - skin), 0, 2.1)
        depth = skin + arch * ((0.77 + 0.30 * rng[h, 6]) * lift + 0.045) + 0.025 * t
        depth += (root[h, 1] - skin[0]) * (1 - smooth(0, 0.15, t))
        work[segment, :3] = in_portrait(x, y, depth)
        work[start[h], :3] = root[h]
        width = np.clip(rest[start[h], 3] * (0.44 + 0.25 * rng[h, 1]), 0.0021, 0.0051)
        widths.append(
            (
                segment,
                width
                * (0.88 + 0.12 * smooth(0, 0.1, t))
                * (1 - 0.94 * smooth(0.40, 1, t)),
            )
        )
        selected.append(h)
    return np.asarray(selected, int), widths


def stagger_follicles(rows, rest, work, envelope, rng, amount):
    """Plant coarser marginal shafts behind their finer neighbours on the actual scalp."""
    start, _, line, arc, length, _ = stations(rows, work)
    before = rest[start, :3]
    col, row, behind, weight = root_support(before)
    weight *= (1 - 0.90 * smooth(992, 1040, col)) * (1 - smooth(23, 48, behind))
    mature = smooth(0.0033, 0.0077, rest[start, 3])
    base = np.interp(
        col,
        [860, 903, 920, 939, 950, 968, 987, 1007, 1032, 1080],
        [5, 9, 11, 7, 5, 8, 10, 8, 3, 1],
    )
    spread = np.sin(col * 0.113 + row * 0.079 + 0.9 * np.sin(row * 0.14 - col * 0.037))
    retreat = (base + 5 * mature + 9 * (rng[:, 5] - 0.5) + 2.4 * spread) * (
        0.18 + 0.99 * mature
    )
    forward = (1 - mature) ** 1.5 * (3 + 8 * rng[:, 1])
    dy = -amount * weight * (retreat - forward)
    dx = amount * weight * (1.9 * spread + 2.8 * (rng[:, 0] - 0.5))
    shift, cross = np.zeros_like(before), np.zeros_like(before)
    cosine = np.ones(len(rows))
    errors = []
    camera = np.array([0.0, 231.5, 155.75])
    for h in np.flatnonzero(np.hypot(dx, dy) > 0.13):
        original, norm = envelope.scalp.outward_surface(tuple(before[h]))
        if np.dot(norm, (camera - original) / np.linalg.norm(camera - original)) < 0.15:
            continue
        u, v, _ = portrait(*original)
        target = (
            in_portrait(np.array([u + dx[h]]), np.array([v + dy[h]]), np.zeros(1))[0]
            - camera
        )
        hit, raw_n, _, _ = envelope.scalp.tree.ray_cast(
            tuple(camera), tuple(target / np.linalg.norm(target)), 270
        )
        if hit is None:
            continue
        n = envelope.scalp.outward_sign * np.asarray(raw_n)
        if np.dot(n, norm) < 0.88 or np.linalg.norm(np.asarray(hit) - original) > 1.7:
            continue
        offset = float(np.dot(before[h] - original, norm))
        planted = np.asarray(hit) + offset * n
        for _ in range(2):
            surface, nn = envelope.scalp.outward_surface(tuple(planted))
            planted += nn * (offset - np.dot(planted - surface, nn))
        surface, nn = envelope.scalp.outward_surface(tuple(planted))
        errors.append(abs(float(np.dot(planted - surface, nn)) - offset))
        shift[h] = planted - before[h]
        cross[h] = np.cross(norm, nn)
        cosine[h] = np.dot(norm, nn)
    changed = np.linalg.norm(shift, axis=1) > 1.0e-5
    ids = np.flatnonzero(changed[line] & (arc < 6.5) & (rest[:, 2] > 157.1))
    h = line[ids]
    radial = work[ids, :3] - before[h]
    r1 = np.cross(cross[h], radial)
    rotation = r1 + np.cross(cross[h], r1) / (1 + cosine[h, None])
    fade = (1 - smooth(0.62, 6.25, arc[ids])) * smooth(0.008, 0.8, length[h] - arc[ids])
    fade *= smooth(157.1, 158.5, rest[ids, 2])
    work[ids, :3] += (shift[h] + rotation) * fade[:, None]
    work[start[changed], :3] = before[changed] + shift[changed]
    maximum = 10 * max(errors, default=0)
    if maximum > 0.025:
        raise ValueError("A moved follicle changed its depth under the skin")
    return changed, {
        "moved_render_follicles": int(np.sum(changed & (rows[:, 2] == 0))),
        "moved_guides": int(np.sum(changed & (rows[:, 2] == 1))),
        "displacement_mm_p50_p95_max": np.percentile(
            10 * np.linalg.norm(shift[changed], axis=1), [50, 95, 100]
        )
        .round(3)
        .tolist(),
        "max_change_in_root_embedding_mm": round(maximum, 5),
    }


def comb(rows, rest, work, envelope, feather, gather, shorts, lay, stagger):
    start, end, line, arc, length, _ = stations(rows, rest)
    root = rest[start, :3]
    col, row, _, weight = root_support(root)
    rng = np.random.default_rng(71819).random((len(rows), 7))
    # Nearby follicles share a sweep, with a looser direction for individual members.
    phase = 0.132 * col + 0.085 * row + 0.8 * np.sin(col * 0.052 - row * 0.083)
    near = np.flatnonzero((weight[line] > 0.002) & (arc < 7.8) & (rest[:, 2] > 158.0))
    hair = line[near]
    x, y, _ = portrait(*rest[near, :3].T)
    margin = np.interp(x, COLUMNS, PHOTO_EDGE) - y
    t = arc[near]
    local = weight[hair] * smooth(-24, -2, margin) * (1 - smooth(29, 63, margin))
    local *= smooth(0.02, 0.61, t) * (1 - smooth(2.65, 6.9, t))
    local *= smooth(0.09, 0.9, length[hair] - t) * smooth(158.0, 159.8, rest[near, 2])
    side = np.clip((x - col[hair]) / 11, -1, 1)
    swirl = np.sin(phase[hair] + 0.34 * t + 0.64 * (rng[hair, 0] - 0.5))
    # Let neighbouring families diverge above their planted roots. Softer,
    # fuller islands remain between the areas where the scalp shows through.
    spread = 5.5 * side + 7.6 * swirl
    rise = 10.1 + 6.8 * np.cos(phase[hair] * 0.79) + 3.3 * (rng[hair, 2] - 0.5)
    xnew = x + gather * local * spread
    ynew = y - gather * local * rise
    if lay:
        outer = smooth(991, 1020, x) * (1 - smooth(1060, 1109, x))
        drape = lay * local * outer
        ynew += drape * (7.6 + 3.9 * rng[hair, 2])
        xnew += drape * (3 + 4 * rng[hair, 4])
    depth = rest[near, 1].copy()
    moved = in_portrait(xnew, ynew, depth)
    old_skin = envelope.front_y(rest[near, 0], rest[near, 2])
    follow = envelope.front_y(moved[:, 0], moved[:, 2])
    valid = np.isfinite(old_skin) & np.isfinite(follow)
    excess = np.clip(depth[valid] - old_skin[valid] - 0.055, 0, 1.85)
    depth[valid] += 0.88 * (follow[valid] - old_skin[valid])
    depth[valid] -= gather * local[valid] * excess * (0.25 + 0.20 * rng[hair[valid], 1])
    active = (local > 0.0001) & ((gather > 0) | (lay > 0))
    work[near[active], :3] = in_portrait(xnew[active], ynew[active], depth[active])

    swept_roots = laid_count = 0
    if lay:
        support, swept_roots = sweep_part_roots(
            rows, rest, work, start, end, line, arc, length, rng, lay
        )
    selected, short_widths = short_hairs(
        rows, rest, work, start, end, length, root, rng, envelope, shorts
    )
    if lay:
        laid, laid_widths = lay_short_layer(
            rows,
            rest,
            work,
            start,
            end,
            length,
            root,
            rng,
            envelope,
            support,
            selected,
            lay,
        )
        laid_count = int(np.sum(rows[laid, 2] == 0))
        selected = np.r_[selected, laid]
        short_widths.extend(laid_widths)
    moved_roots = np.zeros(len(rows), bool)
    planting = {}
    if stagger:
        moved_roots, planting = stagger_follicles(
            rows, rest, work, envelope, rng, stagger
        )
    contact = fit_skin(rows, rest, work, envelope)
    width_zone = weight[hair] * (1 - smooth(1.3, 6.9, t))
    width_zone *= smooth(0.0023, 0.0072, rest[start[hair], 3])
    if lay:
        wedge = np.exp(-0.5 * ((x - 943 + 0.16 * (y - 206)) / 10.7) ** 2)
        recover = smooth(987, 1024, x)
        width_zone *= np.clip(1 + lay * (0.68 * wedge - 0.88 * recover), 0.08, 1.85)
    if stagger:
        width_zone *= np.clip(
            1
            + stagger
            * (
                0.36 * np.exp(-0.5 * ((x - 946) / 11) ** 2)
                - 0.85 * smooth(990, 1022, x)
            ),
            0.12,
            1.6,
        )
    fine = np.clip(0.70 + 0.16 * np.sin(phase) + 0.48 * (rng[:, 0] - 0.5), 0.22, 0.95)
    factor = np.clip(1 - feather * width_zone * fine[hair], 0.145, 1.0)
    work[near, 3] *= factor
    for segment, widths in short_widths:
        work[segment, 3] = widths
    other = np.ones(len(rows), bool)
    other[selected] = False
    assert np.array_equal(work[start[~moved_roots], :3], rest[start[~moved_roots], :3])
    assert np.array_equal(work[end[other], :3], rest[end[other], :3])
    assert np.array_equal(work[rest[:, 2] <= 157.0], rest[rest[:, 2] <= 157.0])
    assert np.isfinite(work).all() and np.all(work[:, 3] > 0)
    changed = np.maximum.reduceat(rest[:, 3] - work[:, 3], start)
    _, _, _, _, final_length, _ = stations(rows, work)
    return {
        "parent": PARENT,
        "feather": feather,
        "gather": gather,
        "shorts": shorts,
        "lay": lay,
        "part_render_roots_with_brush_mask_over_20_percent": swept_roots,
        "laid_short_render_fibres": laid_count,
        "stagger": stagger,
        "roots_preserved": int(np.sum(~moved_roots)),
        "planting": planting,
        "contact": contact,
        "new_short_render_fibres": int(np.sum(rows[selected, 2] == 0)),
        "new_short_guides": int(np.sum(rows[selected, 2] == 1)),
        "new_short_lengths_cm_p10_p50_p90": np.percentile(
            final_length[selected], [10, 50, 90]
        )
        .round(2)
        .tolist()
        if len(selected)
        else [],
        "render_fibres_with_max_diameter_reduction_over_10um": int(
            np.sum((changed > 0.001) & (rows[:, 2] == 0))
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--feather", type=float, required=True)
    parser.add_argument("--gather", type=float, required=True)
    parser.add_argument("--shorts", type=float, default=0.30)
    parser.add_argument("--lay", type=float, default=0.0)
    parser.add_argument("--stagger", type=float, default=0.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if (
        Path(bpy.data.filepath).stem != PARENT
        or not args.name.isidentifier()
        or args.name == PARENT
    ):
        raise ValueError("Supply the editable v70 groom and a new asset name")
    if (
        not 0 <= args.feather <= 1.6
        or not 0 <= args.gather <= 1.75
        or not 0 <= args.shorts <= 0.85
        or not 0 <= args.lay <= 1.4
        or not 0 <= args.stagger <= 1.5
    ):
        raise ValueError("Groom settings outside the supported brush range")
    rows, rest = load_strands(STAGING / "Sources" / ("GA_" + PARENT + ".curves"))
    editable, coords = read_editable_scene()
    if not np.array_equal(editable, rows) or not np.allclose(
        rest, coords, atol=2.5e-5, rtol=0
    ):
        rows, rest = editable, coords
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    work = rest.copy()
    report = comb(
        rows,
        rest,
        work,
        Forehead(Scalp(face)),
        args.feather,
        args.gather,
        args.shorts,
        args.lay,
        args.stagger,
    )
    if (
        report["contact"]["controls_new_depth_over_0_35mm"]
        or report["contact"]["midpoints_new_depth_over_0_35mm"]
    ):
        raise ValueError("The adjusted fibres penetrate the forehead")
    folder = STAGING / args.name
    folder.mkdir(exist_ok=True)
    report["alembic"] = stage_geometry(folder, args.name, rows, work)
    (folder / "hairline.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    save_editable_scene(args.name, folder, rows, work)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
