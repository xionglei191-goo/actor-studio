"""Turn selected outer locks across the host's left collar in native groom space."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dress_studio_crown import read_editable_scene, save_editable_scene
from dress_studio_nape import drape_over_collar, neck_clearance
from dress_studio_temples import downward_section
from fit_studio_lob import (
    Surface,
    measure,
    sample_curves,
    stations,
    surfaces,
    triangles,
)
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry


def face_layers(rows, source):
    roots, tips, line, _, _, _ = stations(rows, source)
    section = downward_section(rows, source, line, 147.0)
    radius = np.nan_to_num(-section[:, 0])
    depth = np.nan_to_num(section[:, 1])
    long = (radius > 5.4) & (source[tips, 2] < 143.9)
    centers, depth_front = [], []
    for mid in np.arange(5.8, 11.6, 0.3):
        local = long & (abs(radius - mid) < 0.35) & (rows[:, 2] == 0)
        if local.sum() < 24:
            continue
        centers.append(mid)
        depth_front.append(np.quantile(depth[local], 0.995))
    front = np.interp(radius, centers, depth_front)
    exposed = smooth(-2.55, -0.15, depth - front) * smooth(-0.75, 1.3, depth)
    exposed *= smooth(6.1, 7.65, radius) * (1 - smooth(10.8, 11.6, radius))
    reach = 1 - smooth(143.9, 146.15, source[tips, 2])
    exposed *= reach
    # Fibres rooted together flow into the same lock. Keep finer variation
    # within a lock and vary the height at which neighbouring locks turn.
    phase = 2.2 * radius + 1.37 * depth + 0.18 * source[roots, 0]
    shell = 0.65 + 0.35 * (0.5 + 0.5 * np.sin(phase)) ** 2
    under = np.zeros(len(rows))
    # Longer shafts slightly behind the visible sheet provide the second set
    # of curls. Each occupies a real cross-section with softer outer edges.
    for r, d, rw, dw in (
        (10.05, -0.35, 0.30, 1.05),
        (9.49, 0.48, 0.39, 1.28),
        (8.83, 1.32, 0.34, 1.10),
        (8.36, 1.95, 0.30, 0.82),
    ):
        core = np.exp(-0.5 * (((radius - r) / rw) ** 2 + ((depth - d) / dw) ** 2))
        under = np.maximum(under, core)
    under *= (1 - smooth(142.7, 144.45, source[tips, 2])) * smooth(0.04, 0.32, under)
    return exposed * shell, under, radius, depth, phase


def subdivide_free_ends(rows, points, weight):
    roots, _, line, _, _, _ = stations(rows, points)
    flexible = (weight[line] > 0.001) & (points[:, 2] < 151.3)
    return subdivide_sections(rows, points, roots, flexible, 0.38)


def subdivide_sections(rows, points, roots, flexible, spacing):
    edge = np.zeros(len(points))
    edge[1:] = np.linalg.norm(np.diff(points[:, :3], axis=0), axis=1)
    edge[roots] = 0
    steps = np.where(flexible, np.clip(np.ceil(edge / spacing), 1, 10), 1).astype(np.int32)
    original = np.repeat(np.arange(len(points)), steps)
    last = np.cumsum(steps, dtype=np.int64) - 1
    sub = np.arange(len(original)) - (last - steps + 1)[original]
    frac = (sub + 1) / steps[original]
    previous = np.maximum(0, original - 1)
    out = points[original].copy()
    inter = frac < 1
    out[inter] = points[previous[inter]] + frac[inter, None] * (
        points[original[inter]] - points[previous[inter]]
    )
    counts = rows.copy()
    counts[:, 0] = np.add.reduceat(steps, roots)
    return counts, out, last


def bend(rows, rest, weight, under, radius, depth, phase, strength, layered, low_roll):
    roots, _, line, _, _, _ = stations(rows, rest)
    segments = np.zeros_like(rest[:, :3])
    segments[1:] = np.diff(rest[:, :3], axis=0)
    segments[roots] = 0
    z = rest[:, 2] - 0.5 * segments[:, 2]
    rng = np.random.default_rng(30261128)
    noise = rng.normal(0, 1, len(rows)) * (rows[:, 2] == 0)
    start = 148.9 + 0.72 * np.sin(phase) + 0.30 * (radius - 8.5) + 0.16 * noise
    length = 6.25 + 0.85 * np.cos(0.67 * phase) + 0.18 * noise
    amount = np.deg2rad(97 + 13 * np.cos(phase - 0.7) + 3.5 * noise)
    if layered:
        start -= 0.5 + 0.36 * np.sin(1.7 * depth + 0.73 * radius)
    if low_roll:
        start = 146.65 + 0.43 * np.sin(phase) + 0.13 * noise
        length = 3.84 + 0.50 * np.cos(0.78 * phase) + 0.13 * noise
    maximum = np.maximum(weight, under)
    active = np.flatnonzero(
        (maximum[line] > 0.001)
        & (z < np.maximum(start[line], 150.8))
        & (segments[:, 2] < 0.65)
    )
    s = line[active]
    turn = smooth(0, 1, (start[s] - z[active]) / length[s])
    angle = strength * weight[s] * amount[s] * turn
    # Rotate the real tangent rather than shifting the tip sideways. The lock
    # lifts and turns back around its underside while retaining shaft length.
    plane = 0.12 + 0.31 * np.sin(phase[s] + 0.65) + 0.06 * noise[s]
    dx, dy, dz = segments[active].T
    if layered:
        # Lift these locks out through the front of the longer underlayer,
        # before turning inward. Their ends cross at different depths.
        advance = np.deg2rad(51) * under[s] * smooth(0, 0.8, (150.65 - z[active]) / 5.1)
        advance *= 1 - 0.78 * smooth(0, 1, (145.1 - z[active]) / 2.7)
        if low_roll:
            advance = (
                np.deg2rad(37) * under[s] * smooth(0, 1, (148.75 - z[active]) / 3.25)
            )
            advance *= 1 - 0.65 * smooth(0, 1, (144.65 - z[active]) / 2.25)
        rotated_y = np.cos(advance) * dy - np.sin(advance) * dz
        rotated_z = np.sin(advance) * dy + np.cos(advance) * dz
        dy, dz = rotated_y, rotated_z
        turns = smooth(0, 1, (147.7 + 0.68 * np.sin(1.6 * phase[s]) - z[active]) / 5.15)
        if low_roll:
            turns = smooth(
                0, 1, (146.64 + 0.56 * np.sin(1.6 * phase[s]) - z[active]) / 3.82
            )
        angle *= 0.67 + 0.33 * smooth(7.25, 8.9, radius[s])
        angle = np.maximum(angle, np.deg2rad(103) * strength * under[s] * turns)
        plane -= 0.21 * under[s]
    hx, hy = np.cos(plane), np.sin(plane)
    h = hx * dx + hy * dy
    da = (np.cos(angle) - 1) * h - np.sin(angle) * dz
    dz2 = np.sin(angle) * h + (np.cos(angle) - 1) * dz
    offsets = np.zeros((len(rest), 3), np.float32)
    offsets[active] = np.column_stack(
        (da * hx, dy + da * hy - segments[active, 1], dz + dz2 - segments[active, 2])
    )
    summed = np.cumsum(offsets, axis=0, dtype=np.float64)
    points = rest.copy()
    points[:, :3] += summed - summed[roots][line]
    return points


def lower_rim(rows, source):
    roots, tips, line, _, _, _ = stations(rows, source)
    x, y, z = source[tips, :3].T
    cx, cz = y - 231.5, z - 155.75
    scale = (960 / np.tan(np.deg2rad(15.912776 / 2))) / (
        -0.9998948 * cx - 0.014504 * cz
    )
    col, row = 960 + x * scale, 540 - scale * (-0.014504 * cx + 0.9998948 * cz)
    columns = np.arange(628, 799, 7)
    ends = (rows[:, 2] == 0) & (row > 792)
    rim = [np.quantile(row[ends & (abs(col - c) < 10)], 0.97) for c in columns]
    lowest = np.interp(col, columns, rim)
    mass = smooth(625, 660, col) * (1 - smooth(768, 795, col))
    mass *= smooth(-8.8, -2.9, y) * smooth(-48, -8, row - lowest)
    mass *= smooth(815, 844, row)
    # Keep the longest tips of some neighbouring locks under the roll.
    mass *= 0.54 + 0.46 * (0.5 + 0.5 * np.cos(2.6 * x + 1.42 * y)) ** 0.65
    section = downward_section(rows, source, line, 146.3)
    radius = -section[:, 0]
    loose = np.zeros(len(rows), np.float32)
    rng = np.random.default_rng(341128)
    for center in (-9.2, -7.8, -6.15, -4.85, -3.5, -1.45, 0.1, 1.85, 3.65, 5.6, 6.6):
        pool = np.flatnonzero(
            (rows[:, 2] == 0)
            & (radius > 8)
            & (z < 144.45)
            & (abs(section[:, 1] - center) < 0.7)
        )
        if len(pool) < 12:
            continue
        far = np.quantile(radius[pool], 0.986)
        dist = ((radius[pool] - far) / 0.29) ** 2 + (
            (section[pool, 1] - center) / 0.49
        ) ** 2
        chosen = pool[np.argsort(dist)[: int(rng.integers(4, 9))]]
        loose[chosen] = rng.uniform(0.47, 0.89) + rng.uniform(-0.08, 0.08, len(chosen))
    return mass, loose


def roll_ends(rows, points, rim, loose):
    roots, tips, line, _, length, portion = stations(rows, points)
    remain = length[line] * (1 - portion)
    txyz = points[tips, :3]
    phase = 1.71 * txyz[:, 0] + 1.17 * txyz[:, 1]
    delta = np.zeros_like(points[:, :3])
    delta[1:] = np.diff(points[:, :3], axis=0)
    delta[roots] = 0
    edge = np.linalg.norm(delta, axis=1)
    to_tip = remain + 0.5 * edge
    ids = np.flatnonzero((rim[line] > 0.001) & (to_tip < 5.6))
    s = line[ids]
    span = 2.6 + 0.65 * np.sin(phase[s]) + 0.35 * np.cos(1.43 * phase[s])
    angle = (
        np.deg2rad(96 + 14 * np.sin(0.93 * phase[s]))
        * rim[s]
        * smooth(0, 1, 1 - to_tip[ids] / span)
    )
    az = np.deg2rad(-48 + 17 * np.sin(phase[s] + 0.7))
    hx, hy = np.cos(az), np.sin(az)
    dx, dy, dz = delta[ids].T
    hor = dx * hx + dy * hy
    dh = (np.cos(angle) - 1) * hor - np.sin(angle) * dz
    vz = np.cos(angle) * dz + np.sin(angle) * hor
    # Distribute a little additional growth along the last few centimetres.
    # Without it, rolling a lower lock would also lift its whole hem away from the shirt.
    growth = 1 + 0.18 * rim[s] * smooth(0, 1, 1 - to_tip[ids] / 5.5)
    offsets = np.zeros_like(delta)
    offsets[ids] = (
        growth[:, None] * np.column_stack((dx + dh * hx, dy + dh * hy, vz)) - delta[ids]
    )
    summed = np.cumsum(offsets, axis=0, dtype=np.float64)
    points[:, :3] += summed - summed[roots][line]
    accents = np.flatnonzero((loose[line] > 0) & (points[:, 2] < 149))
    s = line[accents]
    t = np.clip((148.9 - points[accents, 2]) / np.maximum(3, 148.9 - txyz[s, 2]), 0, 1)
    arc = np.maximum(0, np.sin(np.pi * t)) ** 1.3
    points[accents, 0] -= loose[s] * (arc + 0.23 * t * t)
    points[accents, 1] += loose[s] * (0.30 + 0.19 * np.cos(phase[s])) * arc


def collar_underlayer(rows, points):
    tips = np.cumsum(rows[:, 0], dtype=np.int64) - 1
    x, y, z = points[tips, :3].T
    cx, cz = y - 231.5, z - 155.75
    scale = (960 / np.tan(np.deg2rad(15.912776 / 2))) / (
        -0.9998948 * cx - 0.014504 * cz
    )
    col = 960 + x * scale
    row = 540 - scale * (-0.014504 * cx + 0.9998948 * cz)
    phase = 1.34 * x + 0.88 * y + 0.31 * np.sin(2.16 * x - 1.0 * y)
    silhouette = np.interp(
        col,
        [630, 647, 662, 680, 698, 721, 744, 764, 784, 800],
        [859, 877, 888, 900, 909, 917, 916, 904, 883, 865],
    )
    silhouette += 6.3 * np.sin(phase) - 3 * np.cos(1.54 * phase)
    room = np.clip((silhouette - row) / scale, 0, 2.45)
    # The shirt slopes down in front of the shoulder. Grow the deeper locks
    # into that space, where they remain visible below the swept front layer.
    bank = smooth(637, 668, col) * (1 - smooth(773, 799, col)) * smooth(817, 847, row)
    bank *= smooth(-5.5, -2.0, y) * (1 - smooth(3.1, 5.6, y))
    bank *= 0.67 + 0.33 * (0.5 + 0.5 * np.sin(phase)) ** 0.7
    return bank, room, phase


def drape_underlayer(rows, points, bank, growth, phase):
    _, _, line, along, length, _ = stations(rows, points)
    span = 4.25 + 0.65 * np.sin(phase + 0.5)
    ids = np.flatnonzero((bank[line] > 0.001) & (along > length[line] - span[line]))
    s = line[ids]
    t = np.clip(1 - (length[s] - along[ids]) / span[s], 0, 1)
    w = bank[s] * smooth(0, 0.32, t)
    hook = smooth(0.63, 1, t)
    grow = growth[s]
    points[ids, 2] -= w * grow * (1.34 * t**1.20 - 0.39 * hook)
    points[ids, 1] += (
        w * (0.82 + 0.57 * grow + 0.48 * np.sin(phase[s])) * (t**1.16 - 0.25 * hook)
    )
    points[ids, 0] += (
        w
        * (0.35 + 0.33 * grow + 0.25 * np.cos(phase[s]))
        * (0.32 * t * t + 0.68 * hook)
    )


def in_portrait(col, row, depth):
    focal = 960 / np.tan(np.deg2rad(15.912776 / 2))
    cx = depth - 231.5
    vertical = (540 - row) / focal
    cz = cx * (0.014504 - 0.9998948 * vertical) / (0.9998948 + 0.014504 * vertical)
    return np.column_stack(
        ((col - 960) * (-0.9998948 * cx - 0.014504 * cz) / focal, depth, 155.75 + cz)
    )


def rounded_drape(rows, points, bank, phase):
    roots, ends, line, along, length, portion = stations(rows, points)
    tip = points[ends, :3]
    cx, cz = tip[:, 1] - 231.5, tip[:, 2] - 155.75
    scale = (960 / np.tan(np.deg2rad(15.912776 / 2))) / (
        -0.9998948 * cx - 0.014504 * cz
    )
    col = 960 + tip[:, 0] * scale
    source = (rows[:, 2] == 0) & (bank > 0.48) & (tip[:, 1] > -4)
    quantiles = np.linspace(0, 1, 33)
    rank = np.interp(col, np.quantile(col[source], quantiles), quantiles)
    # Distribute the existing dense bands of tips across the front of the
    # collar. The front surface of the real shirt recedes 2–3 cm here.
    target_col = np.interp(
        rank,
        [0, 0.04, 0.15, 0.30, 0.5, 0.69, 0.84, 0.95, 1],
        [646, 657, 672, 688, 711, 733, 752, 771, 786],
    )
    rng = np.random.default_rng(361128)
    scatter = rng.normal(0, 1, len(rows)) * (rows[:, 2] == 0)
    target_col += 2.5 * np.sin(1.2 * phase) + 2.1 * scatter
    outline = np.interp(
        target_col,
        [642, 655, 670, 684, 702, 721, 741, 758, 773, 790],
        [868, 881, 893, 906, 917, 921, 916, 905, 891, 870],
    )
    # The longest few fibres give the low edge a soft transition into the shirt.
    outline -= (
        3.5 + 6.3 * (1 + np.sin(phase)) + 4.2 * np.cos(1.35 * phase) + 3.5 * scatter
    )
    end_depth = np.clip(
        1.85 + 0.56 * tip[:, 1] + 0.55 * np.cos(phase) + 0.12 * scatter, 1.30, 4.95
    )
    belly = in_portrait(target_col, outline, end_depth + 0.59 + 0.26 * np.sin(phase))
    tip_target = in_portrait(
        target_col + 9 + 5.1 * np.sin(phase + 0.68),
        outline - 6.4 - 4.5 * np.cos(phase),
        end_depth,
    )
    span = 5.4 + 0.68 * np.sin(phase) + 0.18 * scatter
    candidate = np.flatnonzero(bank > 0.001)
    t0 = np.clip(1 - span[candidate] / np.maximum(0.01, length[candidate]), 0, 1)
    anchor = np.zeros((len(rows), 3))
    direction = np.zeros_like(anchor)
    start = sample_curves(points[:, :3], portion, line, roots, ends, candidate, t0)
    previous = sample_curves(
        points[:, :3],
        portion,
        line,
        roots,
        ends,
        candidate,
        np.maximum(0, t0 - 0.45 / np.maximum(0.01, length[candidate])),
    )
    anchor[candidate] = start
    direction[candidate] = (start - previous) / np.maximum(
        0.02, np.linalg.norm(start - previous, axis=1)
    )[:, None]
    ids = np.flatnonzero((bank[line] > 0.001) & (along > length[line] - span[line]))
    s = line[ids]
    t = np.clip(1 - (length[s] - along[ids]) / span[s], 0, 1)
    split = 0.78
    pre = t < split
    u = np.where(pre, t / split, (t - split) / (1 - split))
    a = np.where(pre[:, None], anchor[s], belly[s])
    b = np.where(pre[:, None], belly[s], tip_target[s])
    cross = np.column_stack(
        (
            1.65 + 0.33 * np.sin(phase[s]),
            -0.52 - 0.22 * np.cos(phase[s]),
            -0.14 + 0.12 * np.cos(phase[s]),
        )
    )
    da = np.where(
        pre[:, None],
        direction[s] * (0.86 * np.linalg.norm(belly[s] - anchor[s], axis=1))[:, None],
        cross * ((1 - split) / split),
    )
    db = np.where(pre[:, None], cross, np.array([0.21, -0.73, 0.61]))
    u2, u3 = u * u, u * u * u
    dest = (2 * u3 - 3 * u2 + 1)[:, None] * a + (u3 - 2 * u2 + u)[:, None] * da
    dest += (-2 * u3 + 3 * u2)[:, None] * b + (u3 - u2)[:, None] * db
    blend = bank[s] * smooth(0, 0.19, t) * smooth(-5.65, -2.75, tip[s, 1])
    points[ids, :3] += blend[:, None] * (dest - points[ids, :3])


def check_and_fit(rows, rest, points, weight, collision_surfaces=None):
    roots, ends, line, _, initial_length, _ = stations(rows, rest)
    fixed = (weight[line] <= 0.001) | (rest[:, 2] > 151.4)
    fixed[roots] = True
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    mesh = triangles([face], skin=True)
    neck = {
        side: Surface(
            mesh, np.arange(-9.1, 8.7, 0.10), np.arange(140.4, 152.6, 0.10), 0, side
        )
        for side in (-1, 1)
    }
    ears, shirt = collision_surfaces or surfaces()
    freeform = points.copy()
    for _ in range(12):
        neck_clearance(rows, points, neck, True)
        drape_over_collar(rows, points, shirt)
        points[fixed] = rest[fixed]
        contact = neck_clearance(rows, points, neck, False)
        clothes = measure(rows, points, ears, shirt)
        if not (
            contact["crossings_over_0_35mm"]
            or clothes["shirt_sample_crossings"]
            or clothes["ear_sample_crossings"]
        ):
            break
    else:
        raise ValueError((contact, clothes))
    movement = np.linalg.norm(points[:, :3] - rest[:, :3], axis=1)
    moved = np.maximum.reduceat(movement, roots) > 0.1
    shifted = moved & (rows[:, 2] == 0)
    length_change = (stations(rows, points)[4] - initial_length)[shifted]
    assert np.isfinite(points).all() and np.array_equal(rest[:, 3], points[:, 3])
    assert np.array_equal(rest[roots], points[roots]) and np.array_equal(
        rest[fixed], points[fixed]
    )
    return {
        "render_strands": int((rows[:, 2] == 0).sum()),
        "guides": int((rows[:, 2] == 1).sum()),
        "points": len(points),
        "fully_preserved_points": int(fixed.sum()),
        "render_moved_over_1mm": int(shifted.sum()),
        "guides_moved_over_1mm": int((moved & (rows[:, 2] == 1)).sum()),
        "median_tip_shift_xyz_cm": np.round(
            np.median((points[ends, :3] - rest[ends, :3])[shifted], axis=0) if shifted.any() else np.zeros(3), 3
        ).tolist(),
        "p95_absolute_length_change_cm": round(
            float(np.percentile(abs(length_change), 95)) if length_change.size else 0., 5
        ),
        "max_contact_correction_cm": round(
            float(np.linalg.norm(points[:, :3] - freeform[:, :3], axis=1).max()), 4
        ),
        "neck": contact,
        "ear_and_shirt": clothes,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--strength", type=float, default=1.0)
    cli.add_argument("--layered", action="store_true")
    cli.add_argument("--low-roll", action="store_true")
    cli.add_argument("--soft-hem", action="store_true")
    cli.add_argument("--collar-drape", action="store_true")
    cli.add_argument("--rounded-drape", action="store_true")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    base = "StudioNape29"
    if Path(bpy.data.filepath).stem != base or not 0 < args.strength < 2.25:
        raise ValueError(
            "Open StudioNape29.blend and choose a positive curl strength below 2.25"
        )
    original_objects = set(bpy.context.scene.objects)
    rows, source = load_strands(STAGING / "Sources" / ("GA_" + base + ".curves"))
    authored_rows, authored = read_editable_scene()
    if (
        not np.array_equal(rows, authored_rows)
        or not np.allclose(authored[:, :3], source[:, :3], rtol=0, atol=2.5e-5)
        or not np.allclose(authored[:, 3], source[:, 3], rtol=0, atol=2e-8)
    ):
        rows, source = authored_rows, authored
    weight, under, radius, depth, phase = face_layers(rows, source)
    if not args.layered:
        under.fill(0)
    if args.low_roll:
        tips = np.cumsum(rows[:, 0], dtype=np.int64) - 1
        weight *= 1 - 0.82 * smooth(143.85, 145.35, source[tips, 2])
        # A few outer locks cross the lower left of the target. Most of the
        # deeper hair there stays dark behind them.
        under *= 0.64 + 0.21 * np.cos(2.3 * radius + 0.7 * depth)
    affected = np.maximum(weight, under)
    if args.soft_hem:
        rim, loose = lower_rim(rows, source)
        affected = np.maximum(affected, np.maximum(rim, loose))
    if args.collar_drape or args.rounded_drape:
        bank, growth, drape_phase = collar_underlayer(rows, source)
        affected = np.maximum(affected, bank)
    rows, rest, original_ids = subdivide_free_ends(rows, source, affected)
    points = bend(
        rows,
        rest,
        weight,
        under,
        radius,
        depth,
        phase,
        args.strength,
        args.layered,
        args.low_roll,
    )
    if args.soft_hem:
        roll_ends(rows, points, rim, loose)
    if args.rounded_drape:
        rounded_drape(rows, points, bank, drape_phase)
    elif args.collar_drape:
        drape_underlayer(rows, points, bank, growth, drape_phase)
    report = check_and_fit(rows, rest, points, affected)
    right = source[:, 0] >= 0
    upper = source[:, 2] > 151.4
    for label, mask in (("right_half", right), ("above_shoulder", upper)):
        assert np.array_equal(points[original_ids[mask]], source[mask])
        report["unaltered_" + label + "_original_points"] = int(mask.sum())
    if args.soft_hem:
        report["rolled_under_strands"] = int(((rows[:, 2] == 0) & (rim > 0.18)).sum())
        report["isolated_outer_fibres"] = int((loose > 0).sum())
    if args.collar_drape or args.rounded_drape:
        report["draped_underlayer_strands"] = int(
            ((rows[:, 2] == 0) & (bank * growth > 0.20)).sum()
        )
        report["rounded_drape"] = args.rounded_drape
    for obj in set(bpy.context.scene.objects) - original_objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    report.update(
        {
            "from": base,
            "strength": args.strength,
            "layered": args.layered,
            "low_roll": args.low_roll,
            "original_points": len(source),
            "alembic": stage_geometry(out, args.name, rows, points),
        }
    )
    (out / "curl.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_editable_scene(args.name, out, rows, points)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
