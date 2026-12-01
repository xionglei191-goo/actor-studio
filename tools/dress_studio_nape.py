"""Layer the ends of the host's collarbone cut in native groom centimetres."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dress_studio_crown import save_editable_scene
from dress_studio_temples import downward_section
from fit_studio_lob import (
    Surface,
    clear_segments,
    fit_clearance,
    measure,
    stations,
    surfaces,
    triangles,
)
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry


def depth_layers(rows, section, tips, eligible):
    """Order fibres from the neck out within each local section of the cut."""
    side = np.where(section[:, 0] < 0, -1, 1)
    depth = 0.56 * tips[:, 1] + 0.44 * section[:, 1]
    radius = abs(section[:, 0])
    layer = np.zeros(len(rows), np.float32)
    bins = np.arange(-15, 10, 1.25)
    for direction in (-1, 1):
        valid = eligible & (side == direction)
        sampled = valid & (rows[:, 2] == 0)
        centers, low, high = [], [], []
        for center in bins:
            local = sampled & (abs(depth - center) < 1.35)
            if local.sum() < 60:
                continue
            near, far = np.quantile(radius[local], [0.10, 0.90])
            centers.append(center)
            low.append(near)
            high.append(far)
        inner = np.interp(depth[valid], centers, low)
        outer = np.interp(depth[valid], centers, high)
        layer[valid] = np.clip(
            (radius[valid] - inner) / np.maximum(outer - inner, 0.36), 0, 1
        )
    return side, depth, layer


def cut_to_length(rows, source, line, along, length, cut):
    """Cut along each existing polyline and taper its new last few centimetres."""
    starts = np.cumsum(rows[:, 0], dtype=np.int64) - rows[:, 0]
    ends = starts + rows[:, 0] - 1
    target = length - cut
    j = np.flatnonzero(
        (line[:-1] == line[1:])
        & (cut[line[1:]] > 0.02)
        & (along[:-1] < target[line[1:]])
        & (along[1:] >= target[line[1:]])
    )
    ids = line[j]
    new_ends = ends.copy()
    new_ends[ids] = j + 1
    points = source.copy()
    mix = (target[ids] - along[j]) / np.maximum(along[j + 1] - along[j], 1e-8)
    points[j + 1] = source[j] + mix[:, None] * (source[j + 1] - source[j])
    keep = np.flatnonzero(np.arange(len(points)) <= new_ends[line])
    points = points[keep]
    retained = line[keep]
    distance_to_cut = target[retained] - along[keep]
    taper_length = 1.9 + np.minimum(cut[retained], 2.8) * 0.46
    fade = (1 - smooth(0, taper_length, distance_to_cut)) * (cut[retained] > 0.02)
    points[:, 3] += fade * (source[ends[retained], 3] - points[:, 3])
    output = rows.copy()
    output[:, 0] = new_ends - starts + 1
    return output, points, keep


def open_outer_layers(points, layer, retained, along, front, long_layer, strength):
    """Fan the outer locks to the measured silhouette without moving their follicles."""
    x, y, z = points[:, :3].T.copy()
    side = np.sign(x)
    left = side < 0
    heights = [
        138.7,
        140.1,
        141.4,
        142.9,
        144.6,
        146.4,
        148.9,
        151.4,
        153.5,
        155.5,
        157.7,
        159.6,
        161.8,
    ]
    # Centimetres at the studio portrait scale. The source is especially narrow
    # behind its tucked ear. The opposite side narrows above a rounder hem.
    left_extra = np.interp(
        z,
        heights,
        [0.25, 1.55, 2.2, 2.55, 2.40, 2.15, 2.60, 2.47, 2.43, 2.12, 1.50, 0.61, 0.0],
    )
    right_extra = np.interp(
        z,
        heights,
        [0.18, 0.98, 1.65, 1.36, 0.48, -0.22, -0.43, -0.38, -0.35, 0.0, 0.0, 0.0, 0.0],
    )
    left_shell = np.interp(
        z,
        [139, 142, 145, 148, 150, 153, 157, 161.8],
        [7.7, 8.1, 8.5, 7.9, 8.1, 8.9, 9.1, 8.4],
    )
    right_shell = np.interp(
        z, [139, 142, 145, 148, 152, 155, 161.8], [7.8, 8.7, 9.6, 9.8, 10.6, 10.6, 9.0]
    )
    shell = smooth(0.55, 0.98, abs(x) / np.where(left, left_shell, right_shell))
    rear = 1 - smooth(-1.8, 2.0, y)
    upper_tuck = smooth(152.8, 155.1, z)
    held = smooth(0.65, 4.0, along) * (1 - upper_tuck * (1 - rear)) * (z < 161.8)
    # Keep the camera-facing right temple, the part and the upper frontal bank intact.
    held *= np.where(left, 1.0, 1 - smooth(153.4, 155.0, z))
    grow = held * shell * strength
    points[:, 0] += side * grow * np.where(left, left_extra, right_extra)
    release = np.exp(-(((z - 150.8) / 2.55) ** 2)) * left
    points[:, 1] += grow * release * (0.65 + 0.55 * front[retained])
    tail = 1 - smooth(140.4, 146.5, z)
    points[:, 2] -= grow * tail * (0.28 + 0.72 * long_layer[retained])
    points[:, 1] += grow * tail * (0.2 + 0.65 * front[retained]) * layer[retained]


def round_lower_locks(rows, points, weight, layer, side, depth, turn, rng):
    """Comb through the inherited elbow in the donated long style below each ear."""
    roots, ends, line, along, _, _ = stations(rows, points)
    a = downward_section(rows, points, line, 153.8)
    upper = downward_section(rows, points, line, 155.2)
    eligible = (weight > 0.03) & np.isfinite(a[:, 0]) & (points[ends, 2] < 147)
    upper = np.where(np.isfinite(upper), upper, a)
    tips = points[ends, :3].copy()
    shell = smooth(4.8, 8.5, abs(tips[:, 0]))
    tips[:, 0] += side * shell * np.where(side < 0, 0.24, -0.68)
    span = 153.8 - tips[:, 2]
    height = np.maximum(4, span)
    front = smooth(-7, 4, depth)
    phase = 2.15 * depth + 0.55 * points[roots, 1] + 0.8 * layer
    # At the top, follow the hair coming around the ear. At the bottom, rotate
    # each lock back into the neck by a different amount so the ends overlap.
    tangent = np.clip((a - upper) / 1.4, -0.54, 0.54)
    start_slope = (1 - 0.70 * shell) * side * tangent[:, 0] - 0.15 * shell
    end_slope = -(0.25 + 0.43 * layer) * (0.90 + 0.32 * np.cos(phase))
    start_derivative = (
        np.column_stack((side * start_slope, tangent[:, 1])) * height[:, None]
    )
    end_derivative = (
        np.column_stack((side * end_slope, 0.21 * np.sin(phase) + 0.18 * turn))
        * height[:, None]
    )
    ids = np.flatnonzero(eligible[line] & (points[:, 2] < 153.8) & (along > 0.6))
    strands = line[ids]
    t = np.clip((153.8 - points[ids, 2]) / height[strands], 0, 1)
    t2, t3 = t * t, t * t * t
    curve = (2 * t3 - 3 * t2 + 1)[:, None] * a[strands]
    curve += (t3 - 2 * t2 + t)[:, None] * start_derivative[strands]
    curve += (-2 * t3 + 3 * t2)[:, None] * tips[strands, :2]
    curve += (t3 - t2)[:, None] * end_derivative[strands]
    arc = np.sin(np.pi * t)
    waist = arc * np.exp(-(((t - 0.40) / 0.24) ** 2))
    r = layer[strands]
    sg = side[strands]
    curve[:, 0] += sg * (
        -(0.25 + 0.73 * (sg < 0)) * waist * shell[strands]
        + (0.16 + 0.16 * r) * arc * np.sin(3.8 * t + phase[strands])
    )
    curve[:, 1] += arc * (
        (0.18 + 0.23 * r) * np.cos(3.6 * t + phase[strands]) + 0.55 * front[strands]
    )
    # Sub-millimetre spread through the shaft opens into a few millimetres at
    # the end. The motion guides follow the centre of the same local locks.
    noise = rng.normal(0, [0.11, 0.16], (len(rows), 2)) * (rows[:, 2:3] == 0)
    curve += (t**1.5)[:, None] * noise[strands]
    blend = weight[strands] * smooth(0, 0.19, t) * smooth(0.6, 1.8, along[ids]) * 0.91
    points[ids, :2] += blend[:, None] * (curve - points[ids, :2])
    points[ids, 3] *= 1 - 0.29 * weight[strands] * smooth(0.65, 1, t)
    return int((eligible & (rows[:, 2] == 0)).sum())


def finish_perimeter(rows, points, weight, depth, layer, rng):
    roots, ends, line, along, _, _ = stations(rows, points)
    ids = np.flatnonzero(
        (points[:, 2] > 137.4)
        & (points[:, 2] < 155.0)
        & (along > 0.65)
        & (weight[line] > 0)
    )
    strands = line[ids]
    x, y, z = points[ids, :3].T.copy()
    side = np.sign(x)
    camera_x = y + 4.5 - 236.0
    camera_z = z - 15.25 - 140.5
    distance = -0.9998948 * camera_x - 0.014504 * camera_z
    scale = (960 / np.tan(np.deg2rad(15.912776 / 2))) / distance
    row = 540 - scale * (-0.014504 * camera_x + 0.9998948 * camera_z)
    col = 960 + x * scale
    # Sketch measured against the eyes-and-chin-aligned photograph. Only
    # the outer bank receives the full offset. The exported result is 3D.
    levels = [456, 510, 550, 570, 605, 640, 675, 710, 745, 780, 815, 840, 875, 910, 935]
    left = np.interp(
        row,
        levels,
        [611, 617, 615, 628, 630, 613, 608, 601, 617, 615, 632, 641, 667, 700, 712],
    )
    right = np.interp(
        row,
        levels,
        [
            1290,
            1302,
            1302,
            1308,
            1298,
            1295,
            1291,
            1292,
            1295,
            1303,
            1300,
            1302,
            1287,
            1260,
            1250,
        ],
    )
    inside = np.where(side < 0, col - left, right - col)
    outside = 1 - smooth(4, 104, inside)
    desired_left = np.interp(
        row, levels, [0, 0, 1, 1, -6, -30, -36, -23, -18, -13, 14, 18, 6, 0, 0]
    )
    desired_right = np.interp(
        row,
        levels,
        [0, -7, -12, -16, -17, -26, -31, -36, -38, -29, -20, -17, -12, -3, 0],
    )
    displacement = np.where(side < 0, desired_left, desired_right) / scale
    fade = smooth(0.65, 2.6, along[ids]) * (1 - smooth(153.8, 155, z))
    points[ids, 0] += side * outside * fade * 0.94 * displacement

    # Narrow neighbouring locks catch the studio softbox at different heights.
    # Work in centimetres across the section so adjacent fibres stay together.
    end_height = points[ends, 2][strands]
    t = np.clip((153.7 - z) / np.maximum(4.0, 153.7 - end_height), 0, 1)
    arch = np.sin(np.pi * t)
    phase = (
        3.67 * depth[strands] + 0.84 * points[roots[strands], 0] + 1.3 * layer[strands]
    )
    flow = fade * weight[strands] * (0.52 + 0.48 * layer[strands])
    points[ids, 0] += (
        flow
        * side
        * arch
        * (0.22 * np.sin(5.3 * t + phase) + 0.09 * np.sin(4.5 * t + 1.81 * phase))
    )
    points[ids, 1] += (
        flow
        * arch
        * (0.46 * np.cos(4.5 * t + phase) + 0.16 * np.sin(6.2 * t + 1.57 * phase))
    )

    # Peel small families of real surface hairs away from adjacent locks.
    # Their tips settle back towards the collar at separately chosen angles.
    section = downward_section(rows, points, line, 146.3)
    pick = (weight > 0.5) & (rows[:, 2] == 0) & np.isfinite(section[:, 0])
    lift = np.zeros(len(rows))
    swing = np.zeros(len(rows))
    for hand in (-1, 1):
        for center in (-11.5, -9.2, -7.1, -5.7, -4.0, -2.1, -0.7, 1.4, 3.15, 5.8):
            pool = np.flatnonzero(
                pick & (hand * section[:, 0] > 0) & (abs(section[:, 1] - center) < 0.76)
            )
            if len(pool) < 12:
                continue
            radius = np.quantile(hand * section[pool, 0], 0.94)
            dist = ((hand * section[pool, 0] - radius) / 0.29) ** 2 + (
                (section[pool, 1] - center) / 0.5
            ) ** 2
            chosen = pool[np.argsort(dist)[: int(rng.integers(4, 10))]]
            lift[chosen] = rng.uniform(0.36, 0.88) + rng.uniform(
                -0.10, 0.10, len(chosen)
            )
            swing[chosen] = rng.uniform(-0.85, 0.85)
    loose = lift[strands] > 0
    points[ids, 0] += flow * side * lift[strands] * (arch + 0.34 * t)
    points[ids, 1] += flow * swing[strands] * arch
    points[ids, 3] *= 1 - 0.28 * loose * smooth(0.15, 0.9, t)
    return int(np.count_nonzero(lift))


def sweep_over_ear(rows, points):
    """Keep a layer of the host's long hair in front of the sharp ear tuck."""
    roots, ends, line, along, _, _ = stations(rows, points)
    top = downward_section(rows, points, line, 159.0)
    tuck = downward_section(rows, points, line, 156.3)
    long = (points[ends, 2] < 146.8) & np.isfinite(top[:, 0]) & np.isfinite(tuck[:, 0])
    valid = np.flatnonzero(long & (top[:, 0] < -7.0) & (tuck[:, 0] < -7.8))
    v = top[valid, 1]
    cross_x, cross_y = tuck[valid].T
    lift = np.zeros(len(rows), np.float32)
    lift[valid] = (
        smooth(-0.35, 0.95, v)
        * (1 - smooth(3.0, 3.85, v))
        * smooth(7.8, 8.35, -cross_x)
        * (1 - smooth(-4.15, -3.55, cross_y))
    )
    ids = np.flatnonzero((lift[line] > 0.002) & (points[:, 2] < 160.6) & (along > 0.7))
    strands = line[ids]
    z = points[ids, 2].copy()
    levels = [139, 141.5, 144.0, 146.4, 149.0, 152.5, 155.8, 157.5, 159.0, 160.6]
    # Follow the upper ear in front, then let each lock fall behind the lobe.
    # The deepest turn depends on where the shaft crosses the upper section.
    outer = np.clip((-tuck[strands, 0] - 8.0) / 2.7, 0, 1)
    phase = 1.8 * top[strands, 1] + 2.5 * outer + 0.35 * points[roots[strands], 0]
    band = np.interp(z, levels, [0.35, 0.65, 0.82, 0.92, 0.95, 1, 1, 0.96, 0.38, 0])
    weight = lift[strands] * band * smooth(0.7, 2.0, along[ids])
    envelope = np.interp(
        z, levels, [8.7, 8.75, 8.0, 7.7, 7.5, 7.7, 7.9, 7.95, 7.9, 8.0]
    )
    envelope += 1.95 * outer + 0.24 * np.sin(phase + 0.53 * (z - 148))
    desired_depth = np.interp(
        z, levels, [2.9, 3.15, 2.8, 0.35, -0.45, 0.95, 2.3, 2.7, 2.7, 1.8]
    )
    desired_depth += (top[strands, 1] - 1.35) * 0.55 + 0.48 * np.cos(phase + 0.33 * z)
    points[ids, 0] += weight * (-envelope - points[ids, 0])
    points[ids, 1] += weight * (desired_depth - points[ids, 1])
    return lift


def comb(
    rows,
    source,
    strength,
    reference_volume=False,
    curved_ends=False,
    finish=False,
    ear_sweep=False,
):
    starts, ends, line, along, length, _ = stations(rows, source)
    tips = source[ends, :3]
    section = downward_section(rows, source, line, 148.1)
    valid_section = np.isfinite(section[:, 0])
    section = np.where(valid_section[:, None], section, tips[:, :2])
    eligible = valid_section & (length > 12) & (tips[:, 2] < 147.1)
    side, depth, layer = depth_layers(rows, section, tips, eligible)
    weight = eligible * smooth(2.15, 5.25, abs(section[:, 0]))
    weight *= 1 - smooth(144.6, 147.1, tips[:, 2])
    root = source[starts]
    # Adjacent locks share a bend, while front and back layers turn at
    # different heights. The two sides start from different ear tucks.
    path = depth + 0.24 * root[:, 0] + 0.16 * root[:, 1] + 1.1 * (side < 0)
    knots = [-16, -12.7, -10.4, -8.1, -5.9, -3.65, -1.85, 0.2, 2.35, 4.9, 7.7, 10]
    spread = np.interp(
        path,
        knots,
        [-0.8, 0.4, -0.65, 1.05, -0.65, -1.15, 1.1, 0.45, -1.45, 0.65, -1.0, -1.2],
    )
    roll = np.interp(
        path,
        knots,
        [0.3, -0.35, 0.75, 1.25, -0.2, 0.85, -0.35, 1.40, 0.15, 1.05, 0.65, 0.25],
    )
    turn = np.interp(
        path,
        knots,
        [-1.45, 0.70, 1.65, -1.15, 1.1, -0.60, 1.80, -1.35, -0.85, 1.60, -1.4, -0.4],
    )
    rng = np.random.default_rng(241127)
    drift = rng.normal(0, 0.19, len(rows)) * (rows[:, 2] == 0)
    front = smooth(-5, 4, depth)
    cut = (
        weight
        * np.clip(
            0.10
            + layer**1.55 * (2.55 + 0.83 * front + 0.56 * roll)
            + 0.42 * (1 + spread) * layer
            + drift,
            0,
            4.8,
        )
        * strength
    )
    long_layer = np.interp(
        path,
        knots,
        [0.76, 0.94, 0.43, 0.89, 0.49, 1.0, 0.35, 0.90, 0.22, 0.66, 0.89, 0.43],
    )
    if reference_volume:
        cut *= 1 - 0.85 * long_layer
    if curved_ends:
        feather = rng.random(len(rows)) ** 2.4
        feather[rows[:, 2] == 1] = 1 / 3.4
        cut += weight * feather * (0.63 + 0.71 * layer)
    rows, points, keep = cut_to_length(rows, source, line, along, length, cut)
    starts, ends, line, along, _, _ = stations(rows, points)
    tip_height = points[ends, 2].copy()
    ids = np.flatnonzero((weight[line] > 0) & (points[:, 2] < 155.0) & (along > 0.6))
    strand = line[ids]
    z = points[ids, 2].copy()
    flow = smooth(0, 1, (154.7 - z) / np.maximum(154.7 - tip_height[strand], 3))
    arc = np.sin(np.pi * flow)
    outside = layer[strand]
    front_bank = front[strand]
    hand = side[strand]
    contact = smooth(0.6, 2.5, along[ids]) * weight[strand] * strength
    # Release the tucked side gradually below the ear. Its old outline
    # narrowed sharply and then jumped outward several centimetres lower.
    under_ear = (
        np.exp(-(((z - 149.4) / 2.7) ** 2)) * (hand < 0) * (0.4 + 0.6 * front_bank)
    )
    radial = under_ear * (0.68 + 0.60 * outside)
    radial += arc * (0.25 + 0.72 * roll[strand] + 0.28 * outside)
    radial += flow**1.5 * (spread[strand] + 1.55 * (outside - 0.57) - 0.32)
    if reference_volume:
        radial *= 0.60
    points[ids, 0] += contact * hand * radial
    points[ids, 1] += contact * (
        under_ear * 1.35
        + arc * (front_bank - 0.24)
        + flow**1.4 * (turn[strand] + 0.68 * (outside - 0.5))
    )
    # Let the retained underlayer reach the collar beneath the shorter surface.
    points[ids, 2] -= contact * flow**2 * 0.48 * (1 - outside) ** 2
    loose = (
        (weight > 0.55)
        & (layer > 0.55)
        & (rows[:, 2] == 0)
        & (rng.random(len(rows)) < 0.010)
    )
    lift = np.zeros(len(rows))
    lift[loose] = rng.uniform(0.26, 0.62, loose.sum())
    points[ids, 0] += contact * hand * lift[strand] * (arc + 0.4 * flow)
    points[ids, 3] *= 1 - 0.18 * loose[strand] * flow
    if reference_volume:
        open_outer_layers(points, layer, line, along, front, long_layer, strength)
    curved = (
        round_lower_locks(rows, points, weight, layer, side, depth, turn, rng)
        if curved_ends
        else 0
    )
    perimeter = (
        finish_perimeter(rows, points, weight, depth, layer, rng) if finish else 0
    )
    sweep = (
        sweep_over_ear(rows, points) if ear_sweep else np.zeros(len(rows), np.float32)
    )
    report = {
        "source": "GA_StudioTemple23",
        "strength": strength,
        "reference_volume": reference_volume,
        "lower_strands_recurved": curved,
        "perimeter_flyaway_strands": perimeter,
        "ear_sweep_render_strands": int(((sweep > 0.5) & (rows[:, 2] == 0)).sum()),
        "ear_sweep_guides": int(((sweep > 0.5) & (rows[:, 2] == 1)).sum()),
        "trimmed_over_1cm": int(((cut > 1.0) & (rows[:, 2] == 0)).sum()),
        "trimmed_over_2cm": int(((cut > 2.0) & (rows[:, 2] == 0)).sum()),
        "loose_surface_fibres": int(loose.sum()),
        "trim_cm_quantiles_10_50_90": np.round(
            np.quantile(cut[weight > 0.6], [0.1, 0.5, 0.9]), 3
        ).tolist(),
    }
    return rows, points, keep, sweep, report


def neck_clearance(rows, points, fields, correct):
    """Inspect the lower cheek and neck laterally, including space between vertices."""
    p = points[:, :3]
    starts, _, _, along, _, _ = stations(rows, points)
    same = np.ones(len(p), bool)
    same[starts] = False
    ids = np.flatnonzero(
        same
        & (p[:, 2] > 140.5)
        & (p[:, 2] < 152.5)
        & (abs(p[:, 0]) > 2.5)
        & (p[:, 1] > -9)
        & (p[:, 1] < 8.5)
    )
    # A strand begins inside the skin at its own follicle. Measure the free shaft.
    ids = ids[along[ids - 1] > 0.7]
    samples = crossings = 0
    worst = 0.0
    for side, field in fields.items():
        j = ids[p[ids, 0] * side > 0]
        delta = np.zeros(len(j), np.float32)
        for f in (0.0, 0.25, 0.5, 0.75, 1.0):
            v = p[j - 1] * (1 - f) + p[j] * f
            surface = field.at(v[:, 1], v[:, 2])
            valid = np.isfinite(surface) & (v[:, 2] > 141.1) & (v[:, 2] < 151.8)
            valid &= (v[:, 1] > -8.6) & (v[:, 1] < 8.15)
            depth = np.where(valid, surface - side * v[:, 0], -10)
            samples += int(valid.sum())
            crossings += int((depth > 0.035).sum())
            worst = max(worst, float(depth.max(initial=0)))
            delta = np.maximum(delta, depth + 0.07)
        if correct:
            push = np.zeros(len(p), np.float32)
            np.maximum.at(push, j - 1, delta)
            np.maximum.at(push, j, delta)
            p[:, 0] += side * push
    return {
        "samples": samples,
        "crossings_over_0_35mm": crossings,
        "worst_mm": round(10 * worst, 3),
    }


def tuck_low_roots(rows, points, original, roots, line):
    """Keep the short path around the ear close to its original scalp surface."""
    x, y, z = original[roots, :3].T
    bank = (
        smooth(5.65, 6.55, -x)
        * smooth(-5.0, -2.8, y)
        * (1 - smooth(4.9, 6.45, y))
        * smooth(153.7, 155.0, z)
        * (1 - smooth(158.95, 160.25, z))
    )
    # The shafts rooted beside the ear cross the front of the thick outer bank.
    # Let them grow around the ear, before rejoining the longer layers below.
    blend = bank[line] * smooth(150.45, 155.0, original[:, 2])
    ids = np.flatnonzero(blend > 0.0001)
    points[ids, :2] += blend[ids, None] * (original[ids, :2] - points[ids, :2])
    return int(((bank > 0.5) & (rows[:, 2] == 0)).sum())


def drape_over_collar(rows, points, shirt):
    p = points[:, :3]
    starts = np.cumsum(rows[:, 0], dtype=np.int64) - rows[:, 0]
    same = np.ones(len(p), bool)
    same[starts] = False
    j = np.flatnonzero(same[1:] & (np.minimum(p[:-1, 2], p[1:, 2]) < 145.0)) + 1
    delta = np.zeros(len(j), np.float32)
    for f in np.linspace(0, 1, 9):
        v = (1 - f) * p[j - 1] + f * p[j]
        x, y, z = v.T
        inside = (
            (abs(x) > 3.4) & (abs(x) < 14.7) & (y > -15.9) & (y < 9.6) & (z < 144.5)
        )
        height = np.nan_to_num(shirt.at(x, y), nan=120)
        delta = np.maximum(delta, np.where(inside, height + 0.10 - z, 0))
    push = np.zeros(len(p), np.float32)
    np.maximum.at(push, j - 1, delta)
    np.maximum.at(push, j, delta)
    p[:, 2] += push


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="StudioNape24")
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--reference-volume", action="store_true")
    parser.add_argument("--curved-ends", action="store_true")
    parser.add_argument("--finish-perimeter", action="store_true")
    parser.add_argument("--ear-sweep", action="store_true")
    parser.add_argument("--tuck-low-roots", action="store_true")
    parser.add_argument("--save-blend", action="store_true")
    args = parser.parse_args(
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    )
    if not 0 < args.strength <= 1.6:
        raise ValueError("Layering strength must be within (0, 1.6]")
    model, source = load_strands(STAGING / "Sources/GA_StudioTemple23.curves")
    base_objects = set(bpy.context.scene.objects)
    face = next(o for o in base_objects if o.type == "MESH" and "FaceMesh" in o.name)
    tree = triangles([face], skin=True)
    neck = {
        s: Surface(
            tree, np.arange(-9.1, 8.7, 0.10), np.arange(140.4, 152.6, 0.10), 0, s
        )
        for s in (-1, 1)
    }
    ears, shirt = surfaces()
    rows, points, keep, sweep, report = comb(
        model,
        source,
        args.strength,
        args.reference_volume,
        args.curved_ends,
        args.finish_perimeter,
        args.ear_sweep,
    )
    report["source_neck"] = neck_clearance(model, source, neck, False)
    roots, _, lines, along, _, _ = stations(rows, points)
    original = source[keep]
    if args.tuck_low_roots:
        report["low_root_tuck_strands"] = tuck_low_roots(
            rows, points, original, roots, lines
        )
    still = original[:, 2] >= 155.1
    if args.reference_volume:
        left_rear = (
            (original[:, 0] < 0) & (original[:, 1] < 2.1) & (original[:, 2] < 161.85)
        )
        still &= ~left_rear
    if args.ear_sweep:
        still &= ~(
            (sweep[lines] > 0.002) & (original[:, 0] < -5.5) & (original[:, 2] < 160.6)
        )
    report["neck_before_contact_fit"] = neck_clearance(rows, points, neck, False)
    fit_clearance(points[:, :3], lines, along, ears, shirt)
    clear_segments(rows, points, ears, shirt)
    points[still] = original[still]
    # Where skin meets the collar, moving a shaft off one surface can put its
    # neighbour against the other. Recheck the actual segments after both fits.
    for _ in range(12):
        neck_clearance(rows, points, neck, True)
        drape_over_collar(rows, points, shirt)
        points[still] = original[still]
        report["neck"] = neck_clearance(rows, points, neck, False)
        report["ear_and_shirt"] = measure(rows, points, ears, shirt)
        if not (
            report["neck"]["crossings_over_0_35mm"]
            or report["ear_and_shirt"]["ear_sample_crossings"]
            or report["ear_and_shirt"]["shirt_sample_crossings"]
        ):
            break
    delta = np.linalg.norm(points[:, :3] - original[:, :3], axis=1)
    moved = np.maximum.reduceat(delta, roots) > 0.1
    report.update(
        {
            "render_strands": int((rows[:, 2] == 0).sum()),
            "guides": int((rows[:, 2] == 1).sum()),
            "points": len(points),
            "fixed_upper_points": int(still.sum()),
            "upper_max_change_cm": float(abs(points[still] - original[still]).max()),
            "root_max_change_cm": float(delta[roots].max()),
            "render_moved_over_1mm": int((moved & (rows[:, 2] == 0)).sum()),
            "guides_moved_over_1mm": int((moved & (rows[:, 2] == 1)).sum()),
        }
    )
    if (
        not np.isfinite(points).all()
        or points[:, 3].min() <= 0
        or report["root_max_change_cm"] > 2e-5
    ):
        raise ValueError(f"Invalid roots or diameters: {points[:, 3].min()}, {report}")
    if (
        report["upper_max_change_cm"] > 2e-5
        or report["neck"]["crossings_over_0_35mm"]
        or report["ear_and_shirt"]["ear_sample_crossings"]
        or report["ear_and_shirt"]["shirt_sample_crossings"]
    ):
        raise ValueError(report)
    for obj in set(bpy.context.scene.objects) - base_objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    report["alembic"] = stage_geometry(out, args.name, rows, points)
    (out / "nape.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if args.save_blend:
        save_editable_scene(args.name, out, rows, points)


if __name__ == "__main__":
    main()
