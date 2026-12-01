"""Comb an asymmetric frontal wave on the host's actual scalp and forehead."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dress_studio_crown import (
    Scalp,
    front_edge,
    read_editable_scene,
    save_editable_scene,
)
from dress_studio_shoulder_curls import in_portrait, subdivide_sections
from fit_studio_lob import stations
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry

# Visible boundary of hair against forehead, aligned by the outer eyes and chin.
# Endpoints outside the measurable skin region guide the return to the temples.
COLUMNS = np.array(
    [
        720,
        740,
        760,
        780,
        800,
        820,
        840,
        860,
        880,
        900,
        920,
        940,
        960,
        980,
        1000,
        1020,
        1040,
        1060,
        1080,
        1100,
        1120,
        1140,
        1160,
        1180,
        1200,
    ]
)
SOURCE_EDGE = [
    412,
    396,
    366,
    290,
    258,
    247,
    238,
    227,
    226,
    209,
    202,
    202,
    203,
    197,
    200,
    211,
    215,
    216,
    225,
    237,
    265,
    313,
    373,
    411,
    430,
]
PHOTO_EDGE = [
    422,
    413,
    385,
    323,
    283,
    263,
    249,
    236,
    226,
    223,
    221,
    228,
    233,
    229,
    225,
    228,
    236,
    251,
    279,
    314,
    381,
    410,
    423,
    430,
    435,
]


def portrait(x, y, z):
    cx, cz = y - 231.5, z - 155.75
    scale = (960 / np.tan(np.deg2rad(15.912776 / 2))) / (
        -0.9998948 * cx - 0.014504 * cz
    )
    return 960 + x * scale, 540 - scale * (-0.014504 * cx + 0.9998948 * cz), scale


class Forehead:
    def __init__(self, scalp):
        self.scalp = scalp
        self.step = 0.085
        self.x0, self.z0 = -9.0, 155.0
        xs = np.arange(self.x0, 9.01, self.step)
        zs = np.arange(self.z0, 169.3, self.step)
        self.front = np.full((len(xs), len(zs)), np.nan, np.float32)
        for i, x in enumerate(xs):
            for j, z in enumerate(zs):
                hit = scalp.tree.ray_cast((x, 16, z), (0, -1, 0), 19)[0]
                if hit is not None:
                    self.front[i, j] = hit.y

    def front_y(self, x, z):
        u = np.clip((x - self.x0) / self.step, 0, self.front.shape[0] - 1.001)
        v = np.clip((z - self.z0) / self.step, 0, self.front.shape[1] - 1.001)
        i, j = u.astype(np.int32), v.astype(np.int32)
        a, b = u - i, v - j
        return (1 - a) * ((1 - b) * self.front[i, j] + b * self.front[i, j + 1]) + a * (
            (1 - b) * self.front[i + 1, j] + b * self.front[i + 1, j + 1]
        )

    def clearance(self, p):
        x, y, z = p[:, :3].T
        front = self.front_y(x, z)
        top = self.scalp.height(x, y)
        df = np.where(
            np.isfinite(front) & (abs(x) < 8.92) & (z >= self.z0) & (y > 1.1),
            y - front,
            -1000.0,
        )
        dz = np.where(
            np.isfinite(top) & (abs(x) < 8.15) & (y > -7.98) & (y < 9.88),
            z - top,
            -1000.0,
        )
        return np.maximum(df, dz), df > dz

    def fit(self, before, after):
        old, _ = self.clearance(before)
        dist, forward = self.clearance(after)
        valid = (old > -999) & (dist > -999)
        required = np.minimum(0.0, old)
        gap = np.where(valid, required - dist, 0.0)
        push = np.where(gap > 0.006, gap + 0.015, 0)
        after[:, 1] += np.where(forward, push, 0)
        after[:, 2] += np.where(forward, 0, push)
        return float(push.max(initial=0))

    def worse(self, before, after):
        old, _ = self.clearance(before)
        now, _ = self.clearance(after)
        valid = (old > -999) & (now > -999)
        return np.where(valid, np.maximum(np.minimum(old, 0) - now, 0), 0)


def sculpt(rows, rest, strength, lift):
    roots, ends, line, along, length, _ = stations(rows, rest)
    root = rest[roots, :3]
    rng = np.random.default_rng(391128)
    arc = np.cumsum(
        np.r_[0, np.linalg.norm(np.diff(rest[:, :3], axis=0), axis=1)], dtype=np.float64
    )
    early = np.minimum(
        np.searchsorted(arc, arc[roots] + np.minimum(1.65, length)), ends
    )
    direction = np.where(rest[early, 0] > root[:, 0], 1.0, -1.0)
    phase = 1.47 * root[:, 1] + 0.44 * root[:, 0] + 0.39 * np.sin(1.05 * root[:, 1])
    # Neighbouring follicles form small locks. Individual shafts vary slightly
    # within each lock so the reflection does not follow a single uniform arc.
    phase += rng.normal(0, 0.18, len(rows)) * (rows[:, 2] == 0)
    right = (direction > 0).astype(float)
    work = rest.copy()
    ix = np.flatnonzero(
        (rest[:, 2] > 156.0)
        & (root[line, 2] > 155)
        & (along > 0.05)
        & (length[line] > 0.6)
    )
    strand = line[ix]
    x, y, z = rest[ix, :3].T
    s = along[ix]
    ph = phase[strand]
    main = right[strand]
    wave = np.sin(ph + 0.105 * s) + 0.28 * np.sin(2.28 * ph - 0.19 * s)
    upper = smooth(159.2, 165.2, z) * smooth(-8.8, -4.9, y) * (1 - smooth(7.6, 10.0, y))
    centre = np.exp(-0.5 * ((x + 1.45) / 4.55) ** 2)
    anchored = smooth(0.05, 1.95, s) * smooth(0.6, 6.3, length[strand])
    crown = upper * centre * anchored
    # Move the visible crest toward the left and roll the larger bank up and
    # back across the part. The follicles stay on the original scanned skin.
    fold = np.exp(-0.5 * ((x + 1.35) / 2.6) ** 2) * np.exp(
        -0.5 * ((s - 2.9) / 2.6) ** 2
    )
    lifted = lift * crown
    work[ix, 0] += lifted * (-0.98 - 0.44 * main * fold + 0.17 * wave)
    work[ix, 2] += lifted * (0.94 + 0.32 * main * fold + 0.20 * wave)
    work[ix, 1] += lifted * (0.20 + 0.51 * wave - 0.13 * np.cos(0.72 * ph))
    # Drape the visible frontal lengths over the forehead in a series of
    # overlapping arcs. A centimetre of outward clearance permits a lower
    # frontal line without burying the lock below the skin.
    u, v, scale = portrait(x, y, z)
    current = np.interp(u, COLUMNS, SOURCE_EDGE)
    fore = (
        smooth(1.5, 5.95, y)
        * smooth(2.1, 6.25, root[strand, 1])
        * smooth(155.9, 158.8, z)
        * (1 - smooth(365, 435, v))
        * smooth(699, 766, u)
        * (1 - smooth(1165, 1230, u))
    )
    layer = anchored * fore * smooth(-115, -5, v - current)
    layer *= (
        np.clip(
            0.93 + 0.20 * np.sin(ph + 0.22 * s) + 0.07 * np.cos(2.7 * ph), 0.62, 1.18
        )
        * strength
    )
    inward = (
        -np.tanh(x / 0.95)
        * smooth(1.4, 5.15, abs(x))
        * (0.32 + 0.43 * smooth(-0.5, 3.6, x))
    )
    dx = inward * layer
    drop = np.clip(
        (np.interp(u + dx * scale, COLUMNS, PHOTO_EDGE) - current) / scale, 0, 2.3
    )
    work[ix, 0] += dx
    work[ix, 1] += layer * (0.43 + 0.68 * drop + 0.17 * np.sin(ph - 0.24 * s))
    work[ix, 2] -= layer * drop
    # Flow through the leading lock and back toward the right temple, with a
    # different peak on each strip of the front bank.
    roll = main * anchored * fore * smooth(1.0, 3.5, s) * (1 - smooth(6.3, 12.0, s))
    roll *= np.exp(-0.5 * ((x - 1.8) / 3.5) ** 2) * strength
    work[ix, 1] += roll * (0.37 + 0.40 * wave)
    work[ix, 2] += roll * (0.12 + 0.21 * wave)
    return work


def comb_frontal_layer(rows, rest, work, forehead, sparse=False):
    roots, ends, line, along, length, _ = stations(rows, rest)
    root = rest[roots, :3]
    rx, ry, rz = root.T
    arc = np.cumsum(
        np.r_[0, np.linalg.norm(np.diff(rest[:, :3], axis=0), axis=1)], dtype=np.float64
    )
    look = np.minimum(np.searchsorted(arc, arc[roots] + np.minimum(6.0, length)), ends)
    side = np.where(rest[look, 0] > rx, 1.0, -1.0)
    rng = np.random.default_rng(112840)
    strand_noise = rng.uniform(0, 1, len(rows))
    depth = front_edge(rx, ry, rz, rows) - ry
    leading = (
        (1 - smooth(1.45, 2.85, depth))
        * smooth(3.8, 6.5, ry)
        * smooth(7.5, 12.8, length)
    )
    leading *= 1 - smooth(4.9, 6.75, abs(rx))
    # Stationary under-hair fills the old temple and part as the outer layer
    # moves. Only the lofted shafts carry the new silhouette.
    substrate = (strand_noise < (0.79 if sparse else 0.26)) & (rz > 158.6) & (ry > 2.0)
    base_factor = np.where(substrate, 0.29 if sparse else 0.08, 1.0)
    work[:, :3] = rest[:, :3] + base_factor[line, None] * (work[:, :3] - rest[:, :3])
    selection = (leading > 0.01) & (~substrate)
    points = np.flatnonzero(
        selection[line] & (along > 0.06) & (along < 16.7) & (rest[:, 2] > 156.0)
    )
    j = line[points]
    s = along[points]
    sign = side[j]
    phase = (
        1.62 * ry[j]
        + 0.38 * rx[j]
        + 0.34 * np.cos(1.19 * ry[j])
        + 0.34 * (strand_noise[j] - 0.5)
    )
    swing = np.sin(phase + 0.19 * s)
    # Each lock rolls from its own follicle, travels across the forehead, and
    # merges into its former direction before the outer temple.
    outgoing = rx[j] + sign * (
        s * (0.59 + 0.09 * np.sin(phase)) + 0.12 * swing * smooth(0.4, 2.0, s)
    )
    x = rest[points, 0] + 0.69 * (outgoing - rest[points, 0]) * (
        1 - smooth(5.7, 13.9, s)
    )
    x -= 0.4 * sign * smooth(0.5, 3, s) * (1 - smooth(5.0, 8.0, s))
    y = 9.68 - 0.048 * x * x + 0.21 * swing
    u = portrait(x, y, rest[points, 2])[0]
    offset = (
        3.6
        + 21.5 * np.maximum(depth[j], 0)
        + 4.3 * swing
        + 1.8 * (strand_noise[j] - 0.5)
        + 16 * np.exp(-0.5 * ((s - 1.25) / 0.85) ** 2)
    )
    row = np.interp(u, COLUMNS, PHOTO_EDGE) - offset
    z = in_portrait(u, row, y)[:, 2]
    support = forehead.front_y(x, z)
    pad = 0.11 + 0.10 * (1 + np.cos(phase))
    y = np.maximum(y, np.nan_to_num(support, nan=-20) + pad)
    target = in_portrait(u, row, y)
    blend = (
        leading[j]
        * smooth(0.07, 1.58, s)
        * (1 - smooth(7.6, 16.5, s))
        * smooth(156.0, 157.0, rest[points, 2])
    )
    if sparse:
        blend *= 0.48 + 0.36 * strand_noise[j] + 0.13 * np.sin(phase + 0.21 * s)
    work[points, :3] += blend[:, None] * (target - work[points, :3])
    return int((selection & (rows[:, 2] == 0)).sum())


def grow_on_forehead(rows, rest, work, scalp):
    roots, _, line, along, _, _ = stations(rows, rest)
    old = rest[roots, :3]
    rx, ry, rz = old.T
    depth = front_edge(rx, ry, rz, rows) - ry
    field = smooth(3.9, 6.65, ry) * (1 - smooth(0.75, 3.05, depth))
    field *= smooth(157.2, 160.0, rz) * (1 - smooth(6.2, 8.0, abs(rx)))
    shift = np.zeros_like(old)
    cross = np.zeros_like(old)
    alignment = np.ones(len(rows))
    skin_error = []
    for i in np.flatnonzero(field > 0.025):
        root = old[i]
        pos, n = scalp.surface(tuple(root))
        old_hit = scalp.tree.ray_cast(
            (float(pos[0]), 19.0, float(pos[2])), (0, -1, 0), 23
        )[0]
        if old_hit is None or abs(old_hit.y - pos[1]) > 0.42:
            continue
        u, _, scale = portrait(*pos)
        inward = (
            -np.tanh(rx[i] / 1.5)
            * smooth(1.4, 5.4, abs(rx[i]))
            * (0.18 + 0.32 * smooth(-0.6, 3.4, rx[i]))
        )
        dx = inward * field[i]
        difference = np.interp(u + dx * scale, COLUMNS, PHOTO_EDGE) - np.interp(
            u, COLUMNS, SOURCE_EDGE
        )
        drop = np.clip(difference / scale, -0.015, 1.72) * field[i]
        loc, normal, _, _ = scalp.tree.ray_cast(
            (float(pos[0] + dx), 19.0, float(pos[2] - drop)), (0, -1, 0), 23
        )
        if loc is None:
            continue
        loc = np.asarray(loc)
        normal = np.asarray(normal)
        if np.dot(normal, n) < 0.50:
            continue
        # Retain each real follicle's signed embedding in skin and rotate the
        # first centimetres of the shaft along with its local surface normal.
        offset = float(np.dot(root - pos, n))
        fitted = loc + offset * normal
        for _ in range(2):
            check, cn = scalp.surface(tuple(fitted))
            fitted += cn * (offset - np.dot(fitted - check, cn))
        newpos, nn = scalp.surface(tuple(fitted))
        skin_error.append(abs(float(np.dot(fitted - newpos, nn)) - offset))
        shift[i] = fitted - root
        cross[i] = np.cross(n, normal)
        alignment[i] = np.dot(n, normal)
    moved = np.linalg.norm(shift, axis=1) > 0.00001
    ix = np.flatnonzero(moved[line] & (along < 13.9) & (rest[:, 2] > 156.0))
    j = line[ix]
    s = along[ix]
    radial = work[ix, :3] - old[j]
    first = np.cross(cross[j], radial)
    rotation = first + np.cross(cross[j], first) / (1 + alignment[j, None])
    # The substituted local tangent frame only follows the proximal strand.
    rot_weight = 1 - smooth(2.4, 6.5, s)
    w = (1 - smooth(3.4, 13.9, s)) * smooth(156.0, 157.1, rest[ix, 2])
    work[ix, :3] += w[:, None] * (shift[j] + rot_weight[:, None] * rotation)
    work[roots[moved], :3] = old[moved] + shift[moved]
    return {
        "moved_follicles": int(moved.sum()),
        "moved_render_follicles": int((moved & (rows[:, 2] == 0)).sum()),
        "max_root_slide_cm": round(float(np.linalg.norm(shift, axis=1).max()), 4),
        "max_root_embedding_change_mm": round(10 * max(skin_error, default=0), 4),
    }


def fill_crown(rows, rest, work, envelope, amount, historical_winding=False):
    roots, _, _, along, length, _ = stations(rows, rest)
    original = rest[roots, :3]
    rx, ry, rz = original.T
    total_length = np.cumsum(
        np.r_[0, np.linalg.norm(np.diff(rest[:, :3], axis=0), axis=1)], dtype=np.float64
    )
    ends = roots + rows[:, 0] - 1
    forward = np.minimum(
        np.searchsorted(total_length, total_length[roots] + np.minimum(6.0, length)),
        ends,
    )
    right = rest[forward, 0] > rx
    area = (rz > 159.8) & (ry > 1.1) & (ry < 8.8) & (abs(rx) < 6.2) & (length > 9.0)
    # An extra follicle sits between two neighbouring sources that grow in the
    # same direction. These shorter natural layers stop above the ear.
    rng = np.random.default_rng(421128)
    cells = []
    curves = []
    embed = []
    families = {"under": 0, "surface": 0, "loose": 0}
    for guide in (0, 1):
        for group in (0, 1):
            for bank in (False, True):
                pool = np.flatnonzero(
                    area
                    & (rows[:, 2] == guide)
                    & (rows[:, 1] == group)
                    & (right == bank)
                )
                if len(pool) < 3:
                    continue
                tree = KDTree(len(pool))
                for i in pool:
                    tree.insert(tuple(work[roots[i], :3]), int(i))
                tree.balance()
                # There is more exposed skin behind the larger, rightward wave.
                density = np.exp(
                    -0.5
                    * ((rx[pool] - (0.1 if bank else -2.9)) / (2.5 if bank else 1.6))
                    ** 2
                )
                density *= 0.36 + 0.64 * np.exp(-0.5 * ((ry[pool] - 6.2) / 2.35) ** 2)
                target = round(
                    amount
                    * (len(pool) * (0.245 if bank else 0.13))
                    * (0.70 if guide else 1.0)
                )
                for i in rng.choice(
                    pool, target, replace=target > len(pool), p=density / density.sum()
                ):
                    neighbours = tree.find_n(
                        tuple(work[roots[i], :3]), min(13, len(pool))
                    )
                    options = [
                        j for _, j, d in neighbours if j != i and 0.035 < d < 1.15
                    ]
                    if not options:
                        continue
                    j = int(rng.choice(options))
                    t = rng.uniform(0.24, 0.76)

                    def interp(table, i, ss):
                        segment = slice(roots[i], ends[i] + 1)
                        return np.column_stack(
                            [
                                np.interp(ss, along[segment], table[segment, col])
                                for col in range(4)
                            ]
                        )

                    roll = rng.random()
                    kind = (
                        "under"
                        if roll < 0.64
                        else ("surface" if roll < 0.975 else "loose")
                    )
                    span = (
                        rng.uniform(5.5, 13.9)
                        if kind == "under"
                        else rng.uniform(6.3, 16.5)
                    )
                    if kind == "loose":
                        span = rng.uniform(3.5, 10.4)
                    span = min(span, length[i] - 0.2, length[j] - 0.2)
                    s = np.linspace(0, span, max(9, int(span / 0.27) + 1))
                    current = (1 - t) * interp(work, i, s) + t * interp(work, j, s)
                    original_lock = (1 - t) * interp(rest, i, s) + t * interp(
                        rest, j, s
                    )
                    root_surface = envelope.scalp.surface if historical_winding else envelope.scalp.outward_surface
                    pos, n = root_surface(tuple(current[0, :3]))
                    planted = pos - rng.uniform(0.004, 0.015) * n
                    phase = (
                        1.48 * planted[1]
                        + 0.35 * planted[0]
                        + 0.42 * np.sin(1.2 * planted[1])
                    )
                    current_placement = 0.34 if kind == "under" else 0.75
                    delta = current[:, :3] - current[0, :3]
                    delta = current_placement * delta + (1 - current_placement) * (
                        original_lock[:, :3] - original_lock[0, :3]
                    )
                    current[:, :3] = planted + delta
                    arc = smooth(0.12, 1.6, s) * (1 - smooth(5.2, 14.0, s))
                    wave = np.sin(phase + 0.17 * s + rng.uniform(-0.18, 0.18))
                    sign = 1 if bank else -1
                    if kind == "under":
                        current[:, 1] += arc * (0.16 + 0.18 * wave)
                        current[:, 2] += 0.045 * arc * wave
                    else:
                        current[:, 0] -= (
                            sign
                            * arc
                            * (0.28 + 0.38 * np.sin(phase))
                            * np.exp(-0.5 * ((s - 2.4) / 1.9) ** 2)
                        )
                        current[:, 1] += arc * (0.77 + 0.58 * wave)
                        current[:, 2] += arc * (
                            0.41 + 0.38 * wave - 0.24 * smooth(3.5, 7.6, s)
                        )
                        if kind == "loose":
                            u = s / span
                            current[:, 2] += (
                                rng.uniform(0.25, 0.78)
                                * np.sin(np.pi * u * 0.86) ** 1.7
                            )
                            current[:, 0] += sign * rng.uniform(0.13, 0.41) * u**1.3
                    low = np.flatnonzero(current[:, 2] < rng.uniform(156.2, 157.6))
                    if len(low):
                        current = current[: low[0]]
                    if len(current) < 8:
                        continue
                    end = np.linspace(0, 1, len(current))
                    scale = (
                        rng.uniform(0.75, 1.04)
                        if kind != "loose"
                        else rng.uniform(0.51, 0.80)
                    )
                    current[:, 3] *= scale * (
                        1 - 0.94 * smooth(rng.uniform(0.55, 0.78), 1, end)
                    )
                    current[0, :3] = planted
                    cells.append([len(current), group, guide])
                    curves.append(current.astype(np.float32))
                    embed.append(float(np.dot(planted - pos, n)))
                    families[kind] += 1
    extra = np.asarray(cells, dtype=np.int32)
    hair = np.concatenate(curves)
    starts, _, ids, _, _, _ = stations(extra, hair)
    free = np.ones(len(hair), bool)
    free[starts] = False
    mids = np.flatnonzero(ids[1:] == ids[:-1])
    for _ in range(10):
        clear, face = envelope.clearance(hair)
        inside = (clear > -999) & (clear < 0.01) & free
        for dim, mask in ((1, face), (2, ~face)):
            use = inside & mask
            hair[use, dim] += 0.025 - clear[use]
        md, face = envelope.clearance((hair[mids] + hair[mids + 1]) * 0.5)
        inside = (md > -999) & (md < -0.022)
        if not inside.any():
            break
        for dim, mask in ((1, face), (2, ~face)):
            use = inside & mask
            push = np.zeros(len(hair), np.float32)
            for step in (0, 1):
                pick = mids[use] + step
                ok = free[pick]
                np.maximum.at(push, pick[ok], (0.025 - md[use][ok]) * 1.25)
            hair[:, dim] += push
    d, _ = envelope.clearance(hair[free])
    m, _ = envelope.clearance((hair[mids] + hair[mids + 1]) * 0.5)
    report = {
        "new_render_strands": int((extra[:, 2] == 0).sum()),
        "new_guides": int((extra[:, 2] == 1).sum()),
        "new_points": len(hair),
        "families_including_guides": families,
        "historical_infill_winding": historical_winding,
        "follicle_embedding_mm": np.round(
            10 * np.percentile(np.asarray(embed) * (envelope.scalp.outward_sign if historical_winding else 1), [0, 50, 100]), 3
        ).tolist(),
        "points_inside_over_0_35mm": int(((d > -999) & (d < -0.035)).sum()),
        "midpoints_inside_over_0_35mm": int(((m > -999) & (m < -0.035)).sum()),
    }
    return np.vstack((rows, extra)), np.vstack((work, hair)), report


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--drape", type=float, default=1.0)
    cli.add_argument("--lift", type=float, default=1.0)
    cli.add_argument("--front-layer", action="store_true")
    cli.add_argument("--grow-edge", action="store_true")
    cli.add_argument("--infill", type=float, default=0.0)
    cli.add_argument("--historical-infill-winding", action="store_true",
                     help="Reproduce the original v42/v43 curve coordinates")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if Path(bpy.data.filepath).stem != "StudioCurl38":
        raise ValueError("Open the editable StudioCurl38 groom")
    rows, source = load_strands(STAGING / "Sources/GA_StudioCurl38.curves")
    edit, vertices = read_editable_scene()
    if (
        not np.array_equal(edit, rows)
        or not np.allclose(source[:, :3], vertices[:, :3], rtol=0, atol=2.5e-5)
        or not np.allclose(source[:, 3], vertices[:, 3], rtol=0, atol=2e-8)
    ):
        rows, source = edit, vertices
    roots, _, line, _, length, _ = stations(rows, source)
    section = (
        (source[:, 2] > 156.15) & (source[roots[line], 2] > 155) & (length[line] > 1.0)
    )
    rows, rest, original = subdivide_sections(rows, source, roots, section, 0.40)
    work = sculpt(rows, rest, args.drape, args.lift)
    roots, ends, line, _, length, _ = stations(rows, rest)
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    envelope = Forehead(Scalp(face))
    leading = (
        comb_frontal_layer(rows, rest, work, envelope, args.grow_edge)
        if args.front_layer
        else 0
    )
    root_report = (
        grow_on_forehead(rows, rest, work, envelope.scalp)
        if args.grow_edge
        else {"moved_follicles": 0}
    )
    fitted_roots = work[roots].copy()
    free = np.any(work[:, :3] != rest[:, :3], axis=1)
    free[roots] = False
    moved = np.flatnonzero(free)
    maximum = 0.0
    for _ in range(3):
        adjusted = work[moved].copy()
        maximum = max(maximum, envelope.fit(rest[moved], adjusted))
        work[moved] = adjusted
    if args.front_layer:
        segments = np.flatnonzero((line[1:] == line[:-1]) & (free[:-1] | free[1:]))
        # A bent segment can cut inside the skin between clear controls. Share
        # the midpoint correction between its two free endpoints.
        for _ in range(12):
            before = (rest[segments] + rest[segments + 1]) * 0.5
            middle = (work[segments] + work[segments + 1]) * 0.5
            gap = envelope.worse(before, middle)
            hits = gap > 0.019
            if not hits.any():
                break
            hit = segments[hits]
            mid = middle[hits]
            _, forward = envelope.clearance(mid)
            for axis, mask in ((1, forward), (2, ~forward)):
                segments_hit = hit[mask]
                if not len(segments_hit):
                    continue
                move = np.zeros(len(work), np.float32)
                correction = (gap[hits][mask] + 0.021) * 1.27
                for offset in (0, 1):
                    ids = segments_hit + offset
                    editable = free[ids]
                    np.maximum.at(move, ids[editable], correction[editable])
                work[:, axis] += move
    assert np.array_equal(work[roots], fitted_roots) and np.array_equal(
        work[:, 3], rest[:, 3]
    )
    if not args.grow_edge:
        assert np.array_equal(work[roots], rest[roots])
    lower = source[:, 2] <= 156.0
    assert np.array_equal(work[original[lower]], source[lower])
    difficulty = envelope.worse(rest[moved], work[moved])
    mid = np.flatnonzero((line[1:] == line[:-1]) & (free[:-1] | free[1:]))
    midgap = envelope.worse(
        (rest[mid] + rest[mid + 1]) * 0.5, (work[mid] + work[mid + 1]) * 0.5
    )
    movement = np.linalg.norm(work[:, :3] - rest[:, :3], axis=1)
    changed = np.maximum.reduceat(movement, roots) > 0.10
    report = {
        "parent": "StudioCurl38",
        "drape": args.drape,
        "lift": args.lift,
        "frontal_layer": leading,
        "render_strands": int((rows[:, 2] == 0).sum()),
        "guides": int((rows[:, 2] == 1).sum()),
        "points": len(work),
        "original_points_below_156cm_preserved": int(lower.sum()),
        "roots_preserved": len(roots) - root_report["moved_follicles"],
        "root_fit": root_report,
        "shafts_moved_over_1mm": int((changed & (rows[:, 2] == 0)).sum()),
        "guides_moved_over_1mm": int((changed & (rows[:, 2] == 1)).sum()),
        "scalp_checked_controls": len(difficulty),
        "scalp_checked_midpoints": len(midgap),
        "new_depth_over_0_35mm_points": int((difficulty > 0.035).sum()),
        "new_depth_over_0_35mm_midpoints": int((midgap > 0.035).sum()),
        "worst_added_penetration_mm": round(
            10 * max(float(difficulty.max()), float(midgap.max())), 4
        ),
        "max_surface_correction_cm": round(maximum, 4),
        "p95_length_change_cm": round(
            float(np.percentile(abs(stations(rows, work)[4] - length)[changed], 95)), 4
        ),
    }
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    if args.infill:
        rows, work, report["infill"] = fill_crown(
            rows, rest, work, envelope, args.infill, args.historical_infill_winding
        )
        report.update(
            render_strands=int((rows[:, 2] == 0).sum()),
            guides=int((rows[:, 2] == 1).sum()),
            points=len(work),
        )
    report["alembic"] = stage_geometry(out, args.name, rows, work)
    (out / "forelock.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_editable_scene(args.name, out, rows, work)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
