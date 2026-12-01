"""Dress the collar in depth and lift a sparse set of individually rooted hairs."""

import numpy as np

from dress_studio_forelock import portrait
from dress_studio_shoulder_curls import in_portrait
from fit_studio_lob import stations
from style_reference_hair import smooth


def curved_trace(axis, ticks, offsets):
    ticks = np.asarray(ticks, float)
    offsets = np.asarray(offsets, float)
    m = np.gradient(offsets, ticks)
    j = np.clip(np.searchsorted(ticks, axis) - 1, 0, len(ticks) - 2)
    h = ticks[j + 1] - ticks[j]
    t = np.clip((axis - ticks[j]) / h, 0, 1)
    return (
        ((2 * t - 3) * t * t + 1) * offsets[j]
        + ((t - 2) * t + 1) * t * h * m[j]
        + (3 - 2 * t) * t * t * offsets[j + 1]
        + (t - 1) * t * t * h * m[j + 1]
    )


def section(points, owner, axis, across, where, bounds, decreasing=False, *, arc=None):
    a, b = axis[:-1], axis[1:]
    crosses = (a >= where) & (b < where) if decreasing else (a <= where) & (b > where)
    j = np.flatnonzero(
        (owner[:-1] == owner[1:])
        & crosses
        & (across[:-1] > bounds[0] - 30)
        & (across[:-1] < bounds[1] + 30)
    )
    t = (where - a[j]) / (b[j] - a[j])
    q = across[j] + t * (across[j + 1] - across[j])
    depth = points[j, 1] + t * (points[j + 1, 1] - points[j, 1])
    good = (q >= bounds[0]) & (q <= bounds[1])
    j, q, depth = j[good], q[good], depth[good]
    order = np.lexsort((-depth, owner[j]))
    _, first = np.unique(owner[j[order]], return_index=True)
    k = order[first]
    hairs, q, depth = owner[j[k]], q[k], depth[k]
    centers = np.arange(bounds[0], bounds[1] + 5, 5)
    surface = np.array(
        [
            np.percentile(s, 97.5) if len(s) else np.nan
            for c in centers
            for s in [depth[abs(q - c) < 10]]
        ]
    )
    measured = np.isfinite(surface)
    outer = np.interp(q, centers[measured], surface[measured]) if measured.any() else depth.copy()
    result = (hairs, q, depth, outer)
    if arc is None:
        return result
    start = j[k]
    along = arc[start] + t[good][k] * (arc[start + 1] - arc[start])
    return (*result, along)


def drape_collar(rows, work, shirt, amount, surface=0.0, turn_under=0.0):
    roots, ends, owner, arc, length, _ = stations(rows, work)
    tip = work[ends, :3]
    col, row, _ = portrait(*tip.T)
    left = col < 960
    bounds = smooth(625, 662, col) * (1 - smooth(778, 817, col)) + smooth(
        1100, 1146, col
    ) * (1 - smooth(1260, 1290, col))
    phase = 0.118 * col + 0.92 * tip[:, 1] + 0.4 * np.sin(0.45 * tip[:, 0])
    select = 0.19 + 0.81 * smooth(0.10, 0.87, 0.5 + 0.5 * np.sin(phase))
    select += (
        surface
        * (0.40 - 0.28 * select)
        * (0.65 + 0.35 * np.sin(0.062 * col - 0.83 * tip[:, 1]) ** 2)
    )
    bank = (
        amount
        * bounds
        * select
        * smooth(785, 843, row)
        * smooth(-10.4, -4.4, tip[:, 1])
        * (1 - smooth(3.5, 6.2, tip[:, 1]))
    )
    bank *= np.where(left, 0.80, 1.0)
    span = 6.7 + 0.82 * np.cos(phase)
    i = np.flatnonzero(
        (bank[owner] > 0.008)
        & (arc > length[owner] - span[owner])
        & (work[:, 2] < 147.2)
    )
    h = owner[i]
    c, v, _ = portrait(*work[i, :3].T)
    t = np.clip(1 - (length[h] - arc[i]) / span[h], 0, 1)
    w = bank[h] * smooth(0, 0.25, t) * smooth(0, 1, 147.2 - work[i, 2])
    blend = smooth(0, 1, t)
    side = np.where(left[h], -1.0, 1.0)
    hem = np.interp(
        col,
        [
            625,
            660,
            688,
            716,
            744,
            770,
            807,
            1102,
            1133,
            1161,
            1187,
            1213,
            1240,
            1268,
            1290,
        ],
        [854, 883, 899, 908, 908, 893, 870, 854, 878, 903, 917, 915, 904, 885, 861],
    )
    rng = np.random.default_rng(521126)
    target = (
        hem
        - 9
        + 8 * np.sin(phase + 1.1)
        + 9 * np.cos(0.53 * phase)
        + rng.normal(0, 3.4, len(rows)) * (rows[:, 2] == 0)
    )
    target += surface * (-4.2 + 2.3 * np.sin(col * 0.13 + tip[:, 1] * 1.22))
    dv = np.clip(target[h] - row[h], -35, 66)
    c += (
        w
        * side
        * (
            np.sin(np.pi * t) ** 2 * (12 + 8 * np.cos(phase[h]))
            - blend * (13 + 9 * np.sin(phase[h]))
        )
    )
    v += w * blend * dv
    if turn_under:
        # The last centimetre turns back round the shoulder. Independent
        # lengths keep a short upturned lock from ending on the next one.
        curl = turn_under * w * (0.52 + 0.48 * np.cos(0.44 * phase[h] + tip[h, 1]) ** 2)
        start = 0.60 + 0.06 * np.sin(phase[h])
        angle = np.pi * smooth(start, 1.0, t)
        c -= side * curl * (1.0 - np.cos(angle)) * (11.5 + 5 * np.sin(phase[h]))
        v += curl * (13.0 * np.sin(angle) - 11.5 * (1.0 - np.cos(angle)))
    depth = work[i, 1] + w * blend * np.clip(
        3.9 + 0.76 * np.sin(phase[h]) - tip[h, 1], -0.7, 10.0
    )
    xyz = in_portrait(c, v, depth)
    # At a long tip the shirt slopes away from the camera. Carry the lock
    # around the fabric in depth before the final all-segment contact check.
    before = depth.copy()
    for _ in range(8):
        x, y, z = xyz.T
        height = shirt.at(x, y)
        on_front = (
            (y > -5.5) & (y < 9.8) & np.isfinite(height) & (w > 0.12) & (z < 144.5)
        )
        blocked = on_front & (height + 0.125 > z)
        if not blocked.any():
            break
        slope = np.nan_to_num(
            (height[blocked] - shirt.at(x[blocked], y[blocked] + 0.25)) / 0.25, nan=0.55
        )
        depth[blocked] += np.minimum(
            1.3, (height[blocked] + 0.13 - z[blocked]) / np.maximum(0.38, slope)
        )
        xyz[blocked] = in_portrait(c[blocked], v[blocked], depth[blocked])
    active = w > 0.0001
    work[i[active], :3] = xyz[active]
    assert not np.isin(i[active], roots).any()
    return {
        "render_strands": int(((bank > 0.08) & (rows[:, 2] == 0)).sum()),
        "guides": int(((bank > 0.08) & (rows[:, 2] == 1)).sum()),
        "controls_moved_in_front_of_fabric": int(((depth - before) > 0.05).sum()),
        "max_forward_correction_cm": round(float((depth - before).max(initial=0)), 3),
    }


CROWN_X = [686, 710, 739, 765, 790, 812, 835, 856, 879, 902, 920]
# Source section, number of render fibres and individually traced centreline.
CROWN = [
    (87, 5, [244, 192, 152, 123, 98, 79, 74, 81, 100, 115, 124]),
    (96, 9, [237, 187, 148, 120, 95, 83, 80, 89, 102, 121, 130]),
    (109, 7, [250, 203, 165, 132, 110, 89, 87, 95, 111, 127, 137]),
    (114, 25, [264, 210, 172, 142, 121, 104, 98, 103, 119, 138, 151]),
    (129, 11, [245, 205, 167, 143, 124, 113, 114, 109, 117, 130, 143]),
    (143, 28, [256, 220, 181, 155, 131, 122, 118, 124, 132, 137, 145]),
    (157, 13, [253, 207, 173, 151, 140, 139, 145, 137, 128, 138, 148]),
    (173, 22, [275, 232, 198, 176, 156, 143, 139, 142, 138, 147, 156]),
    (188, 12, [251, 212, 180, 165, 163, 169, 172, 160, 154, 155, 162]),
    (193, 26, [282, 236, 208, 184, 174, 161, 156, 152, 151, 162, 175]),
    (207, 19, [277, 242, 211, 190, 178, 170, 161, 155, 159, 171, 185]),
]
LOW_Y = [625, 667, 707, 744, 775, 805, 831, 855, 880, 903, 920]
LEFT = [
    (642, 7, [676, 668, 651, 631, 611, 596, 586, 583, 601, 635, 664]),
    (653, 8, [673, 668, 650, 636, 623, 608, 603, 604, 617, 646, 673]),
    (655, 15, [682, 673, 652, 646, 638, 625, 615, 617, 632, 662, 693]),
    (669, 14, [690, 680, 672, 657, 641, 631, 634, 646, 671, 706, 735]),
    (676, 26, [684, 675, 670, 674, 683, 704, 734, 768, 793, 798, 793]),
    (697, 16, [706, 694, 685, 678, 665, 656, 659, 674, 703, 740, 768]),
    (713, 32, [718, 708, 704, 710, 722, 746, 776, 800, 813, 810, 799]),
    (735, 21, [735, 723, 711, 698, 686, 682, 693, 717, 749, 777, 796]),
]
RIGHT = [
    (1163, 16, [1197, 1176, 1159, 1145, 1144, 1152, 1170, 1187, 1183, 1164, 1145]),
    (1178, 26, [1211, 1190, 1169, 1160, 1163, 1183, 1202, 1211, 1203, 1181, 1160]),
    (1198, 22, [1230, 1209, 1189, 1182, 1191, 1206, 1217, 1216, 1207, 1189, 1171]),
    (1215, 18, [1252, 1231, 1219, 1208, 1221, 1241, 1262, 1274, 1262, 1239, 1218]),
    (1227, 24, [1255, 1245, 1230, 1221, 1238, 1259, 1279, 1291, 1282, 1254, 1237]),
    (1243, 9, [1272, 1265, 1247, 1240, 1256, 1278, 1298, 1308, 1301, 1280, 1258]),
    (1256, 6, [1288, 1274, 1257, 1252, 1262, 1285, 1303, 1316, 1312, 1297, 1276]),
]


# These loose groups cross the visible outline before joining the underlying
# mass again. Every member remains attached to its own original scalp root.
CROWN_OUTER = [
    (89, 11, [225, 166, 119, 90, 71, 61, 67, 84, 103, 118, 130]),
    (99, 18, [238, 173, 123, 87, 62, 54, 67, 88, 107, 126, 141]),
    (111, 26, [237, 174, 121, 95, 81, 69, 66, 79, 105, 131, 149]),
    (124, 33, [243, 182, 137, 103, 80, 66, 73, 86, 100, 122, 139]),
    (141, 38, [248, 183, 132, 107, 94, 89, 92, 104, 122, 138, 151]),
    (149, 41, [260, 199, 152, 123, 110, 102, 108, 119, 127, 137, 151]),
    (167, 47, [272, 211, 163, 142, 127, 121, 113, 106, 124, 140, 153]),
    (184, 36, [271, 218, 172, 153, 144, 142, 139, 132, 131, 145, 160]),
    (202, 29, [278, 225, 187, 166, 166, 158, 151, 142, 149, 163, 176]),
]
LEFT_OUTER = [
    (644, 17, [673, 653, 633, 609, 595, 582, 586, 604, 629, 662, 694]),
    (651, 22, [687, 669, 644, 622, 609, 596, 596, 609, 636, 677, 709]),
    (664, 38, [689, 679, 655, 635, 627, 624, 639, 665, 695, 733, 753]),
    (671, 46, [697, 682, 674, 661, 661, 679, 704, 731, 758, 779, 777]),
    (685, 32, [701, 690, 681, 666, 649, 638, 641, 655, 687, 723, 750]),
    (706, 44, [717, 708, 702, 697, 704, 719, 747, 782, 805, 813, 802]),
    (717, 55, [725, 716, 702, 694, 694, 704, 728, 756, 783, 791, 774]),
    (737, 32, [747, 737, 723, 705, 685, 682, 699, 725, 761, 786, 785]),
]
RIGHT_OUTER = [
    (1161, 39, [1188, 1171, 1153, 1138, 1143, 1160, 1180, 1194, 1190, 1177, 1159]),
    (1179, 47, [1213, 1193, 1170, 1155, 1159, 1178, 1201, 1211, 1200, 1177, 1153]),
    (1191, 36, [1228, 1209, 1180, 1177, 1190, 1209, 1222, 1222, 1205, 1181, 1160]),
    (1212, 42, [1241, 1230, 1215, 1201, 1212, 1234, 1258, 1271, 1262, 1232, 1208]),
    (1228, 43, [1258, 1243, 1230, 1219, 1236, 1261, 1284, 1299, 1286, 1254, 1225]),
    (1241, 26, [1265, 1252, 1239, 1231, 1247, 1272, 1296, 1309, 1292, 1267, 1245]),
    (1250, 16, [1273, 1265, 1253, 1251, 1272, 1290, 1311, 1314, 1304, 1283, 1269]),
]


def visible_depth(points, front):
    """Estimate the facing surface of the dressed hair in 5-pixel cells."""
    bounds = (650, 32, 952, 305) if front else (543, 590, 1340, 950)
    near = (points[:, 2] > 157.0) if front else (points[:, 2] < 152.0)
    return projected_depth(points[near, :3], bounds)


def projected_depth(p, bounds):
    """Frontmost 98.5th percentile of native fibre depth in a portrait rectangle."""
    left, top, right, bottom = bounds
    u, v, _ = portrait(*p.T)
    inside = (u >= left) & (u <= right) & (v >= top) & (v <= bottom)
    w, h = (right - left) // 5 + 1, (bottom - top) // 5 + 1
    col = ((u[inside] - left) // 5).astype(int)
    row = ((v[inside] - top) // 5).astype(int)
    depth = p[inside, 1]
    cell = row * w + col
    order = np.lexsort((depth, cell))
    cells, first, count = np.unique(cell[order], return_index=True, return_counts=True)
    values = np.full((h, w), np.nan)
    index = first + np.floor(0.985 * (count - 1)).astype(int)
    values.flat[cells] = depth[order[index]]
    # Extend only to adjacent empty cells. Further outside the outline the
    # loose hair follows its unoccluded native depth.
    for _ in range(3):
        padded = np.pad(values, 1, constant_values=np.nan)
        neighbours = np.stack(
            [padded[y : y + h, x : x + w] for y, x in ((0, 1), (1, 0), (2, 1), (1, 2))]
        )
        n = np.isfinite(neighbours).sum(axis=0)
        fill = ~np.isfinite(values) & (n > 0)
        values[fill] = np.nansum(neighbours, axis=0)[fill] / n[fill]
    return values, left, top


def sample_depth(surface, u, v):
    grid, left, top = surface
    x, y = (u - left) / 5, (v - top) / 5
    col = np.clip(np.floor(x).astype(int), 0, grid.shape[1] - 2)
    row = np.clip(np.floor(y).astype(int), 0, grid.shape[0] - 2)
    tx, ty = np.clip(x - col, 0, 1), np.clip(y - row, 0, 1)
    z = (
        (1 - tx) * (1 - ty) * grid[row, col]
        + tx * (1 - ty) * grid[row, col + 1]
        + (1 - tx) * ty * grid[row + 1, col]
        + tx * ty * grid[row + 1, col + 1]
    )
    return np.where(
        (x >= 0) & (x < grid.shape[1] - 1) & (y >= 0) & (y < grid.shape[0] - 1),
        z,
        np.nan,
    )


def fine_strokes(
    rows, rest, work, layout, u, v, amount, front, surface=0.0, density=1.0
):
    roots, ends, owner, arc, _, _ = layout
    rng = np.random.default_rng(521127 + int(front))
    axis, across = (u, v) if front else (v, u)
    ticks = CROWN_X if front else LOW_Y
    used = np.zeros(len(rows), bool)
    traces = []
    depth_field = visible_depth(work, front) if surface else None
    banks = (
        [(CROWN, (65, 230))] if front else [(LEFT, (605, 800)), (RIGHT, (1108, 1280))]
    )
    if surface:
        banks += (
            [(CROWN_OUTER, (65, 230))]
            if front
            else [(LEFT_OUTER, (605, 800)), (RIGHT_OUTER, (1108, 1280))]
        )
    for strokes, ranges in banks:
        exposed = (
            strokes is CROWN_OUTER or strokes is LEFT_OUTER or strokes is RIGHT_OUTER
        )
        hairs, q, depth, outer = section(
            rest, owner, axis, across, 835 if front else 744, ranges, front
        )
        for k, (at, count, shape) in enumerate(strokes):
            count = round(density * count)
            if count == 0:
                continue
            pool = (~used[hairs]) & (abs(q - at) < 18) & (depth > outer - 2.45)
            if front:
                pool &= rest[roots[hairs], 1] > -0.7
            else:
                pool &= (v[ends[hairs]] > 805) & (depth > -3.1)
            score = (
                ((q - at) / 4.5) ** 2
                + ((depth - outer + 0.34) / 0.58) ** 2
                + 0.36 * rng.uniform(size=len(q))
            )
            picked = []
            for guide in (0, 1):
                possible = np.flatnonzero(pool & (rows[hairs, 2] == guide))
                picked.extend(
                    possible[
                        np.argsort(score[possible])[
                            : count if not guide else int(count >= 16)
                        ]
                    ]
                )
            sub = hairs[picked]
            if len(sub) == 0:
                continue
            used[sub] = True
            point_ids = np.concatenate([np.arange(roots[h], ends[h] + 1) for h in sub])
            which = np.repeat(np.arange(len(sub)), rows[sub, 0])
            a = axis[point_ids].copy()
            blend = (
                smooth(ticks[0], ticks[1] + 8, a) * (1 - smooth(874, 921, a))
                if front
                else smooth(624, 718, a)
            )
            blend *= smooth(0.15, 1.5, arc[point_ids]) * (
                smooth(157.4, 160, rest[point_ids, 2])
                if front
                else (1 - smooth(147.8, 149.7, rest[point_ids, 2]))
            )
            blend *= amount
            h = owner[point_ids]
            if not front:
                tip_row = (
                    (867 + (k % 4) * 10 + 6 * np.sin(1.9 * k))
                    if count >= 15
                    else (849 + (k % 4) * 13)
                )
                tip_mix = smooth(0, 1, 1 - (arc[ends[h]] - arc[point_ids]) / 5.4)
                a += (
                    blend
                    * tip_mix
                    * np.clip(tip_row + 3 * np.sin(which) - v[ends[h]], -37, 82)
                )
            jitter = rng.uniform(-1, 1, (len(sub), 3))
            t = (a - ticks[0]) / (ticks[-1] - ticks[0])
            center = curved_trace(a, ticks, shape)
            offset = (q[picked][which] - at) * (0.38 + 0.20 * np.cos(5 * t)) + jitter[
                which, 0
            ] * (1.6 if count > 14 else 1.1)
            if exposed:
                offset += np.sin(np.pi * np.clip(t, 0, 1)) * (
                    jitter[which, 2] * (2.9 + 3.3 * (1 - density) if front else 4.8)
                    + jitter[which, 1] * np.cos(9 * t + k) * 1.7
                )
            normal = (
                center
                + offset
                + 2.9 * jitter[which, 1] * np.sin(8 * t + k)
                + 2.2 * np.sin(4.3 * t + k)
            )
            z0 = rest[point_ids, 1]
            # Work from the front-facing source section so these fine locks
            # settle on the visible curtain instead of being buried in it.
            destdepth = z0 + (
                0.38 + 0.18 * np.sin(5.4 * t + k) + 0.17 * jitter[which, 2]
            ) * (1 if front else 2.5)
            if depth_field is not None:
                cu, cv = (a, normal) if front else (normal, a)
                facing = sample_depth(depth_field, cu, cv)
                spread = (
                    0.19 + 0.085 * np.sin(7 * t + 0.83 * k) + 0.08 * jitter[which, 0]
                )
                lift = np.clip(facing + spread - destdepth, 0.0, 2.7 if front else 4.1)
                destdepth += (
                    np.where(np.isfinite(lift), lift, 0)
                    * min(surface, 1.0)
                    * (1.0 if exposed else 0.72)
                )
            target = (
                in_portrait(a, normal, destdepth)
                if front
                else in_portrait(normal, a, destdepth)
            )
            valid = blend > 0.001
            ids = point_ids[valid]
            work[ids, :3] += blend[valid, None] * (target[valid] - work[ids, :3])
            traces.append(int((rows[sub, 2] == 0).sum()))
    return {
        "render_strands": int((used & (rows[:, 2] == 0)).sum()),
        "guides": int((used & (rows[:, 2] == 1)).sum()),
        "render_strands_per_stroke": traces,
    }
