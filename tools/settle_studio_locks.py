"""Support shoulder locks in profile and vary the tangent of the forelock fibres."""

import numpy as np

from dress_studio_forelock import COLUMNS, PHOTO_EDGE, portrait
from dress_studio_shoulder_curls import in_portrait
from finish_studio_loose_locks import sample_depth, visible_depth
from style_reference_hair import smooth


def profile_limits(rest):
    x, y, z = rest[:, :3].T
    side = (x < -3.4) & (y > -8.4) & (z > 139) & (z < 148.8)
    height = z[side]
    profile = 0.845 * x[side] + 0.535 * y[side]
    levels = np.arange(139.25, 148.61, 0.20)
    bounds = []
    for h in levels:
        values = profile[abs(height - h) < 0.23]
        bounds.append(
            np.percentile(values, [96.7, 99.35])
            if values.size > 45
            else [np.nan, np.nan]
        )
    bounds = np.asarray(bounds)
    known = np.isfinite(bounds[:, 0])
    return levels[known], bounds[known]


def settle_profile(xyz, old, t, phase, noise, envelope, kind, amount):
    """Turn the broad locks back into the oblique volume of the original bank."""
    levels, bounds = envelope
    x, y, z = xyz.T
    weight = (
        amount
        * smooth(0.39, 0.91, t)
        * smooth(139.35, 141.5, z)
        * (1 - smooth(145.8, 147.2, z))
    )
    # A few fine hairs may pass the bulk. A whole clump projecting this far
    # reads edge-on as a pointed spike across the neck.
    limit = np.interp(z, levels, bounds[:, int(kind == "loose")])
    limit += (0.24 if kind == "loose" else -0.18) + 0.24 * np.sin(phase) + 0.18 * noise
    excess = 0.845 * x + 0.535 * y - limit
    excess = np.maximum(0, excess) * weight
    move_side = 0.42 if kind == "loose" else 0.60
    xyz[:, 0] -= excess * move_side / 0.845
    xyz[:, 1] -= excess * (1 - move_side) / 0.535
    carry = weight * (0.15 if kind == "loose" else 0.28) * (0.78 + 0.22 * np.cos(phase))
    xyz[:, :3] += carry[:, None] * (old[:, :3] - xyz)
    return xyz


def clear_fabric(u, v, depth, shirt):
    """Carry low ends forwards around a descending neckline, keeping their image path."""
    depth = depth.copy()
    xyz = in_portrait(u, v, depth)
    for _ in range(9):
        x, y, z = xyz.T
        height = shirt.at(x, y)
        blocked = (
            np.isfinite(height)
            & (y > -6.4)
            & (y < 10.2)
            & (z < 145.8)
            & (height + 0.12 > z)
        )
        if not blocked.any():
            break
        slope = (height[blocked] - shirt.at(x[blocked], y[blocked] + 0.24)) / 0.24
        slope = np.maximum(0.36, np.nan_to_num(slope, nan=0.55))
        depth[blocked] += np.minimum(1.1, (height[blocked] + 0.14 - z[blocked]) / slope)
        xyz[blocked] = in_portrait(u[blocked], v[blocked], depth[blocked])
    return xyz


def hem_correction(work, layout, calibration, strength, shirt):
    roots, _, owner, _, _, _ = layout
    u, v, _ = portrait(*work[:, :3].T)
    ids = np.flatnonzero((u > 627) & (u < 816) & (v > 855) & (work[:, 2] < 145.5))
    x = calibration["x"]
    edge = np.interp(u[ids], x, calibration["edge"])
    weight = (
        smooth(-34, -5, v[ids] - edge)
        * smooth(630, 665, u[ids])
        * (1 - smooth(768, 806, u[ids]))
    )
    phase = work[roots[owner[ids]], 0] * 1.4 + work[ids, 1] * 0.76
    delta = (
        strength
        * weight
        * np.interp(u[ids], x, calibration["shift"])
        * (0.94 + 0.15 * np.sin(phase))
    )
    keep = abs(delta) > 0.03
    use = ids[keep]
    work[use, :3] = clear_fabric(u[use], v[use] + delta[keep], work[use, 1], shirt)
    return {
        "controls": len(use),
        "max_up_px": round(float(-delta.min(initial=0)), 2),
        "max_down_px": round(float(delta.max(initial=0)), 2),
    }


def taper_loose_fibres(rows, work, chosen, strength):
    from fit_studio_lob import stations

    roots, ends, owner, arc, length, _ = stations(rows, work)
    u, v, _ = portrait(*work[:, :3].T)
    # Include loose, already-rooted shafts passing outside the dense contour
    # even if their final point is combed back inside the curl.
    external = np.logical_or.reduceat(
        (u < 627) & (u > 555) & (v > 743) & (v < 872), roots
    )
    selected = (chosen | external) & (rows[:, 2] == 0) & (u[ends] < 860)
    remain = length[owner] - arc
    ids = np.flatnonzero(selected[owner] & (remain < 4.2) & (remain > 0.01) & (v > 728))
    h = owner[ids]
    root_width = work[roots[h], 3]
    tip_width = work[ends[h], 3]
    phase = 0.78 * work[roots[h], 1] + 1.17 * work[roots[h], 0]
    fine = 0.40 + 0.16 * (0.5 + 0.5 * np.cos(phase))
    taper_cm = 0.45 + 0.32 * (0.5 + 0.5 * np.sin(1.7 * phase))
    target = tip_width + (fine * root_width - tip_width) * smooth(
        0, taper_cm, remain[ids]
    )
    weight = strength * (1 - smooth(2.7, 4.2, remain[ids])) * smooth(728, 786, v[ids])
    before = work[ids, 3].copy()
    work[ids, 3] += weight * np.maximum(0, target - before)
    added = (work[ids, 3] - before) > 0.00001
    band = (remain[ids] > 0.6) & (remain[ids] < 1.4) & added
    return {
        "fibres": len(np.unique(h[added])),
        "changed_controls": int(added.sum()),
        "before_after_median_diameter_microns_at_one_cm": [
            round(float(np.median(a[band])) * 1e4, 2) for a in (before, work[ids, 3])
        ]
        if band.any()
        else [],
    }


def loosen_forelock(rows, rest, work, layout, u, v, amount):
    roots, ends, owner, arc, _, _ = layout
    ids = np.flatnonzero(
        (u > 668)
        & (u < 935)
        & (v > 52)
        & (v < 278)
        & (rest[:, 2] > 157.05)
        & (arc > 0.12)
    )
    h = owner[ids]
    a, b = u[ids], v[ids]
    surface = sample_depth(visible_depth(rest, True), a, b)
    # Only the outer face of the existing bank picks up this reflection.
    coverage = smooth(-3.0, -0.28, np.nan_to_num(rest[ids, 1] - surface, nan=-9.0))
    weight = amount * coverage * smooth(675, 741, a) * (1 - smooth(866, 927, a))
    weight *= smooth(62, 101, b) * (
        1 - smooth(-37, -6, b - np.interp(a, COLUMNS, PHOTO_EDGE))
    )
    weight *= smooth(0.15, 1.65, arc[ids]) * smooth(157.05, 159.0, rest[ids, 2])
    keep = weight > 0.0003
    ids, h, a, b, w = ids[keep], h[keep], a[keep], b[keep], weight[keep]
    if not ids.size:
        return {"render_fibres": 0, "guides": 0}
    # A small group shares the loose bend, and each shaft has its own
    # secondary bend. Native-depth motion breaks up the reflection without
    # combing all the projected centrelines into a new set of bright arcs.
    rng = np.random.default_rng(561991)
    independent = rng.uniform(-1, 1, (len(rows), 4))
    rx, ry, _ = rest[roots[h], :3].T
    s = arc[ids]
    family = 1.7 * rx + 2.13 * ry + 1.08 * np.sin(0.83 * rx - ry)
    p = independent[h]
    local = (
        (2.84 + 0.53 * np.sin(0.72 * family)) * s
        + family
        + 0.56 * np.sin(0.82 * s + family)
    )
    individual = (
        (5.23 + 1.68 * p[:, 1]) * s
        + 3.1 * p[:, 0]
        + 0.63 * np.sin(1.31 * s + p[:, 2] * 2)
    )
    dep = rest[ids, 1] + w * (
        (0.128 + 0.033 * np.sin(family)) * np.sin(local)
        + (0.062 + 0.021 * p[:, 3]) * np.sin(individual)
    )
    before = np.maximum(ids - 1, roots[h])
    after = np.minimum(ids + 1, ends[h])
    tx, ty = u[after] - u[before], v[after] - v[before]
    norm = np.maximum(0.1, np.hypot(tx, ty))
    wiggle = w * (
        1.35 * np.sin(0.83 * local + 1.7 * p[:, 3]) + 0.65 * np.sin(individual - 1.2)
    )
    work[ids, :3] = in_portrait(a - wiggle * ty / norm, b + wiggle * tx / norm, dep)
    used = np.unique(h)
    return {
        "render_fibres": int((rows[used, 2] == 0).sum()),
        "guides": int((rows[used, 2] == 1).sum()),
        "median_depth_change_mm": round(
            float(10 * np.median(abs(dep - rest[ids, 1]))), 3
        ),
    }
