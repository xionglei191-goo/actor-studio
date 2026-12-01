"""Align outer strands with photographic lock directions while retaining 3D depth."""

import numpy as np

from dress_studio_forelock import COLUMNS, PHOTO_EDGE, portrait
from dress_studio_shoulder_curls import in_portrait
from fit_studio_lob import stations
from style_reference_hair import smooth


def follow_flow(rows, work, guide, amount):
    starts, _, owner, s, _, _ = stations(rows, work)
    root = work[starts, :3]
    u, v, _ = portrait(*work[:, :3].T)
    x0, y0 = guide["origin"]
    step = int(guide["step"])
    directions = guide["direction"]
    midu = (u[:-1] + u[1:]) * 0.5
    midv = (v[:-1] + v[1:]) * 0.5
    selected = np.flatnonzero(
        (owner[1:] == owner[:-1])
        & (midu > 748)
        & (midu < 1143)
        & (midv > 65)
        & (midv < 224)
        & (work[:-1, 1] > 1.7)
        & (root[owner[:-1], 1] > 0.7)
        & (s[:-1] > 0.13)
        & (s[:-1] < 13.8)
    )
    if not len(selected):
        return {"photo_guided_strands": 0}
    x, y = midu[selected], midv[selected]
    # The frontmost depth in each small patch comes from the actual current
    # groom. Limit photographic guidance to the visible outer centimetres.
    bins = ((x - 745) // 8).astype(int) + 52 * ((y - 60) // 8).astype(int)
    depth = (work[selected, 1] + work[selected + 1, 1]) * 0.5
    order = np.lexsort((depth, bins))
    unique, first, count = np.unique(bins[order], return_index=True, return_counts=True)
    top = np.zeros(bins.max() + 1, np.float32)
    top[unique] = depth[order[first + np.rint(0.98 * (count - 1)).astype(int)]]
    skin = smooth(-2.15, -0.13, depth - top[bins])
    du = (x - x0) / step
    dv = (y - y0) / step
    col = du.astype(int)
    row = dv.astype(int)
    fu = (du - col)[:, None]
    fv = (dv - row)[:, None]
    flow = (1 - fv) * (
        (1 - fu) * directions[row, col] + fu * directions[row, col + 1]
    ) + fv * ((1 - fu) * directions[row + 1, col] + fu * directions[row + 1, col + 1])
    confidence = np.linalg.norm(flow, axis=1)
    target = 0.5 * np.arctan2(flow[:, 1], flow[:, 0])
    dx = u[selected + 1] - u[selected]
    dy = v[selected + 1] - v[selected]
    theta = np.arctan2(dy, dx)
    difference = (target - theta + np.pi / 2) % np.pi - np.pi / 2
    boundary = np.interp(x, COLUMNS, PHOTO_EDGE)
    region = (
        smooth(751, 789, x)
        * (1 - smooth(1100, 1141, x))
        * smooth(68, 96, y)
        * (1 - smooth(boundary - 35, boundary - 11, y))
    )
    influence = (
        amount
        * skin
        * region
        * smooth(0.16, 0.76, confidence)
        * smooth(0.13, 1.7, s[selected])
    )
    use = influence > 0.012
    selected = selected[use]
    theta = theta[use]
    influence = influence[use]
    target_delta = np.clip(difference[use], -0.77, 0.77) * influence
    magnitude = np.hypot(dx[use], dy[use])
    wanted = (
        np.column_stack(
            (
                np.cos(theta + target_delta) - np.cos(theta),
                np.sin(theta + target_delta) - np.sin(theta),
            )
        )
        * magnitude[:, None]
    )
    hairs, remap = np.unique(owner[selected], return_inverse=True)
    if not len(hairs):
        return {"photo_guided_strands": 0}
    lengths = rows[hairs, 0]
    n = int(lengths.max())
    sequence = np.arange(n)
    ids = starts[hairs, None] + np.minimum(lengths[:, None] - 1, sequence)
    interval = np.linalg.norm(np.diff(work[ids, :3], axis=1), axis=2)
    spacing = np.clip(interval, 0.045, 1.05)
    active = sequence[:-1] < (lengths[:, None] - 1)
    stiffness = np.where(active, 1 / spacing, 0)
    lower = np.zeros(ids.shape, np.float32)
    upper = np.zeros_like(lower)
    lower[:, 1:] = -stiffness
    upper[:, :-1] = -stiffness
    diagonal = -lower - upper + 0.055
    desired = np.zeros((*ids.shape, 2), np.float32)
    slot = selected - starts[hairs[remap]]
    desired[remap, slot] = wanted * stiffness[remap, slot, None]
    rhs = -desired.copy()
    rhs[:, 1:] += desired[:, :-1]
    # A tridiagonal least-squares solve per actual strand holds both ends
    # while fitting the desired tangents over several neighbouring controls.
    fixed = (sequence == 0) | (sequence >= (lengths[:, None] - 1))
    diagonal[fixed] = 1
    lower[fixed] = 0
    upper[fixed] = 0
    rhs[fixed] = 0
    for k in range(1, n):
        factor = lower[:, k] / diagonal[:, k - 1]
        diagonal[:, k] -= factor * upper[:, k - 1]
        rhs[:, k] -= factor[:, None] * rhs[:, k - 1]
    delta = np.zeros_like(rhs)
    delta[:, -1] = rhs[:, -1] / diagonal[:, -1, None]
    for k in range(n - 2, -1, -1):
        delta[:, k] = (rhs[:, k] - upper[:, k, None] * delta[:, k + 1]) / diagonal[
            :, k, None
        ]
    norm = np.linalg.norm(delta, axis=2)
    delta *= np.minimum(1.0, 13.5 / np.maximum(norm, 1e-5))[:, :, None]
    real = (
        (~fixed)
        & (s[ids] < 17)
        & (work[ids, 2] > 158.7)
        & (v[ids] < 234)
        & (norm > 0.02)
    )
    flat = ids[real]
    d = delta[real]
    keep = (
        smooth(158.7, 160.2, work[flat, 2])
        * (1 - smooth(210, 234, v[flat]))
        * (1 - smooth(13.8, 17, s[flat]))
    )
    d *= keep[:, None]
    work[flat, :3] = in_portrait(u[flat] + d[:, 0], v[flat] + d[:, 1], work[flat, 1])
    return {
        "photo_guided_strands": int((rows[hairs, 2] == 0).sum()),
        "photo_guided_motion_guides": int((rows[hairs, 2] == 1).sum()),
        "photo_guided_segments": len(selected),
        "photo_guided_controls": len(flat),
        "max_photographic_displacement_px": round(
            float(np.linalg.norm(d, axis=1).max()), 2
        ),
    }
