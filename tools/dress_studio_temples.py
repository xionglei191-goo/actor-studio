"""Comb the outer temple locks and the section released below the tucked ear."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dress_studio_crown import save_editable_scene
from fit_studio_lob import (
    clear_segments,
    fit_clearance,
    measure,
    stations,
    surfaces,
    triangles,
)
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry


def downward_section(rows, points, strand_ids, height):
    """Frontmost descending intersection on each strand in native head space."""
    xyz = points[:, :3]
    seg = np.flatnonzero(
        (xyz[:-1, 2] >= height)
        & (xyz[1:, 2] < height)
        & (strand_ids[1:] == strand_ids[:-1])
    )
    u = (height - xyz[seg, 2]) / (xyz[seg + 1, 2] - xyz[seg, 2])
    pos = xyz[seg] + (xyz[seg + 1] - xyz[seg]) * u[:, None]
    result = np.full((len(rows), 2), np.nan, np.float32)
    order = np.argsort(pos[:, 1], kind="stable")
    result[strand_ids[seg[order]]] = pos[order, :2]
    return result


def section_locks(front_depth, side):
    # Adjacent locks follow the same comb. Their bends peak at different heights.
    centers = np.array([-7.4, -4.7, -2.3, 0.4, 2.35, 4.7, 6.4, 8.25])
    widths = np.array([1.6, 1.25, 1.22, 1.05, 0.93, 0.88, 0.80, 0.64])
    distance = (front_depth[:, None] - centers - 0.23 * side[:, None]) / widths
    weights = np.exp(-0.5 * distance**2)
    weights /= np.maximum(weights.sum(axis=1)[:, None], 1e-8)
    bend_height = weights @ np.array(
        [157.1, 155.1, 157.8, 155.5, 158.4, 156.8, 158.6, 159.8]
    )
    sweep = weights @ np.array([0.19, -0.33, 0.67, -0.39, 0.94, 0.18, 0.79, 0.29])
    volume = weights @ np.array([0.31, -0.16, 0.36, -0.28, 0.44, -0.18, 0.24, -0.07])
    release = weights @ np.array([0.31, 1.55, 0.64, 1.78, 0.39, 1.43, 0.72, 0.42])
    return bend_height, sweep, volume, release


def soften_face_edge(
    rows, points, source, strand, along, anchor, ridge, tips, rng, layered
):
    candidates = (
        (anchor[:, 0] > 3.6)
        & (anchor[:, 0] < 6.48)
        & (anchor[:, 1] > 6.7)
        & (anchor[:, 1] < 8.9)
    )
    positions = np.flatnonzero(candidates & (rows[:, 2] == 0) & ~np.isfinite(tips))
    selected = rng.choice(
        positions, min(108 if layered else 166, len(positions)), replace=False
    )
    picked = np.zeros(len(rows), bool)
    picked[selected] = True
    picked |= candidates & (rows[:, 2] == 1) & (ridge > 0.15)
    # The inside and outside of the sweep overlap. Fibres in each small section
    # share curvature while retaining their original follicle and terminal direction.
    width = rng.uniform(0.50, 0.80, len(rows)).astype(np.float32)
    xmid = np.nan_to_num(anchor[:, 0], nan=4.6)
    ymid = np.nan_to_num(anchor[:, 1], nan=7.3)
    bank = np.clip(
        0.48
        + 0.27 * np.sin(1.8 * xmid + 1.25 * ymid)
        + 0.15 * np.sin(4.1 * xmid - 0.7 * ymid)
        + rng.normal(0, 0.145, len(rows)),
        0,
        1,
    )
    ix = np.flatnonzero(
        picked[strand] & (source[:, 2] > 153.5) & (source[:, 2] < 164.2) & (along > 0.4)
    )
    s = strand[ix]
    x, y, z = points[ix, :3].T.copy()
    line = np.interp(
        z,
        [153.5, 155.1, 157.55, 159.3, 160.95, 162.4, 164.2],
        [8.60, 7.65, 6.30, 5.45, 4.70, 3.93, 3.40],
    )
    spread = np.interp(z, [153.5, 156.6, 160.1, 164.2], [0.87, 1.05, 0.74, 0.45])
    wave = 0.21 * np.sin((z - 157.8) * 0.67 + 1.15 * bank[s]) + 0.12 * np.sin(
        1.34 * ymid[s] + 0.42 * z
    )
    position = line + spread * bank[s] + wave
    envelope = (
        smooth(153.5, 156.5, z)
        * (1 - smooth(162.25, 164.2, z))
        * smooth(0.4, 2.0, along[ix])
    )
    if layered:
        position += 0.27 + 0.44 * bank[s] * np.exp(-(((z - 160.8) / 2.1) ** 2))
        envelope *= 0.46 + 0.31 * (1 - bank[s])
        width *= 0.83
    change = envelope * np.clip(position - x, -1.42, 1.05)
    points[ix, 0] += change
    points[ix, 1] -= 0.62 * change
    # Keep the swept filaments tangent to the measured forehead.
    host = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    mesh = triangles([host], skin=True)
    for j, blend in zip(ix, envelope):
        if blend > 0.05:
            xx, yy, zz = points[j, :3]
            hit = mesh.ray_cast((xx, 19, zz), (0, -1, 0), 22)[0]
            if hit is not None:
                points[j, 1] = max(yy, hit.y + 0.035 * blend)
    render = picked[strand] & (rows[strand, 2] == 0)
    points[render, 3] *= width[strand[render]]
    shorten = rng.choice(selected, size=min(38, len(selected)), replace=False)
    tips[shorten] = rng.uniform(150.8, 157.1, len(shorten))
    return len(selected)


def split_surface_locks(rows, points, source, strand, along, section, rng):
    # Measure the outer layer per side and depth on the original ear-height section.
    outer = np.zeros(len(rows), np.float32)
    for side in (-1, 1):
        known = np.isfinite(section[:, 1]) & (section[:, 0] * side > 3.5)
        positions = np.flatnonzero(known & (rows[:, 2] == 0))
        centers = []
        inside = []
        outside = []
        for y0 in np.arange(-9.5, 8.9, 0.68):
            near = positions[abs(section[positions, 1] - y0) < 0.60]
            if len(near) > 22:
                low, high = np.percentile(side * section[near, 0], [53, 91])
                centers.append(y0)
                inside.append(low)
                outside.append(max(high, low + 0.09))
        y = section[known, 1]
        outer[known] = smooth(
            np.interp(y, centers, inside),
            np.interp(y, centers, outside),
            side * section[known, 0],
        )
    depth = np.nan_to_num(section[:, 1], nan=-14)
    outer *= smooth(-8.8, -4.8, depth) * (1 - smooth(8.0, 9.15, depth))
    eligible = np.flatnonzero((outer > 0.75) & (rows[:, 2] == 0))
    free = np.zeros(len(rows), np.float32)
    loose = rng.choice(eligible, min(104, len(eligible)), replace=False)
    free[loose] = rng.uniform(0.25, 0.67, len(loose))

    idx = np.flatnonzero(
        (outer[strand] > 0.002)
        & (along > 0.55)
        & (source[:, 2] > 142.6)
        & (source[:, 2] < 165.7)
    )
    s = strand[idx]
    x, y, z = points[idx, :3].T.copy()
    side = np.sign(x)
    g = depth[s]
    # The broad face-side lock peels behind the ear. A narrower lock in front
    # crosses its glint before turning back. Vary the release along each flank.
    near_face = np.exp(-(((g - 6.3) / 1.54) ** 2))
    forward = np.exp(-(((g - 3.85) / 1.34) ** 2))
    mid = np.exp(-(((g - 0.55) / 1.64) ** 2))
    rear = np.exp(-(((g + 3.35) / 1.83) ** 2))
    phase = 0.56 * np.sin(g * 1.08 + 0.75 * side)
    upper = np.exp(-(((z - 159.75 - phase) / 2.67) ** 2))
    cheek = np.exp(-(((z - 154.15 - phase) / 3.21) ** 2))
    neck = np.exp(-(((z - 147.95 + phase) / 2.85) ** 2))
    damp_left = np.where(side < 0, 0.71, 1.0)
    flow = (
        near_face * (0.078 * upper - 0.145 * cheek)
        + forward * (-0.074 * upper + 0.137 * cheek)
        + mid * (0.087 * upper - 0.088 * cheek)
        + rear * (-0.084 * upper + 0.084 * cheek)
    ) * damp_left
    flow += neck * (0.091 * near_face - 0.080 * mid + 0.092 * rear)
    hold = (
        outer[s]
        * smooth(0.55, 3.3, along[idx])
        * (1 - smooth(163.1, 165.7, z))
        * smooth(142.6, 145.0, z)
    )
    angle = side * hold * flow
    cs, sn = np.cos(angle), np.sin(angle)
    dx = x * cs + (y + 0.7) * sn - x
    dy = (y + 0.7) * cs - x * sn - (y + 0.7)
    surface = (
        upper * (0.33 * near_face - 0.22 * forward + 0.30 * mid)
        + cheek * (-0.22 * near_face + 0.44 * forward + 0.28 * rear)
        + neck * (0.28 * near_face - 0.24 * mid + 0.22 * rear)
    )
    # A sparse subset of native tapered fibres sits above the lock for part
    # of its length. The ends flow back into the neighbouring section.
    lift = free[s] * np.exp(-(((z - (155.8 + 1.6 * np.sin(0.86 * g))) / 4.15) ** 2))
    radial = np.maximum(np.hypot(x, y + 0.7), 1.0)
    points[idx, 0] += dx + hold * (surface + lift) * x / radial
    points[idx, 1] += dy + hold * (surface + lift) * (y + 0.7) / radial
    points[:, 3] *= np.where(free[strand] > 0, 0.69, 1.0)
    return {
        "outer_section_render": int(((outer > 0.35) & (rows[:, 2] == 0)).sum()),
        "outer_section_guides": int(((outer > 0.35) & (rows[:, 2] == 1)).sum()),
        "looser_outer_fibres": len(loose),
    }


def comb_banks(rows, points, soft_edge, layered):
    start, _, strand, along, length, _ = stations(rows, points)
    xyz = points[:, :3]
    original = xyz.copy() if soft_edge else None
    root = xyz[start].copy()
    middle = downward_section(rows, points, strand, 160.15)
    lower = downward_section(rows, points, strand, 155.8)
    front = downward_section(rows, points, strand, 161.86)
    where = np.where(
        np.isfinite(middle), middle, np.where(np.isfinite(lower), lower, root[:, :2])
    )
    side = np.where(where[:, 0] >= 0, 1.0, -1.0)
    height, swing, volume, release = section_locks(where[:, 1], side)
    # The isolated lock traverses both measured sections on nearly the same line.
    deviation = ((middle[:, 0] - 4.74) / 0.40) ** 2 + (
        (middle[:, 1] - 8.10) / 0.45
    ) ** 2
    deviation += ((front[:, 0] - 4.05) / 0.55) ** 2 + ((front[:, 1] - 8.03) / 0.56) ** 2
    ridge = np.nan_to_num(np.exp(-0.28 * deviation), nan=0)
    rng = np.random.default_rng(210731)
    edge = np.flatnonzero((ridge > 0.51) & (rows[:, 2] == 0) & (length > 16))
    wisps = rng.choice(edge, size=min(21, len(edge) // 4), replace=False)
    shorten = np.zeros(len(rows), bool)
    shorten[wisps] = True

    use = np.flatnonzero(
        (abs(xyz[:, 0]) > 2.35)
        & (xyz[:, 2] > 142.3)
        & (xyz[:, 2] < 166.7)
        & (along > 0.22)
    )
    s = strand[use]
    x, y, z = xyz[use].T.copy()
    sg = np.where(x > 0, 1.0, -1.0)
    side_weight = smooth(2.35, 6.0, abs(x)) * smooth(-8.7, -3.5, y)
    held = smooth(0.22, 3.0, along[use]) * (1 - smooth(163.4, 166.7, z))
    held *= smooth(142.3, 145.9, z)
    front_bank = smooth(0.9, 6.9, y)
    crest = np.exp(-(((z - height[s]) / 3.25) ** 2))
    return_arc = np.exp(-(((z - (height[s] - 5.0)) / 3.0) ** 2))
    top_arc = np.exp(-(((z - 160.0) / 3.15) ** 2))
    right = x > 0
    # Tangential motion around the brow carries the isolated long ribbon into the side section.
    sweep = side_weight * (
        (0.028 + 0.080 * swing[s]) * crest - 0.035 * swing[s] * return_arc
    )
    sweep += right * front_bank * side_weight * (0.068 * crest + 0.040 * top_arc)
    gather = 0.171 * ridge[s] * np.where(shorten[s], 0.42, 1.0)
    sweep += right * gather * np.exp(-(((z - 160.0) / 3.4) ** 2))
    angle = sg * held * sweep
    cs, sn = np.cos(angle), np.sin(angle)
    new_x = x * cs + (y + 0.65) * sn
    new_y = (y + 0.65) * cs - x * sn - 0.65

    # Shallow shoulders in the outer layer break a single continuous specular band.
    relief = held * side_weight * (volume[s] * crest - 0.58 * volume[s] * return_arc)
    radial = np.sqrt(x * x + (y + 0.65) ** 2)
    new_x += relief * x / np.maximum(radial, 1)
    new_y += relief * (y + 0.65) / np.maximum(radial, 1)

    # Open the right cheek gradually into the forward edge of the ear.
    ear_height = np.exp(-(((z - 154.35) / 3.65) ** 2))
    tuck = held * right * side_weight * front_bank * ear_height
    new_y -= tuck * (0.86 + 0.88 * smooth(0.4, 6.4, where[s, 1]) + 0.42 * swing[s])
    # On the already-tucked side, release the hair down the neck in overlapping sections.
    left = x < 0
    under_ear = np.exp(-(((z - 148.9) / 2.75) ** 2))
    below = held * left * smooth(5.7, 8.4, -x) * smooth(-8.0, -4.4, y) * under_ear
    new_x += below * (0.32 + 0.45 * smooth(7.7, 9.6, -x))
    new_y -= below * (0.54 + 0.21 * release[s])
    new_z = z - below * release[s]
    if soft_edge:
        # Return the outer fringe towards the forehead while the original hard
        # lock remains integrated into it. The recession fades down the cheek.
        face_edge = right * smooth(3.5, 7.4, y) * smooth(154.4, 159.0, z)
        strand_mix = 1 - face_edge * ((0.48 if layered else 0.68) - 0.29 * ridge[s])
        new_x = x + (new_x - x) * strand_mix
        new_y = y + (new_y - y) * strand_mix
        posterior = left * smooth(7.55, 9.15, -x) * (1 - smooth(-3.2, 0.9, y))
        posterior *= smooth(-13.5, -8.2, y) * np.exp(-(((z - 148.3) / 3.45) ** 2))
        new_x += 0.85 * held * posterior
        new_y -= 0.42 * held * posterior
    xyz[use, 0], xyz[use, 1], xyz[use, 2] = new_x, new_y, new_z

    tips = np.full(len(rows), np.inf)
    tips[wisps] = rng.uniform(152.1, 158.0, len(wisps))
    woven = (
        soften_face_edge(
            rows, points, original, strand, along, middle, ridge, tips, rng, layered
        )
        if soft_edge
        else 0
    )
    report = {
        "identified_edge_render": int(np.sum((ridge > 0.51) & (rows[:, 2] == 0))),
        "identified_edge_guides": int(np.sum((ridge > 0.51) & (rows[:, 2] == 1))),
        "face_framing_shortened": int(np.isfinite(tips).sum()),
        "finer_edge_strands": woven,
    }
    if layered:
        report.update(
            split_surface_locks(rows, points, original, strand, along, lower, rng)
        )
    return tips, report


def taper_wisps(rows, points, heights):
    """Cut only the selected edge fibres, interpolating a new tapered terminal vertex."""
    keep = np.ones(len(points), bool)
    starts = np.cumsum(rows[:, 0], dtype=np.int64) - rows[:, 0]
    output = rows.copy()
    for i in np.flatnonzero(np.isfinite(heights)):
        part = points[starts[i] : starts[i] + rows[i, 0]]
        dz = part[:, 2] - heights[i]
        crossings = np.flatnonzero((dz[:-1] >= 0) & (dz[1:] < 0))
        if not len(crossings):
            continue
        k = crossings[0] + 1
        f = dz[k - 1] / (dz[k - 1] - dz[k])
        tip_width = part[-1, 3] * 0.82
        part[k] = part[k - 1] + f * (part[k] - part[k - 1])
        path = np.r_[
            0, np.cumsum(np.linalg.norm(np.diff(part[: k + 1, :3], axis=0), axis=1))
        ]
        u = path / max(path[-1], 1e-8)
        fade = smooth(0.47, 1.0, u)
        part[: k + 1, 3] = 0.73 * part[: k + 1, 3] * (1 - fade) + tip_width * fade
        keep[starts[i] + k + 1 : starts[i] + len(part)] = False
        output[i, 0] = k + 1
    return output, points[keep]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name")
    parser.add_argument("--study", type=int, choices=(21, 22, 23), default=23)
    parser.add_argument("--save-blend", action="store_true")
    args = parser.parse_args(
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    )
    rows, points = load_strands(STAGING / "Sources/GA_StudioCrown20.curves")
    initial = points.copy()
    old_objects = set(bpy.context.scene.objects)
    ears, shirt = surfaces()
    name = args.name or f"StudioTemple{args.study}"
    tips, report = comb_banks(rows, points, args.study >= 22, args.study == 23)
    _, _, strand, along, _, _ = stations(rows, points)
    fit_clearance(points[:, :3], strand, along, ears, shirt)
    clear_segments(rows, points, ears, shirt)
    roots = np.cumsum(rows[:, 0], dtype=np.int64) - rows[:, 0]
    displacement = np.linalg.norm(points[:, :3] - initial[:, :3], axis=1)
    moved = np.maximum.reduceat(displacement, roots)
    report.update(
        {
            "source": "GA_StudioCrown20",
            "root_max_shift_cm": float(displacement[roots].max()),
            "render_strands_moved_over_1mm": int(
                ((moved > 0.1) & (rows[:, 2] == 0)).sum()
            ),
            "guides_moved_over_1mm": int(((moved > 0.1) & (rows[:, 2] == 1)).sum()),
        }
    )
    rows, points = taper_wisps(rows, points, tips)
    report["clearance"] = measure(rows, points, ears, shirt)
    if (
        not np.isfinite(points).all()
        or np.any(points[:, 3] <= 0)
        or report["root_max_shift_cm"] > 0.00002
    ):
        raise ValueError("Invalid temple geometry")
    if (
        report["clearance"]["ear_sample_crossings"]
        or report["clearance"]["shirt_sample_crossings"]
    ):
        raise ValueError(f"Temple locks cross their host: {report['clearance']}")
    for obj in set(bpy.context.scene.objects) - old_objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    out = STAGING / name
    out.mkdir(exist_ok=True)
    report["render_strands"] = int((rows[:, 2] == 0).sum())
    report["guides"] = int((rows[:, 2] == 1).sum())
    report["points"] = len(points)
    report["alembic"] = stage_geometry(out, name, rows, points)
    (out / "temples.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if args.save_blend:
        save_editable_scene(name, out, rows, points)


if __name__ == "__main__":
    main()
