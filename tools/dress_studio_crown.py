"""Dress the part and hairline against the host's scalp in native centimetres."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_studio_lob import stations, triangles
from style_reference_hair import (
    AXES,
    STAGING,
    blender_curve_data,
    existing_geometry,
    load_strands,
    smooth,
    stage_geometry,
)


class Scalp:
    def __init__(self, face):
        self.tree = triangles([face], skin=True)
        # The Blender-to-native coordinate transform reflects Y. Determine
        # the physical outside from a ray entering the top of this mesh.
        _, normal, _, _ = self.tree.ray_cast((0, 0, 179), (0, 0, -1), 27)
        self.outward_sign = (1 if normal.z > 0 else -1) if normal is not None else None
        self.step = 0.05
        self.x0, self.y0 = -8.2, -8.0
        xs = np.arange(self.x0, 8.21, self.step)
        ys = np.arange(self.y0, 9.96, self.step)
        self.z = np.full((len(xs), len(ys)), np.nan, np.float32)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                hit, top_normal, _, _ = self.tree.ray_cast((x, y, 179), (0, 0, -1), 27)
                if hit is not None:
                    self.z[i, j] = hit.z
                    if self.outward_sign is None and abs(top_normal.z) > 0.5:
                        self.outward_sign = 1 if top_normal.z > 0 else -1

    def height(self, x, y):
        u = np.clip((x - self.x0) / self.step, 0, self.z.shape[0] - 1.001)
        v = np.clip((y - self.y0) / self.step, 0, self.z.shape[1] - 1.001)
        i, j = u.astype(np.int32), v.astype(np.int32)
        a, b = u - i, v - j
        return (1 - a) * ((1 - b) * self.z[i, j] + b * self.z[i, j + 1]) + a * (
            (1 - b) * self.z[i + 1, j] + b * self.z[i + 1, j + 1]
        )

    def surface(self, point):
        pos, norm, _, _ = self.tree.find_nearest(point)
        return np.asarray(pos, dtype=np.float32), np.asarray(norm, dtype=np.float32)

    def outward_surface(self, point):
        if self.outward_sign is None:
            raise ValueError("Could not find the outside of the scalp from above")
        position, normal = self.surface(point)
        return position, self.outward_sign * normal


def old_part(y):
    return np.interp(
        y, [-7, -4, -1, 2, 4, 6, 8.4], [-1.05, -1.23, -1.25, -1.49, -1.47, -1.31, -0.90]
    )


def part_shift(y):
    bend = np.interp(
        y,
        [-7, -4.5, -1, 1.8, 4, 6.1, 8.4, 9.2],
        [0, -0.11, -0.42, -0.62, -0.50, -0.25, 0.25, 0.35],
    )
    return bend + 0.073 * np.sin(1.42 * y + 0.7) + 0.024 * np.sin(3.85 * y)


def front_edge(x, y, z, groups):
    outer = (groups[:, 2] == 0) & (abs(x) < 6.8) & (y > 3.4) & (z > 156.7)
    xs = np.arange(-6.6, 6.61, 0.12)
    edge = np.array([np.quantile(y[outer & (abs(x - xx) < 0.22)], 0.982) for xx in xs])
    return np.interp(x, xs, edge)


def overlap_part(
    rows, points, scalp, start, line, along, length, root, root_d, side, soft_part
):
    """Carry small locks from alternating follicles across the curved part."""
    rng = np.random.default_rng(185596)
    ry = root[:, 1]
    density = np.zeros(len(rows))
    drift = np.zeros(len(rows))
    # Each window is a separate lock along the front-to-back axis. Their
    # different lengths leave intermittent glimpses of the underlying skin.
    windows = (
        (8.0, 0.31, -1, 0.82),
        (7.25, 0.50, 1, 0.86),
        (6.42, 0.23, -1, 0.65),
        (5.42, 0.40, -1, 0.72),
        (4.21, 0.37, 1, 0.86),
        (3.52, 0.19, -1, 0.65),
        (2.05, 0.41, -1, 0.82),
        (1.02, 0.31, 1, 0.72),
        (-0.37, 0.47, 1, 0.74),
        (-2.1, 0.37, -1, 0.70),
        (-3.50, 0.25, 1, 0.62),
    )
    if soft_part:
        windows = (
            (7.53, 0.76, -1, 0.31),
            (5.06, 0.95, 1, 0.27),
            (1.42, 1.17, -1, 0.23),
            (-2.64, 0.85, 1, 0.26),
        )
    for y0, width, direction, rate in windows:
        weight = np.exp(-(((ry - y0) / width) ** 2)) * (side == direction) * rate
        strongest = weight > density
        drift[strongest] = (0.20 + 0.10 * np.sin(y0)) * direction
        density = np.maximum(density, weight)
    span = 0.45 if soft_part else 0.62
    selected = (
        (length > 12)
        & (root[:, 2] > 161)
        & (abs(root_d) < span)
        & (rng.random(len(rows)) < density)
    )
    roots = points[start, :3].copy()
    reach = (
        rng.uniform(0.045, 0.21, len(rows))
        if soft_part
        else rng.uniform(0.15, 0.46, len(rows))
    )
    target_x = old_part(ry) + part_shift(ry) - side * reach
    dx = target_x - roots[:, 0]
    idx = np.flatnonzero(selected[line] & (along < 3.45))
    j, s = line[idx], along[idx]
    mix = 1 - smooth(0.0, 3.45, s)
    x, y, z = points[idx, :3].T
    xx = x + dx[j] * mix
    yy = y + drift[j] * mix
    dh = scalp.height(xx, yy) - scalp.height(x, y)
    points[idx, 0], points[idx, 1] = xx, yy
    points[idx, 2] = z + np.nan_to_num(dh, nan=0.0) + 0.097 * np.sin(s * np.pi / 3.45)
    return int((selected & (rows[:, 2] == 0)).sum())


def shape_crown(rows, points, scalp, rng, rolled, soft_part):
    start, end, line, along, length, t = stations(rows, points)
    old = points[:, :3].copy()
    root = old[start]
    rx, ry, rz = root.T
    # Read the actual bank on ambiguous follicles whose strands cross the part.
    distance = np.cumsum(
        np.r_[0, np.linalg.norm(np.diff(old, axis=0), axis=1)], dtype=np.float64
    )
    probe = np.minimum(
        np.searchsorted(distance, distance[start] + np.minimum(1.6, length)), end
    )
    side = np.where(old[probe, 0] > rx, 1.0, -1.0)
    root_d = rx - old_part(ry)
    short = (length < 5.8) & (rz > 160) & (ry > -4.5) & (abs(root_d) < 1.45)
    thin_zone = (1 - smooth(0.40, 1.45, abs(root_d))) * smooth(-4.5, -3, ry)
    remove = short & (rows[:, 2] == 0) & (rng.random(len(rows)) < 0.70 * thin_zone)

    # Move the crown as a continuous surface field. Roots follow the scanned
    # skin while the neck and shoulder sections keep their previous coordinates.
    upper = np.flatnonzero((old[:, 2] > 158.4) & (old[:, 1] > -6.4))
    j = line[upper]
    x, y, z = old[upper].T
    dist = x - old_part(y)
    field = smooth(158.4, 162.3, z) * smooth(-6.4, -3.5, y)
    shift = part_shift(y) * np.exp(-((dist / 3.6) ** 2))
    half_gap = 0.061 + 0.035 * np.sin(1.45 * y) + 0.017 * np.cos(3.6 * y)
    if rolled:
        half_gap *= 0.57
    shift += np.tanh(dist / 0.060) * half_gap * np.exp(-((dist / 0.52) ** 2))
    moved_x = x + field * shift
    difference = scalp.height(moved_x, y) - scalp.height(x, y)
    points[upper, 0] = moved_x
    points[upper, 2] += np.nan_to_num(difference, nan=0.0).clip(-0.36, 0.36)
    original_bank = points[upper, :3].copy() if soft_part else None

    # Long front layers rise off their roots, sweep back, then settle into
    # the original sides. Neighbouring roots share a lock's curvature.
    s = along[upper]
    extent = smooth(4.0, 12.0, length[j]) * field
    fore = np.exp(-(((ry[j] - 6.65) / 4.25) ** 2))
    bank = np.exp(-(((abs(root_d[j]) - 1.15) / 3.2) ** 2))
    main = (side[j] + 1) * 0.5
    twist = 1.40 * ry[j] + 0.19 * rx[j] + 0.056 * rx[j] ** 2
    lock = np.sin(twist) + 0.30 * np.sin(2.63 * twist + 0.5)
    arch = (1 - np.exp(-s / 0.72)) * np.exp(-(((s - 2.35 - 0.25 * lock) / 3.25) ** 2))
    contact = 1 - smooth(0.12, 1.05, front_edge(rx, ry, rz, rows) - ry)
    if rolled:
        # Keep a lower, nearly tangent anterior layer over the base of the
        # lifted bank. Lifting every leading follicle exposes parallel gaps.
        arch = (
            smooth(0.10, 1.86, s)
            * np.exp(-(((s - 2.85 - 0.30 * lock) / 3.1) ** 2))
            * (0.77 - 0.46 * contact[j])
        )
        if soft_part:
            arch *= 1 - 0.22 * main * fore
    roll = extent * arch * bank
    points[upper, 2] += roll * (
        (0.19 + 0.48 * main) * (0.34 + fore) + fore * (0.26 + 0.14 * lock)
    )
    points[upper, 0] -= side[j] * roll * (0.03 + 0.27 * main) * fore
    sweep = (1 - np.exp(-s / 1.8)) * np.exp(-(((s - 4.4) / 3.4) ** 2))
    points[upper, 1] += roll * fore * (0.43 + 0.20 * main)
    points[upper, 1] -= extent * sweep * fore * (0.39 + 0.36 * main + 0.22 * lock)
    points[upper, 2] += extent * sweep * (0.04 + 0.11 * fore) * lock
    if rolled:
        points[upper, 1] += extent * sweep * contact[j] * (0.50 + 0.23 * main)
        # Vary the turn of whole neighbouring locks, with phase following the
        # crown surface. This breaks the single flat catchlight across a bank.
        wave = np.sin(2.05 * (y - 0.105 * dist**2) + 0.37 * np.cos(y * 1.3))
        arc = (
            extent
            * smooth(0.1, 2.4, s)
            * (1 - smooth(7.2, 13.3, s))
            * (0.32 + 0.68 * fore)
        )
        if soft_part:
            wave = np.sin(
                1.65 * (y - 0.09 * dist**2) + 0.47 * np.cos(y * 1.3) + 0.13 * dist
            )
            arc *= 0.53
        points[upper, 1] += arc * wave * 0.23
        points[upper, 2] += arc * wave * 0.075
        if soft_part:
            # Keep the narrow leading bank over the roots seen through it in
            # front view, then merge it progressively into the lifted section.
            cover = 0.86 * contact[j] * (1 - smooth(3.5, 7.0, s))
            points[upper, :3] += (original_bank - points[upper, :3]) * cover[:, None]

    # Retained short follicles lie along the scalp rather than standing up
    # in a dense patch between the two long banks.
    idx = np.flatnonzero(short[line])
    si = line[idx]
    u = t[idx]
    new_root = points[start, :3].copy()
    reach = np.clip(length * rng.uniform(0.57, 0.86, len(rows)), 0.32, 2.65)
    travel_y = rng.uniform(-0.64, 0.18, len(rows))
    curl = rng.uniform(-0.19, 0.19, len(rows))
    dx = side[si] * reach[si] * (0.81 * u + 0.19 * u**2)
    dy = reach[si] * (u * travel_y[si] + curl[si] * np.sin(np.pi * u))
    xx = new_root[si, 0] + dx
    yy = new_root[si, 1] + dy
    root_h = scalp.height(new_root[si, 0], new_root[si, 1])
    height = scalp.height(xx, yy)
    good = np.isfinite(height) & np.isfinite(root_h)
    idx, si, u = idx[good], si[good], u[good]
    points[idx, 0], points[idx, 1] = xx[good], yy[good]
    offset = new_root[si, 2] - root_h[good]
    points[idx, 2] = (
        height[good]
        + offset * (1 - u)
        + 0.047 * u
        + (0.055 + 0.035 * np.sin(ry[si] * 2)) * np.sin(np.pi * u)
    )
    fine = rng.uniform(0.37, 0.68, len(rows))
    points[idx, 3] *= fine[si] * (1 - 0.18 * u**2)

    # A sparse set of longer surface fibres lifts away from the local locks
    # in an arc, meeting the parent lock again before reaching the temple.
    candidates = np.flatnonzero(
        (rows[:, 2] == 0)
        & (length > 14)
        & (rz > 162)
        & (ry > -2.7)
        & (abs(root_d) < 4.6)
    )
    loose = rng.choice(candidates, min(248, len(candidates)), replace=False)
    rise = np.zeros(len(rows), dtype=np.float32)
    rise[loose] = rng.uniform(0.16, 0.62, len(loose))
    amp = rise[j] * extent * smooth(0.2, 2.6, s) * (1 - smooth(3.4, 8.4, s))
    points[upper, 2] += amp
    points[upper, 1] += amp * (0.45 + 0.44 * np.sin(ry[j] * 1.7))
    points[upper, 3] *= np.where(rise[j] > 0, 0.78, 1)

    cross_count = (
        overlap_part(
            rows,
            points,
            scalp,
            start,
            line,
            along,
            length,
            root,
            root_d,
            side,
            soft_part,
        )
        if rolled
        else 0
    )
    render = rows[:, 2] == 0
    return ~remove, {
        "removed_central_short_render_strands": int(remove.sum()),
        "redressed_central_short_render_strands": int((short & render & ~remove).sum()),
        "raised_surface_fibres": int(len(loose)),
        "render_strands_crossing_in_locks": cross_count,
        "maximum_original_point_shift_below_158_cm_mm": float(
            np.abs(points[old[:, 2] < 158, :3] - old[old[:, 2] < 158]).max() * 10
        ),
    }


def hairline(rows, points, scalp, rng):
    start = np.cumsum(rows[:, 0], dtype=np.int64) - rows[:, 0]
    roots = points[start, :3]
    x, y, z = roots.T
    outer = (rows[:, 2] == 0) & (abs(x) < 6.8) & (y > 3.4) & (z > 156.7)
    behind = front_edge(x, y, z, rows) - y
    sites = np.flatnonzero(outer & (behind > -0.16) & (behind < 0.36))
    chosen = rng.choice(sites, min(610, len(sites)), replace=False)
    new_rows = np.zeros((len(chosen), 3), dtype=np.int32)
    new_rows[:, 0], new_rows[:, 1] = 12, rows[chosen, 1]
    curves = np.empty((len(chosen), 12, 4), dtype=np.float32)
    u = np.linspace(0, 1, 12)
    for k, i in enumerate(chosen):
        pos, n = scalp.surface(roots[i])
        side = -1 if pos[0] < old_part(pos[1]) + part_shift(pos[1]) else 1
        lateral = np.array([side, 0.0, 0.0])
        lateral -= n * np.dot(lateral, n)
        lateral /= np.linalg.norm(lateral)
        toward_face = np.cross(n, lateral)
        if np.dot(toward_face, (0, 0.7, -1)) < 0:
            toward_face *= -1
        origin = (
            pos
            + rng.uniform(-0.22, 0.17) * toward_face
            + rng.uniform(-0.065, 0.065) * lateral
        )
        sweep = rng.uniform(0.35, 1.40)
        advance = rng.uniform(-0.32, 0.40)
        wave = rng.uniform(0.06, 0.29)
        elevation = rng.uniform(0.017, 0.075)
        root_width = rng.uniform(0.0018, 0.0048)
        for j, t in enumerate(u):
            query = (
                origin
                + lateral * (sweep * t)
                + toward_face * (advance * t + wave * np.sin(np.pi * t))
            )
            skin, normal = scalp.surface(query)
            curves[k, j, :3] = skin + normal * (
                0.005 + 0.008 * t + elevation * np.sin(np.pi * t)
            )
            curves[k, j, 3] = root_width * (0.09 + 0.91 * (1 - t**1.45))
    return new_rows, curves.reshape(-1, 4)


def save_editable_scene(name, folder, rows, points):
    curves = [o for o in bpy.context.scene.objects if o.type == "CURVES"]
    existing = {
        (o["studio_groom_guide_object"], o["studio_groom_group_id"]): o
        for o in curves
        if "studio_groom_guide_object" in o
    }
    hair = next((o for (guide, _), o in existing.items() if not guide), curves[0])
    unmarked_source = not existing
    collection = hair.users_collection[0]
    materials = list(hair.data.materials)
    group_types = np.unique(rows[:, [2, 1]], axis=0)
    for index, (is_guide, group_id) in enumerate(group_types):
        selected = (rows[:, 2] == is_guide) & (rows[:, 1] == group_id)
        kind = "Guides" if is_guide else "Strands"
        label = f"{name}_{kind}_{group_id}"
        data = blender_curve_data(
            label, rows[selected], points[np.repeat(selected, rows[:, 0])]
        )
        obj = existing.pop((int(is_guide), int(group_id)), None)
        if obj is None and index == 0 and unmarked_source:
            obj = hair
        if obj is not None:
            current_materials = list(obj.data.materials) or materials
            obj.data, obj.name = data, label
        else:
            current_materials = materials
            obj = bpy.data.objects.new(label, data)
            collection.objects.link(obj)
        if is_guide:
            obj.hide_render = True
            obj.hide_set(True)
        else:
            for material in current_materials:
                data.materials.append(material)
        obj["studio_groom_guide_object"] = int(is_guide)
        obj["studio_groom_group_id"] = int(group_id)
        obj["studio_curve_order"] = np.flatnonzero(selected).tolist()
        obj.matrix_world = Matrix.Identity(4)
    for obsolete in existing.values():
        bpy.data.objects.remove(obsolete, do_unlink=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")))


def read_editable_scene():
    objects = [
        o
        for o in bpy.context.scene.objects
        if o.type == "CURVES" and "studio_groom_guide_object" in o
    ]
    if not objects:
        raise ValueError("Open the editable studio groom before exporting curve edits")
    headers, vertices, order = [], [], []
    next_order = (
        max((max(o["studio_curve_order"], default=-1) for o in objects), default=-1) + 1
    )
    for obj in sorted(objects, key=lambda o: o.name):
        rows, points = existing_geometry(obj)
        if not len(rows):
            continue
        rows[:, 1] = obj["studio_groom_group_id"]
        rows[:, 2] = obj["studio_groom_guide_object"]
        indices = np.asarray(obj["studio_curve_order"], dtype=np.int64)[: len(rows)]
        if len(indices) < len(rows):
            new_count = len(rows) - len(indices)
            indices = np.concatenate(
                (indices, np.arange(next_order, next_order + new_count))
            )
            next_order += new_count
        order.append(indices)
        matrix = np.asarray(obj.matrix_world)
        if not np.array_equal(matrix, np.eye(4)):
            local = points[:, :3] / AXES
            start = np.cumsum(rows[:, 0], dtype=np.int64) - rows[:, 0]
            end = start + rows[:, 0] - 1
            idx = np.arange(len(points))
            prev, after = np.maximum(idx - 1, 0), np.minimum(idx + 1, len(points) - 1)
            prev[start], after[end] = start, end
            tangent = local[after] - local[prev]
            linear = matrix[:3, :3]
            stretch = np.linalg.norm(tangent @ linear.T, axis=1) / np.maximum(
                np.linalg.norm(tangent, axis=1), 1e-12
            )
            # For an affine object transform use the equivalent circular
            # cross section of each fibre, preserving volume per unit length.
            volume = abs(np.linalg.det(linear))
            stretch = np.where(stretch > 1e-8, stretch, np.cbrt(volume))
            points[:, 3] *= np.sqrt(volume / np.maximum(stretch, 1e-12))
            points[:, :3] = (local @ linear.T + matrix[:3, 3]) * AXES
        headers.append(rows)
        vertices.append(points)
    if not headers:
        raise ValueError("The editable studio groom contains no strands or guides")
    rows, points = np.concatenate(headers), np.concatenate(vertices)
    perm = np.argsort(np.concatenate(order), kind="stable")
    counts = rows[perm, 0]
    start = np.cumsum(rows[:, 0], dtype=np.int64) - rows[:, 0]
    new_start = np.cumsum(counts, dtype=np.int64) - counts
    remap = np.arange(len(points)) + np.repeat(start[perm] - new_start, counts)
    return rows[perm], points[remap]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="StudioCrown20")
    parser.add_argument("--study", choices=("18", "19", "20"), default="20")
    parser.add_argument("--save-blend", action="store_true")
    parser.add_argument("--export-edits", action="store_true")
    args = parser.parse_args(
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    )
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    if args.export_edits:
        rows, pts = read_editable_scene()
        print(stage_geometry(out, args.name, rows, pts), flush=True)
        return
    rows, points = load_strands(STAGING / "Sources" / "GA_StudioCollarbone17.curves")
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    scalp = Scalp(face)
    keep, report = shape_crown(
        rows,
        points,
        scalp,
        np.random.default_rng(181146),
        args.study in ("19", "20"),
        args.study == "20",
    )
    baby_rows, baby_points = hairline(
        rows, points, scalp, np.random.default_rng(180522)
    )
    verts = np.concatenate((points[np.repeat(keep, rows[:, 0])], baby_points))
    rows = np.concatenate((rows[keep], baby_rows))
    if not np.isfinite(verts).all() or not (verts[:, 3] > 0).all():
        raise ValueError("Invalid crown strand geometry")
    report.update(
        {
            "fine_hairline_strands": len(baby_rows),
            "render_strands": int((rows[:, 2] == 0).sum()),
            "guides": int((rows[:, 2] == 1).sum()),
            "points": len(verts),
        }
    )
    report["alembic"] = stage_geometry(out, args.name, rows, verts)
    (out / "crown.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if args.save_blend:
        save_editable_scene(args.name, out, rows, verts)


if __name__ == "__main__":
    main()
