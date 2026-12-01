"""Restyle the studio's bound curves in their original scalp coordinate space.

Run in Blender background mode with the original AnchorHair blend open.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "ue5" / "ActorStudioUE" / "Staging" / "BioHumanGroom"
sys.path.insert(0, str(STAGING))
from generate_anchor_collarbone_lob import hairline_min_z


def smooth(low, high, values):
    t = np.clip((values - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def skin_surface():
    verts, faces = [], []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not ("FaceMesh" in obj.name or "BodyMesh" in obj.name):
            continue
        start = len(verts)
        world = obj.matrix_world
        verts.extend(world @ v.co for v in obj.data.vertices)
        faces.extend([start + i for i in poly.vertices] for poly in obj.data.polygons if poly.material_index == 0)
    return BVHTree.FromPolygons(verts, faces)


def locks(points, rng):
    """Group by root and by the path around the ear so nearby layers stay distinct."""
    station = points[:, 10]
    features = np.column_stack((points[:, 0, 0], points[:, 0, 1], station[:, 0] * 1.3, station[:, 1] * 1.2))
    sample = features[::9]
    centers = sample[rng.choice(len(sample), 92, replace=False)].copy()
    for _ in range(8):
        group = ((sample[:, None] - centers) ** 2).sum(axis=-1).argmin(axis=1)
        for i in range(len(centers)):
            region = sample[group == i]
            if len(region):
                centers[i] = region.mean(axis=0)
    group = np.concatenate([
        ((f[:, None] - centers) ** 2).sum(axis=-1).argmin(axis=1)
        for f in np.array_split(features, 20)
    ])
    guides = np.stack([points[group == i].mean(axis=0) for i in range(len(centers))])
    return group, guides


def restyle(points, radii):
    rng = np.random.default_rng(1847)
    root = points[:, 0]
    theta = np.arctan2(root[:, 0], -(root[:, 1] + 0.008))
    axis = np.linspace(-np.pi, np.pi, 1025)
    edge_height = np.interp(theta, axis, [hairline_min_z(a) for a in axis])
    clearance = root[:, 2] - edge_height
    coast = 0.0022 * np.sin(theta * 13 + 0.5) + 0.0015 * np.sin(theta * 23 - 1)
    frontal = 1 - smooth(0.95, 1.65, np.abs(theta))
    frontier = (1 - smooth(-0.001, 0.009, clearance - coast)) * frontal
    fine = radii[:, 5] < 0.000024
    keep = fine | (rng.random(len(points)) > frontier * 0.76)
    points, radii, frontier = points[keep].copy(), radii[keep].copy(), frontier[keep]
    root = points[:, 0].copy()
    u = np.linspace(0, 1, points.shape[1], dtype=np.float32)[None, :]
    side = np.sign(points[:, 12, 0])[:, None]
    long = np.linalg.norm(points[:, -1] - root, axis=1) > 0.090
    group, guides = locks(points[long], rng)
    n = len(guides)
    phase = rng.uniform(-np.pi, np.pi, n)[group, None]
    curl = rng.uniform(-0.009, 0.013, n)[group, None]
    front = (1 - smooth(-0.026, 0.056, points[long, 12, 1]))[:, None]
    length = rng.uniform(0.86, 1.015, n)[group, None]
    length -= front * rng.uniform(0.012, 0.105, n)[group, None]
    length += rng.normal(0, 0.022, (len(group), 1))
    time = np.clip(u - (1 - np.clip(length, 0.68, 1)) * smooth(0.29, 1, u), 0, 1)
    index = time * (points.shape[1] - 1)
    left = np.minimum(index.astype(np.int32), points.shape[1] - 2)
    fraction = (index - left)[:, :, None]
    rows = np.arange(len(group))[:, None]
    current = points[long]
    guide = guides[group]
    strand = current[rows, left] * (1 - fraction) + current[rows, left + 1] * fraction
    center = guide[rows, left] * (1 - fraction) + guide[rows, left + 1] * fraction
    gather = (0.13 * smooth(0.27, 0.65, u) + 0.38 * smooth(0.60, 0.96, u))[:, :, None]
    strand += (center - strand) * gather

    # Face-framing locks alternate between a turn around the ear and a flick at the collar.
    z = strand[:, :, 2].copy()
    envelope = smooth(0.22, 0.72, u) * front
    side_long = side[long]
    ear = np.exp(-((z - 1.531) / 0.034) ** 2)
    jaw = np.exp(-((z - 1.473) / 0.033) ** 2)
    shoulder = np.exp(-((z - 1.423) / 0.030) ** 2)
    strand[:, :, 0] += side_long * envelope * (
        0.005 * ear - 0.004 * jaw + 0.009 * shoulder
        + curl * smooth(0.55, 1, u) + 0.005 * np.sin(u * 6.7 + phase)
    )
    tuck = (side_long < 0) * (0.50 + 0.50 * np.cos(phase)) * 0.030
    strand[:, :, 1] += envelope * (ear * tuck - 0.004 * jaw + 0.011 * np.sin(phase + 4.7 * u))
    points[long] = strand

    # Lay the first few millimetres along the forehead instead of leaving an upright fringe.
    hairline = np.maximum(frontier, 0.8 * np.exp(-((clearance[keep] - 0.006) / 0.010) ** 2) * frontal[keep])
    early = (1 - np.exp(-u / 0.042)) * np.exp(-u / 0.115)
    points[:, :, 0] += side * hairline[:, None] * early * 0.015
    points[:, :, 1] -= hairline[:, None] * early * 0.002
    points[:, :, 2] -= hairline[:, None] * early * 0.004

    # Keep the original follicles. Use the fitted face and neck to lift displaced points.
    skin = skin_surface()
    corrected = 0
    for i in range(len(points)):
        for j in range(1, points.shape[1]):
            if j > 5 and not long[i]:
                continue
            point = Vector(points[i, j])
            loc, normal, _, _ = skin.find_nearest(point, 0.007)
            if loc is not None and (point - loc).dot(normal) < 0.00024:
                points[i, j] = loc + normal * 0.00024
                corrected += 1
    root_shift = np.abs(points[:, 0] - root).max()
    body_scale = 0.84 - 0.17 * hairline[:, None] * (1 - smooth(0.02, 0.33, u))
    taper = 1 - 0.74 * smooth(0.62, 1.0, u)
    radii *= body_scale * taper
    report = dict(source_curves=len(keep), retained_curves=len(points), styled_locks=n,
                  max_root_shift_mm=float(root_shift * 1000), lifted_control_points=corrected,
                  mean_tip_diameter_um=float(np.mean(radii[long, -1]) * 2e6))
    return points, radii, report


def linear_samples(points, radii):
    """Evaluate an interpolating cubic and export explicit polyline samples to Alembic."""
    n = points.shape[1]
    times = np.linspace(0, n - 1, 2 * n - 1, dtype=np.float32)
    i = np.minimum(times.astype(int), n - 2)
    t = (times - i)[None, :, None]
    chunks = []
    for part in np.array_split(points, 16):
        a, b, c, d = (part[:, np.clip(i + shift, 0, n - 1)] for shift in (-1, 0, 1, 2))
        curve = b + 0.5 * t * ((c - a) + t * ((2*a - 5*b + 4*c - d) + t * (3*b - a - 3*c + d)))
        chunks.append(curve.astype(np.float32))
    radial = radii[:, i] * (1 - t[0, :, 0]) + radii[:, i + 1] * t[0, :, 0]
    return np.concatenate(chunks), radial.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="CollarboneLayers13")
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    hair = next(obj for obj in bpy.context.scene.objects if obj.type == "CURVES")
    original = hair.data
    coords = np.empty(len(original.points) * 3, np.float32)
    radii = np.empty(len(original.points), np.float32)
    original.attributes["position"].data.foreach_get("vector", coords)
    original.attributes["radius"].data.foreach_get("value", radii)
    count = len(original.curves)
    p, r, report = restyle(coords.reshape(count, -1, 3), radii.reshape(count, -1))
    p, r = linear_samples(p, r)
    data = bpy.data.hair_curves.new(args.name)
    data.add_curves([p.shape[1]] * len(p))
    curve_types = data.attributes.get("curve_type") or data.attributes.new("curve_type", "INT8", "CURVE")
    curve_types.data.foreach_set("value", np.ones(len(p), dtype=np.int8))
    data.attributes["position"].data.foreach_set("vector", p.ravel())
    radius = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", r.ravel())
    for mat in original.materials:
        data.materials.append(mat)
    hair.data = data
    hair.name = "GA_" + args.name
    bpy.data.hair_curves.remove(original)
    bpy.ops.object.select_all(action="DESELECT")
    hair.select_set(True)
    bpy.context.view_layer.objects.active = hair
    bpy.context.view_layer.update()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.alembic_export(filepath=str(out / (hair.name + ".abc")), selected=True,
                              start=1, end=1, curves_as_mesh=False, export_hair=True)
    scene = bpy.context.scene
    scene.cycles.samples = args.samples
    scene.render.resolution_percentage = 75
    camera = scene.camera
    for label, loc, target, lens in (
        ("front", (0, -1.65, 1.540), (0, -0.02, 1.525), 85),
        ("hairline", (-0.02, -0.66, 1.630), (-0.005, -0.05, 1.610), 92),
    ):
        camera.data.lens = lens
        camera.location = Vector(loc)
        camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out / (label + ".png"))
        if label == "front":
            bpy.ops.wm.save_as_mainfile(filepath=str(out / (args.name + ".blend")))
        bpy.ops.render.render(write_still=True)
    (out / "geometry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Restyled studio groom", report)


if __name__ == "__main__":
    main()
