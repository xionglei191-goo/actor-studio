"""Author the shoulder-length studio groom in native UE centimetres.

Run in Blender with the fitted host scene open. The Alembic writer labels
diameters as vertex data so the Unreal importer preserves the taper.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree


ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "ue5" / "ActorStudioUE" / "Staging" / "BioHumanGroom"
SOURCES = STAGING / "Sources"
AXES = np.array([100.0, -100.0, 100.0], dtype=np.float32)


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def load_strands(path):
    with path.open("rb") as f:
        magic, n, k = np.fromfile(f, "<i4", 3)
        strands = np.fromfile(f, "<i4", 3 * n).reshape(n, 3)
        points = np.fromfile(f, "<f4", 4 * k).reshape(k, 4)
        if magic != 0x31434853 or strands[:, 0].sum() != k or f.read(1):
            raise ValueError("Invalid studio strand description")
    return strands, points


def existing_geometry(hair):
    data = hair.data
    starts = np.empty(len(data.curve_offset_data), np.int32)
    data.curve_offset_data.foreach_get("value", starts)
    strands = np.zeros((len(data.curves), 3), np.int32)
    strands[:, 0] = np.diff(starts)
    co = np.empty(len(data.points) * 3, np.float32)
    radius = np.empty(len(data.points), np.float32)
    data.attributes["position"].data.foreach_get("vector", co)
    data.attributes["radius"].data.foreach_get("value", radius)
    return strands, np.column_stack((co.reshape(-1, 3) * AXES, radius * 200))


def authorship(strands, source, finished):
    counts = strands[:, 0]
    ends = np.cumsum(counts, dtype=np.int64) - 1
    starts = ends - counts + 1
    xyz = source[:, :3]
    profile = source[:, 3]
    roots = xyz[starts]
    x, y, z = roots.T
    # Move the part across the crown along the curved scalp.
    crown = smooth(155, 165, z)
    forward = smooth(-7.5, 3.5, y)
    angle = -0.118 * crown * (0.58 + 0.42 * forward)
    cos, sin = np.cos(angle), np.sin(angle)
    moved = roots.copy()
    moved[:, 0] = cos * x + sin * (z - 154.5)
    moved[:, 2] = -sin * x + cos * (z - 154.5) + 154.5
    tree = KDTree(len(roots))
    for i, root in enumerate(roots):
        tree.insert(root, i)
    tree.balance()
    closest = np.asarray([tuple(tree.find(Vector(p))[0]) for p in moved], dtype=np.float32)
    normal = (moved - (0.0, -0.4, 154.5)) / np.array((7.6**2, 9.8**2, 12.0**2))
    normal /= np.maximum(1e-7, np.linalg.norm(normal, axis=1, keepdims=True))
    correction = np.sum((moved - closest) * normal, axis=1)
    moved -= normal * np.clip(correction, -0.22, 0.22)[:, None]

    curve_id = np.repeat(np.arange(len(counts)), counts)
    steps = np.zeros(len(source), np.float32)
    steps[1:] = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    steps[starts] = 0
    distance = np.cumsum(steps, dtype=np.float64)
    lengths = distance[ends] - distance[starts]
    u = ((distance - distance[starts][curve_id]) / np.maximum(lengths[curve_id], 1e-6)).astype(np.float32)
    p = xyz.copy()
    # Apply the root displacement to the first section and graduate into the existing flow.
    p += (moved - roots)[curve_id] * (1 - smooth(0.10, 0.81, u))[:, None]
    high = smooth(152, 164, xyz[:, 2])
    mass = smooth(4.5, 17.0, lengths)[curve_id]
    takeoff = (1 - np.exp(-u / 0.075)) * mass
    right = smooth(-1.8, 1.8, xyz[:, 0] + 0.9)
    front = smooth(-5.0, 5.5, xyz[:, 1])
    volume = high * takeoff * (0.84 + 0.64 * right) * (0.73 + 0.27 * front)
    p[:, 2] += volume
    p[:, 0] += volume * (right * 0.75 - 0.23)
    p[:, 1] -= (0.70 + 0.43 * right) * takeoff * high * front
    # The front banks sweep differently at the ear. The lower ends follow
    # the donor's existing clumps, with a broad inward turn above the shoulder.
    side = np.tanh(xyz[:, 0] / 2.4)
    side_mass = smooth(2.6, 7.0, abs(xyz[:, 0])) * takeoff
    ear = np.exp(-((xyz[:, 2] - 153.2) / 3.7)**2)
    jaw = np.exp(-((xyz[:, 2] - 146.7) / 3.6)**2)
    collar = np.exp(-((xyz[:, 2] - 140.0) / 3.3)**2)
    phase = (0.42 * xyz[ends, 1] + 0.28 * xyz[ends, 0] + 0.16 * roots[:, 1])[curve_id]
    flank = side_mass * (0.44 + 0.56 * front)
    p[:, 0] += side * flank * ((0.08 + 1.35 * right) * ear + 0.90 * jaw
                               - (0.45 + 0.36 * np.cos(phase)) * collar)
    p[:, 1] += flank * (-(2.25 * (1 - right) + 0.31 * right) * ear
                         + 0.40 * jaw + (0.60 + 0.52 * np.sin(phase)) * collar)
    fall = smooth(0.38, 1, u) * (1 - smooth(142, 153.5, xyz[:, 2])) * mass
    p[:, 2] += fall * (1.60 + 0.72 * np.sin(phase) + 0.60 * (1 - front))
    p[:, 0] += side * fall * (0.43 + 0.32 * np.cos(phase + 0.7))
    # Preserve the source's authored root-to-tip variation in each render group.
    width = np.clip(profile, 0.00024, 0.0110) * (0.93 - 0.06 * smooth(0.76, 1, u))
    if finished:
        # Bring the lower back bank around the nape instead of letting it fan
        # across the back of the shoulders. Keep the separate front layers.
        back = smooth(1.3, 10, -xyz[:, 1]) * smooth(8, 20, lengths)[curve_id]
        lower = (1 - smooth(139, 151.5, xyz[:, 2])) * smooth(0.33, 0.9, u) * back
        p[:, 0] -= side * lower * np.maximum(0, abs(p[:, 0]) - 6.7) * 0.79
        p[:, 1] += lower * (1.9 + 0.45 * np.cos(phase))
        p[:, 2] += lower * (2.75 + 1.1 * np.sin(phase * 0.67))
        # Tuck one bank behind the ear and carry the opposing bank forwards.
        left = 1 - right
        p[:, 1] += flank * ear * (-2.65 * left + 1.30 * right)
        p[:, 0] -= side * flank * left * ear * 0.72
        p[:, 0] += side * flank * right * (0.69 * ear - 1.05 * jaw + 0.65 * collar)
        p[:, 1] += flank * right * (0.70 * jaw - 0.56 * collar)
        # Dress the fine forehead hairs according to the direction of the
        # adjacent bank. Keep scattered longer hairs and their original tips.
        tips = p[ends]
        fringe = (smooth(5.6, 8.1, tips[:, 1]) * (1 - smooth(162.3, 165.0, tips[:, 2]))
                  * (1 - smooth(4.1, 6.9, abs(tips[:, 0]))) * (1 - smooth(5.5, 9.0, lengths)))
        rng = np.random.default_rng(1847)
        retention = 1 - fringe * rng.uniform(0.41, 0.69, len(roots))
        for count in np.unique(counts[fringe > 0]):
            active = np.flatnonzero((counts == count) & (fringe > 0))
            local = np.arange(count)
            cursor = local[None, :] * retention[active, None]
            lo = cursor.astype(int)
            hi = np.minimum(lo + 1, count - 1)
            weight = (cursor - lo)[:, :, None]
            p[starts[active, None] + local] = ((1 - weight) * p[starts[active, None] + lo]
                                                + weight * p[starts[active, None] + hi])
        wisps = fringe[curve_id]
        p[:, 0] += wisps * u**1.3 * np.tanh((p[:, 0] + 1) / 0.9) * 0.45
        p[:, 2] += wisps * np.sin(u * np.pi) * 0.16
        width *= 1 - 0.35 * wisps
    result = np.column_stack((p, width)).astype(np.float32)
    report = {"median_root_shift_mm": float(np.median(np.linalg.norm(moved - roots, axis=1)) * 10),
              "max_root_radial_correction_mm": float(np.max(np.abs(np.clip(correction, -0.22, 0.22))) * 10)}
    return result, report


def stage_geometry(out, name, strands, points):
    path = out / (name + ".curves")
    with path.open("wb") as f:
        np.array([0x31434853, len(strands), len(points)], dtype="<i4").tofile(f)
        strands.astype("<i4", copy=False).tofile(f)
        points.astype("<f4", copy=False).tofile(f)
    abc = out / ("GA_" + name + ".abc")
    writer = str(SOURCES / "groom_alembic.exe")
    subprocess.run([writer, str(path), str(abc)], check=True)
    return subprocess.check_output([writer, "--inspect", str(abc)], text=True).strip()


def blender_curve_data(name, rows, pts):
    data = bpy.data.hair_curves.new(name)
    data.add_curves(rows[:, 0].tolist())
    data.set_types(type="POLY")
    data.attributes["position"].data.foreach_set("vector", (pts[:, :3] / AXES).ravel())
    radius = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", np.ascontiguousarray(pts[:, 3] / 200))
    return data


def preview(hair, out, name, strands, points):
    # Guides drive motion in engine. Only the render strands belong in the still.
    render = strands[:, 2] == 0
    pts = points[np.repeat(render, strands[:, 0])]
    previous = hair.data
    data = blender_curve_data(name, strands[render], pts)
    for material in previous.materials:
        data.materials.append(material)
    hair.data = data
    hair.name = "GA_" + name
    bpy.data.hair_curves.remove(previous)
    scene = bpy.context.scene
    scene.cycles.samples = 22
    scene.render.resolution_percentage = 75
    bpy.context.preferences.filepaths.save_version = 0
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
            bpy.ops.wm.save_as_mainfile(filepath=str(out / (name + ".blend")))
        bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--existing", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--finished", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    hair = next(obj for obj in bpy.context.scene.objects if obj.type == "CURVES")
    report = {}
    if args.existing:
        strands, points = existing_geometry(hair)
    else:
        strands, source = load_strands(SOURCES / "Hair_L_Straight.curves")
        points, report = authorship(strands, source, args.finished)
    report["alembic"] = stage_geometry(out, args.name, strands, points)
    ends = np.cumsum(strands[:, 0]) - 1
    render = strands[:, 2] == 0
    for label, indices in (("root", ends - strands[:, 0] + 1), ("tip", ends)):
        report[label + "_diameter_microns_p10_p50_p90"] = np.percentile(points[indices[render], 3] * 10000,
                                                                        (10, 50, 90)).round(2).tolist()
    (out / "geometry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)
    if args.preview:
        preview(hair, out, args.name, strands, points)


if __name__ == "__main__":
    main()
