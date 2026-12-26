"""Fit individual eyebrow strands from the MetaHuman library to the studio portrait.

Run in Blender's background Python using curves exported by StudioExportGroom.
Export M_Swept, M_Natural and M_Dense with the project's StudioExportGroom
commandlet. Export the two facial UV patches with studio_portrait_brows.export_rest_surfaces.
The Alembic stores diameters at every point in native Unreal centimetres.
"""
from pathlib import Path
import argparse
import json
import sys
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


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


def stage_geometry(out, name, strands, points):
    """Verify the final groom before publishing. Intermediate curves stay private."""
    writer = Path(__file__).resolve().parents[1] / "ue5/ActorStudioUE/Staging/BioHumanGroom/Sources/groom_alembic.exe"
    with TemporaryDirectory(dir=out, prefix=".author-") as temp:
        path = Path(temp) / "input.curves"
        with path.open("wb") as f:
            np.array([0x31434853, len(strands), len(points)], dtype="<i4").tofile(f)
            strands.astype("<i4", copy=False).tofile(f)
            points.astype("<f4", copy=False).tofile(f)
        abc = Path(temp) / "groom.abc"
        subprocess.run([str(writer), str(path), str(abc)], check=True)
        summary = subprocess.check_output([str(writer), "--inspect", str(abc)], text=True).strip()
        abc.replace(out / f"GA_{name}.abc")
    return summary


def triangle_weights(points, tris):
    a = tris[:, 1] - tris[:, 0]
    b = tris[:, 2] - tris[:, 0]
    delta = points - tris[:, 0]
    aa, ab, bb, da, db = (np.einsum('ij,ij->i', q, r) for q, r in
                           ((a, a), (a, b), (b, b), (delta, a), (delta, b)))
    determinant = aa*bb - ab*ab
    if np.any(determinant <= 1e-18):
        raise ValueError("Degenerate rest-surface triangle")
    y = (bb*da-ab*db)/determinant
    z = (aa*db-ab*da)/determinant
    return np.column_stack((1-y-z, y, z))


def load_surface(path):
    data = json.loads(path.read_text())
    xyz = np.asarray(data["xyz"], np.float64)
    uv = np.asarray(data["uv"], np.float64)
    normal = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    area = np.linalg.norm(normal, axis=1)
    uv_a, uv_b = uv[:, 1]-uv[:, 0], uv[:, 2]-uv[:, 0]
    valid = (area > 1e-7) & (abs(uv_a[:, 0]*uv_b[:, 1]-uv_a[:, 1]*uv_b[:, 0]) > 1e-8)
    xyz, uv, normal = xyz[valid], uv[valid], normal[valid]
    normal[normal[:, 1] < 0] *= -1
    _, vertex_ids = np.unique(xyz.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    vertex_ids = vertex_ids.reshape(-1, 3)
    vertex_normals = np.zeros((vertex_ids.max()+1, 3))
    for corner in range(3):
        np.add.at(vertex_normals, vertex_ids[:, corner], normal)
    vertex_normals /= np.maximum(1e-9, np.linalg.norm(vertex_normals, axis=1, keepdims=True))
    return xyz, uv, vertex_normals[vertex_ids]


def project_to_triangles(mesh, points):
    vertices = mesh.reshape(-1, 3)
    indices = np.arange(len(vertices)).reshape(-1, 3)
    tree = BVHTree.FromPolygons(vertices.tolist(), indices.tolist(), all_triangles=True)
    hits = [tree.find_nearest(point) for point in points]
    hit_position = np.asarray([hit[0] for hit in hits], dtype=np.float64)
    triangle_id = np.asarray([hit[2] for hit in hits])
    weights = triangle_weights(hit_position, mesh[triangle_id])
    return hit_position, triangle_id, weights


def sample_triangle(values, ids, weights):
    return np.einsum('ij,ijk->ik', weights, values[ids])


def transfer_dense(vertices, surface_dir):
    # The dense groom was authored on Legacy02. Locate each follicle by its UV
    # on the Legacy01 rest mesh, preserving signed depth against the surface.
    src, src_uv, src_norm = load_surface(surface_dir / "head02.json")
    dst, dst_uv, dst_norm = load_surface(surface_dir / "head01.json")
    xyz = vertices[:, :3]
    hit, tri, weights = project_to_triangles(src, xyz)
    mapped_uv = sample_triangle(src_uv, tri, weights)
    normal = sample_triangle(src_norm, tri, weights)
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
    distance = ((xyz-hit)*normal).sum(axis=1)
    uv3 = np.pad(dst_uv, ((0, 0), (0, 0), (0, 1)))
    q = np.pad(mapped_uv, ((0, 0), (0, 1)))
    hit_uv, tri2, weights2 = project_to_triangles(uv3, q)
    error = np.linalg.norm(hit_uv-q, axis=1)
    normal2 = sample_triangle(dst_norm, tri2, weights2)
    normal2 /= np.maximum(1e-8, np.linalg.norm(normal2, axis=1, keepdims=True))
    projected = vertices.copy()
    projected[:, :3] = sample_triangle(dst, tri2, weights2) + distance[:, None]*normal2
    return projected, error


def resample_arc(xyz, times):
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    stations /= max(stations[-1], 1e-8)
    return np.column_stack([np.interp(times, stations, axis) for axis in xyz.T])


def finish_fibers(points, length, diameter, tip):
    xyz = points[:, :3]
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    if stations[-1] <= 1e-7:
        return points.copy()
    stations /= stations[-1]
    # Trim along the authored curve to keep the hair lying against the brow.
    end = stations * length
    trimmed = np.column_stack([np.interp(end, stations, channel) for channel in points.T])
    trimmed[:, 3] *= diameter * (1 - tip * smooth(.48, 1, stations))
    return trimmed.astype(np.float32)


def fit(sources, surface_dir, output):
    name = 'StudioPortraitEyebrows'
    smooth_direction, down_fraction, down_diameter = .78, 1.45, .0034
    rows_out, vertices_out = [], []
    tree = None
    for style, max_diameter, fraction, cut, tip in (
        ("M_Swept", .0055, 1., .94, .46),
        ("M_Natural", .0044, 1.2, .88, .53),
        ("M_Dense", .0041, 1.32, .81, .58),
    ):
        rows, vertices = load_strands(sources / ("Eyebrows_" + style + ".curves"))
        starts = np.r_[0, np.cumsum(rows[:-1, 0])]
        roots = vertices[starts, :3]
        if style == "M_Dense":
            mapped, uv_error = transfer_dense(vertices[starts], surface_dir)
            roots = mapped[:, :3]
        render = rows[:, 2] == 0
        widths = vertices[np.repeat(render, rows[:, 0]), 3]
        scale = max_diameter / widths.max()
        lateral = np.clip((np.abs(roots[:, 0])-.7) / 5.13, 0, 1)
        if tree is None:
            tree = KDTree(int(render.sum()))
            source_fibers = [vertices[start:start+row[0]] for start, row in zip(starts, rows)]
            down_rng = np.random.default_rng(9637)
            max_primary_width = widths.max()
            for idx in np.flatnonzero(render):
                tree.insert(roots[idx], int(idx))
            tree.balance()
            use = np.ones(len(rows), dtype=bool)
        else:
            distance = np.asarray([tree.find(xyz)[2] for xyz in roots])
            # Prefer fine hairs between existing follicles, within the swept silhouette.
            room = (.48 + .52*smooth(.012, .075, distance)) * (1-smooth(.14, .29, distance))
            area = .71 + .29*smooth(.14, .58, lateral)
            rng = np.random.default_rng(313 if style == "M_Natural" else 227)
            use = render & (rng.random(len(rows)) < fraction*area*room)
            if style == "M_Dense":
                use &= (uv_error < .00025) & (distance < .18)
        for idx in np.flatnonzero(use):
            row = rows[idx]
            start = starts[idx]
            segment = vertices[start:start+row[0]]
            if style == "M_Dense":
                nearby = tree.find_n(roots[idx], 4)
                weights = 1 / np.maximum(.012, [candidate[2] for candidate in nearby]) ** 1.4
                weights /= weights.sum()
                tracks = []
                times = np.linspace(0, 1, len(segment))
                for _, source_id, _ in nearby:
                    neighbor = source_fibers[source_id][:, :3]
                    tracks.append(resample_arc(neighbor, times))
                tracks = np.array(tracks)
                follicle = np.average(tracks[:, 0], axis=0, weights=weights)
                follicle += .20 * (roots[idx] - follicle)
                arcs = tracks - tracks[:, :1]
                shape = (1-smooth_direction)*arcs[0] + smooth_direction*np.average(arcs, axis=0, weights=weights)
                segment = segment.copy()
                segment[:, :3] = follicle + shape
            # Individual cut lengths follow the native arc. Keep the rising
            # inner hairs a little shorter and retain the taper at the tail.
            length = cut - .065*(1-smooth(.09, .44, lateral[idx]))
            rows_out.append(row)
            vertices_out.append(finish_fibers(segment, length, scale, tip))
            if style == "M_Swept" and render[idx]:
                # Shorter hairs grow between the long guard hairs in the same
                # local direction. Interpolate between two nearby rooted arcs.
                neighbors = [(source_id, distance) for _, source_id, distance in tree.find_n(roots[idx], 7)
                             if source_id != idx and .012 < distance < .18]
                count = int(down_fraction) + int(down_rng.random() < down_fraction % 1)
                for _ in range(count if neighbors else 0):
                    source_id, _ = neighbors[down_rng.integers(len(neighbors))]
                    other = source_fibers[source_id]
                    times = np.linspace(0, 1, len(segment))
                    nearby_shape = resample_arc(other[:, :3], times)
                    blend = down_rng.uniform(.22, .78)
                    short = segment.copy()
                    short[:, :3] = (1-blend)*segment[:, :3] + blend*nearby_shape
                    short_scale = down_diameter * down_rng.uniform(.78, 1.) / max_primary_width
                    rows_out.append(row)
                    vertices_out.append(finish_fibers(short, down_rng.uniform(.49, .77), short_scale, .61))
    strands = np.asarray(rows_out, np.int32)
    points = np.concatenate(vertices_out)
    assert np.isfinite(points).all() and np.all(points[:, 3] >= 0)
    output.mkdir(parents=True, exist_ok=True)
    receipt = stage_geometry(output, name, strands, points)
    return int(np.sum(strands[:, 2] == 0)), int(np.sum(strands[:, 2] != 0)), receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--surfaces", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    render, guides, description = fit(args.sources, args.surfaces, args.output)
    print(f"{render} render hairs, {guides} guides. {description}")

