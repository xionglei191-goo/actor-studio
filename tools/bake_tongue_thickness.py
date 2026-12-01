"""Bake vertical tongue compression about the host's own upper and lower surfaces."""

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

FIELD_CM = 0.35
MAP_SIZE = 1024


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def uv_islands(uv):
    points, ids = np.unique(np.round(uv.reshape(-1, 2), 6), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    edges = coo_matrix(
        (np.ones(ids.size), (ids.ravel(), ids[:, [1, 2, 0]].ravel())),
        shape=(len(points), len(points)),
    )
    _, labels = connected_components(edges, directed=False)
    return labels[ids[:, 0]]


def load_geometry(path):
    data = json.loads(gzip.decompress(path.read_bytes()))
    vertices = np.zeros((max(int(i) for i in data["v"]) + 1, 3), float)
    skin = np.zeros(len(vertices))
    for i, v in data["v"].items():
        vertices[int(i)] = v
        skin[int(i)] = data["w"][i]
    indices = np.asarray([tri[0] for tri in data["t"]])
    uv = np.asarray([tri[1] for tri in data["t"]])
    groups = uv_islands(uv)
    tongue = [g for g in np.unique(groups) if skin[indices[groups == g]].mean() > 0.5]
    if len(tongue) != 1:
        raise ValueError(
            "Expected one tongue UV island with dominant tongue-bone weights"
        )
    return vertices, indices, uv, groups == tongue[0]


def barycentric(points, triangles):
    a, b, c = triangles[..., 0, :], triangles[..., 1, :], triangles[..., 2, :]
    px, py = points[..., 0] - c[..., 0], points[..., 1] - c[..., 1]
    dx, dy = a[..., 0] - c[..., 0], a[..., 1] - c[..., 1]
    ex, ey = b[..., 0] - c[..., 0], b[..., 1] - c[..., 1]
    determinant = dx * ey - ex * dy
    safe = np.where(abs(determinant) > 1.0e-9, determinant, 1)
    u = (ey * px - ex * py) / safe
    v = (-dy * px + dx * py) / safe
    weights = np.stack(np.broadcast_arrays(u, v, 1 - u - v), axis=-1)
    return weights, (np.min(weights, axis=-1) >= -1.0e-6) & (abs(determinant) > 1.0e-9)


def compression(vertices, indices):
    surface = vertices[indices]
    z_delta = np.zeros(len(vertices))
    for i in np.unique(indices):
        x, y, z = vertices[i]
        b, hit = barycentric(np.array([x, y]), surface[:, :, :2])
        depths = (b[hit] * surface[hit, :, 2]).sum(1)
        if not len(depths):
            continue
        low, high = depths.min(), depths.max()
        thickness = high - low
        # Contract both surfaces toward the inside of the tongue. More of
        # the reduction comes from the dorsal dome. The root fades to zero.
        anchor = low + 0.40 * thickness
        influence = smooth(3.65, 5.70, y) * smooth(0.12, 0.55, thickness)
        influence *= 1 - 0.30 * smooth(9.12, 9.42, y)
        z_delta[i] = np.clip(0.185 * influence * (anchor - z), -FIELD_CM, FIELD_CM)
    return z_delta


def floor_attachment(vertices, triangles, tongue):
    """Measure distance along the tongue to the vertices it shares with the oral floor."""
    positions, corners = np.unique(
        np.round(vertices[triangles].reshape(-1, 3), 5), axis=0, return_inverse=True
    )
    corners = corners.reshape(-1, 3)
    shared = np.intersect1d(corners[tongue], corners[~tongue])
    weight = np.ones(len(vertices))
    attached = np.zeros(len(vertices), dtype=bool)
    if not len(shared):
        return weight, attached

    faces = corners[tongue]
    edges = np.stack((faces.ravel(), faces[:, [1, 2, 0]].ravel()), axis=1)
    start, end = np.unique(np.sort(edges, axis=1), axis=0).T
    length = np.linalg.norm(positions[end] - positions[start], axis=1)
    graph = coo_matrix((length, (start, end)), shape=(len(positions),) * 2).tocsr()
    distance = dijkstra(graph, directed=False, indices=shared, min_only=True)
    # The two surfaces must meet under every pose. Recover full compression
    # over the next 6 mm along the surface, including around the ventral fold.
    weight[triangles[tongue]] = smooth(0.1, 0.7, distance[faces])
    attached[triangles[tongue]] = np.isin(faces, shared)
    return weight, attached


def pin_attachment_pixels(mask, tris, uv, tongue, attached):
    # WPO is evaluated at vertices. Both UVs of every shared physical point
    # need a zero bilinear footprint, including the simplified mesh LODs.
    pins = np.unique(uv[tongue][attached[tris[tongue]]], axis=0)
    for pixel in np.rint(pins * MAP_SIZE - 0.5).astype(int):
        cv2.circle(mask, tuple(pixel), 2, 0, thickness=-1)


def bake(geometry, output, *, attachment_lods=()):
    vertices, tris, uv, tongue = load_geometry(geometry)
    weight, attached = floor_attachment(vertices, tris, tongue)
    dz = compression(vertices, tris[tongue]) * weight
    field = np.zeros((MAP_SIZE, MAP_SIZE, 4), np.float32)
    covered = np.zeros((MAP_SIZE, MAP_SIZE), bool)
    neighbours = np.zeros((MAP_SIZE, MAP_SIZE), np.uint8)
    free_surface = np.ones((MAP_SIZE, MAP_SIZE), np.uint8)
    pin_attachment_pixels(free_surface, tris, uv, tongue, attached)
    for path in attachment_lods:
        lod_vertices, lod_tris, lod_uv, lod_tongue = load_geometry(path)
        _, lod_attached = floor_attachment(lod_vertices, lod_tris, lod_tongue)
        pin_attachment_pixels(free_surface, lod_tris, lod_uv, lod_tongue, lod_attached)
    for ids, tex, on_tongue in zip(tris, uv, tongue):
        pix = tex * MAP_SIZE - 0.5
        if not on_tongue:
            cv2.fillConvexPoly(
                neighbours, np.round(pix * 256).astype(np.int32), 1, shift=8
            )
            continue
        left, top = np.maximum(np.floor(pix.min(0)).astype(int), 0)
        right, bottom = np.minimum(np.ceil(pix.max(0)).astype(int), MAP_SIZE - 1)
        yy, xx = np.mgrid[top : bottom + 1, left : right + 1]
        b, hit = barycentric(np.stack([xx, yy], axis=-1), pix)
        delta = b @ dz[ids]
        # Store upward and downward centimetres separately. Adjacent triangles
        # read the same signed offset even across split tangent frames.
        positive = np.clip(delta / FIELD_CM, 0, 1)
        negative = np.clip(-delta / FIELD_CM, 0, 1)
        values = np.dstack(
            [positive, negative, np.zeros_like(delta), np.ones_like(delta)]
        )
        field[top : bottom + 1, left : right + 1][hit] = values[hit]
        covered[top : bottom + 1, left : right + 1] |= hit
    distance, near = distance_transform_edt(~covered, return_indices=True)
    other_distance = distance_transform_edt(neighbours == 0)
    pad = (distance <= 7) & (distance + 1 < other_distance) & (neighbours == 0)
    result = np.zeros_like(field, dtype=np.uint8)
    result[pad] = np.rint(np.clip(field[near[0], near[1]][pad], 0, 1) * 255).astype(
        np.uint8
    )
    result[free_surface == 0, :2] = 0
    if result[..., :2][neighbours != 0].any() or np.max(result[..., :2]) < 100:
        raise ValueError("Thickness field escaped the tongue or had no displacement")
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(output, optimize=True)
    return int(tongue.sum()), float(dz.min()), float(dz.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "geometry",
        type=Path,
        help="LOD0 tongue and oral triangles from export_tongue_geometry",
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--attachment-lod", type=Path, action="append", default=[],
        help="Also pin floor attachments from this simplified tongue geometry (repeat per LOD)",
    )
    args = parser.parse_args()
    print(bake(args.geometry, args.output, attachment_lods=args.attachment_lod))
