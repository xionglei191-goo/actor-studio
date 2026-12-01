"""Measure the central oral floor relative to its flanks and the fixed lower dental arch."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from tools.bake_tongue_thickness import barycentric, load_geometry, uv_islands
from tools.measure_apical_elevation import texture_channel
from tools.measure_tongue_clearance import surfaces


def floor_samples(source, actual_uv, neutral):
    vertices, triangles, uv, tongue = load_geometry(source)
    vertices *= 10
    pts, idx = np.unique(vertices[triangles].round(4).reshape(-1, 3), axis=0, return_inverse=True)
    corners = idx.reshape(-1, 3)
    seam = np.intersect1d(corners[tongue], corners[~tongue])
    if not len(seam):
        raise ValueError("Source has no junction between tongue and oral floor")
    front = seam[np.argmax(pts[seam, 1])]
    center = pts[front]
    islands = uv_islands(uv)
    adjacent = np.unique(islands[~tongue & (corners == front).any(axis=1)])
    if len(adjacent) != 1:
        raise ValueError("Cannot identify anterior mandibular soft tissue on this mesh")
    floor = np.flatnonzero(islands == adjacent[0])
    tree = cKDTree(actual_uv)

    def register(tri, corner):
        ids = np.asarray(tree.query_ball_point(uv[tri, corner], .00065), dtype=int)
        if not len(ids):
            raise ValueError("Source corner is missing in the rendered oral mesh")
        error = np.linalg.norm(neutral[ids] - vertices[triangles[tri, corner]], axis=1)
        if error.min() > .12:
            raise ValueError("Source LOD does not match rendered landmarks")
        return int(ids[error.argmin()])

    tri, corner = np.argwhere((corners == front) & (islands == adjacent[0])[:, None])[0]
    junction = register(tri, corner)
    samples = {}
    for forward in (1.5, 3.5, 5.5, 7.5, 10.):
        for side in (-4., 0., 4.):
            weights, hit = barycentric(center[:2] + [side, forward], vertices[triangles[floor], :2])
            valid = np.flatnonzero(hit)
            if not len(valid):
                raise ValueError(f"Missing oral-floor surface at {side}, {forward} mm")
            height = (weights[valid] * vertices[triangles[floor[valid]], 2]).sum(axis=1)
            # Pick the floor layer that extends anteriorly from the neutral junction.
            local = valid[np.argmin(abs(height - (center[2] + .13 * forward)))]
            samples[(side, forward)] = ([register(floor[local], j) for j in range(3)], weights[local])
    return junction, samples


def register_mandible(positions, rest):
    """Least-squares rigid transform from posed enamel into the neutral jaw frame."""
    current_mean, rest_mean = positions.mean(0), rest.mean(0)
    u, _, v = np.linalg.svd((positions - current_mean).T @ (rest - rest_mean))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ v)
    rotation = u @ correction @ v
    translation = rest_mean - current_mean @ rotation
    error = positions @ rotation + translation - rest
    return rotation, translation, float(np.sqrt(np.mean(np.sum(error * error, axis=1))))


def rigid_enamel(rest, opened, candidates):
    """Reject coarsened UV samples that also include lip or gingival tissue."""
    indices = np.flatnonzero(candidates)
    a, b = rest[indices], opened[indices]
    # Coordinates are exported at 0.0001 mm; rigid crown distances agree well
    # within two microns, even where a coarse UV also samples nearby soft tissue.
    consistent = abs(cdist(a, a) - cdist(b, b)) < .002
    indices = indices[consistent.sum(1) > 2 * len(indices) / 3]
    if len(indices) < 10:
        raise ValueError("Insufficient rigid lower enamel for mandibular registration")
    return indices


def measure(mesh, enamel_mask, source):
    with gzip.open(mesh, "rt", encoding="utf-8") as f:
        recording = json.load(f)
    uv = np.asarray(recording["uv"])
    raw = {k: 10. * np.asarray(v["positions"]) for k, v in recording["poses"].items()}
    neutral = raw["0.0_rest"]
    rendered, _, _ = surfaces(mesh, source=source)
    junction, points = floor_samples(source, uv, neutral)
    opened = raw["0.24_rest"]
    jaw = rigid_enamel(neutral, opened, (texture_channel(enamel_mask, "R", uv) > .8)
                       & (np.linalg.norm(opened - neutral, axis=1) > .3))
    end_idx, end_weights = points[(0., 10.)]
    neutral_end = end_weights @ rendered["0.0_rest"][end_idx]
    poses = {}
    for name, positions in rendered.items():
        rot, trans, err = register_mandible(raw[name][jaw], neutral[jaw])
        if err > .04:
            raise ValueError(f"Rigid lower-enamel fit exceeds 0.04 mm at {name}")
        in_jaw = positions @ rot + trans
        ridge = {}
        for forward in (1.5, 3.5, 5.5, 7.5, 10.):
            heights = []
            for side in (-4., 0., 4.):
                ids, w = points[(side, forward)]
                heights.append(float(w @ in_jaw[ids, 2]))
            ridge[str(forward)] = round(heights[1] - (heights[0] + heights[2]) * .5, 3)
        poses[name] = dict(
            junction_rise_mm=round(float(in_jaw[junction, 2] - rendered["0.0_rest"][junction, 2]), 3),
            floor_ridge_above_flanks_mm=ridge,
            mandibular_end_travel_mm=round(float(np.linalg.norm(end_weights @ in_jaw[end_idx] - neutral_end)), 3),
            jaw_fit_rms_mm=round(err, 4),
        )
    return dict(jaw_enamel_vertices=len(jaw), flank_distance_mm=4., poses=poses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("mesh", "enamel_mask", "source", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.mesh, args.enamel_mask, args.source), indent=2) + "\n", encoding="utf8")
