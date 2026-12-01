"""Measure central-incisor opening, anterior palatal approach and the tongue-floor junction on a posed portrait."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from tools.bake_tongue_thickness import load_geometry
from tools.measure_tongue_clearance import THICKNESS, heights, surfaces


def texture_channel(path, channel, uv):
    with Image.open(path) as image:
        pixels = np.asarray(image.getchannel(channel), dtype=np.float32) / 255
    return map_coordinates(pixels, (uv[:, 1] * pixels.shape[0] - .5, uv[:, 0] * pixels.shape[1] - .5),
                           order=1, mode="grid-wrap")


def dorsal_midline_samples(rest, tongue, depths):
    """Register material points on the upper tongue by a vertical ray in the rest pose."""
    a, b, c = rest[tongue].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    determinant = ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]
    valid = np.abs(determinant) > 1.e-6
    inverse = np.divide(1., determinant, out=np.zeros_like(determinant), where=valid)
    anterior_y = rest[tongue, 1].max()
    samples = []
    for depth in depths:
        dx, dy = -a[:, 0], anterior_y - depth - a[:, 1]
        u = (dx*ac[:, 1] - dy*ac[:, 0])*inverse
        v = (ab[:, 0]*dy - ab[:, 1]*dx)*inverse
        hits = np.flatnonzero(valid & (u >= 0) & (v >= 0) & (u + v <= 1))
        if not len(hits):
            raise ValueError(f"No dorsal tongue at {depth} mm behind the tip")
        z = a[hits, 2] + u[hits]*ab[hits, 2] + v[hits]*ac[hits, 2]
        i = hits[z.argmax()]
        samples.append((tongue[i], np.array([1. - u[i] - v[i], u[i], v[i]])))
    return samples


def floor_landmarks(source, uv, skin_rest):
    vertices, triangles, triangle_uv, tongue = load_geometry(source)
    vertices *= 10
    points, corners = np.unique(np.round(vertices[triangles].reshape(-1, 3), 4), axis=0, return_inverse=True)
    corners = corners.reshape(-1, 3)
    shared = np.intersect1d(corners[tongue], corners[~tongue])
    if not len(shared):
        raise ValueError("No tongue-floor junction in this source mesh")
    center = int(np.argmax(points[shared, 1]))
    attachment = points[shared[center]]
    # Fixed central ventral samples 7–13 mm anterior to the junction.
    delta = points - attachment
    ventral = np.unique(corners[tongue])
    ventral = ventral[(abs(delta[ventral, 0]) < 2) & (delta[ventral, 1] > 7) & (delta[ventral, 1] < 13)
                      & (delta[ventral, 2] > 0) & (delta[ventral, 2] < 11)]
    if not len(ventral):
        raise ValueError("No anterior ventral centreline samples")
    uv_tree = cKDTree(uv)

    def register(point_ids, region):
        output = []
        for point in point_ids:
            source_uv = triangle_uv[region][corners[region] == point]
            neighbors = set()
            for coordinate in source_uv:
                neighbors.update(uv_tree.query_ball_point(coordinate, .00065))
            ids = np.array(sorted(neighbors), dtype=int)
            if not len(ids):
                raise ValueError("Source UV missing from render data")
            error = np.linalg.norm(skin_rest[ids] - points[point], axis=1)
            if error.min() > .12:
                raise ValueError("No matching neutral vertex within 0.12 mm")
            output.append(ids[error.argmin()])
        return np.array(output)

    return register(shared, tongue), register(shared, ~tongue), center, register(ventral, tongue)


class ApicalElevation:
    """Register fixed landmarks once, then measure the same tissue in every pose."""
    def __init__(self, rest, opening_rest, wider_rest, arch, tongue, uv, skin_rest, enamel_mask, source):
        stationary = np.linalg.norm(wider_rest - opening_rest, axis=1) < .04
        lingual = np.zeros(len(rest), dtype=bool)
        lingual[tongue] = True
        enamel = texture_channel(enamel_mask, "R", uv)
        dental = texture_channel(THICKNESS.parent.parent / "PortraitTeeth/T_LowerArchVector.png", "A", uv)
        self.teeth = []
        for side in (-1, 1):
            for is_upper in (True, False):
                area = (side*rest[:, 0] > .8) & (side*rest[:, 0] < 4.5) & (enamel > .70) & ~lingual
                area &= stationary == is_upper
                area &= rest[:, 1] > rest[area, 1].max() - 8
                edge = np.percentile(rest[area, 2], 3 if is_upper else 97)
                near_edge = rest[:, 2] < edge + .25 if is_upper else rest[:, 2] > edge - .25
                ids = np.flatnonzero(area & near_edge)
                if not len(ids) or dental[ids].max() > .002:
                    raise ValueError("Central-incisor landmarks missing or affected by posterior tooth displacement")
                self.teeth.append(ids)
        self.front = tongue[rest[tongue, 1].mean(1) > rest[tongue, 1].max() - 6]
        self.front = self.front[np.abs(rest[self.front, 0].mean(1)) <= 6]
        if not len(self.front):
            raise ValueError("Anterior tongue surface missing")
        self.weights = np.array([(a/12, b/12, 1-(a+b)/12) for a in range(13) for b in range(13-a)])
        incisors_y = np.mean([rest[idx, 1].mean() for idx in self.teeth[::2]])
        rays = np.array([(x, y) for x in np.arange(-3, 3.01, .25)
                         for y in np.arange(incisors_y-12, incisors_y-7+.01, .20)])
        roof = arch[(enamel[arch] < .10).all(1)]
        ceiling = heights(rest, roof, rays, np.min)
        target = np.column_stack((rays, ceiling))[np.isfinite(ceiling)]
        if len(target) < 50:
            raise ValueError("Insufficient anterior palatal soft-tissue coverage")
        self.palate = cKDTree(target)
        self.tongue_seam, self.floor_seam, self.midline, self.ventral = floor_landmarks(source, uv, skin_rest)
        depths = [5, 10, 15]
        self.dorsal = dorsal_midline_samples(rest, tongue, depths)
        self.landmarks = dict(central_incisor_samples=[len(q) for q in self.teeth],
                              anterior_tongue_triangles=len(self.front), palatal_samples=len(target),
                              target_bounds_mm=np.round([target.min(0), target.max(0)], 3).tolist(),
                              floor_joins=len(self.floor_seam), ventral_samples=len(self.ventral),
                              dorsal_depths_from_tip_mm=depths)

    def measure(self, vertices):
        edges = [np.median(vertices[idx, 2]) for idx in self.teeth]
        aperture = .5 * (edges[0] - edges[1] + edges[2] - edges[3])
        surface = np.einsum("ij,tjk->tik", self.weights, vertices[self.front]).reshape(-1, 3)
        closest = self.palate.query(surface)[0].min()
        separation = np.linalg.norm(vertices[self.floor_seam] - vertices[self.tongue_seam], axis=1)
        height = np.median(vertices[self.ventral, 2]) - vertices[self.floor_seam[self.midline], 2]
        lower_incisor = .5 * (edges[1] + edges[3])
        dorsal = [round(float(weights @ vertices[tri, 2] - lower_incisor), 4) for tri, weights in self.dorsal]
        return dict(incisor_vertical_mm=round(float(aperture), 3), apex_to_palatal_patch_mm=round(float(closest), 3),
                    ventral_height_above_join_mm=round(float(height), 3), max_floor_separation_mm=round(float(separation.max()), 4),
                    dorsal_height_above_lower_incisor_mm=dorsal)


def lower_enamel_intersections(vertices, tongue, lower_teeth):
    """Count crossing triangle pairs. Coincident seam endpoints do not count as penetration."""
    lingual, enamel = vertices[tongue], vertices[lower_teeth]
    overlap = ((lingual.min(1)[:, None] <= enamel.max(1)) &
               (lingual.max(1)[:, None] >= enamel.min(1))).all(axis=2)
    li, ei = np.nonzero(overlap)
    if not len(li):
        return 0

    def crosses(edges, surface):
        side1, side2 = surface[:, 1]-surface[:, 0], surface[:, 2]-surface[:, 0]
        result = np.zeros(len(edges), dtype=bool)
        for j in range(3):
            start, end = edges[:, j], edges[:, (j+1) % 3]
            ray = end-start
            p = np.cross(ray, side2)
            det = np.sum(side1*p, axis=1)
            valid = np.abs(det) > 1.e-8
            inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
            origin = start-surface[:, 0]
            u = np.sum(origin*p, axis=1)*inv
            q = np.cross(origin, side1)
            v = np.sum(ray*q, axis=1)*inv
            t = np.sum(side2*q, axis=1)*inv
            result |= valid & (u >= -1.e-6) & (v >= -1.e-6) & (u+v <= 1.000001) & (t > 1.e-5) & (t < .99999)
        return result

    return int(np.count_nonzero(crosses(lingual[li], enamel[ei]) | crosses(enamel[ei], lingual[li])))


def measure_elevation(mesh, enamel_mask, source, *, check_lower_teeth=False):
    vertices, arch, tongue = surfaces(mesh, source=source)
    with gzip.open(mesh, "rt", encoding="utf8") as stream:
        sample = json.load(stream)
    profile = ApicalElevation(vertices["0.0_rest"], vertices["0.08_rest"], vertices["0.24_rest"], arch, tongue,
                              np.array(sample["uv"]), 10*np.array(sample["poses"]["0.0_rest"]["positions"]),
                              enamel_mask, source)
    rows = {name: profile.measure(v) for name, v in vertices.items()}
    if check_lower_teeth:
        uv = np.array(sample["uv"])
        enamel = texture_channel(enamel_mask, "R", uv)
        correction = texture_channel(THICKNESS.parent.parent / "PortraitTeeth/T_LowerArchVector.png", "A", uv)
        jaw_travel = np.linalg.norm(vertices["0.24_rest"] - vertices["0.08_rest"], axis=1)
        eligible = (jaw_travel > .15) & (enamel > .65) & (correction < .002)
        eligible[tongue] = False
        faces = np.array([tri for tri, _ in sample["triangles"]])
        teeth = faces[eligible[faces].all(1)]
        teeth = teeth[vertices["0.0_rest"][teeth, 1].mean(1) >= 72.]
        if not len(teeth):
            raise ValueError("No anterior lower enamel triangles on the portrait")
        profile.landmarks["lower_enamel_triangles"] = len(teeth)
        for name, v in vertices.items():
            rows[name]["lower_enamel_intersections"] = lower_enamel_intersections(v, tongue, teeth)
    return dict(landmarks=profile.landmarks, poses=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="posed render samples from verify_tongue_motion.py")
    parser.add_argument("enamel_mask", type=Path, help="masks1.tga from studio_portrait_teeth.export_inputs")
    parser.add_argument("source", type=Path, help="LOD0 from studio_portrait_tongue.export_tongue_geometry")
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-lower-teeth", action="store_true", help="test the tongue against the posed anterior lower enamel")
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure_elevation(args.mesh, args.enamel_mask, args.source, check_lower_teeth=args.check_lower_teeth), indent=2), encoding="utf8")

