"""Measure crossings between the evaluated tongue and the textured crowns of both dental arches."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from tools.measure_lingual_floor import register_mandible, rigid_enamel
from tools.measure_tongue_clearance import THICKNESS, posed_surfaces, unit_rows


ARCH_FIELD = THICKNESS.parent.parent / "PortraitTeeth/T_LowerArchVector.png"


def sample_texture(texture, uv):
    shape = uv.shape[:-1]
    uv = uv.reshape(-1, 2)
    coords = [uv[:, 1]*texture.shape[0]-.5, uv[:, 0]*texture.shape[1]-.5]
    return map_coordinates(texture, coords, order=1, mode="grid-wrap").reshape(shape)


def dental_displacement(field, pose, drop_mm):
    # Match the studio tooth material's tangent-space direction and the fallback at folded UVs.
    vectors = [np.asarray(pose[k]) for k in ("tangents", "bitangents", "normals")]
    direction = unit_rows(sum(c[:, None]*axis for c, axis in zip((field[:, :3]*2-1).T, vectors)))
    trust = np.clip((-direction[:, 2]-.70)/(.97-.70), 0., 1.)
    trust *= trust*(3.-2.*trust)
    direction *= trust[:, None]
    direction[:, 2] -= 1.-trust
    return unit_rows(direction) * (field[:, 3]*drop_mm)[:, None]


def edge_hits(edges, target, *, target_is_tooth):
    """Barycentric coordinates on the tooth for each proper segment/triangle crossing."""
    a, b, c = target.transpose(1, 0, 2)
    ab, ac = b-a, c-a
    weights = np.full((len(edges), 3, 3), np.nan)
    for j in range(3):
        origin = edges[:, j]-a
        ray = edges[:, (j+1) % 3]-edges[:, j]
        p = np.cross(ray, ac)
        det = (ab*p).sum(1)
        valid = abs(det) > 1.e-8
        inverse = np.divide(1., det, where=valid, out=np.zeros_like(det))
        q = np.cross(origin, ab)
        u, v, t = (origin*p).sum(1)*inverse, (ray*q).sum(1)*inverse, (ac*q).sum(1)*inverse
        valid &= (u >= -1.e-7) & (v >= -1.e-7) & (u+v <= 1.0000001) & (t > 1.e-6) & (t < .999999)
        if target_is_tooth:
            weights[valid, j] = np.column_stack((1.-u[valid]-v[valid], u[valid], v[valid]))
        else:
            weights[valid, j, :] = 0.
            weights[valid, j, j] = 1.-t[valid]
            weights[valid, j, (j+1) % 3] = t[valid]
    return weights


def enamel_crossings(vertices, tongue, teeth, uv, enamel):
    """Return tongue face, tooth face and barycentrics of crossings on the enamel mask.

    An isolated point of contact or a coplanar touch has no crossing segment.
    Test the material inside that segment, including triangles that straddle the gingiva.
    """
    lingual, dental = vertices[tongue], vertices[teeth]
    centers, other = lingual.mean(1), dental.mean(1)
    radii = np.linalg.norm(lingual-centers[:, None], axis=2).max(1)
    bound = np.linalg.norm(dental-other[:, None], axis=2).max()
    lists = cKDTree(other).query_ball_point(centers, radii+bound)
    li = np.repeat(np.arange(len(tongue)), [len(x) for x in lists])
    ei = np.asarray([j for group in lists for j in group], dtype=int)
    keep = ((lingual.min(1)[li] <= dental.max(1)[ei]) & (lingual.max(1)[li] >= dental.min(1)[ei])).all(1)
    li, ei = li[keep], ei[keep]
    hits = np.concatenate((edge_hits(lingual[li], dental[ei], target_is_tooth=True),
                           edge_hits(dental[ei], lingual[li], target_is_tooth=False)), axis=1)
    keep = np.isfinite(hits[:, :, 0]).sum(1) >= 2
    hits, li, ei = hits[keep], li[keep], ei[keep]
    if not len(hits):
        return li, ei, np.empty((0, 3))
    points = hits @ dental[ei]
    pairs = np.linalg.norm(points[:, :, None]-points[:, None, :], axis=3)
    longest = np.nan_to_num(pairs, nan=-1.).reshape(len(hits), -1).argmax(1)
    left, right = np.divmod(longest, 6)
    ix = np.arange(len(hits))
    keep = pairs[ix, left, right] > .01  # mm, well above the precision of the exported positions
    lo, hi = hits[ix, left], hits[ix, right]
    probe = lo[:, None]+np.linspace(.05, .95, 7)[None, :, None]*(hi-lo)[:, None]
    mask = sample_texture(enamel, probe @ uv[teeth[ei]])
    keep &= mask.max(1) > .65
    best = probe[ix, mask.argmax(1)]
    return li[keep], ei[keep], best[keep]


class IncisorClearance:
    """Probe the tongue underside normal to the inner surface of this host's lower incisors."""
    axes = unit_rows(np.array([[1., 0., 0.], [0., .82, .57], [0., -.57, .82]]))

    def __init__(self, rest, opened, normals, tongue, lower_faces, uv, enamel):
        self.jaw = rigid_enamel(rest, opened, (np.linalg.norm(opened-rest, axis=1) > .15)
                               & (sample_texture(enamel, uv) > .85))
        self.rest = rest[self.jaw]
        center = rest[lower_faces].mean(1)
        inner = (abs(center[:, 0]) < 12.) & (center[:, 1] > 85.) & (normals[lower_faces].mean(1) @ self.axes[2] > .5)
        faces = lower_faces[inner]
        bary = np.array([[a, b, 6-a-b] for a in range(7) for b in range(7-a)]) / 6
        enamel_points = (bary @ rest[faces])[sample_texture(enamel, bary @ uv[faces]) > .65]
        self.points = np.unique(enamel_points.round(4), axis=0) @ self.axes.T
        lingual = rest[tongue].mean(1)
        self.front = tongue[(abs(lingual[:, 0]) < 15.) & (lingual[:, 1] > 76.)]
        if not len(self.points) or not len(self.front):
            raise ValueError("No matched lower-incisor and tongue samples")

    def measure(self, tongue_surface, skin):
        rotation, translation, error = register_mandible(skin[self.jaw], self.rest)
        if error > .005:
            raise ValueError("Lower-incisor registration exceeds 0.005 mm")
        a, b, c = ((tongue_surface[self.front] @ rotation + translation) @ self.axes.T).transpose(1, 0, 2)
        ab, ac = b-a, c-a
        det = ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0]
        det = np.where(abs(det) > 1.e-9, det, np.nan)
        dx, dy = (self.points[:, None, j]-a[:, j] for j in (0, 1))
        u, v = (dx*ac[:, 1]-dy*ac[:, 0])/det, (dy*ab[:, 0]-dx*ab[:, 1])/det
        overlap = (u >= -.00001) & (v >= -.00001) & (u+v < 1.00001)
        if not overlap.any():
            return None
        gap = a[:, 2]+u*ab[:, 2]+v*ac[:, 2]-self.points[:, None, 2]
        return round(float(gap[overlap].min()), 5)


def incisor_reference(path):
    """Retain only neutral dental geometry so both runs can use identical material points."""
    with gzip.open(path, "rt", encoding="utf8") as stream:
        capture = json.load(stream)
    return {**{k: capture[k] for k in ("triangles", "uv")},
            "poses": {k: capture["poses"][k] for k in ("0.0_rest", "0.08_rest", "0.24_rest")}}


def incisor_gauge(reference, faces, uv, tongue, enamel):
    if not np.array_equal(faces, [tri for tri, _ in reference["triangles"]]) or not np.array_equal(uv, reference["uv"]):
        raise ValueError("Paired incisor measurements require identical render-buffer topology and UVs")
    poses = reference["poses"]
    rest, small, opened = (10*np.asarray(poses[k]["positions"]) for k in ("0.0_rest", "0.08_rest", "0.24_rest"))
    moving = np.linalg.norm(opened-small, axis=1) > .15
    moving[tongue] = False
    lower_faces = faces[moving[faces].all(1)]
    return IncisorClearance(rest, opened, np.asarray(poses["0.0_rest"]["normals"]), tongue, lower_faces, uv, enamel)


def measure(mesh, enamel_mask, source, *, incisor_clearance=False, reference_mesh=None):
    reference = incisor_reference(reference_mesh) if reference_mesh is not None else None
    with gzip.open(mesh, "rt", encoding="utf8") as f:
        sample = json.load(f)
    uv = np.asarray(sample["uv"])
    faces = np.asarray([tri for tri, _ in sample["triangles"]])
    rendered, _, tongue = posed_surfaces(sample, source=source)
    rest = 10*np.asarray(sample["poses"]["0.0_rest"]["positions"])
    change = 10*(np.asarray(sample["poses"]["0.24_rest"]["positions"])-np.asarray(sample["poses"]["0.08_rest"]["positions"]))
    travel = np.linalg.norm(change, axis=1)
    is_tongue = np.zeros(len(uv), dtype=bool)
    is_tongue[tongue] = True
    upper = (travel[faces] < .04).all(1)
    lower = (travel[faces] > .15).all(1)
    eligible = ~is_tongue[faces].any(1) & (upper | lower)
    teeth, is_lower = faces[eligible], lower[eligible]
    with Image.open(enamel_mask) as image:
        enamel = np.asarray(image.getchannel("R"), dtype="f") / 255
    with Image.open(ARCH_FIELD) as image:
        texture = np.asarray(image.convert("RGBA"), dtype="f") / 255
    field = np.column_stack([sample_texture(channel, uv) for channel in texture.transpose(2, 0, 1)])
    drop_mm = 10*float(sample["posterior_drop_cm"])
    if not 0. < drop_mm <= 2. or np.max(field[:, 3]) < .9:
        raise ValueError("Missing the rendered posterior arch profile")
    rows = {}
    gaps = {}
    if incisor_clearance:
        gauge = incisor_gauge(reference or sample, faces, uv, tongue, enamel)
    for name, vertices in rendered.items():
        vertices = vertices + dental_displacement(field, sample["poses"][name], drop_mm)
        if incisor_clearance:
            gaps[name] = gauge.measure(vertices, 10*np.asarray(sample["poses"][name]["positions"]))
        li, ei, weights = enamel_crossings(vertices, tongue, teeth, uv, enamel)
        dental_points = (weights[:, None] @ rest[teeth[ei]])[:, 0]
        rows[name] = [
            dict(arch="lower" if is_lower[e] else "upper",
                 region="anterior" if xyz[1] >= 72. else ("posterior_x_negative" if xyz[0] < 0. else "posterior_x_positive"),
                 rest_mm=np.round(xyz, 3).tolist(), tongue_face=int(t), crown_face=int(e))
            for t, e, xyz in zip(li, ei, dental_points)]
    result = dict(tongue_faces=len(tongue), eligible_lower_triangles=int(is_lower.sum()),
                  eligible_upper_triangles=int((~is_lower).sum()), posterior_drop_mm=drop_mm, poses=rows)
    if incisor_clearance:
        result.update(incisor_probes=len(gauge.points), incisor_gap_mm=gaps)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mesh", "enamel_mask", "source", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--incisor-clearance", action="store_true", help="also measure the jaw-relative gap at the inner lower incisors")
    parser.add_argument("--incisor-reference", type=Path, help="use the same neutral render-buffer points as this capture")
    args = parser.parse_args()
    result = measure(args.mesh, args.enamel_mask, args.source, incisor_clearance=args.incisor_clearance or args.incisor_reference is not None,
                     reference_mesh=args.incisor_reference)
    args.output.write_text(json.dumps(result, separators=(",", ":")), encoding="utf8")
