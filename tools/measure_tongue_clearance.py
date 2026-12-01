"""Measure anterior tongue-to-upper-arch clearance on posed Actor Studio LOD0 samples (mm)."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from tools.bake_tongue_thickness import load_geometry, uv_islands

THICKNESS = Path(__file__).resolve().parents[1] / "ue5/ActorStudioUE/Staging/PortraitTongue/T_TongueThickness.png"


def unit_rows(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1.e-8)


def tongue_region(uv, triangles, *, source=None, motion=None):
    if source is None:
        # Individual floor vertices move with the tongue. The calibration gestures
        # move most of the lingual island and only a small part of the oral floor.
        islands = uv_islands(uv[triangles])
        regions = [np.unique(triangles[islands == i]) for i in np.unique(islands)]
        candidates = [ids for ids in regions if (motion[ids] > .025).mean() > .5]
        if len(candidates) != 1:
            raise ValueError("Ambiguous moving oral region. Supply the matching neutral source LOD.")
        tongue = np.zeros(len(uv), dtype=bool)
        tongue[candidates[0]] = True
        return tongue

    _, _, source_uv, tongue_faces = load_geometry(source)
    lingual_dist = cKDTree(source_uv[tongue_faces].reshape(-1, 2)).query(uv)[0]
    other_dist = cKDTree(source_uv[~tongue_faces].reshape(-1, 2)).query(uv)[0]
    if (np.minimum(lingual_dist, other_dist).max() > .001
            or np.any(np.isclose(lingual_dist, other_dist, atol=1.e-7))):
        raise ValueError("Oral UVs do not uniquely register to this source LOD")
    return lingual_dist < other_dist


def surfaces(path, *, source=None):
    with gzip.open(path, "rt", encoding="utf8") as f:
        sample = json.load(f)
    return posed_surfaces(sample, source=source)


def posed_surfaces(sample, *, source=None):
    if not any("/PortraitTongue/Profile/MI_Teeth_Baked" in m for m in sample["parents"]):
        raise ValueError("The active material does not match the sampled thickness profile")
    poses = sample["poses"]
    rest_normals = unit_rows(np.array(poses["0.0_rest"]["normals"]))
    uv = np.array(sample["uv"])
    with Image.open(THICKNESS) as f:
        texture = np.asarray(f.convert("RGB"), dtype=float)/255.
    h, w = texture.shape[:2]
    tex_coords = uv[:, 1]*h-.5, uv[:, 0]*w-.5
    # The portrait material stores signed thickness in red minus green, with a 0.35 cm amplitude.
    shift = map_coordinates(texture[:, :, 0]-texture[:, :, 1], tex_coords, order=1, mode="grid-wrap")
    offset_mm = 3.5*sample["gain"]*shift
    verts = {}
    for phase, row in poses.items():
        normals = unit_rows(np.array(row["normals"]))
        axis = np.cross(rest_normals, normals)
        cos_theta = np.sum(normals*rest_normals, axis=1, keepdims=True).clip(-1., 1.)
        up = np.broadcast_to([0., 0., 1.], normals.shape)
        # Same shortest-arc rotation used by the material to carry its rest-up offset.
        cross = np.cross(axis, up)
        carried = unit_rows(up + cross + np.cross(axis, cross)/np.maximum(1.+cos_theta, 1.e-4))
        verts[phase] = 10.*np.array(row["positions"]) + offset_mm[:, None]*carried
    triangles = np.array([indices for indices, _ in sample["triangles"]])
    rest = verts.get("0.08_rest", verts["0.0_rest"])
    motion = None
    if source is None:
        probes = ["0.08_" + g for g in ("tip", "blade", "back", "drop")]
        if "0.08_rest" not in verts or any(k not in verts for k in probes):
            raise ValueError("Supply a matching source LOD or capture the single-gesture calibration poses")
        motion = np.maximum.reduce([np.linalg.norm(verts[key] - rest, axis=1) for key in probes])
    tongue = tongue_region(uv, triangles, source=source, motion=motion)
    upper_arch = ~tongue & (np.linalg.norm(verts["0.24_rest"]-rest, axis=1) < .04)
    return verts, triangles[np.all(upper_arch[triangles], axis=1)], triangles[np.all(tongue[triangles], axis=1)]


def heights(vertices, triangles, rays, reduce):
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    ab, ac = b-a, c-a
    det = ab[:,0]*ac[:,1] - ab[:,1]*ac[:,0]
    valid = np.abs(det) > 1.e-8
    inverse = np.divide(1., det, out=np.zeros_like(det), where=valid)
    result = np.full(len(rays), np.nan)
    for i, (x, y) in enumerate(rays):
        dx, dy = x-a[:,0], y-a[:,1]
        u, v = (dx*ac[:,1]-dy*ac[:,0])*inverse, (ab[:,0]*dy-ab[:,1]*dx)*inverse
        hit = valid & (u >= -1.e-6) & (v >= -1.e-6) & (u+v <= 1.+1.e-6)
        if hit.any():
            z = a[:,2] + u*ab[:,2] + v*ac[:,2]
            result[i] = reduce(z[hit])
    return result


def measure(path, *, lateral=False, paired=False, source=None):
    lateral = lateral or paired
    vertices, arch, tongue = surfaces(path, source=source)
    rays = np.array([(x, y) for x in (-4., 0., 4.) for y in np.arange(73., 98., .5)])
    ceiling = heights(vertices["0.08_rest"], arch, rays, np.min)
    if lateral:
        # The host's upper surface and dorsal tongue overlap on both sides of this region.
        side_x = (-16., -12., 12., 16.)
        side_y = np.arange(57., 83.5, .5)
        sides = np.array([(x,y) for x in side_x for y in side_y])
        side_ceiling = heights(vertices["0.08_rest"], arch, sides, np.min)
    result = {}
    paired_sections = {}
    for phase, v in vertices.items():
        gap = ceiling - heights(v, tongue, rays, np.max)
        if not np.isfinite(gap[rays[:,0] == 0]).any():
            raise ValueError(f"No midline arch/tongue overlap for {phase}")
        i = int(np.nanargmin(gap))
        result[phase] = dict(min_mm=float(gap[i]), x_mm=float(rays[i,0]), y_mm=float(rays[i,1]),
                             midline_mm=float(np.nanmin(gap[rays[:,0] == 0])), rays_hit=int(np.isfinite(gap).sum()))
        if lateral:
            sections = (side_ceiling-heights(v,tongue,sides,np.max)).reshape(len(side_x),-1)
            row = {}
            for x, section in zip(side_x,sections):
                coverage = int(np.isfinite(section).sum())
                if coverage:
                    closest = int(np.nanargmin(section))
                    row[f"{x:g}"] = dict(min_mm=float(section[closest]), y_mm=float(side_y[closest]),
                                          median_mm=float(np.nanmedian(section)), rays_hit=coverage)
                else:
                    row[f"{x:g}"] = dict(min_mm=None, y_mm=None, median_mm=None, rays_hit=0)
            result[phase]["lateral_sections"] = row
            if paired and phase.endswith(("_base","_final")):
                paired_sections[phase] = sections
    if paired:
        finals = [name for name in paired_sections if name.endswith("_final")]
        if not finals:
            raise ValueError("Paired clearance needs base and final poses on the same rays")
        for final in finals:
            base = final.removesuffix("_final")+"_base"
            difference = paired_sections[final]-paired_sections[base]
            common = np.isfinite(difference)
            if not common.any(axis=1).all():
                raise ValueError(f"No shared side samples for {final}")
            result[final]["paired_lateral"] = {
                f"{x:g}":dict(median_change_mm=float(np.nanmedian(delta)),common_rays=int(mask.sum()))
                for x,delta,mask in zip(side_x,difference,common)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lateral", action="store_true", help="also sample the oral mesh 12 and 16 mm on either side")
    parser.add_argument("--paired", action="store_true", help="compare matched _base and _final poses at common side rays")
    parser.add_argument("--check", action="store_true", help="fail for sampled tongue/arch intersections")
    parser.add_argument("--source", type=Path, help="Matching neutral source LOD for anatomical tongue/floor separation")
    args = parser.parse_args()
    report = measure(args.mesh, lateral=args.lateral, paired=args.paired, source=args.source)
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result+"\n", encoding="utf8")
    else:
        print(result)
    if args.check and any(row["min_mm"] < 0. for row in report.values()):
        raise SystemExit("Anterior tongue crossed the sampled arch")
    if args.check and (args.lateral or args.paired):
        for pose,row in report.items():
            for x,section in row["lateral_sections"].items():
                if not section["rays_hit"] or section["min_mm"] < 0.:
                    raise SystemExit(f"Invalid lateral tongue clearance at {pose}, x={x} mm")
