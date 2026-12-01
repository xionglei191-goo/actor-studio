"""Register verified donor periocular skin to the lab's neutral closed eye.

Run with .env/Scripts/python tools/scan-eyelid-fit.py from actor-studio.
Only scratch outputs are generated. Source positions, UVs, crop, triangle
subdivision, registration and relief calibration remain independently inspectable.
"""
import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import PchipInterpolator, LinearNDInterpolator
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "assets/ocular/lee-perry-smith"
REGIONS = ROOT / "assets/ocular/v4-research/lee-perry-smith"
UPSTREAM = "https://raw.githubusercontent.com/mrdoob/three.js/0af9729d0c143a86a1d725d6e2c3ad83301f3f34/examples/models/gltf/LeePerrySmith/LeePerrySmith.glb"
SCAN_SHA = "402b8a8ac9f03232e6d64b5962929703a069daf99d3c49ac8eb0e48bedc9c576"
WIDTH = 28.15
SOURCE_CANTHI = (.21, .79)
UNIT = WIDTH / (SOURCE_CANTHI[1] - SOURCE_CANTHI[0])
LEFT, TOP, STEP, W, H = -24., 18., .12, 401, 276
DATATYPES = {5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_glb(path):
    raw = path.read_bytes()
    if raw[:4] != b"glTF" or struct.unpack_from("<I", raw, 4)[0] != 2:
        raise ValueError(f"Invalid glTF 2 container: {path}")
    size = struct.unpack_from("<I", raw, 12)[0]
    j = json.loads(raw[20:20 + size])
    binary = raw[28 + size:]

    def accessor(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        dtype, width = np.dtype(DATATYPES[a["componentType"]]), WIDTHS[a["type"]]
        offset = a.get("byteOffset", 0) + v.get("byteOffset", 0)
        strides = (v.get("byteStride", width * dtype.itemsize), dtype.itemsize)
        return np.ndarray((a["count"], width), dtype, binary, offset, strides).copy()

    meshes = []
    for m in j["meshes"]:
        for p in m["primitives"]:
            attrs = {key: accessor(a) for key, a in p["attributes"].items()}
            meshes.append((m["name"], attrs, accessor(p["indices"]).reshape(-1, 3)))
    return meshes


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-12)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0., 1.)
    return t * t * (3. - 2. * t)


def image_samples(image, uv):
    # These external maps use image V downward and the mesh's original V upward.
    x = (uv[:, 0] * (image.shape[1] - 1)).astype("f")
    y = ((1. - uv[:, 1]) * (image.shape[0] - 1)).astype("f")
    # OpenCV map dimensions cannot exceed 32767.
    pieces = [cv2.remap(image, x[i:i + 14000, None], y[i:i + 14000, None],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
              for i in range(0, x.size, 14000)]
    return np.concatenate(pieces, axis=0)[:, 0]


def tessellate(attrs, faces, subdivisions):
    pos, normals, uv = attrs["POSITION"], attrs["NORMAL"], attrs["TEXCOORD_0"]
    p = pos[faces]
    keep = ((p[:, :, 0].max(1) > -.125) & (p[:, :, 0].min(1) < 1.16) &
            (p[:, :, 1].max(1) > 1.21) & (p[:, :, 1].min(1) < 2.16) &
            (p[:, :, 2].mean(1) > 1.13))
    # The source also contains deep inner orbital shells at the same projected XY.
    # Keep shallow returns in the crease, not the back of the ocular socket.
    canonical = (pos - np.asarray([.5, 1.70, 1.85])) * UNIT
    exterior = filled(raster_faces(canonical, faces[keep]))
    centre = canonical[faces].mean(axis=1)
    near_surface = sample_field(exterior, centre) - centre[:, 2] < 2.50
    keep &= near_surface | (np.abs(centre[:, 0]) > 23.) | (centre[:, 1] < -14.) | (centre[:, 1] > 17.)
    face_id = np.flatnonzero(keep)
    triplets = faces[keep]
    w, topology, lookup = [], [], {}
    for i in range(subdivisions + 1):
        for j in range(subdivisions + 1 - i):
            lookup[i, j] = len(w)
            w.append([1. - (i + j) / subdivisions, i / subdivisions, j / subdivisions])
    for i in range(subdivisions):
        for j in range(subdivisions - i):
            topology.append([lookup[i, j], lookup[i + 1, j], lookup[i, j + 1]])
            if i + j + 1 < subdivisions:
                topology.append([lookup[i + 1, j], lookup[i + 1, j + 1], lookup[i, j + 1]])
    bary = np.asarray(w, "f")
    p0, n0 = pos[triplets], normals[triplets]
    linear = np.einsum("ij,fjk->fik", bary, p0)
    normal = norm(np.einsum("ij,fjk->fik", bary, n0))
    separation = np.einsum("fijk,fjk->fij", linear[:, :, None, :] - p0[:, None, :, :], n0)
    # Phong projection on the original vertex tangent planes is shared on triangle edges.
    projected = linear - .70 * np.einsum("ij,fij,fjk->fik", bary, separation, n0)
    surface_uv = np.einsum("ij,fjk->fik", bary, uv[triplets])
    flat = projected.reshape(-1, 3)
    all_indices = (np.asarray(topology)[None, :, :] +
                   (np.arange(len(face_id)) * len(bary))[:, None, None])
    # UV seams remain distinct, so vertices with different measured relief do not merge.
    weld_key = np.round(np.c_[flat, surface_uv.reshape(-1, 2)] * 1.e6).astype("i4")
    _, first, inv = np.unique(weld_key, axis=0, return_index=True, return_inverse=True)
    first = first.ravel()
    return (flat[first], normal.reshape(-1, 3)[first], surface_uv.reshape(-1, 2)[first],
            inv.ravel()[all_indices.reshape(-1, 3)].astype("u4"), face_id[first // len(bary)],
            bary[first % len(bary)], len(face_id))


def relief_amplitude(pos, uv, triangles, disp, normal_image):
    # Compare the tangential differential of displacement with the independent
    # published tangent-normal map. X handedness is determined by the UV Jacobian.
    ids = triangles[::2]
    p, t = pos[ids] * UNIT, uv[ids]
    ab, ac = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    du, dv = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    determinant = du[:, 0] * dv[:, 1] - dv[:, 0] * du[:, 1]
    valid = np.abs(determinant) > 1.e-12
    pos_u = (ab * dv[:, 1, None] - ac * du[:, 1, None]) / np.where(valid, determinant, 1.)[:, None]
    centre = t.mean(1)
    physical_step = .09
    dt = physical_step / np.maximum(np.linalg.norm(pos_u, axis=1), 1.)
    dx = np.c_[dt, np.zeros_like(dt)]
    grad = (image_samples(disp, centre + dx) - image_samples(disp, centre - dx)) / (2. * physical_step)
    tangent_normal = image_samples(normal_image, centre) * 2. - 1.
    predicted = -tangent_normal[:, 0] / np.maximum(.25, tangent_normal[:, 2])
    valid &= (tangent_normal[:, 2] > .69) & (np.abs(grad) > .005)
    a, b = grad[valid], predicted[valid]
    weights = np.ones_like(a)
    for _ in range(6):
        gain = float(np.sum(weights * a * b) / np.sum(weights * a * a))
        residual = b - gain * a
        mad = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        weights = np.minimum(1., 1.5 * max(mad, .015) / np.maximum(np.abs(residual), 1.e-6))
    correlation = float(np.corrcoef(a, b)[0, 1])
    used = abs(gain) if abs(correlation) >= .31 and .1 <= abs(gain) <= 8 else 1.6
    return dict(samples=int(len(a)), signedFitMmPerUnit=gain, correlation=correlation,
                displacementMmPerNormalizedUnit=used,
                provenance="Cross-map fit" if used == abs(gain) else "Engineering assumption; cross-map fit inconclusive")


def raster_faces(pos, faces):
    xy = np.c_[(pos[:, 0] - LEFT) / STEP, (TOP - pos[:, 1]) / STEP]
    image = np.full((H, W), -np.inf, "f")
    for face in faces:
        tri = xy[face]
        x0, y0 = np.maximum(np.floor(tri.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(tri.max(0)).astype(int), [W - 1, H - 1])
        if x0 > x1 or y0 > y1:
            continue
        a, b, c = tri
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1.e-10:
            continue
        y, x = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        wa = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / det
        wb = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / det
        wc = 1. - wa - wb
        depth = wa * pos[face[0], 2] + wb * pos[face[1], 2] + wc * pos[face[2], 2]
        patch = image[y0:y1 + 1, x0:x1 + 1]
        np.maximum(patch, np.where(np.minimum(np.minimum(wa, wb), wc) >= -1.e-6, depth, -np.inf), out=patch)
    return image


def cloud_depth(pos):
    x = np.rint((pos[:, 0] - LEFT) / STEP).astype(int)
    y = np.rint((TOP - pos[:, 1]) / STEP).astype(int)
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    image = np.full((H, W), -np.inf, "f")
    np.maximum.at(image, (y[valid], x[valid]), pos[valid, 2])
    # The point-density estimate supplies only the broad registration field.
    # A 0.12 mm neighbourhood prevents a deposited occluded point in a partly
    # sampled pixel from appearing as a visible hole in the contact estimate.
    return ndimage.maximum_filter(image, size=3)


def filled(image):
    valid = np.isfinite(image)
    _, nearest = ndimage.distance_transform_edt(~valid, return_indices=True)
    return image[tuple(nearest)]


def sample_field(field, pos):
    xy = [(TOP - pos[:, 1]) / STEP, (pos[:, 0] - LEFT) / STEP]
    return ndimage.map_coordinates(field, xy, order=1, mode="nearest")


def vertex_normals(pos, tri):
    face = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    n = np.zeros_like(pos)
    for i in range(3):
        np.add.at(n, tri[:, i], face)
    return norm(n)


def write_glb(path, name, pos, tri, attribution, uv=None, supplied_normals=None, weight=None):
    normal = supplied_normals if supplied_normals is not None else vertex_normals(pos, tri)
    arrays = [(np.asarray(pos * .001, "<f4"), 5126, "VEC3"),
              (np.asarray(normal, "<f4"), 5126, "VEC3"),
              (np.asarray(tri, "<u4").reshape(-1, 1), 5125, "SCALAR")]
    attributes = {"POSITION": 0, "NORMAL": 1}
    if uv is not None:
        arrays.append((np.asarray(uv, "<f4"), 5126, "VEC2"))
        attributes["TEXCOORD_0"] = 3
    if weight is not None:
        arrays.append((np.asarray(weight, "<f4")[:, None], 5126, "SCALAR"))
        attributes["_SCAN_WEIGHT"] = len(arrays)-1
    binary, acc, views = bytearray(), [], []
    for i, (a, kind, typ) in enumerate(arrays):
        block = a.tobytes()
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(block)))
        acc.append(dict(bufferView=i, componentType=kind, count=len(a), type=typ,
                        min=a.min(0).astype(float).tolist(), max=a.max(0).astype(float).tolist()))
        binary.extend(block)
    doc = dict(asset=dict(version="2.0", generator="actor-studio scan eyelid study", copyright=attribution),
               scene=0, scenes=[dict(nodes=[0])], nodes=[dict(name=name, mesh=0)],
               meshes=[dict(name=name, primitives=[dict(attributes=attributes, indices=2)])],
               accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(binary))])
    data = json.dumps(doc, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    data += b" " * (-len(data) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(data) + len(binary)) +
                     struct.pack("<I4s", len(data), b"JSON") + data +
                     struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


def evaluate_pose(destination, tri):
    radii = np.linspace(0., 5.8, 120)
    angles = np.linspace(0., 2. * np.pi, 360, endpoint=False)
    rr, theta = np.meshgrid(radii, angles)
    probe = np.c_[np.ravel(rr * np.cos(theta)), np.ravel(rr * np.sin(theta))]
    sq = np.sum(probe * probe, axis=1)
    apex = 12.943707506224468
    cornea = apex - sq / (7.8 * (1. + np.sqrt(1. - .74 * sq / 7.8 ** 2)))
    # Use the actual front-most target triangles for independent optical testing.
    face_extents = destination[tri][:, :, :2]
    mask = np.all(face_extents.min(1) <= [6.2, 6.2], axis=1) & np.all(face_extents.max(1) >= [-6.2, -6.2], axis=1)
    actual = raster_faces(destination, tri[mask])
    clearance = sample_field(filled(actual), probe) - cornea
    return dict(visibleSampleCount=len(probe), checkedNeutralClosedOnly=True,
                minimumProjectedClearanceMm=float(np.min(clearance)),
                protrudingProbeCount=int(np.sum(clearance < 0)),
                donorTrianglesAcrossCornea=int(mask.sum()))


def checked_skin_regions(uv):
    regions = json.loads((REGIONS / "regions.json").read_text("utf-8"))
    image_uv = np.c_[uv[:, 0], 1. - uv[:, 1]]
    classes = np.zeros(len(uv), "u1")
    confidence = np.zeros(len(uv), "f")
    raw_height = np.full(len(uv), .5, "f")
    for eye in regions["eyes"].values():
        x0, y0, x1, y1 = eye["sourceUV"]
        inside = ((image_uv[:, 0] >= x0) & (image_uv[:, 0] < x1) &
                  (image_uv[:, 1] >= y0) & (image_uv[:, 1] < y1))
        if not np.any(inside):
            continue
        shape = (eye["height"], eye["width"])
        for key in ["validUint8", "regionsUint8", "heightFloat32"]:
            asset = REGIONS / eye[key]
            if sha(asset) != eye["sha256"][asset.name]:
                raise ValueError("Source crop hash changed: " + asset.name)
        valid = np.fromfile(REGIONS / eye["validUint8"], "u1").reshape(shape)
        cls = np.fromfile(REGIONS / eye["regionsUint8"], "u1").reshape(shape)
        height = np.fromfile(REGIONS / eye["heightFloat32"], "<f4").reshape(shape)
        x = (image_uv[inside, 0] - x0) / (x1-x0) * shape[1] - .5
        y = (image_uv[inside, 1] - y0) / (y1-y0) * shape[0] - .5
        classes[inside] = ndimage.map_coordinates(cls, [y, x], order=0, mode="nearest")
        distance = ndimage.map_coordinates(ndimage.distance_transform_edt(valid), [y, x], order=1, mode="nearest")
        confidence[inside] = smoothstep(2., 14., distance)
        raw_height[inside] = ndimage.map_coordinates(height, [y, x], order=1, mode="nearest")
    return classes, confidence, raw_height


def blend_gradients(source, target, weight):
    """Fit measured slope changes. A mask edge itself must never raise a skin ridge."""
    native = source - ndimage.gaussian_filter(source, 3.1/STEP)
    base = target - ndimage.gaussian_filter(target, 3.1/STEP)
    error = .56 * np.tanh((native-base) / .56)
    limit = .36 * STEP
    horizontal = np.clip(np.diff(error, axis=1), -limit, limit) * .5*(weight[:, 1:]+weight[:, :-1])
    vertical = np.clip(np.diff(error, axis=0), -limit, limit) * .5*(weight[1:]+weight[:-1])
    rhs = np.zeros_like(error)
    rhs[:, :-1] -= horizontal
    rhs[:, 1:] += horizontal
    rhs[:-1] -= vertical
    rhs[1:] += vertical
    active = weight > .001
    rows = np.full(active.shape, -1, "i4")
    rows[active] = np.arange(active.sum())
    # At the margin of a reliable region both the measured gradient and the
    # displacement return gently to zero. A screened term removes donor skull bias.
    penalty = .23**2 + 2.3*(1. - weight[active])**2
    ii = [rows[active]]
    jj = [rows[active]]
    vv = [4. + penalty*STEP**2]
    for a, b in [(rows[:, 1:], rows[:, :-1]), (rows[1:], rows[:-1])]:
        ok = (a >= 0) & (b >= 0)
        ii.extend([a[ok], b[ok]])
        jj.extend([b[ok], a[ok]])
        vv.extend([-np.ones(ok.sum()), -np.ones(ok.sum())])
    matrix = sparse.coo_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))),
                               shape=(int(active.sum()), int(active.sum()))).tocsr()
    result = np.zeros_like(weight, "f")
    result[active] = spsolve(matrix, rhs[active])
    return result


def registered_skin_candidate(out, v3, common_base, normals, uv, triangles, calibrated_gain, seam,
                              xgrid, ygrid, baseline, attribution):
    classes, trust, height16 = checked_skin_regions(uv)
    # Identity colour and artificial eye apertures never enter the deformation.
    centre = float(np.median(height16[trust > .9]))
    surface = common_base + normals * ((height16 - centre) * calibrated_gain * trust)[:, None]
    outer = filled(cloud_depth(surface))
    visible = (sample_field(outer, surface) - surface[:, 2]) < .48
    i = np.flatnonzero(visible)
    cells = np.round(surface[i, :2] / .085).astype("i4")
    order = np.lexsort((-surface[i, 2], cells[:, 1], cells[:, 0]))
    sorted_cells = cells[order]
    selected = i[order[np.r_[True, np.any(np.diff(sorted_cells, axis=0), axis=1)]]]
    points = surface[selected, :2]
    values = np.c_[surface[selected, 2], uv[selected], trust[selected]]
    xy_grid = np.c_[xgrid.ravel(), ygrid.ravel()]
    field = LinearNDInterpolator(points, values)(xy_grid)
    nearest = cKDTree(points).query(xy_grid)[1]
    missing = ~np.isfinite(field[:, 0])
    field[missing] = values[nearest[missing]]
    field = field.reshape(H, W, 4)
    class_grid = classes[selected[nearest]].reshape(H, W)
    dy = ygrid - np.interp(xgrid, seam[:, 0], seam[:, 1])
    # The central closing plate in this old donor's rendered eye is unreliable.
    # Preserve the target's closed skin there, even when an original artist
    # stretched a valid upper-lid UV triangle into that screen-space region.
    corner = smoothstep(6.8, 12.8, np.abs(xgrid))
    upper_allowed = smoothstep(6.4 - 4.7 * corner, 8.25 - 5.3 * corner, dy)
    lower_allowed = 1. - smoothstep(-2.15, -.95, dy)
    orbital = 1. - smoothstep(14.6, 18.2, np.abs(xgrid))
    extras = np.maximum(smoothstep(8., 10., dy), np.maximum(lower_allowed, corner))
    recognized = np.where(class_grid >= 2, 1., np.where(class_grid == 1, .68*extras, 0.))
    valid = (field[:, :, 3] > .90) & (class_grid > 0)
    inset = smoothstep(.18, 2.40, ndimage.distance_transform_edt(valid) * STEP)
    weight = field[:, :, 3] * inset * ndimage.gaussian_filter(recognized, .73/STEP) * orbital * np.maximum(lower_allowed, upper_allowed)
    weight *= 1.-smoothstep(11., 15.8, np.abs(dy))
    weight[~valid] = 0.
    # The high/middle spatial frequencies here are differences of two sampled
    # surfaces, not parameterized lines. Suppress low-frequency donor skull form.
    donor_depth = field[:, :, 0]
    delta = blend_gradients(donor_depth, baseline, weight)
    # A renderer already shading pores from these same UVs can consume this
    # wider-band field instead. Reapply a soft support limit for excluded areas.
    broad_delta = ndimage.gaussian_filter(delta, .70/STEP) * smoothstep(0., .38, weight)
    grad_y, grad_x = np.gradient(delta, -STEP, STEP)
    final_pos, final_tri, final_normal, final_weight, final_uv = [], [], [], [], []
    part_ranges = []
    tally = 0
    # Refine target triangles while retaining the four separate contact surfaces.
    # Their original seams and normals survive wherever trusted coverage is zero.
    for name, attrs, tris in v3:
        p, n = attrs["POSITION"] * 1000., attrs["NORMAL"]
        ids = tris[(p[tris][:, :, 0].min(1) < 25.) & (p[tris][:, :, 0].max(1) > -25.) &
                   (p[tris][:, :, 1].min(1) < 20.) & (p[tris][:, :, 1].max(1) > -17.)]
        edges = np.sort(np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]]), axis=1)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        ab, bc, ca = np.split(inverse.ravel() + len(p), 3)
        refined = np.concatenate([np.c_[ids[:, 0], ab, ca], np.c_[ab, ids[:, 1], bc],
                                  np.c_[ca, bc, ids[:, 2]], np.c_[ab, bc, ca]])
        pp = np.vstack([p, p[unique].mean(1)])
        nn = norm(np.vstack([n, n[unique].mean(1)]))
        referenced, remap = np.unique(refined, return_inverse=True)
        pp, nn, refined = pp[referenced], nn[referenced], remap.reshape(-1, 3)
        w = sample_field(weight, pp)
        if "margin" not in name:
            nn[:, 0] -= sample_field(grad_x, pp) * nn[:, 2]
            nn[:, 1] -= sample_field(grad_y, pp) * nn[:, 2]
            pp[:, 2] += sample_field(delta, pp)
        else:
            w.fill(0.)
        final_pos.append(pp)
        final_normal.append(norm(nn))
        final_uv.append(np.stack([sample_field(field[:, :, j], pp) for j in (1, 2)], axis=1))
        final_weight.append(w)
        final_tri.append(refined + tally)
        part_ranges.append(dict(name=name, vertexOffset=tally, vertexCount=len(pp),
                                triangleCount=len(refined)))
        tally += len(pp)
    result = np.concatenate(final_pos)
    result_triangles = np.concatenate(final_tri)
    write_glb(out / "retargeted-closed.glb", "Target eye with valid donor orbital detail", result,
              result_triangles, attribution, np.concatenate(final_uv), np.concatenate(final_normal),
              np.concatenate(final_weight))
    # Independent retained donor topology can be inspected at any angle. It
    # deliberately has holes in unverified regions and is never shown as closure.
    shell_weight = sample_field(weight, surface) * trust * visible
    allowed_faces = triangles[shell_weight[triangles].min(axis=1) > .35]
    subset, remap = np.unique(allowed_faces, return_inverse=True)
    write_glb(out / "trusted-scan-patches.glb", "Documented donor periocular skin patches",
              surface[subset], remap.reshape(-1, 3), attribution, uv[subset], weight=shell_weight[subset])
    np.savez_compressed(out / "trusted-field.npz", delta_z_mm=delta, broad_delta_z_mm=broad_delta.astype("f"),
                        confidence=weight.astype("f"),
                        source_uv=field[:, :, 1:3].astype("f"), source_region=class_grid,
                        target_seam_xy_mm=seam, origin_xy_mm=[LEFT, TOP], spacing_xy_mm=[STEP, -STEP],
                        donor_roi_source_vertex=selected, donor_roi_source_triangle_indices=allowed_faces)
    central = (np.abs(xgrid) <= 7.) & (dy >= 0.) & (dy <= 5.)
    return dict(uvSet="TEXCOORD_0, using source image (u,1-v) only where _SCAN_WEIGHT > 0.",
                fields="trusted-field.npz; row zero at y=18 mm, 0.12 mm per pixel downward. Both delta_z_mm and broad_delta_z_mm already include support weights; do not weight twice. The latter additionally suppresses submillimetre height for use with scan-based material maps. Normals can be derived from the chosen field gradient.",
                targetParts=part_ranges,
                validSourceClasses="regions.json approved visible skin, upper/lower exterior, infraorbital, medial and temporal surface. Artificial aperture, lash roots and brow are excluded.",
                originalDisplacement="6000x6000 original uint16 bump via verified per-eye normalized F32 crops. Cross-map gain is estimated and is not a physically calibrated scan scale.",
                unmappedClosure="All central samples |x|<=7 mm and 0<=distance above target closed seam<=5 mm keep the v3 shape; lower and upper contact margins also remain v3.",
                maxCentralModificationMm=float(np.abs(delta[central]).max()),
                transferredVertices=int(np.sum(np.concatenate(final_weight) > .05)),
                targetVertices=len(result), verifiedSourceTriangles=len(allowed_faces),
                deltaRangeMm=[float(delta.min()), float(delta.max())],contact=evaluate_pose(result, result_triangles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".cache/eyelid-v4")
    parser.add_argument("--scan", type=Path, help="Existing pinned LeePerrySmith.glb, hash-checked")
    parser.add_argument("--subdivisions", type=int, default=18)
    parser.add_argument("--diagnostics", action="store_true", help="Also export source and registered meshes with zero relief")
    args = parser.parse_args()
    if not 3 <= args.subdivisions <= 48:
        parser.error("subdivisions must be between 3 and 48")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    subprocess.run(["node", "tools/scan-eyelid-target.mjs", str(out)], cwd=ROOT, check=True)
    source = out / "LeePerrySmith.glb"
    if args.scan and args.scan.resolve() != source:
        if sha(args.scan) != SCAN_SHA:
            raise ValueError("Unexpected donor GLB hash")
        shutil.copyfile(args.scan, source)
    if not source.exists():
        with urllib.request.urlopen(UPSTREAM, timeout=30) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != SCAN_SHA:
            raise ValueError("Unexpected donor GLB download hash")
        source.write_bytes(raw)
    if sha(source) != SCAN_SHA:
        raise ValueError("Unexpected donor GLB hash")
    manifest = json.loads((SOURCES / "source.json").read_text("utf-8"))
    for entry in manifest["files"]:
        if sha(SOURCES / entry["name"]) != entry["sha256"]:
            raise ValueError("Changed source " + entry["name"])
    disp_name = next(e["name"] for e in manifest["files"] if e["role"] == "displacement")
    normal_name = next(e["name"] for e in manifest["files"] if e["role"] == "tangent-space normal")
    disp = np.asarray(Image.open(SOURCES / disp_name).convert("L"), "f") / 255.
    normals = np.asarray(Image.open(SOURCES / normal_name).convert("RGB"), "f") / 255.
    _, attrs, original_faces = read_glb(source)[0]
    pos, n, uv, tri, original_face_id, bary, coarse_count = tessellate(attrs, original_faces, args.subdivisions)
    calibration = relief_amplitude(pos, uv, tri, cv2.GaussianBlur(disp, (0, 0), 1.4), normals)
    raw = image_samples(disp, uv)
    displace = (raw - np.median(raw)) * calibration["displacementMmPerNormalizedUnit"]
    detailed = pos + n * (displace[:, None] / UNIT)
    v3 = read_glb(out / "target-v3.glb")
    v3_depth = filled(np.maximum.reduce([raster_faces(a["POSITION"] * 1000., f) for _, a, f in v3]))
    target = json.loads((out / "target-v3.json").read_text("utf-8"))
    target_seam = np.asarray(target["seam"])
    review = json.loads((ROOT / "evidence/eyelid-v3/geometry-review.json").read_text("utf-8"))
    sections = review["scanReference"]["sections"]
    sx = np.array([.21] + [q["sourceX"] for q in sections] + [.79])
    sy = np.array([1.696] + [q["sourceSeamY"] for q in sections] + [1.647])
    source_seam = PchipInterpolator(sx, sy)
    x = (detailed[:, 0] - SOURCE_CANTHI[0]) * UNIT - 14.15
    source_y = source_seam(np.clip(detailed[:, 0], sx[0], sx[-1]))
    v = (detailed[:, 1] - source_y) * UNIT
    target_y = np.interp(x, target_seam[:, 0], target_seam[:, 1])
    # First show the unwarped donor at a common eye width and camera. Orient
    # the donor's frontal depth plane toward the eye axis before registration.
    raw_aligned = np.c_[x, (detailed[:, 1] - source_seam(.5)) * UNIT - 4.,
                        (detailed[:, 2] - np.median(detailed[:, 2])) * UNIT]
    common = raw_aligned.copy()
    common[:, 1] = target_y + v
    donor_depth = filled(cloud_depth(common))
    diff = v3_depth - donor_depth
    # Recover global orientation (yaw/roll/depth) from the same orbital surround.
    yy, xx = np.mgrid[:H, :W]
    xx, yy = LEFT + xx * STEP, TOP - yy * STEP
    border = (np.abs(xx) < 18.) & (yy > -12.) & (yy < 12.)
    design = np.stack([np.ones_like(xx), xx, yy], axis=-1)
    trend = np.linalg.lstsq(design[border], diff[border], rcond=None)[0]
    rigid_depth = design @ trend
    raw_aligned[:, 2] += trend[0] + trend[1] * x + trend[2] * raw_aligned[:, 1]
    common[:, 2] += sample_field(rigid_depth, common)
    donor_depth += rigid_depth
    # A wide-band correction brings the donor's orbit into the target character.
    # All surfaces at a given XY receive the same Z offset, including occluded
    # surfaces inside the crease. No visible-depth remesh is used to build the patch.
    orbital_delta = ndimage.gaussian_filter(v3_depth - donor_depth, sigma=5.15 / STEP, mode="nearest")
    boundary = np.maximum(smoothstep(13.4, 20.6, np.abs(xx)), smoothstep(8.3, 14.2, np.abs(yy)))
    orbital_delta += boundary * (v3_depth - donor_depth - orbital_delta)
    result = common.copy()
    result[:, 2] += sample_field(orbital_delta, common)
    r2 = xx * xx + yy * yy
    cornea = 12.943707506224468 - r2 / (7.8 * (1. + np.sqrt(np.maximum(0., 1. - .74 * r2 / 7.8 ** 2))))
    deficit = np.maximum(0., cornea + .34 - donor_depth - orbital_delta) * (r2 <= 5.94 ** 2)
    padding = ndimage.gaussian_filter(ndimage.maximum_filter(deficit, size=25), sigma=3.3)
    result[:, 2] += sample_field(padding, result)
    attribution = ("Adapted from Infinite, 3D Head Scan, Lee Perry-Smith / Infinite-Realities. "
                   "CC BY 3.0 https://creativecommons.org/licenses/by/3.0/. "
                   "Cropped, subdivided, displaced and registered. Source: " + UPSTREAM)
    write_glb(out / "donor-aligned.glb", "Scaled donor patch", raw_aligned, tri, attribution, uv)
    write_glb(out / "diagnostic-unmasked.glb", "Rejected full-surface transfer including unverified aperture",
              result, tri, attribution, uv)
    if args.diagnostics:
        def registered_xy_z(original, registered):
            xx = (original[:, 0] - SOURCE_CANTHI[0]) * UNIT - 14.15
            if registered:
                yy = (np.interp(xx, target_seam[:, 0], target_seam[:, 1]) +
                      (original[:, 1] - source_seam(np.clip(original[:, 0], sx[0], sx[-1]))) * UNIT)
            else:
                yy = (original[:, 1] - source_seam(.5)) * UNIT - 4.
            zz = ((original[:, 2] - np.median(detailed[:, 2])) * UNIT +
                  trend[0] + trend[1] * xx + trend[2] * yy)
            pts = np.c_[xx, yy, zz]
            if registered:
                pts[:, 2] += sample_field(orbital_delta + padding, pts)
            return pts
        original_index = original_faces[np.unique(original_face_id)]
        vertices, remap = np.unique(original_index, return_inverse=True)
        coarse_detail = registered_xy_z(attrs["POSITION"][vertices], False)
        normal_shear = np.array([[1., 0., -trend[1]], [0., 1., -trend[2]], [0., 0., 1.]])
        coarse_normal = norm(attrs["NORMAL"][vertices] @ normal_shear.T)
        write_glb(out / "source-unmodified-triangles.glb", "Original donor triangles, zero displacement",
                  coarse_detail, remap.reshape(-1, 3), attribution, attrs["TEXCOORD_0"][vertices], coarse_normal)
        write_glb(out / "registration-zero-relief.glb", "Registration with no donor height map",
                  registered_xy_z(pos, True), tri, attribution, uv)
    base_x = (pos[:, 0] - SOURCE_CANTHI[0]) * UNIT - 14.15
    base_y = (np.interp(base_x, target_seam[:, 0], target_seam[:, 1]) +
              (pos[:, 1] - source_seam(np.clip(pos[:, 0], sx[0], sx[-1]))) * UNIT)
    base_z = ((pos[:, 2] - np.median(detailed[:, 2])) * UNIT + trend[0] +
              trend[1]*base_x + trend[2]*base_y)
    trusted_report = registered_skin_candidate(
        out, v3, np.c_[base_x, base_y, base_z], n, uv, tri,
        calibration["displacementMmPerNormalizedUnit"], target_seam, xx, yy, v3_depth, attribution)
    np.savez_compressed(out / "registration.npz", source_face=original_face_id.astype("i4"), barycentrics=bary,
                        source_uv=uv, source_base_pos_source_units=pos, donor_aligned_mm=raw_aligned.astype("f"),
                        target_mm=result.astype("f"), triangles=tri, source_displacement_mm=displace.astype("f"),
                        orbital_correction_mm=orbital_delta.astype("f"), contact_pad_mm=padding.astype("f"),
                        registered_xy_mm=common[:, :2].astype("f"))
    q = evaluate_pose(result, tri)
    report = dict(source=UPSTREAM, sourceSha256=SCAN_SHA, attribution=attribution,
                  targetSourceSha256=target["sha256"], cropCoarseTriangles=coarse_count,
                  tessellationPerOriginalEdge=args.subdivisions, vertices=len(result), triangles=len(tri),
                  donorVUpTextureSample="external source JPEG is sampled at (u, 1-v)",
                  donorEyeWidthInOriginalUnits=.58, normalizedWidthMm=WIDTH, sourceUnitMm=UNIT,
                  donorSeamXYSourceUnits=np.c_[sx, sy].tolist(), baselineTargetSeamMm=target_seam.tolist(),
                  registration="Canthal-width and seam correspondence in XY. Global Z-plane alignment, 5.15 mm Gaussian orbital fit, edge blending, then a shared neighbourhood contact pad on the neutral cornea. Same-basis donor has only global tilt/depth and uniform scale.",
                  surfaceDetailCalibration=calibration, globalDepthPlane=trend.tolist(),
                  rejectedFullSurfaceControl=dict(maximumEnBlocContactPadMm=float(padding.max()),
                      opticalContactCheck=q, status="Rejected. The unweighted source has an unverified aperture, an artificial colour fill and underlying orbital shells. Neither it nor its nine sections measures a real closed lid."),
                  trustedTissueCandidate=trusted_report,
                  registrationField=dict(originUpperLeftMm=[LEFT, TOP], stepMm=STEP, columns=W, rows=H),
                  dataLimits=["The head scan includes an unverified eye aperture. Original retopologized triangle shape is not evidence of measured closure. The previously reported nine profiles are mesh shape, not human closed-lid measurements.",
                              "The target person's original photograph constrains frontal appearance. Their actual closed 3D eyelid and occluded surfaces are not observed.",
                              "The isolated static patch is not bound to blinking, oblique gaze or the production avatar."])
    (out / "fit-report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    shutil.copyfile(SOURCES / "LeePerrySmith_License.txt", out / "donor-license.txt")
    print(json.dumps({k: report[k] for k in ["cropCoarseTriangles", "vertices", "triangles",
                                              "surfaceDetailCalibration", "trustedTissueCandidate"]}, indent=2))


if __name__ == "__main__":
    main()
