"""Build the independent v6/v8 bob from a fitted head and its hair-only reference."""

import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import cv2
import numpy as np
from build_detailed_actor import Gltf, normals
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "assets/private/ten24-head/runtime"
OUT = RUNTIME / "v6"
PROOF = ROOT / "evidence/eyelid-v6/hair"
FROZEN = "ea4b223e231a721e8f4820a0fe06ae4147adc968c15e5f35d79e79a06f8621d2"
spec = importlib.util.spec_from_file_location(
    "hairfit", Path(__file__).with_name("fit-private-hair.py")
)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
smooth, unit = prior.smooth, prior.vecunit
TAU = 2 * np.pi


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_image(image, xy):
    """Bilinear lookup without OpenCV's 32767-pixel single dimension limit."""
    shape = xy.shape[:-1]
    xy = xy.reshape(-1, 2)
    chunks = []
    for start in range(0, len(xy), 24000):
        coords = xy[start : start + 24000].astype("f")[:, None]
        chunks.append(
            cv2.remap(
                image, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )[:, 0]
        )
    return np.concatenate(chunks).reshape(*shape, *image.shape[2:])


class Reference:
    def __init__(self):
        self.rgb = np.asarray(Image.open(ROOT / "reference/model.png").convert("RGB"))
        probability = (
            np.load(ROOT / ".cache/detail-hair-mask.npy").squeeze().astype("f")
        )
        pts = prior.scanfit.points(
            json.loads((ROOT / ".cache/portrait-landmarks.json").read_text("utf8"))
        )
        eye = pts[[468, 473]]
        self.mid = eye[:, 0].mean()
        self.ipd = abs(eye[1, 0] - eye[0, 0])
        brow = pts[[105, 334], 1].mean()
        h, w = probability.shape
        yy, xx = np.mgrid[:h, :w]
        self.ipd = float(self.ipd)
        xweight = 1 - smooth(0.83, 1.23, abs(xx - self.mid) / self.ipd)
        lab = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2LAB).astype("f")
        lum = lab[..., 0]
        lab_a = lab[..., 1] - 128.0
        lab_b = lab[..., 2] - 128.0
        light = gaussian_filter(lum, (1.5, 1.1))
        lo, hi = int(brow - 1.26 * self.ipd), int(brow - 0.27 * self.ipd)
        grad = gaussian_filter(lum, (3.0, 1.35), order=(1, 0)) + 0.45 * gaussian_filter(
            lum, (1.2, 0.75), order=(1, 0)
        )
        rough = []
        bound = []
        for x in range(w):
            holes = np.flatnonzero(probability[lo:hi, x] < 0.48)
            guide = lo + int(holes[0]) if len(holes) else hi - 1
            rough.append(guide)
            rows = np.arange(max(lo, guide - 25), min(hi, guide + 23))
            score = grad[rows, x] - 0.018 * (rows - guide) ** 2
            bound.append(rows[score.argmax()])
        # Retain locally observed hair wisps while keeping the broad parting continuous.
        bound = np.asarray(bound, float)
        broad = gaussian_filter1d(bound, 7.5)
        self.bound = broad + 0.45 * np.clip(gaussian_filter1d(bound, 2) - broad, -2, 2)
        binary = probability > 0.50
        sdf = (distance_transform_edt(binary) - distance_transform_edt(~binary)).astype(
            "f"
        )
        band = 1 - smooth(24, 44, abs(yy - np.asarray(rough)[None]))
        reliable = smooth(lo + 1, lo + 13, np.asarray(rough)) * (
            1 - smooth(hi - 22, hi - 5, np.asarray(rough))
        )
        reliable = gaussian_filter1d(reliable.astype(float), 4)
        mix = band * xweight * reliable[None]
        self.sdf = (sdf * (1 - mix) + (self.bound[None] - yy) * mix).astype("f")
        # Approximate the fractional hair coverage using observed colors on
        # either side of the forehead border. Only the scalar matte is needed
        # where the existing skin surface should remain visible between roots.
        column = np.arange(w)
        y0 = self.bound.astype(int)
        fg = gaussian_filter1d(
            np.median(
                np.stack([self.rgb[y0 - j, column] for j in (8, 12, 16)]), axis=0
            ),
            4,
            axis=0,
        )
        bg = gaussian_filter1d(
            np.median(
                np.stack([self.rgb[y0 + j, column] for j in (8, 12, 16)]), axis=0
            ),
            5,
            axis=0,
        )
        vector = bg - fg
        observed_alpha = np.clip(
            ((bg[None] - self.rgb) * vector[None]).sum(2)
            / np.maximum((vector * vector).sum(1), 80),
            0,
            1,
        )
        near_root = (
            (1 - smooth(18, 32, abs(yy - self.bound[None]))) * xweight * reliable[None]
        )
        base_alpha = smooth(-5.2, 8.6, self.sdf)
        self.alpha = (
            base_alpha * (1 - 0.82 * near_root)
            + (0.82 * near_root) * (0.35 * base_alpha + 0.65 * observed_alpha)
        ).astype("f")
        # The segmentation includes reddish forehead/temple skin along the parting.
        # Reject warm/bright skin pixels in both RGB and CIE LAB so roots never bleed skin tone.
        red, green, blue = np.moveaxis(self.rgb.astype("f"), 2, 0)
        warm = (
            ((red - green > 10.5) & (green - blue > 1.0) & (lum > 70) & (red > 1.18 * np.maximum(blue, 1)))
            | ((lab_a > 4.2) & (lab_b > 5.0) & (lum > 66))
        )
        near = (xweight > 0.010) & ((abs(yy - self.bound[None]) < 48) | (self.sdf < 9.0))
        skin = (warm & near) | ((light > 132) & (near | (probability < 0.72))) | (warm & (probability < 0.76))
        safe = (
            (self.sdf > 2.6)
            & (probability > 0.64)
            & ~skin
            & ((near_root < 0.25) | (observed_alpha > 0.85))
        )
        nearest = distance_transform_edt(
            ~safe, return_distances=False, return_indices=True
        )
        self.clean = self.rgb[nearest[0], nearest[1]]
        self.safe = safe
        self.removed = int(np.count_nonzero(binary & skin & near))
        self.y_brow = float(brow)


def make_grid(old, head, reference, project):
    """A fixed-azimuth scalp grid does not contain the stretched v5 opening quad."""
    nrow, nangle = 145, 320
    angles = np.linspace(-np.pi, np.pi, nangle + 1)
    frame = np.arange(97)
    old = old[:-1].reshape(97, 181, 3)
    cx, cz = 0.12, -87.0
    theta = np.arctan2(old[:, :, 0] - cx, old[:, :, 2] - cz)
    radius = np.hypot(old[:, :, 0] - cx, old[:, :, 2] - cz)
    ha = np.arctan2(head[:, 0] - cx, head[:, 2] - cz)
    hr = np.hypot(head[:, 0] - cx, head[:, 2] - cz)
    skin = cKDTree(np.c_[95 * np.cos(ha), 95 * np.sin(ha), head[:, 1]])
    radii = []
    heights = []
    coverage = []
    src_u = []
    for row in range(97):
        idx = np.argsort(theta[row])
        ar = theta[row, idx]
        rr = np.interp(angles, ar, radius[row, idx], period=TAU)
        y = np.interp(angles, ar, old[row, idx, 1], period=TAU)
        ix = np.searchsorted(ar, angles)
        prev = ar[(ix - 1) % len(ar)]
        nxt = ar[ix % len(ar)]
        width = (nxt - prev) % TAU
        missing = (width > np.radians(13)) & (row > 2)
        distance = np.minimum((angles - prev) % TAU, (nxt - angles) % TAU)
        in_gap = missing & (distance > 1e-6)
        if np.any(in_gap):
            phi = angles[in_gap]
            dist, ids = skin.query(
                np.c_[95 * np.cos(phi), 95 * np.sin(phi), y[in_gap]], k=10
            )
            weight = 1 / np.maximum(dist, 0.3) ** 2
            scalp = (hr[ids] * weight).sum(1) / weight.sum(1) + 1.7
            blend = smooth(0, np.radians(4), distance[in_gap])
            rr[in_gap] += blend * (scalp - rr[in_gap])
        # The signed arc distance only governs the unobserved wraparound part.
        if np.any(in_gap):
            phi = angles[in_gap]
            contour = [phi.min(), phi.max()]
            # The opening lies at the anterior meridian (theta=0).
            cov = np.maximum(contour[0] - angles, angles - contour[1]) * 89
        else:
            cov = np.full_like(angles, 60.0)
        # UV mean crosses only the original center seam; rear texels follow it continuously.
        idx_value = np.arange(181) / 180
        src_u.append(np.interp(angles, ar, idx_value[idx], period=TAU))
        radii.append(rr)
        heights.append(y)
        coverage.append(cov)
    radii = np.array(radii)[:, :-1]
    heights = np.asarray(heights)[:, :-1]
    coverage = np.asarray(coverage)[:, :-1]
    # Stronger curvature smoothing around the cap-to-side transition removes
    # the pre-existing ring from the donor prior before generating any polygons.
    r0 = gaussian_filter(radii, (1.25, 1.45), mode=("nearest", "wrap"))
    w = 1 - smooth(5, 18, abs(frame - 20.7))
    r0 += (gaussian_filter(radii, (4.2, 3.1), mode=("nearest", "wrap")) - r0) * w[
        :, None
    ]
    h0 = gaussian_filter(heights, (0.48, 1.03), mode=("nearest", "wrap"))

    def resample(a):
        p = np.linspace(0, len(a) - 1, nrow)
        i = np.minimum(p.astype(int), len(a) - 2)
        t = p - i
        out = a[i] * (1 - t[:, None]) + a[i + 1] * t[:, None]
        return np.c_[out, out[:, 0]]

    rr, yy, cov, legacy_u = map(resample, [r0, h0, coverage, np.array(src_u)[:, :-1]])
    v = np.linspace(0, 1, nrow)[:, None]
    a = angles[None, :]
    lateral = smooth(0.2, 0.82, np.abs(np.sin(a))) + 0.4 * (
        1 - smooth(-0.75, 0.0, np.cos(a))
    )
    advect = (
        a
        + 0.055 * np.sin(v * 8.2 + 1.4 * np.sin(2 * a))
        + 0.042 * np.sin(v * 5.4 - 4 * a)
    )
    ridges = (
        0.78 * np.sin(23 * advect + 1.7 * np.sin(4 * a))
        + 1.05 * np.sin(39 * advect + 1.3 * np.cos(3 * a))
        + 0.33 * np.sin(68 * advect - 1.4 * np.cos(9 * a))
    )
    rr += ridges * smooth(0.16, 0.52, v) * lateral
    tips = smooth(0.77, 1, v)
    yy += tips * (
        2.2 + 3.7 * np.sin(19 * a + 1.2 * np.cos(7 * a)) + 2.6 * np.sin(36 * a - 1.8)
    )
    xyz = np.stack([cx + rr * np.sin(a), yy, cz + rr * np.cos(a)], axis=-1)
    px, _ = project(xyz.reshape(-1, 3))
    px = px.reshape(*xyz.shape[:2], 2)
    observed = sample_image(reference.sdf, px) * 0.40
    face = smooth(-0.05, 0.42, np.cos(a))
    # A backing strand must not bridge from one side to the other behind the
    # neck when the projected observation belongs to a different depth.
    visible = np.minimum(observed + 1.6, cov + 11)
    signed = face * visible + (1 - face) * np.minimum(cov + 1.5, 35)
    signed[0, :] = 12
    return xyz, signed, legacy_u


def grid_sample(grid, u, v):
    u = np.asarray(u)
    v = np.asarray(v)
    u, v = np.broadcast_arrays(u, v)
    x = (u % 1) * (grid.shape[1] - 1)
    y = np.clip(v, 0, 1) * (grid.shape[0] - 1)
    j = np.minimum(x.astype(int), grid.shape[1] - 2)
    i = np.minimum(y.astype(int), grid.shape[0] - 2)
    dx = x - j
    dy = y - i
    if grid.ndim == 3:
        dx = dx[..., None]
        dy = dy[..., None]
    return (grid[i, j] * (1 - dx) + grid[i, j + 1] * dx) * (1 - dy) + (
        grid[i + 1, j] * (1 - dx) + grid[i + 1, j + 1] * dx
    ) * dy


def clip_shell(xyz, signed):
    rows, cols = signed.shape
    v, u = np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, cols), indexing="ij")
    uv = np.stack([u, v], axis=2)
    pos = xyz.reshape(-1, 3).tolist()
    tex = uv.reshape(-1, 2).tolist()
    values = signed.ravel()
    faces = []
    edges = {}

    # Original winding follows height decreasing from crown to tips.
    def intersection(i, j):
        key = (min(i, j), max(i, j))
        if key not in edges:
            w = values[i] / (values[i] - values[j])
            p = np.asarray(pos[i])
            q = np.asarray(pos[j])
            a = np.asarray(tex[i])
            b = np.asarray(tex[j])
            edges[key] = len(pos)
            pos.append((p + w * (q - p)).tolist())
            tex.append((a + w * (b - a)).tolist())
        return edges[key]

    def add_triangle(ids):
        flags = values[list(ids)] >= 0
        if flags.all():
            faces.append(ids)
            return
        if not flags.any():
            return
        poly = []
        for k, i in enumerate(ids):
            j = ids[(k + 1) % 3]
            if flags[k]:
                poly.append(i)
            if flags[k] != flags[(k + 1) % 3]:
                poly.append(intersection(i, j))
        for k in range(1, len(poly) - 1):
            faces.append([poly[0], poly[k], poly[k + 1]])

    for y in range(rows - 1):
        for x in range(cols - 1):
            i = y * cols + x
            add_triangle([i, i + cols, i + 1])
            add_triangle([i + 1, i + cols, i + cols + 1])
    # Close only the crown. The hairline itself has a separate collection of
    # fine growing hairs; a solid vertical wall here creates a wig seam.
    crown = np.array(pos[:cols])
    top = len(pos)
    pos.append((crown.mean(0) + [0, 0.8, 0]).tolist())
    tex.append([0.5, 0])
    faces.extend([[top, j, j + 1] for j in range(cols - 1)])
    faces = np.array(faces)
    used, inv = np.unique(faces.ravel(), return_inverse=True)
    return (
        np.asarray(pos)[used],
        inv.reshape(-1, 3),
        np.asarray(tex)[used],
        np.asarray([tex[j] for j in edges.values()]),
    )


def make_atlas(xyz, legacy_u, reference, project, old):
    w, h = 1792, 1024
    v, u = np.meshgrid(
        (np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij"
    )
    a = TAU * (u - 0.5)
    mat = old.doc["materials"][0]
    mt = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    ix = old.doc["textures"][mt]["source"]
    im = np.asarray(
        Image.open(io.BytesIO(prior.image_bytes(old, old.doc["images"][ix]))).convert(
            "RGB"
        )
    )
    fallback = sample_image(
        im,
        np.stack(
            [grid_sample(legacy_u, u, v) * (im.shape[1] - 1), v * (im.shape[0] - 1)],
            axis=-1,
        ),
    ).astype("f")
    p = grid_sample(xyz, u, v)
    xy = project(p.reshape(-1, 3))[0].reshape(h, w, 2)
    hair = sample_image(reference.clean, xy).astype("f")
    front = smooth(-0.18, 0.53, np.cos(a))
    blend = front[..., None]
    rgb = hair * blend + fallback * (1 - blend)
    # Behind the photographed ear the old directional texture is broad. Fine
    # strands share a curved guide field; scales vary by region, as do the widths.
    advect = (
        a
        + 0.055 * np.sin(v * 8.2 + 1.4 * np.sin(2 * a))
        + 0.042 * np.sin(v * 5.4 - 4 * a)
    )
    rng = np.random.default_rng(7006)
    noise = rng.normal(0, 1, 4096)
    phase = (
        advect / TAU + 0.014 * np.sin(3 * a + 5 * v) + 0.0035 * np.sin(10 * v + 9 * a)
    ) % 1
    fibers = np.interp(phase, np.arange(4096) / 4096, noise, period=1)
    lobe = np.sin(23 * advect + 1.7 * np.sin(4 * a)) + 0.5 * np.sin(
        39 * advect + 1.3 * np.cos(3 * a)
    )
    variation = (2.15 * fibers + 3.25 * lobe) * (1 - 0.87 * front)
    rgb = np.clip(0.94 * rgb + variation[..., None], [4, 3, 4], [167, 152, 161]).astype(
        "u1"
    )
    # The tangent-space normal texture tracks the observed brightness ridges in
    # front and our modeled fiber field behind. Keep large lighting out of it.
    lumin = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    ht = (lumin - gaussian_filter(lumin, (1.8, 2.0))) * 0.004 + fibers * (
        1 - front
    ) * 0.017
    ny, nx = np.gradient(ht)
    n = unit(
        np.stack(
            [-np.clip(nx, -0.18, 0.18), np.clip(ny, -0.15, 0.15), np.ones_like(nx)],
            axis=-1,
        )
    )
    root_density = sample_image(reference.alpha, xy)
    # Modulate root fringe density with fine fiber wisps & darken root-adjacent pigment slightly to prevent halo
    wisp_feather = smooth(-0.12, 0.92, root_density + 0.085 * np.clip(fibers, -1.4, 1.4) * (1 - root_density))
    edge_density = (1 - front) + front * wisp_feather
    root_shade = 1.0 - 0.14 * front * (1.0 - smooth(0.35, 0.92, root_density))
    rgb = np.clip(rgb.astype("f") * root_shade[..., None], 3, 168).astype("u1")
    tip_at = (
        0.985
        + 0.010 * np.sin(39 * advect)
        + 0.009 * np.sin(66 * advect + 1.2)
        + 0.0045 * np.clip(fibers, -1.5, 1.5)
    )
    density = edge_density * smooth(-0.008, 0.020, tip_at - v)
    return np.dstack(
        [rgb, np.rint(255 * np.clip(density, 0, 1)).astype("u1")]
    ), np.rint((n * 0.5 + 0.5) * 255).astype("u1")


def blank():
    model = object.__new__(Gltf)
    model.data = bytearray()
    model.dirty = set()
    model.doc = {
        "asset": {"version": "2.0", "generator": "Local fitted coiffure v6"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "images": [],
        "textures": [],
        "bufferViews": [],
        "accessors": [],
        "buffers": [{}],
        "extensionsUsed": ["KHR_materials_specular"],
    }
    return model


def texture(model, name, array):
    image = io.BytesIO()
    Image.fromarray(array).save(image, format="PNG")
    return model.texture(name, image.getvalue())


def mesh(model, name, points, faces, uv, mat, color=None, transparent=None):
    points = np.asarray(points)
    faces = np.asarray(faces, int)
    uv = np.asarray(uv)
    n = normals(points, faces)
    attrs = {
        "POSITION": model.add(points, target=34962, limits=True),
        "NORMAL": model.add(n, target=34962),
        "TEXCOORD_0": model.add(uv, target=34962),
    }
    if color is not None:
        attrs["COLOR_0"] = model.add(color, target=34962)
    i = len(model.doc["meshes"])
    groups = (
        [(mat, faces)]
        if transparent is None
        else [(mat, faces[~transparent]), (2, faces[transparent])]
    )
    primitives = [
        {
            "attributes": attrs,
            "indices": model.add(
                group.ravel(), 5123 if len(points) <= 65535 else 5125, 34963
            ),
            "material": material,
        }
        for material, group in groups
    ]
    model.doc["meshes"].append({"name": name, "primitives": primitives})
    model.doc["nodes"].append({"name": name, "mesh": i})
    model.doc["scenes"][0]["nodes"].append(i)
    return {"vertices": len(points), "triangles": len(faces)}


class Strands:
    def __init__(self):
        self.points = []
        self.uv = []
        self.triangles = []
        self.colors = []
        self.curves = 0

    def add(self, center, surface_normal, radius, uv, tint, thickness=0.28, sides=4):
        # A lenticular cross-section carries a highlight and a thickness visible
        # when a lock turns edge-on; a flat camera-facing rectangle cannot do so.
        tan = unit(np.gradient(center, axis=0))
        wide = unit(np.cross(tan, surface_normal))
        n = unit(np.cross(wide, tan))
        phi = np.arange(sides) * TAU / sides
        verts = (
            center[:, None]
            + wide[:, None] * (radius[:, None, None] * np.cos(phi)[None, :, None])
            + n[:, None]
            * (radius[:, None, None] * thickness * np.sin(phi)[None, :, None])
        )
        start = len(self.points)
        self.points.extend(verts.reshape(-1, 3))
        self.uv.extend(
            np.broadcast_to(uv[:, None], (*verts.shape[:2], 2)).reshape(-1, 2)
        )
        self.colors.extend(np.broadcast_to(np.asarray(tint), (len(center) * sides, 3)))
        for t in range(len(center) - 1):
            for j in range(sides):
                a = start + t * sides + j
                b = start + t * sides + (j + 1) % sides
                self.triangles.extend([[a, a + sides, b], [b, a + sides, b + sides]])
        self.curves += 1


def groom(xyz, signed, boundary_uv, surface, rng):
    n = unit(np.cross(np.gradient(xyz, axis=0), np.gradient(xyz, axis=1)))
    root = Strands()
    locks = Strands()
    fly = Strands()

    def at(uv):
        return grid_sample(xyz, uv[:, 0], uv[:, 1]), unit(
            grid_sample(n, uv[:, 0], uv[:, 1])
        )

    # Start outward from hairline & temple samples with fine cross-rim variation.
    # Include temple framing (|u - 0.5| up to 0.285, v up to 0.62) for soft cheekbone transition.
    root_uv = boundary_uv[
        (abs(boundary_uv[:, 0] - 0.5) < 0.285)
        & (boundary_uv[:, 1] > 0.05)
        & (boundary_uv[:, 1] < 0.62)
    ]
    for k in range(330):
        u, v = root_uv[rng.integers(len(root_uv))]
        t = np.linspace(0, 1, 12)
        sign = 1 if u > 0.5 else -1
        is_temple = (abs(u - 0.5) > 0.145) or (v > 0.28)
        # First anchor behind the *visible* edge so fine wisps emerge from dense hair.
        h = 0.002
        metric = np.array([620.0, 300.0])
        gradient = (
            np.array(
                [
                    (grid_sample(signed, u + h, v) - grid_sample(signed, u - h, v))
                    / (2 * h),
                    (grid_sample(signed, u, v + h) - grid_sample(signed, u, v - h))
                    / (2 * h),
                ]
            )
            / metric
        )
        if np.linalg.norm(gradient) < 0.14:
            continue
        inside = unit(gradient)
        tangent = np.array([-inside[1], inside[0]])
        if tangent[0] * sign < 0:
            tangent = -tangent
        if is_temple and tangent[1] < 0:
            tangent = -tangent
        anchor = np.array([u, v]) + inside / metric * rng.uniform(3.2, 5.2)
        length = rng.uniform(4.2, 9.6) if is_temple else rng.uniform(2.6, 6.8)
        outward = rng.uniform(1.4, 4.1) if is_temple else rng.uniform(1.1, 3.4)
        movement = (
            t[:, None] * tangent * (length / metric)
            - inside / metric * (outward * t + 0.45 * np.sin(np.pi * t))[:, None]
        )
        uv = anchor + movement
        p, nn = at(uv)
        radius = rng.uniform(0.035, 0.082) * (1 - t) ** 0.72 + 0.0025
        # Use the wearer's physical forehead/temple as the guide surface for tapered baby hairs.
        q, qn, dist = surface.query(p)
        follow = (
            np.clip(t * 1.75, 0, 1) * smooth(-0.8, 5.5, dist) * (1 - smooth(9, 22, dist))
        )
        p += (q + qn * (0.24 + 0.34 * np.sin(t * np.pi))[:, None] - p) * follow[:, None]
        p += nn * (0.08 + 0.20 * np.sin(t * np.pi))[:, None]
        # Guarantee zero skin intersection along every root/temple wisp
        q2, qn2, dist2 = surface.query(p)
        p += qn2 * np.maximum(0.20 - dist2, 0.0)[:, None]
        shade = rng.uniform(0.70, 1.22)
        root.add(p, nn, radius, uv, [shade] * 3, 0.62, 4)
    for k in range(690):
        major = k < 180
        side = rng.choice([-1, 1])
        theta = side * rng.uniform(0.64, 2.93)
        u = 0.5 + theta / TAU
        end = rng.uniform(0.85, 1.045) if k % 3 else rng.uniform(0.43, 0.89)
        begin = max(0.07, end - rng.uniform(0.23, 0.68))
        t = np.linspace(0, 1, 22 if major else 16)
        vs = begin + (end - begin) * t
        phase = rng.normal(0, 0.27) + 0.8 * np.cos(theta)
        flow = 0.015 * np.sin(1.8 * np.pi * vs + phase) + 0.006 * np.sin(
            4 * np.pi * vs + 2 * theta
        )
        us = u + flow - flow[0] + rng.uniform(-0.010, 0.010) * t
        uv = np.c_[us, np.minimum(vs, 1)]
        p, nn = at(uv)
        valid = grid_sample(signed, us, vs)
        idx = np.flatnonzero(valid > 1.0)
        if len(idx) < 8:
            continue
        # End at the observed side opening unless the guide already reaches tips.
        start = idx[0]
        stop = idx[-1] + 1
        cuts = np.where(valid[start:stop] < -0.6)[0]
        if len(cuts):
            stop = start + cuts[0]
        if stop - start < 7:
            continue
        p = p[start:stop]
        nn = nn[start:stop]
        uv = uv[start:stop]
        vs = vs[start:stop]
        t = np.linspace(0, 1, len(p))
        p[:, 1] -= np.maximum(vs - 1, 0) * 270
        stand = rng.uniform(0.55, 2.8) if major else rng.uniform(0.45, 3.4)
        p += (
            nn * (0.2 + stand * np.sin(t * np.pi * 0.82) ** 1.2 + 0.65 * t * t)[:, None]
        )
        width = rng.uniform(0.48, 1.65) if major else rng.uniform(0.055, 0.145)
        radius = (
            width
            * (0.24 + 0.96 * np.sin(np.pi * (t * 0.82 + 0.03)) ** 0.64)
            * (1 - t * 0.97) ** 0.63
            + 0.012
        )
        # Ensure lock/flyaway cross-sections clear the fitted scalp & cheekbones cleanly
        _, qn_s, dist_s = surface.query(p)
        min_clear = radius * (0.42 if major else 0.85) + 0.18
        p += qn_s * np.maximum(min_clear - dist_s, 0.0)[:, None]
        tint = rng.uniform(0.68, 1.31)
        (locks if major else fly).add(
            p, nn, radius, uv, [tint] * 3, 0.37 if major else 0.82, 6 if major else 3
        )
    return root, locks, fly


def root_contact(xyz, signed, head, faces, ref, project, camera):
    # A frontmost depth buffer lets the thin hair root approach the actual
    # fitted forehead along the calibrated camera rays. The reference silhouette
    # is unchanged while the unrealistic floating contact shadow is reduced.
    shape = (ref.rgb.shape[0] // 2, ref.rgb.shape[1] // 2)
    depth = np.full(shape, np.inf)
    labels = np.zeros(shape, "u1")
    color = np.zeros((*shape, 3), "u1")
    dummy = np.ones((1, 1, 4), "u1") * 255
    pixels, z = project(head)
    prior.raster(
        pixels * 0.5,
        z,
        faces,
        np.zeros((len(head), 2)),
        dummy,
        1,
        depth,
        labels,
        color,
        np.ones(len(head)),
    )
    px, zd = project(xyz.reshape(-1, 3))
    idx = np.rint(px * 0.5).astype(int)
    idx[:, 0] = np.clip(idx[:, 0], 0, shape[1] - 1)
    idx[:, 1] = np.clip(idx[:, 1], 0, shape[0] - 1)
    camera_gap = (depth[idx[:, 1], idx[:, 0]] - zd).reshape(signed.shape)
    finite = np.isfinite(camera_gap)
    gap = np.where(finite, camera_gap, 0)
    theta = np.linspace(-np.pi, np.pi, xyz.shape[1])[None, :]
    weight = (
        (1 - smooth(2, 15, np.maximum(signed, 0)))
        * smooth(-4, -1, signed)
        * smooth(0.15, 0.62, np.cos(theta))
        * smooth(-5, 37, xyz[:, :, 1])
        * (1 - smooth(28, 54, gap))
        * finite
    )
    correction = weight * np.clip(gap - 1.25, 0, 23)
    correction = gaussian_filter(correction, (1.0, 0.85), mode=("nearest", "wrap"))
    direction = (xyz - camera) / zd.reshape(signed.shape)[:, :, None]
    xyz += direction * correction[:, :, None]
    return {
        "maximumCameraDepthCorrectionMm": float(correction.max()),
        "samplesOver1mm": int((correction > 1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--head-glb",
        type=Path,
        default=RUNTIME / "identity-fitted-head.glb",
        help="Fitted head GLB to conform hair to",
    )
    parser.add_argument(
        "--fit-json",
        type=Path,
        default=None,
        help="Fit metadata JSON (defaults to identity-fit.json beside --head-glb)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT,
        help="Output directory or explicit .glb path (e.g. runtime/v8 or runtime/v8/identity-hair.glb)",
    )
    parser.add_argument(
        "--proof",
        type=Path,
        default=None,
        help="Optional QA diagnostic directory",
    )
    args = parser.parse_args()

    if args.out.suffix.lower() == ".glb":
        out = args.out
        out_dir = out.parent
    else:
        out_dir = args.out
        out = out_dir / "identity-hair.glb"

    fit_file = args.fit_json if args.fit_json is not None else (args.head_glb.parent / "identity-fit.json")
    proof_dir = (
        args.proof
        if args.proof is not None
        else (ROOT / "evidence/identity-oral-v8/hair" if out_dir.name == "v8" else PROOF)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    proof_dir.mkdir(parents=True, exist_ok=True)

    base = RUNTIME / "identity-hair.glb"
    head_file = args.head_glb
    if digest(base) != FROZEN:
        raise ValueError("Expected the frozen v5 hair as the styling prior")
    old = Gltf(base)
    h = Gltf(head_file)
    ref = Reference()
    fit = json.loads(fit_file.read_text("utf8"))
    project, _, camera = prior.photo_camera(fit)
    m, prs = prior.scanfit.nodes_world(h.doc)["Head"]
    pr = prs[0]
    attr = pr["attributes"]
    H = prior.scanfit.transform(h.array(attr["POSITION"]), m)
    hn = unit(h.array(attr["NORMAL"]) @ np.linalg.inv(m[:3, :3]))
    hf = h.array(pr["indices"]).reshape(-1, 3)
    surface = prior.SkinSurface(H, hf, hn)
    outer = old.doc["meshes"][0]["primitives"][0]
    coarse = old.array(outer["attributes"]["POSITION"])
    xyz, signed, leguv = make_grid(coarse, H, ref, project)
    contact = root_contact(xyz, signed, H, hf, ref, project, camera)
    # Full cranial & hairline non-intersection solve across the scalp grid before clipping,
    # eliminating scalp intersections on updated 3D craniofacial shapes (e.g. v8).
    cranial = (signed > -2.5) & (xyz[:, :, 1] > -62.0)
    for _ in range(3):
        pts_c = xyz[cranial]
        _, normal_c, dist_c = surface.query(pts_c)
        target_clear = np.where(signed[cranial] < 9.0, 0.76, 0.92)
        delta_c = np.maximum(target_clear - dist_c, 0.0)
        push = np.zeros_like(xyz)
        push[cranial] = normal_c * delta_c[:, None]
        push = 0.65 * push + 0.35 * gaussian_filter(push, (0.75, 0.75, 0.0), mode=("nearest", "wrap", "nearest"))
        xyz += push
    p, f, uv, edge_uv = clip_shell(xyz, signed)
    # Final post-clip vertex clearance pass so clipped edge midpoints also have zero scalp penetration
    for _ in range(2):
        _, n_clip, sd_clip = surface.query(p)
        need = (sd_clip < 0.32) & (sd_clip > -35.0)
        if not np.any(need):
            break
        p[need] += n_clip[need] * (0.35 - sd_clip[need])[:, None]
    rgb, norm = make_atlas(xyz, leguv, ref, project, old)
    model = blank()
    tex = texture(model, "Hair · sanitized reference and modeled posterior", rgb)
    nt = texture(model, "Hair · local directional ridge normal", norm)
    model.doc["materials"] = [
        {
            "name": "Hair · photographed dark bob",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.90, 0.88, 0.90, 1],
                "baseColorTexture": {"index": tex},
                "metallicFactor": 0,
                "roughnessFactor": 0.68,
            },
            "normalTexture": {"index": nt, "scale": 0.65},
            "extensions": {"KHR_materials_specular": {"specularFactor": 0.14}},
        },
        {
            "name": "Hair · growing hairline and flyaways",
            "extras": {"castShadow": False},
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.018, 0.011, 0.012, 1],
                "metallicFactor": 0,
                "roughnessFactor": 0.64,
            },
            "extensions": {"KHR_materials_specular": {"specularFactor": 0.14}},
        },
    ]
    model.doc["materials"].append(
        {
            **model.doc["materials"][0],
            "name": "Hair · softly varying root and tip coverage",
            "alphaMode": "BLEND",
            "extras": {"castShadow": False},
        }
    )
    px, _ = project(p)
    distance = sample_image(ref.sdf, px)
    border = (distance < 26) & (np.cos((uv[:, 0] - 0.5) * TAU) > -0.25)
    fringe = np.any((border | (uv[:, 1] > 0.938))[f], axis=1)
    layers = {
        "V6_Coiffure": mesh(model, "V6_Coiffure", p, f, uv, 0, transparent=fringe)
    }
    # Build dedicated tapered cross-section meshes rather than dark flat rim strips.
    for name, g, mi in zip(
        ["V6_Hairline", "V6_TaperedLocks", "V6_Flyaways"],
        groom(xyz, signed, edge_uv, surface, np.random.default_rng(30681)),
        [1, 0, 1],
    ):
        pts_g = np.asarray(g.points, dtype=float)
        _, n_g, sd_g = surface.query(pts_g)
        bad_g = (sd_g < 0.08) & (sd_g > -25.0)
        if np.any(bad_g):
            pts_g[bad_g] += n_g[bad_g] * (0.12 - sd_g[bad_g])[:, None]
        layers[name] = mesh(
            model, name, pts_g, g.triangles, g.uv, mi, np.clip(g.colors, 0, 1)
        )
        layers[name]["individualGuides"] = g.curves
    temp = out.with_suffix(".writing.glb")
    model.write(temp)
    temp.replace(out)
    print("Saved", str(out), digest(out), out.stat().st_size, flush=True)
    # Save the observed forehead foreground mask as an independently checkable QA overlay.
    image = ref.rgb.copy()
    outline, _ = cv2.findContours(
        (ref.sdf > 0).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(image, outline, -1, (69, 215, 219), 1)
    Image.fromarray(image).crop((485, 65, 1050, 286)).save(
        proof_dir / "reference-hairline.png"
    )
    final = Gltf(out)
    all_sd = []
    for layer in final.doc["meshes"]:
        for primitive in layer["primitives"]:
            v = final.array(primitive["attributes"]["POSITION"])
            faces = final.array(primitive["indices"]).ravel()
            assert np.isfinite(v).all() and faces.max() < len(v)
        v_layer = final.array(layer["primitives"][0]["attributes"]["POSITION"])
        _, _, sd_layer = surface.query(v_layer)
        all_sd.append(sd_layer)
    _, _, sd = surface.query(p)
    combined_sd = np.concatenate(all_sd)
    meta = {
        "asset": out.name,
        "sha256": digest(out),
        "bytes": out.stat().st_size,
        "headGLB": str(head_file),
        "headSHA256": digest(head_file),
        "fitJSON": str(fit_file),
        "sourceHairV5SHA256": digest(base),
        "referenceSHA256": digest(ROOT / "reference/model.png"),
        "units": "millimeters, +Y up and +Z front",
        "layers": layers,
        "sourceForeheadSkinColorSamplesRejected": ref.removed,
        "rootContact": contact,
        "translucentFringeTriangles": int(fringe.sum()),
        "rendererContract": "Use material extras.castShadow=false for the optical BLEND fringe and subpixel flyaways. The opaque coiffure and tapered locks cast ordinary shadows. Three.js GLTFLoader exposes extras as material.userData.",
        "geometry": "A fixed azimuth grid fits the v5 bob envelope, with angular and vertical curvature regularization, temple framing wisps, and full cranial non-intersection clearance. Iso-contour triangle clipping follows the refined portrait matte.",
        "appearance": "Frontal color samples from a LAB+RGB skin-rejected cleaned hair lookup with feathered root density and subtle root shading. The posterior texture and curls are modeled.",
        "scalpSignedMm": {
            **prior.stat(sd),
            "belowMinus1mm": int((sd < -1).sum()),
            "belowZeroMm": int((sd < 0).sum()),
            "allLayersBelowMinus1mm": int((combined_sd < -1).sum()),
            "allLayersBelowZeroMm": int((combined_sd < 0).sum()),
        },
        "limits": [
            "Static rest hairstyle. No lateral or posterior photograph of this person or captured strand dynamics.",
            "Global proportions are constrained by the fitted capture; numerical clearance is not a perceptual score.",
        ],
    }
    (out_dir / (out.stem + ".json")).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps({"layers": meta["layers"], "scalpSignedMm": meta["scalpSignedMm"]}), flush=True)


if __name__ == "__main__":
    main()
