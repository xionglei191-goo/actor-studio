"""Fit the three active production hair layers to the private scanned head, on CPU."""

import argparse
import hashlib
import importlib.util
import io
import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from build_detailed_actor import Gltf, normals, references
from numba import njit
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "assets/private/ten24-head/runtime"
LAYERS = ["DH_Coiffure", "DH_HairInnerMargins", "DH_TempleFilaments"]
spec = importlib.util.spec_from_file_location(
    "scanfit", Path(__file__).with_name("fit-scanned-head.py")
)
scanfit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanfit)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def vecunit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def smooth(lo, hi, x):
    a = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return a * a * (3 - 2 * a)


def stat(a):
    a = np.asarray(a)
    return {
        q: float(np.percentile(a, n))
        for q, n in [("min", 0), ("p05", 5), ("median", 50), ("p95", 95), ("max", 100)]
    }


def image_bytes(glb, image):
    v = glb.doc["bufferViews"][image["bufferView"]]
    a = v.get("byteOffset", 0)
    return bytes(glb.data[a : a + v["byteLength"]])


def photo_camera(fit):
    cam = fit["camera"]
    r = np.array(cam["rotationCanonicalToCameraCV"])
    t = np.array(cam["translationCameraCV_mm"])
    f = cam["focalPxAssumed"]
    c = np.array(cam["principalPointPx"])
    o = -r.T @ t

    def project(p):
        v = p @ r.T + t
        return c + f * v[:, :2] / v[:, 2, None], v[:, 2]

    def at_z(px, z):
        ray = np.column_stack(((px - c) / f, np.ones(len(px)))) @ r
        return o + ray * ((z - o[2]) / ray[:, 2])[:, None]

    return project, at_z, o


def layers(glb):
    nodes = scanfit.nodes_world(glb.doc)
    active = []
    observed = []
    for name, (mat, prims) in nodes.items():
        for pr in prims:
            m = glb.doc["materials"][pr.get("material", 0)].get("name", "")
            if m.startswith("Hair"):
                observed.append(name)
                a = pr["attributes"]
                p = glb.array(a["POSITION"]).astype(float)
                if (
                    glb.doc["nodes"][
                        next(
                            i
                            for i, x in enumerate(glb.doc["nodes"])
                            if x.get("name") == name
                        )
                    ].get("skin")
                    is not None
                ):
                    weights = glb.array(a["WEIGHTS_0"])
                    joints = glb.array(a["JOINTS_0"])
                    if (
                        not np.allclose(weights[:, 0], 1, atol=1e-5)
                        or np.unique(joints[:, 0]).size != 1
                    ):
                        raise ValueError(
                            "Source hair now needs an evaluated multi-joint rest-pose bake"
                        )
                active.append(
                    (
                        name,
                        {
                            "original": p,
                            "verts": scanfit.transform(p, mat),
                            "faces": glb.array(pr["indices"]).reshape(-1, 3),
                            "uv": glb.array(a["TEXCOORD_0"]),
                            "sourcePrimitive": pr,
                            "material": pr["material"],
                        },
                    )
                )
    if set(observed) != set(LAYERS) or len(observed) != len(LAYERS):
        raise ValueError("Formal actor hair-layer inventory changed")
    return dict(active)


def frame_from_eyes(a, b):
    x = vecunit(b - a)
    up = np.array([0.0, 1.0, 0.0])
    z = vecunit(np.cross(x, up))
    y = vecunit(np.cross(z, x))
    return np.column_stack((x, y, z))


def relax_frontal_transition(grid, head, project, unproject):
    """Rebuild the tight cap-to-temple transition in physical angular coordinates.

    At the first open ring, the source's two seam vertices move several
    centimeters sideways in one row. Filtering in its UV indices would mix
    unrelated sides of the opening. Sample circumferential radii on a common
    angular grid; outside the hairline the forehead defines the continuation.
    Keep original portrait rays over most of the visible frontal section.
    """
    rows = len(grid)
    gaps = np.linalg.norm(grid[:, 0] - grid[:, -1], axis=1)
    upper = np.diff(gaps[: rows // 2])
    opening = int(np.argmax(upper))
    if upper[opening] < 8.0:
        return {"applied": False}
    circle = 2 * np.pi
    angles = np.arange(360) * circle / 360
    row_y = grid[:, :, 1].mean(axis=1)
    x0 = np.median((grid[opening, :, 0].max() + grid[opening, :, 0].min()) / 2)
    z0 = np.median(
        (
            grid[opening - 8 : opening + 8, :, 2].max(axis=1)
            + grid[opening - 8 : opening + 8, :, 2].min(axis=1)
        )
        / 2
    )

    def polar(points):
        dx, dz = points[..., 0] - x0, points[..., 2] - z0
        return np.arctan2(dx, dz) % circle, np.hypot(dx, dz)

    phi, raw_radius = polar(grid)
    skin = head[(head[:, 1] > row_y[opening] - 65) & (head[:, 1] < row_y[opening] + 65)]
    skin_theta, skin_r = polar(skin)
    support = cKDTree(
        np.c_[95 * np.cos(skin_theta), 95 * np.sin(skin_theta), skin[:, 1]]
    )
    field = np.empty((rows, len(angles)))
    for row in range(rows):
        order = np.argsort(phi[row])
        a = phi[row, order]
        field[row] = np.interp(angles, a, raw_radius[row, order], period=circle)
        if abs(row - opening) > 20:
            continue
        lookup = np.searchsorted(a, angles)
        prev = a[(lookup - 1) % len(a)]
        nex = a[lookup % len(a)]
        width = (nex - prev) % circle
        inside = width > np.deg2rad(7)
        if not np.any(inside):
            continue
        aa = angles[inside]
        samples = np.c_[95 * np.cos(aa), 95 * np.sin(aa), np.full(len(aa), row_y[row])]
        dist, ind = support.query(samples, k=12)
        w = 1 / np.maximum(dist, 0.3) ** 2
        forehead = np.sum(w * skin_r[ind], axis=1) / w.sum(1) + 1.5
        edge = np.minimum((aa - prev[inside]) % circle, (nex[inside] - aa) % circle)
        mix = smooth(0, np.deg2rad(4), edge)
        field[row, inside] = (1 - mix) * field[row, inside] + mix * forehead
    regular = gaussian_filter(field, sigma=(3.2, 1.7), mode=("nearest", "wrap"))
    source = grid.copy()
    xy, _ = project(source.reshape(-1, 3))
    xy = xy.reshape(*grid.shape[:2], 2)
    for row in range(max(0, opening - 14), min(rows, opening + 15)):
        amount = 1 - smooth(5, 14, abs(row - opening - 0.5))
        angle = phi[row]
        direction = np.stack([np.sin(angle), np.cos(angle)], axis=1)
        desired = np.interp(angle, angles, regular[row], period=circle)
        offset = amount * (desired - raw_radius[row])
        # Around the silhouette the camera ray is tangent to the cylinder, so
        # a radial adjustment remains well conditioned. Toward the face solve
        # the new depth at the original image x and keep the exact camera ray.
        radial = source[row].copy()
        radial[:, 0] += offset * direction[:, 0]
        radial[:, 2] += offset * direction[:, 1]
        rr = raw_radius[row] + offset
        along = source[row, :, 0] - x0
        z_at_x = z0 + np.sign(direction[:, 1]) * np.sqrt(
            np.maximum(rr * rr - along * along, 0)
        )
        ray = unproject(xy[row], z_at_x)
        lock = smooth(0.32, 0.68, np.abs(direction[:, 1]))[:, None]
        grid[row] = (1 - lock) * radial + lock * ray
    return {
        "applied": True,
        "openingBetweenRows": [opening, opening + 1],
        "originalOpeningJumpMm": float(upper[opening]),
        "openingCorrectionMm": stat(
            np.linalg.norm(
                grid[opening - 2 : opening + 4] - source[opening - 2 : opening + 4],
                axis=2,
            )
        ),
    }


class SkinSurface:
    """Closest actual triangle with its interpolated, consistently outward skin normal."""

    def __init__(self, positions, faces, normals_):
        self.p = positions
        self.faces = faces
        self.n = normals_
        self.tree = cKDTree(positions[faces].mean(1))

    def query(self, points):
        result = np.empty_like(points)
        norm = np.empty_like(points)
        sd = np.empty(len(points))
        for a in range(0, len(points), 1500):
            src = points[a : a + 1500]
            _, ids = self.tree.query(src, k=12)
            fi = self.faces[ids]
            tri = self.p[fi]
            A, B, C = np.moveaxis(tri, 2, 0)
            q = src[:, None, :]
            ab = B - A
            ac = C - A
            aq = q - A
            aa = (ab * ab).sum(2)
            bb = (ab * ac).sum(2)
            cc = (ac * ac).sum(2)
            d = (aq * ab).sum(2)
            e = (aq * ac).sum(2)
            den = aa * cc - bb**2
            den = np.where(abs(den) > 1e-12, den, 1e-12)
            u = (cc * d - bb * e) / den
            v = (aa * e - bb * d) / den
            inside = (u >= 0) & (v >= 0) & (u + v <= 1)
            bary = np.stack([1 - u - v, u, v], axis=2)
            closest = np.einsum("bki,bkij->bkj", bary, tri)
            best = np.where(inside, np.sum((q - closest) ** 2, axis=2), np.inf)
            for i, j in [(0, 1), (1, 2), (2, 0)]:
                begin = tri[:, :, i]
                delta = tri[:, :, j] - begin
                t = np.clip(
                    np.sum((q - begin) * delta, axis=2)
                    / np.maximum(np.sum(delta * delta, axis=2), 1e-12),
                    0,
                    1,
                )
                p = begin + t[:, :, None] * delta
                err = np.sum((p - q) ** 2, axis=2)
                use = err < best
                best[use] = err[use]
                closest[use] = p[use]
                rr, ss = np.where(use)
                bary[rr, ss] = 0
                bary[rr, ss, i] = 1 - t[rr, ss]
                bary[rr, ss, j] = t[rr, ss]
            jj = np.argmin(best, axis=1)
            ii = np.arange(len(src))
            c = closest[ii, jj]
            n = vecunit(np.einsum("bi,bij->bj", bary[ii, jj], self.n[fi[ii, jj]]))
            diff = src - c
            sign = np.where((diff * n).sum(1) >= 0, 1.0, -1.0)
            result[a : a + len(src)] = c
            norm[a : a + len(src)] = n
            sd[a : a + len(src)] = sign * np.linalg.norm(diff, axis=1)
        return result, norm, sd


def material_subset(source):
    """Remap only the resource indices reached by the selected hair materials."""
    doc = {
        "asset": {"version": "2.0", "generator": "Local hair alignment"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "textures": [],
        "images": [],
        "samplers": [],
        "bufferViews": [],
        "accessors": [],
        "buffers": [{}],
    }
    model = object.__new__(Gltf)
    model.doc = doc
    model.data = bytearray()
    model.dirty = set()
    ids = {}
    texmap = {}
    samplers = {}
    images = {}
    provenance = []

    def map_texture(i):
        if i in texmap:
            return texmap[i]
        tex = deepcopy(source.doc["textures"][i])
        img = tex["source"]
        samp = tex.get("sampler")
        if img not in images:
            record = deepcopy(source.doc["images"][img])
            raw = image_bytes(source, record)
            record["bufferView"] = model.view(raw)
            images[img] = len(doc["images"])
            doc["images"].append(record)
            im = Image.open(io.BytesIO(raw))
            provenance.append(
                {
                    "name": record.get("name"),
                    "bytes": len(raw),
                    "sha256": sha(raw),
                    "dimensions": list(im.size),
                    "mode": im.mode,
                }
            )
        tex["source"] = images[img]
        if samp is not None:
            if samp not in samplers:
                samplers[samp] = len(doc["samplers"])
                doc["samplers"].append(deepcopy(source.doc["samplers"][samp]))
            tex["sampler"] = samplers[samp]
        texmap[i] = len(doc["textures"])
        doc["textures"].append(tex)
        return texmap[i]

    def remap(node):
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            if key.endswith("Texture") and isinstance(value, dict) and "index" in value:
                value["index"] = map_texture(value["index"])
            elif isinstance(value, dict):
                remap(value)

    def add_material(idx):
        if idx not in ids:
            mat = deepcopy(source.doc["materials"][idx])
            remap(mat)
            ids[idx] = len(doc["materials"])
            doc["materials"].append(mat)
            for ext in mat.get("extensions", {}):
                if ext not in doc.setdefault("extensionsUsed", []):
                    doc["extensionsUsed"].append(ext)
        return ids[idx]

    return model, add_material, provenance


@njit(cache=False)
def raster(screen, z, faces, uv, texture, kind, depth, labels, color, lighting):
    height, width = depth.shape
    for f in range(len(faces)):
        i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
        ax, ay = screen[i]
        bx, by = screen[j]
        cx, cy = screen[k]
        den = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(den) < 1.0e-7 or min(z[i], z[j], z[k]) <= 0:
            continue
        xmin = max(0, int(np.floor(min(ax, bx, cx))))
        xmax = min(width - 1, int(np.ceil(max(ax, bx, cx))))
        ymin = max(0, int(np.floor(min(ay, by, cy))))
        ymax = min(height - 1, int(np.ceil(max(ay, by, cy))))
        for yy in range(ymin, ymax + 1):
            for xx in range(xmin, xmax + 1):
                u = ((xx + 0.5 - ax) * (cy - ay) - (yy + 0.5 - ay) * (cx - ax)) / den
                v = ((bx - ax) * (yy + 0.5 - ay) - (by - ay) * (xx + 0.5 - ax)) / den
                w = 1 - u - v
                if min(w, u, v) < 0:
                    continue
                iz = w / z[i] + u / z[j] + v / z[k]
                dist = 1 / iz
                if dist >= depth[yy, xx]:
                    continue
                if kind == 2:
                    s = (
                        w * uv[i, 0] / z[i] + u * uv[j, 0] / z[j] + v * uv[k, 0] / z[k]
                    ) * dist
                    t = (
                        w * uv[i, 1] / z[i] + u * uv[j, 1] / z[j] + v * uv[k, 1] / z[k]
                    ) * dist
                    tx = max(0, min(texture.shape[1] - 1, int(s * texture.shape[1])))
                    ty = max(0, min(texture.shape[0] - 1, int(t * texture.shape[0])))
                    if texture[ty, tx, 3] < 69:
                        continue
                    for n in range(3):
                        color[yy, xx, n] = texture[ty, tx, n]
                else:
                    intensity = max(
                        0.25,
                        min(1.0, w * lighting[i] + u * lighting[j] + v * lighting[k]),
                    )
                    for n in range(3):
                        base = (224, 184, 160)[n] if kind == 1 else (38, 29, 31)[n]
                        color[yy, xx, n] = np.uint8(base * intensity)
                depth[yy, xx] = dist
                labels[yy, xx] = kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--actor", type=Path, default=ROOT / "assets/detailed-actor.glb"
    )
    parser.add_argument(
        "--head", type=Path, default=PRIVATE / "identity-fitted-head.glb"
    )
    parser.add_argument("--out", type=Path, default=PRIVATE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    official = Gltf(args.actor)
    hair = layers(official)
    source_meta = json.loads(
        (ROOT / "assets/detail/metadata.json").read_text(encoding="utf8")
    )
    source_sig = sha(args.actor.read_bytes())
    head_sig = sha(args.head.read_bytes())
    fit = json.loads(
        (args.head.parent / "identity-fit.json").read_text(encoding="utf8")
    )
    if fit["candidateSHA256"] != head_sig:
        raise ValueError("Fit report does not identify this head")
    project, unproject, cam = photo_camera(fit)
    dst = Gltf(args.head)
    headmat, prims = scanfit.nodes_world(dst.doc)["Head"]
    pr = prims[0]
    att = pr["attributes"]
    H = scanfit.transform(dst.array(att["POSITION"]), headmat)
    hn = vecunit(dst.array(att["NORMAL"]) @ np.linalg.inv(headmat[:3, :3]))
    hf = dst.array(pr["indices"]).reshape(-1, 3)
    surface = SkinSurface(H, hf, hn)
    projected = scanfit.VisibleSurface(H, hf, project)
    _, old_fit, observed, _, _ = references()
    ref = json.loads(
        (ROOT / ".cache/portrait-landmarks.json").read_text(encoding="utf8")
    )
    photo = scanfit.points(ref)
    M = np.linalg.lstsq(np.c_[observed[:468], np.ones(468)], old_fit, rcond=None)[0]

    def old_photo(p):
        return (p[:, :2] - M[2]) @ np.linalg.inv(M[:2])

    graph = np.load(ROOT / "assets/detail/graph-source.npz")
    eye_names = ["Right", "Left"]
    old_eyes = (
        np.array([source_meta["geometryEyes"][k]["center"] for k in eye_names]) * 1000
    )
    new_eyes = np.array(
        [
            np.array(fit["eyeRigidMotions"][k]["centerMm"])
            + np.array(fit["eyeRigidMotions"][k]["translationMm"])
            for k in eye_names
        ]
    )
    mouth = [61, 291, 13, 14]
    old_mouth = graph["vertices"][graph["landmark_indices"][mouth]] * 1000
    new_mouth = np.array([projected.point(photo[i], 5)[0] for i in mouth])
    rold = frame_from_eyes(*old_eyes)
    rnew = frame_from_eyes(*new_eyes)
    rot = rnew @ rold.T
    om = old_eyes.mean(0)
    nm = new_eyes.mean(0)
    ao = np.vstack([old_eyes, old_mouth])
    an = np.vstack([new_eyes, new_mouth])
    delta = (ao - om) @ rot.T
    delta2 = an - nm
    weight = np.array([2.0, 2.0, 0.7, 0.7, 0.4, 0.4])
    scale = float(
        np.sum(weight[:, None] * delta[:, :2] * delta2[:, :2])
        / np.sum(weight[:, None] * delta[:, :2] ** 2)
    )

    def initial(p):
        return (p * 1000 - om) @ rot.T * scale + nm

    def match_portrait(p):
        init = initial(p)
        target = unproject(old_photo(p), init[:, 2])
        # The reference constrains fringe and side silhouettes. The rear is a
        # modeled volume; taper the frontal correction toward that prior.
        front = 0.35 + 0.65 * smooth(-150, -28, init[:, 2])
        return init + (target - init) * front[:, None]

    outer = hair["DH_Coiffure"]
    q = outer["verts"]
    outer0 = match_portrait(q)
    uv = outer["uv"]
    nu, nv = (
        len(np.unique(np.round(uv[:-1, 0], 7))),
        len(np.unique(np.round(uv[:-1, 1], 7))),
    )
    if nu * nv + 1 != len(q):
        raise ValueError("The original shell is no longer the row-major hair grid")
    surf_grid = outer0[:-1].reshape(nv, nu, 3)
    gap = np.linalg.norm(surf_grid[:, 0] - surf_grid[:, -1], axis=1)
    edge_weight = smooth(4, 24, gap) * smooth(
        -58, -14, surf_grid[:, [0, -1], 1].mean(1)
    )
    adjusted = outer0.copy()
    local = adjusted[:-1].reshape(nv, nu, 3)
    seam_hits = []
    for edge, col in [(0, 0), (1, nu - 1)]:
        strip = np.zeros((nv, 3))
        ok = np.zeros(nv)
        for y in range(nv):
            if edge_weight[y] < 0.025:
                continue
            ii = y * nu + col
            target_px = old_photo(q[ii : ii + 1])[0]
            hit, miss = projected.point(target_px, 2.2)
            if hit is None:
                continue
            front_dir = vecunit((cam - hit)[None])[0]
            destination = hit + front_dir * 1.5
            # Rays well beyond the facial outline should retain loose, hanging strands.
            difference = destination - outer0[ii]
            length = np.linalg.norm(difference)
            if length > 46:
                continue
            strip[y] = difference
            ok[y] = edge_weight[y] * (1 - smooth(0.5, 2.3, miss))
            seam_hits.append((ii, float(ok[y])))
        weighted = gaussian_filter(strip * ok[:, None], sigma=(1, 0), mode="nearest")
        support = gaussian_filter(ok, sigma=1, mode="nearest")
        change = (
            weighted
            / np.maximum(support[:, None], 1.0e-5)
            * np.maximum(support, ok)[:, None]
        )
        u = np.linspace(0, 1, nu)
        fall = 1 - smooth(0, 0.105, u if edge == 0 else 1 - u)
        local += change[:, None, :] * fall[None, :, None]
    transition = relax_frontal_transition(local, H, project, unproject)
    _, _, initial_sd = surface.query(outer0)
    # Smooth the collision correction over the original hair directions, then
    # transfer it to the inner material and the tapered strips as one field.
    for _ in range(5):
        _, norm, sd = surface.query(adjusted)
        radius = 1.45
        raw = np.maximum(radius - sd, 0)[:, None] * norm
        raw[np.abs(sd) > 110] = 0
        flat = raw[:-1].reshape(nv, nu, 3)
        smoothed = gaussian_filter(flat, sigma=(0.92, 1.05, 0), mode="nearest")
        # The front left/right seam is separate below the parting; no UV wrapping.
        correction = (0.66 * flat + 0.34 * smoothed).reshape(-1, 3)
        adjusted[:-1] += correction
        adjusted[-1] += raw[-1]
        if np.max(np.linalg.norm(correction, axis=1)) < 0.045:
            break
    _, _, final_sd = surface.query(adjusted)
    transfer = cKDTree(q * 1000)
    shell_delta = adjusted - outer0
    final = {"DH_Coiffure": adjusted}
    for name in LAYERS[1:]:
        p = hair[name]["verts"]
        ds, ids = transfer.query(p * 1000, k=6)
        bw = 1 / np.maximum(ds, 0.10) ** 2
        bw /= bw.sum(1, keepdims=True)
        final[name] = match_portrait(p) + np.einsum("ij,ijk->ik", bw, shell_delta[ids])
    # Each two-vertex pair of the dark underlayer returns from a shell edge
    # toward the scalp. The original band's depth was sized for the old head.
    bands = final["DH_HairInnerMargins"].reshape(-1, 2, 3)
    rim = np.concatenate([local[:, 0], local[:, -1], local[-1]], axis=0)
    if len(rim) != len(bands):
        raise ValueError(
            "The authored underlayer no longer matches the shell perimeter"
        )
    bands[:, 0] = rim
    clearance = 0.45
    inward = surface.query(bands[:, 1])[2] < clearance
    start = rim[inward]
    direction = bands[inward, 1] - start
    low = np.zeros(len(start))
    high = np.ones(len(start))
    for _ in range(14):
        between = (low + high) * 0.5
        distance = surface.query(start + between[:, None] * direction)[2]
        safe = distance >= clearance
        low[safe] = between[safe]
        high[~safe] = between[~safe]
    bands[inward, 1] = start + low[:, None] * direction
    out, add_mat, images = material_subset(official)
    rows = {}
    for name in LAYERS:
        data = hair[name]
        p = final[name]
        f = data["faces"]
        uv = data["uv"]
        normal = normals(p, f)
        if name == "DH_Coiffure":
            gp = p[:-1].reshape(nv, nu, 3)
            gn = normal[:-1].reshape(nv, nu, 3)
            seam = np.linalg.norm(gp[:, 0] - gp[:, -1], axis=1) < 1.15
            averaged = vecunit(gn[seam, 0] + gn[seam, -1])
            gn[seam, 0] = averaged
            gn[seam, -1] = averaged
        node = len(out.doc["nodes"])
        material = add_mat(data["material"])
        idxtype = official.doc["accessors"][data["sourcePrimitive"]["indices"]][
            "componentType"
        ]
        primitive = {
            "attributes": {
                "POSITION": out.add(p, 5126, 34962, limits=True),
                "NORMAL": out.add(normal, 5126, 34962),
                "TEXCOORD_0": out.add(uv, 5126, 34962),
            },
            "indices": out.add(f.reshape(-1), idxtype, 34963),
            "material": material,
        }
        out.doc["scenes"][0]["nodes"].append(node)
        out.doc["meshes"].append({"name": name, "primitives": [primitive]})
        out.doc["nodes"].append({"name": name, "mesh": node})
        rows[name] = {
            "vertices": len(p),
            "triangles": len(f),
            "boundsMm": [p.min(0).tolist(), p.max(0).tolist()],
            "originalMaterial": data["material"],
        }
    file = args.out / "identity-hair.glb"
    temp = file.with_suffix(".temporary.glb")
    out.write(temp)
    temp.replace(file)
    check = Gltf(file)
    for i, name in enumerate(LAYERS):
        pr = check.doc["meshes"][i]["primitives"][0]
        assert np.array_equal(
            check.array(pr["attributes"]["TEXCOORD_0"]), hair[name]["uv"]
        )
        assert np.array_equal(
            check.array(pr["indices"]).reshape(-1, 3), hair[name]["faces"]
        )
    assert [sha(image_bytes(check, v)) for v in check.doc["images"]] == [
        v["sha256"] for v in images
    ]
    assert "skins" not in check.doc and set(scanfit.nodes_world(check.doc)) == set(
        LAYERS
    )
    print(
        "HAIR_ASSET_READY",
        str(file),
        file.stat().st_size,
        sha(file.read_bytes()),
        flush=True,
    )
    expected = np.asarray(np.load(ROOT / ".cache/detail-hair-mask.npy")).squeeze()
    if expected.shape != (ref["height"], ref["width"]):
        expected = cv2.resize(expected, (ref["width"], ref["height"]))
    tex_index = official.doc["materials"][outer["material"]]["pbrMetallicRoughness"][
        "baseColorTexture"
    ]["index"]
    imj = official.doc["images"][official.doc["textures"][tex_index]["source"]]
    tex = np.asarray(Image.open(io.BytesIO(image_bytes(official, imj))).convert("RGBA"))

    def render(proj, width, height):
        zbuf = np.full((height, width), np.inf)
        label = np.zeros((height, width), np.uint8)
        color = np.full((height, width, 3), 42, np.uint8)
        hp, hz = proj(H)
        light = np.clip(
            0.67 + 0.28 * hn @ vecunit(np.array([-0.3, 0.55, 0.78])), 0.29, 1.0
        )
        raster(hp, hz, hf, np.zeros((len(H), 2)), tex, 1, zbuf, label, color, light)
        for name in LAYERS:
            p = final[name]
            pp, z = proj(p)
            a = hair[name]
            raster(
                pp,
                z,
                a["faces"],
                a["uv"],
                tex,
                2 if name == "DH_Coiffure" else 3,
                zbuf,
                label,
                color,
                np.full(len(p), 0.9),
            )
        return label, color

    half = lambda p: (project(p)[0] * 0.5, project(p)[1])
    labels, front_image = render(half, ref["width"] // 2, ref["height"] // 2)
    true = (
        cv2.resize(
            expected, (labels.shape[1], labels.shape[0]), interpolation=cv2.INTER_AREA
        )
        > 0.5
    )
    pred = labels >= 2
    compare = {
        "intersectionOverUnion": float(
            (true & pred).sum() / max((true | pred).sum(), 1)
        ),
        "precision": float((true & pred).sum() / max(pred.sum(), 1)),
        "recall": float((true & pred).sum() / max(true.sum(), 1)),
        "referenceHairPixelsShowingSkin": int((true & (labels == 1)).sum()),
        "referenceHairPixels": int(true.sum()),
        "method": "CPU triangle depth test including the original hair atlas alpha cutoff. Half-size source portrait camera, whole image mask at 0.50.",
    }
    yaw = np.deg2rad(68)
    rv = np.array(
        [[np.cos(yaw), 0, -np.sin(yaw)], [0, 1, 0], [np.sin(yaw), 0, np.cos(yaw)]]
    )
    frame_cloud = np.vstack([adjusted, H[H[:, 1] >= adjusted[:, 1].min()]]) @ rv.T
    side_min, side_max = frame_cloud[:, :2].min(0), frame_cloud[:, :2].max(0)
    side_scale = min(
        470 / (side_max[0] - side_min[0]), 475 / (side_max[1] - side_min[1])
    )
    side_center = (side_min + side_max) * 0.5

    def sideproj(p):
        d = p @ rv.T
        return np.c_[
            255 + side_scale * (d[:, 0] - side_center[0]),
            258 - side_scale * (d[:, 1] - side_center[1]),
        ], 550 - d[:, 2]

    _, side_image = render(sideproj, 510, 520)
    portrait = np.asarray(
        Image.open(ROOT / "reference/model.png")
        .convert("RGB")
        .resize((labels.shape[1], labels.shape[0]))
    ).copy()
    for mask, col in [(true, (240, 187, 98)), (pred, (112, 242, 222))]:
        curves, _ = cv2.findContours(
            mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(portrait, curves, -1, col, 1)
    board = Image.new("RGB", (1160, 463), (34, 36, 38))
    draw = ImageDraw.Draw(board)
    for col, im, text_ in [
        (
            0,
            Image.fromarray(portrait).crop((208, 0, 557, 397)),
            "Reference / segment vs fitted contour",
        ),
        (
            1,
            Image.fromarray(front_image).crop((208, 0, 557, 397)),
            "Fitted head and hair / target camera",
        ),
        (
            2,
            Image.fromarray(side_image),
            "68-degree view / geometry and source hair atlas",
        ),
    ]:
        im.thumbnail((370, 405), Image.Resampling.LANCZOS)
        board.paste(im, (col * 386 + 4, 31))
        draw.text((col * 386 + 4, 10), text_, fill="white")
    draw.text(
        (6, 440),
        "Geometry inspection. Amber: source segmentation. Cyan: hair projection. Face is shaded neutral; final shading is reviewed in the head study.",
        fill="#c4d4d1",
    )
    board.save(args.out / "identity-hair-alignment.png")
    contact = [i for i, c in seam_hits if c > 0.5]
    regions = {
        "crown": (adjusted[:, 1] > 74) & (np.abs(adjusted[:, 0]) < 65),
        "upperSides": (np.abs(adjusted[:, 0]) > 65)
        & (adjusted[:, 1] > -35)
        & (adjusted[:, 1] < 90)
        & (adjusted[:, 2] > -135),
        "occipitalVolume": (adjusted[:, 2] < -125) & (adjusted[:, 1] > 15),
    }
    face_centers = adjusted[outer["faces"]].mean(1)
    _, _, face_clearance = surface.query(face_centers)
    for name in LAYERS:
        distances = final_sd if name == "DH_Coiffure" else surface.query(final[name])[2]
        rows[name]["nearestSkinVertexSignedDistanceMm"] = {
            "minimum": float(distances.min()),
            "belowMinus1mm": int(np.count_nonzero(distances < -1)),
        }
    inner_centers = bands.reshape(-1, 3)[hair["DH_HairInnerMargins"]["faces"]].mean(1)
    inner_distances = surface.query(inner_centers)[2]
    rows["DH_HairInnerMargins"]["nearestSkinTriangleCentroidSignedDistanceMm"] = {
        "minimum": float(inner_distances.min()),
        "belowMinus1mm": int(np.count_nonzero(inner_distances < -1)),
    }
    report = {
        "source": str(args.actor),
        "sourceAssetSHA256": source_sig,
        "head": str(args.head),
        "headSHA256": head_sig,
        "asset": file.name,
        "assetSHA256": sha(file.read_bytes()),
        "units": "mm, glTF +Y up, front +Z, same space as fitted head",
        "layers": rows,
        "textures": images,
        "excluded": "Two old hair-culturalibre mesh nodes are disconnected from the production scene. No skin, eyes, brows, garment, skeleton or facial texture is included.",
        "registration": {
            "crownToTempleTransition": transition,
            "undercap": {
                "shellEdgePairsMatched": len(bands),
                "innerTipsClippedAlongOriginalReturnDirection": int(inward.sum()),
                "targetInnerClearanceMm": clearance,
            },
            "sourceEyeCentersMm": old_eyes.tolist(),
            "targetEyeCentersMm": new_eyes.tolist(),
            "mouthLandmarks": mouth,
            "sourceMouthMm": old_mouth.tolist(),
            "targetMouthMm": new_mouth.tolist(),
            "similarityScale": scale,
            "rotation": rot.tolist(),
            "eyeAnchoredTranslationMm": (nm - scale * (rot @ om)).tolist(),
            "anchorResidualAfterSimilarityMm": np.linalg.norm(
                initial(ao / 1000) - an, axis=1
            ).tolist(),
            "frontalRegistration": "Uses original production contour-to-portrait mapping and the fitted portrait camera. Depth starts from the volumetric donor shell. Front seam is registered onto the fitted scalp when a visible surface exists.",
            "materialAndTopology": "Same three original PBR materials, shader-independent parameters, embedded image bytes, UVs and indices. Only bound positions and corresponding normals were baked into target head coordinates.",
        },
        "outerShellNearestSkinSignedDistanceMm": {
            "method": "Closest actual scalp triangle and interpolated outward skin normal; open neck/base can limit signed distance reliability at the longest tips.",
            "beforeCorrection": stat(initial_sd),
            "afterCorrection": stat(final_sd),
            "beforeBelowMinus1mm": int(np.count_nonzero(initial_sd < -1)),
            "afterBelowMinus1mm": int(np.count_nonzero(final_sd < -1)),
            "contactAnchors": len(contact),
            "triangleCentroidCount": len(face_clearance),
            "triangleCentroidsBelowMinus1mm": int(
                np.count_nonzero(face_clearance < -1)
            ),
            "triangleCentroidMinimumMm": float(face_clearance.min()),
            "outerShellRegionsMm": {
                name: {"samples": int(sel.sum()), **stat(final_sd[sel])}
                for name, sel in regions.items()
                if sel.any()
            },
            "foreheadTempleContactAfterMm": stat(final_sd[contact])
            if len(contact)
            else None,
        },
        "frontalPortraitMask": compare,
        "limits": [
            "The bob is a modeled shell with 640 tapered side strips. Its front color is derived from the segmented reference hair; its hidden rear and its individual dynamics were not captured.",
            "Profile is a modeled prior; there is no side photograph for identity validation. The open skull-neck boundary limits signed-distance interpretation under the lower hair tips.",
            "The source hairline and ends remain visible card edges. The occipital hair inherits broad modeled volume and its direction-dependent procedural texture.",
        ],
    }
    (args.out / "identity-hair.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "asset": file.name,
                "layers": len(rows),
                "shell": report["outerShellNearestSkinSignedDistanceMm"],
                "frontal": compare,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
