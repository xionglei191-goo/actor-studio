"""Bind the fitted or custom scan's eyelids, lashes and wet line in canonical mm."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_detailed_actor import Gltf

RUNTIME = ROOT / "assets/private/ten24-head/runtime"
CACHE = ROOT / ".cache/scan-eyelids-v6"
FROZEN_HEAD = "845dc7dda76ec8f8419c1a0c85800cae345a9ebf64fdbf2f2e5b6baf18e1fb92"
SPACING = 0.07
BLINKS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
PITCHES = np.array([-0.48, 0.0, 0.48])


class Mesh:
    def __init__(self, glb, node):
        (prim,) = glb.doc["meshes"][node["mesh"]]["primitives"]
        matrix = np.eye(4)
        if "matrix" in node:
            matrix = np.array(node["matrix"]).reshape(4, 4).T
        else:
            matrix[:3, :3] = Rotation.from_quat(node.get("rotation", [0, 0, 0, 1])).as_matrix() @ np.diag(
                node.get("scale", [1, 1, 1])
            )
            matrix[:3, 3] = node.get("translation", [0, 0, 0])
        self.matrix = matrix
        self.local = glb.array(prim["attributes"]["POSITION"]).astype(float)
        self.xyz = self.local @ matrix[:3, :3].T + matrix[:3, 3]
        self.normals = glb.array(prim["attributes"]["NORMAL"]).astype(float)
        self.uv = glb.array(prim["attributes"]["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in prim["attributes"] else None
        self.uv1 = glb.array(prim["attributes"]["TEXCOORD_1"]).astype(float) if "TEXCOORD_1" in prim["attributes"] else None
        self.portrait_weight = (
            glb.array(prim["attributes"]["_PORTRAIT_WEIGHT"]).astype(float).ravel()
            if "_PORTRAIT_WEIGHT" in prim["attributes"]
            else None
        )
        self.faces = glb.array(prim["indices"]).reshape(-1, 3).astype(np.int32)


@njit
def depth_raster(vertices, faces, xmin, ymin, spacing, nx, ny):
    screen = np.full((ny, nx), -1.0e6)
    for f in faces:
        x0, y0, z0 = vertices[f[0]]
        x1, y1, z1 = vertices[f[1]]
        x2, y2, z2 = vertices[f[2]]
        amin = max(0, int(np.ceil((min(x0, x1, x2) - xmin) / spacing)))
        amax = min(nx - 1, int(np.floor((max(x0, x1, x2) - xmin) / spacing)))
        bmin = max(0, int(np.ceil((min(y0, y1, y2) - ymin) / spacing)))
        bmax = min(ny - 1, int(np.floor((max(y0, y1, y2) - ymin) / spacing)))
        if amin > amax or bmin > bmax:
            continue
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1.0e-13:
            continue
        for j in range(bmin, bmax + 1):
            y = ymin + j * spacing - y0
            for i in range(amin, amax + 1):
                x = xmin + i * spacing - x0
                s = (x * (y2 - y0) - y * (x2 - x0)) / area
                t = ((x1 - x0) * y - (y1 - y0) * x) / area
                if s >= -1.0e-8 and t >= -1.0e-8 and s + t <= 1.00000001:
                    z = z0 + (z1 - z0) * s + (z2 - z0) * t
                    screen[j, i] = max(screen[j, i], z)
    return screen


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gentle_ramp(a, b, x, eps=0.15):
    """C1 monotonic ramp on [a, b] with low peak derivative 1/(1-eps) ~= 1.176 to prevent lid fold-over."""
    t = np.clip((x - a) / np.maximum(1.0e-6, b - a), 0.0, 1.0)
    lo = (t * t) / (2.0 * eps * (1.0 - eps))
    mid = (t - 0.5 * eps) / (1.0 - eps)
    hi = 1.0 - ((1.0 - t) ** 2) / (2.0 * eps * (1.0 - eps))
    return np.where(t < eps, lo, np.where(t > 1.0 - eps, hi, mid))


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1)[:, None], 1.0e-15)


def build_head_topology(head):
    """Build welded vertex mapping, welded outward normals, and sparse graph operators once."""
    welded_xyz, weld_inv = np.unique(np.round(head.xyz, 4), axis=0, return_inverse=True)
    n_weld = len(welded_xyz)
    tr = weld_inv[head.faces]
    tri_pts = welded_xyz[tr]
    fn = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
    wn = np.column_stack([np.bincount(tr.ravel(), np.repeat(fn[:, j], 3), minlength=n_weld) for j in range(3)])
    welded_normals = unit(wn)

    u = np.concatenate([tr[:, 0], tr[:, 1], tr[:, 2], tr[:, 1], tr[:, 2], tr[:, 0]])
    v = np.concatenate([tr[:, 1], tr[:, 2], tr[:, 0], tr[:, 0], tr[:, 1], tr[:, 2]])
    keep = u != v
    u, v = u[keep], v[keep]
    adj = csr_matrix((np.ones(len(u), dtype=float), (u, v)), shape=(n_weld, n_weld))
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(1.0, deg), 0.0)
    avg_op = diags(inv_deg) @ adj
    return welded_xyz, weld_inv, welded_normals, avg_op, adj


class Eye:
    def __init__(self, name, center, meshes, head_topo=None):
        self.name = name
        self.center = np.asarray(center, dtype=float)
        self.lens = meshes["Lens " + name]
        self.head = meshes["Head"]
        self.head_topo = head_topo or build_head_topology(self.head)
        self.posed_head = {}
        self.posed_vertices = {}
        self.swept_fields = {}

        # Fit posterior globe sphere on Lens so optical_z blends smoothly without any silhouette cliff
        lv = self.lens.xyz
        lmid = 0.5 * (lv.max(0) + lv.min(0))
        back = lv[lv[:, 2] < lmid[2]]
        sol = np.linalg.lstsq(np.c_[2 * back, np.ones(len(back))], (back * back).sum(1), rcond=None)[0]
        self.sphere_center = sol[:3]
        self.sphere_radius = float(np.sqrt(sol[3] + np.sum(self.sphere_center**2)))

        d = lv - self.center
        self.rmax = float(np.linalg.norm(d, axis=1).max())
        self.xmin, self.ymin = self.center[:2] - [20.0, 18.0]
        self.xgrid = self.xmin + np.arange(573) * SPACING
        self.ygrid = self.ymin + np.arange(516) * SPACING
        self.head_surface = self.render(self.head)
        self.lens_surface = self.render(self.lens)

        # Build C-infinity smooth anterior optical support field free of polygon/silhouette steps
        xg, yg = np.meshgrid(self.xgrid, self.ygrid)
        rg = np.hypot(xg - self.sphere_center[0], yg - self.sphere_center[1])
        sph_g = self.sphere_center[2] + np.sqrt(np.maximum(0.0, self.sphere_radius**2 - rg**2))
        w_sph = smooth(0.66 * self.sphere_radius, 0.86 * self.sphere_radius, rg)
        merged = np.where(self.lens_surface > -100.0, (1.0 - w_sph) * self.lens_surface + w_sph * sph_g, sph_g)
        self.smooth_lens_field = gaussian_filter(merged, sigma=0.21 / SPACING, mode="nearest")

        opening = (self.lens_surface > self.head_surface) & (self.lens_surface > -100.0)
        ids, _ = label(opening)
        count = np.bincount(ids.ravel())
        count[0] = 0
        mask = ids == np.argmax(count)
        columns = np.flatnonzero(mask.any(axis=0))
        u, l, x = [], [], []
        diff = self.lens_surface - self.head_surface
        for i in columns:
            rows = np.flatnonzero(mask[:, i])
            j0, j1 = rows[[0, -1]]
            if j1 - j0 < 1:
                continue

            def boundary(j, step):
                a, b = diff[j, i], diff[j + step, i]
                return self.ygrid[j] + SPACING * step * np.clip(a / (a - b + 1.0e-15), 0.0, 1.0)

            x.append(self.xgrid[i])
            u.append(boundary(j1, 1))
            l.append(boundary(j0, -1))
        self.x = np.asarray(x)
        self.upper = gaussian_filter1d(u, 2.0, mode="nearest")
        self.lower = gaussian_filter1d(l, 2.0, mode="nearest")
        self.mask = mask

        # Measure lower eyebrow boundary across X so eyelid deformation tapers strictly below the brow ridge
        self.brow_x = np.linspace(self.x[0] - 4.0, self.x[-1] + 4.0, 65)
        u_bx, _ = self.contour(self.brow_x)
        brow_y = u_bx + 12.2
        if "Brows" in meshes:
            bxyz = meshes["Brows"].xyz
            bmask = (bxyz[:, 0] > self.x[0] - 5.5) & (bxyz[:, 0] < self.x[-1] + 5.5) & (bxyz[:, 2] > self.center[2] + 4.0)
            if np.any(bmask):
                bx, by = bxyz[bmask, 0], bxyz[bmask, 1]
                sampled = []
                for idx_q, xq in enumerate(self.brow_x):
                    near = np.abs(bx - xq) < 2.2
                    if np.sum(near) >= 5:
                        sampled.append(float(np.percentile(by[near], 6)))
                    else:
                        sampled.append(float(u_bx[idx_q] + 12.2))
                brow_y = gaussian_filter1d(np.asarray(sampled), 2.2, mode="nearest")
        self.brow_lower_y = brow_y

        welded_rest, _, welded_normals, _, _ = self.head_topo
        wx, wy, wz = welded_rest.T
        # Separate outward-facing skin + full tucked supratarsal crease (nz > 0) from inward-facing conjunctiva (nz < 0)
        self.anterior_weld_mask = (
            smooth(-0.05, 0.32, welded_normals[:, 2])
            * smooth(-3.4, -0.25, wz - self.skin_z(wx, wy, 0.0, 0.0))
            * (wz > self.center[2] + 3.0)
        )

        # Measure ONLY true local supratarsal V-groove concavity (symmetric Gaussian minus surface):
        # zero bias on linear/convex orbital slopes so closure never inflates a preseptal sausage ridge!
        valid_h = np.where(self.head_surface > -100.0, self.head_surface, 0.0)
        w_h = (self.head_surface > -100.0).astype(float)
        sig = (1.20 / SPACING, 0.85 / SPACING)
        self.crease_bridge_surface = gaussian_filter(valid_h, sig, mode="nearest") / np.maximum(
            1.0e-6, gaussian_filter(w_h, sig, mode="nearest")
        )

    def render(self, mesh, xyz=None):
        return depth_raster(
            mesh.xyz if xyz is None else xyz,
            mesh.faces,
            self.xmin,
            self.ymin,
            SPACING,
            len(self.xgrid),
            len(self.ygrid),
        )

    def contour(self, x):
        return np.interp(x, self.x, self.upper), np.interp(x, self.x, self.lower)

    def brow_limit(self, x):
        return np.interp(x, self.brow_x, self.brow_lower_y)

    def mobility_envelope(self, x, y, u, l, upper):
        """Monotonic, fold-free closure envelope proportional to local travel distance:
        prevents dy/dd <= -1 mesh fold-over centrally while staying well below the lateral brow tail."""
        t = np.clip((x - self.x[0]) / np.ptp(self.x), 0.0, 1.0)
        arch = np.sin(np.pi * t)
        gap = np.maximum(0.0, u - l)
        seam = l + gap * (0.155 + 0.035 * arch)
        travel = np.abs(seam - u - 0.50)

        brow_gap = np.maximum(6.5, self.brow_limit(x) - u)
        # Keep d_up_max >= 10.6 mm across medial/lateral ends (where u drops to ~0.9 mm while the
        # baked crease stays at y ~ 7..9.5 mm) so the entire crease hood unfolds smoothly without horns.
        d_up_max = np.minimum(np.maximum(10.6, 1.38 * travel), 0.84 * brow_gap)
        d = np.where(upper, y - u, l - y)
        d_pos = np.maximum(0.0, d)

        elev = np.where(upper, smooth(4.5, 10.5, d_pos), smooth(2.2, 6.8, d_pos))
        pad_outer = 4.20 - 1.40 * elev
        pad_inner = -0.25 + 1.65 * elev
        lateral = smooth(self.x[0] - pad_outer, self.x[0] + pad_inner, x) * (
            1.0 - smooth(self.x[-1] - pad_inner, self.x[-1] + pad_outer, x)
        )
        v_cap = np.where(
            upper,
            1.0 - gentle_ramp(0.20, d_up_max, d_pos),
            1.0 - gentle_ramp(0.15, 8.2, d_pos),
        )
        env = lateral * v_cap
        return env, d, d_up_max, arch

    def bridge_z(self, x, y):
        xx = np.clip((x - self.xmin) / SPACING, 0.0, len(self.xgrid) - 1.0001)
        yy = np.clip((y - self.ymin) / SPACING, 0.0, len(self.ygrid) - 1.0001)
        i, j = xx.astype(int), yy.astype(int)
        s, t = xx - i, yy - j
        surf = self.crease_bridge_surface
        return (
            (1.0 - s) * (1.0 - t) * surf[j, i]
            + s * (1.0 - t) * surf[j, i + 1]
            + (1.0 - s) * t * surf[j + 1, i]
            + s * t * surf[j + 1, i + 1]
        )

    def raw_tissue(self, rest, blink, pitch, upper=None):
        x, y, z = rest.T
        u, l = self.contour(x)
        gap = u - l
        if upper is None:
            upper = y > ((u + l) * 0.5)
        env, d, d_up_max, arch = self.mobility_envelope(x, y, u, l, upper)
        front = self.optical_z(x, y)
        rest_skin = self.skin_z(x, y, 0.0, 0.0)
        outer_skin = smooth(-1.35, -0.15, z - rest_skin)
        support = smooth(-7.2, -1.7, z - front) * env

        # Levator aponeurosis relaxation: release only true local supratarsal V-groove concavity
        sulcus_depth = np.clip(self.bridge_z(x, y) - rest_skin, 0.0, 0.90)
        levator_release = (
            upper
            * smooth(0.10, 0.92, blink)
            * sulcus_depth
            * outer_skin
            * smooth(0.25, 1.35, d)
            * (1.0 - smooth(4.8, 8.2, d))
            * smooth(self.x[0] - 2.6, self.x[0] - 0.1, x)
            * (1.0 - smooth(self.x[-1] + 0.1, self.x[-1] + 2.6, x))
        )

        seam = l + gap * (0.155 + 0.035 * arch)
        tilt = np.sin(pitch)

        up_slide = (seam - u - 0.50) * blink + tilt * ((1.0 - blink) * 3.25 + blink * 0.72) * arch
        lo_slide = (seam - l + 0.42) * blink + tilt * ((1.0 - blink) * 1.35 + blink * 0.72) * arch
        dy = np.where(upper, up_slide, lo_slide) * support
        new_y = y + dy
        next_front = self.optical_z(x, new_y)

        r0 = np.hypot(x - self.center[0], y - self.center[1])
        r1 = np.hypot(x - self.center[0], new_y - self.center[1])
        orbital = 1.0 - smooth(0.54 * self.rmax, 0.90 * self.rmax, np.maximum(r0, r1))
        # Only thin lid-margin skin already hugging the globe (rest_skin - front < 2.8 mm, d < 4.0 mm)
        # tracks incremental next_front - front; higher preseptal skin is already anterior to next_front
        # and must never be extruded forward into a trapezoidal shelf!
        close_to_globe = 1.0 - smooth(1.35, 2.85, np.maximum(0.0, rest_skin - front))
        margin_band = np.where(upper, 1.0 - smooth(1.6, 4.2, np.maximum(0.0, d)), 1.0 - smooth(0.8, 3.4, np.maximum(0.0, d)))
        radial_follow = smooth(-6.0, -0.45, z - front) * env * orbital * close_to_globe * margin_band
        dz = (next_front - front) * radial_follow + 0.75 * levator_release

        sphere = self.sphere_center[2] + np.sqrt(
            np.maximum(0.0, (self.sphere_radius + 0.32) ** 2 - (x - self.sphere_center[0]) ** 2 - (new_y - self.sphere_center[1]) ** 2)
        )
        cap = np.maximum(next_front, sphere)
        outer = np.maximum(0.0, z + dz - cap)

        # Gently relax only the excess pretarsal bulge without crushing the lid 1.2mm behind the crease line
        plate = np.where(upper, 1.0 - smooth(1.6, 4.8, d), 1.0 - smooth(0.6, 4.2, d))
        thickness = np.where(
            upper,
            1.56 + 0.52 * smooth(0.0, 5.2, new_y - seam),
            0.78 + 0.36 * smooth(0.35, 3.4, seam - new_y),
        )
        unroll = smooth(0.08, 0.96, blink) * plate * env * orbital * np.where(upper, 0.54, 0.84)
        dz -= unroll * (outer - thickness * np.tanh(outer / np.maximum(0.25, thickness)))

        is_waterline = (~upper) * (1.0 - smooth(-0.2, 1.25, l - y)) * smooth(-1.5, -0.05, z - rest_skin)
        dz -= smooth(0.38, 0.98, blink) * is_waterline * env * orbital * 0.34

        cur_z = z + dz
        rel_x = x - self.sphere_center[0]
        rel_y = new_y - self.sphere_center[1]
        min_r3d = self.sphere_radius + np.where(upper, 0.36, 0.26)
        req_sphere_z = self.sphere_center[2] + np.sqrt(np.maximum(0.0, min_r3d**2 - rel_x**2 - rel_y**2))
        floor = np.maximum(next_front + np.where(upper, 0.28, 0.22), req_sphere_z)
        lens_x_gate = smooth(self.x[0] - 3.2, self.x[0] - 0.2, x) * (1.0 - smooth(self.x[-1] + 0.2, self.x[-1] + 3.2, x))
        weight = smooth(0.36, 0.98, blink) * env * lens_x_gate * (1.0 - gentle_ramp(2.4, 7.6, np.maximum(0.0, d))) * smooth(-2.8, -0.20, z - front)
        dz += weight * np.maximum(0.0, floor - cur_z)
        return np.column_stack([x, new_y, z + dz])

    def pose_head_vertices(self, blink, pitch):
        """Deform bound Head vertices and apply non-shrinking Taubin + radial crease fairing
        so curvature is C1/C2 smooth from brow to lash margin without any supraorbital pillow."""
        key = (round(float(blink), 6), round(float(pitch), 6))
        if key in self.posed_vertices:
            return self.posed_vertices[key]
        ids = base_binding(self.head, self)
        if blink == 0.0 and pitch == 0.0:
            out = self.head.xyz[ids].copy()
            self.posed_vertices[key] = (ids, out)
            return ids, out

        welded_rest, weld_inv, _, avg_op, adj = self.head_topo
        full_xyz = self.head.xyz.copy()
        full_xyz[ids] = self.raw_tissue(self.head.xyz[ids], blink, pitch)

        if blink > 0.08:
            n_weld = len(welded_rest)
            counts = np.bincount(weld_inv, minlength=n_weld)
            inv_counts = 1.0 / np.maximum(1, counts)
            w_xyz = np.column_stack([np.bincount(weld_inv, full_xyz[:, k], minlength=n_weld) * inv_counts for k in range(3)])

            wx, wy, wz = welded_rest.T
            wu, wl = self.contour(wx)
            w_upper = wy > 0.5 * (wu + wl)
            env, wd, d_up_max, _ = self.mobility_envelope(wx, wy, wu, wl, w_upper)
            anterior_skin = self.anterior_weld_mask

            # Build anterior-skin-only graph averaging operator so inner conjunctival socket (z~10mm) never bleeds into outer skin!
            if not hasattr(self, "ant_avg_op"):
                ant_w = np.maximum(1.0e-5, anterior_skin)
                w_adj = adj @ diags(ant_w)
                row_sum = np.asarray(w_adj.sum(axis=1)).ravel()
                self.ant_avg_op = diags(1.0 / np.maximum(1.0e-9, row_sum)) @ w_adj
            ant_op = self.ant_avg_op

            crease_lat_w = smooth(self.x[0] - 4.5, self.x[0] - 0.3, wx) * (1.0 - smooth(self.x[-1] + 0.3, self.x[-1] + 4.5, wx))
            up_taubin = smooth(-0.15, 0.30, wd) * (1.0 - smooth(0.72 * d_up_max, 1.02 * d_up_max, wd))
            lo_taubin = 0.45 * smooth(0.05, 0.65, wd) * (1.0 - smooth(2.8, 5.8, wd))
            w_taubin = smooth(0.10, 0.85, blink) * env * anterior_skin * np.where(w_upper, up_taubin, lo_taubin)

            up_rad = smooth(-0.10, 0.35, wd) * (1.0 - smooth(4.6, 7.8, wd))
            w_rad = smooth(0.14, 0.88, blink) * crease_lat_w * env * anterior_skin * np.where(w_upper, up_rad, 0.30 * lo_taubin)

            if np.any(w_taubin > 1.0e-4):
                # 1. Smooth unfolded crease & tarsal radial profile on anterior-only graph (zero posterior socket bleed!)
                c0 = self.center
                rel = w_xyz - c0
                rad = np.linalg.norm(rel, axis=1)
                dirs = rel / np.maximum(rad[:, None], 1.0e-9)
                ar = 0.46 * w_rad
                for _ in range(20):
                    rad = (1.0 - ar) * rad + ar * (ant_op @ rad)
                w_xyz = c0 + dirs * rad[:, None]

                # 2. Non-shrinking Taubin 3D surface fairing on anterior-only graph (zero upper-boundary dip!)
                w_xy = w_taubin * smooth(0.35, 1.10, wd)
                lam_xy, mu_xy = 0.44 * w_xy, -0.456 * w_xy
                lam_z, mu_z = 0.48 * w_taubin, -0.496 * w_taubin
                swept_z = self.swept_lens_z(w_xyz[:, 0], w_xyz[:, 1], pitch)
                w_lens_x = smooth(self.x[0] - 3.2, self.x[0] - 0.2, w_xyz[:, 0]) * (1.0 - smooth(self.x[-1] + 0.2, self.x[-1] + 3.2, w_xyz[:, 0]))
                support_gate = (
                    smooth(0.38, 0.94, blink)
                    * w_lens_x
                    * smooth(-0.45, 0.20, wd)
                    * (1.0 - smooth(4.8, 8.6, wd))
                    * env
                    * anterior_skin
                    * smooth(-3.2, -0.15, wz - self.optical_z(wx, wy))
                )
                obs_floor_z = swept_z + np.where(w_upper, 0.28, 0.22)
                for _ in range(24):
                    nb = ant_op @ w_xyz
                    diff = nb - w_xyz
                    w_xyz[:, 0] += lam_xy * diff[:, 0]
                    w_xyz[:, 1] += lam_xy * diff[:, 1]
                    w_xyz[:, 2] += lam_z * diff[:, 2]
                    nb2 = ant_op @ w_xyz
                    diff2 = nb2 - w_xyz
                    w_xyz[:, 0] += mu_xy * diff2[:, 0]
                    w_xyz[:, 1] += mu_xy * diff2[:, 1]
                    w_xyz[:, 2] += mu_z * diff2[:, 2]
                    if blink > 0.42:
                        w_xyz[:, 2] = np.maximum(w_xyz[:, 2], w_xyz[:, 2] + support_gate * np.maximum(0.0, obs_floor_z - w_xyz[:, 2]))

                full_xyz[ids] = w_xyz[weld_inv[ids]]

        out = full_xyz[ids].copy()
        self.posed_vertices[key] = (ids, out)
        return ids, out

    def move_tissue(self, rest, blink, pitch, upper=None):
        return self.raw_tissue(rest, blink, pitch, upper)

    def swept_lens_z(self, x, y, pitch):
        pkey = round(float(pitch), 4)
        if pkey not in self.swept_fields:
            xg, yg = np.meshgrid(self.xgrid, self.ygrid)
            rg = np.hypot(xg - self.sphere_center[0], yg - self.sphere_center[1])
            env_grid = self.sphere_center[2] + np.sqrt(np.maximum(0.0, self.sphere_radius**2 - rg**2))
            rel_lv = self.lens.xyz - self.center
            for yaw in (-0.54, -0.36, -0.18, 0.0, 0.18, 0.36, 0.54):
                rot = Rotation.from_euler("y", yaw).as_matrix() @ Rotation.from_euler("x", -pitch).as_matrix()
                turned = rel_lv @ rot.T + self.center
                rz = self.render(self.lens, turned)
                env_grid = np.where(rz > -100.0, np.maximum(env_grid, rz), env_grid)
            # Smooth lateral/vertical transition of swept corneal dome so no ridge forms
            sm = gaussian_filter(env_grid, sigma=0.75 / SPACING, mode="nearest")
            self.swept_fields[pkey] = np.maximum(env_grid, sm)
        field = self.swept_fields[pkey]
        gx = np.clip((x - self.xmin) / SPACING, 0.0, len(self.xgrid) - 1.000001)
        gy = np.clip((y - self.ymin) / SPACING, 0.0, len(self.ygrid) - 1.000001)
        i = gx.astype(int)
        j = gy.astype(int)
        s = gx - i
        t = gy - j
        interp = (
            (1.0 - s) * (1.0 - t) * field[j, i]
            + s * (1.0 - t) * field[j, i + 1]
            + (1.0 - s) * t * field[j + 1, i]
            + s * t * field[j + 1, i + 1]
        )
        inside = (x >= self.xmin) & (x <= self.xgrid[-1]) & (y >= self.ymin) & (y <= self.ygrid[-1])
        sph = self.sphere_center[2] + np.sqrt(
            np.maximum(0.0, self.sphere_radius**2 - (x - self.sphere_center[0]) ** 2 - (y - self.sphere_center[1]) ** 2)
        )
        return np.where(inside, interp, sph)

    def optical_z(self, x, y):
        gx = np.clip((x - self.xmin) / SPACING, 0.0, len(self.xgrid) - 1.000001)
        gy = np.clip((y - self.ymin) / SPACING, 0.0, len(self.ygrid) - 1.000001)
        i = gx.astype(int)
        j = gy.astype(int)
        s = gx - i
        t = gy - j
        field = self.smooth_lens_field
        interp = (
            (1.0 - s) * (1.0 - t) * field[j, i]
            + s * (1.0 - t) * field[j, i + 1]
            + (1.0 - s) * t * field[j + 1, i]
            + s * t * field[j + 1, i + 1]
        )
        inside = (x >= self.xmin) & (x <= self.xgrid[-1]) & (y >= self.ymin) & (y <= self.ygrid[-1])
        sph = self.sphere_center[2] + np.sqrt(
            np.maximum(0.0, self.sphere_radius**2 - (x - self.sphere_center[0]) ** 2 - (y - self.sphere_center[1]) ** 2)
        )
        return np.where(inside, interp, sph)

    def skin_z(self, x, y, blink=0.0, pitch=0.0):
        key = (round(float(blink), 6), round(float(pitch), 6))
        if key == (0.0, 0.0):
            surface = self.head_surface
        else:
            if key not in self.posed_head:
                ids, wp = self.pose_head_vertices(blink, pitch)
                xyz = self.head.xyz.copy()
                xyz[ids] = wp
                self.posed_head[key] = self.render(self.head, xyz)
            surface = self.posed_head[key]
        xx = np.clip((x - self.xmin) / SPACING, 0.0, len(self.xgrid) - 1.0001)
        yy = np.clip((y - self.ymin) / SPACING, 0.0, len(self.ygrid) - 1.0001)
        i, j = xx.astype(int), yy.astype(int)
        s, t = xx - i, yy - j
        return (
            (1.0 - s) * (1.0 - t) * surface[j, i]
            + s * (1.0 - t) * surface[j, i + 1]
            + (1.0 - s) * t * surface[j + 1, i]
            + s * t * surface[j + 1, i + 1]
        )

    def summarize(self):
        rows = []
        for q in np.linspace(0.05, 0.95, 7):
            x = self.x[0] + q * np.ptp(self.x)
            u, l = self.contour(x)
            rows.append(np.round([x, l, u, self.optical_z(np.array(x), np.array((l + u) / 2.0))], 3).tolist())
        profile_x = np.linspace(self.x[0], self.x[-1], 97)
        hi, lo = self.contour(profile_x)
        profile = np.round(np.column_stack([profile_x, hi, lo]) - self.center[[0, 1, 1]], 5)
        return {
            "center": self.center.tolist(),
            "lensMaxRadiusMm": self.rmax,
            "profile": profile.tolist(),
            "openingSpanMm": [float(self.x[0]), float(self.x[-1])],
            "maxOpeningHeightMm": float(np.max(self.upper - self.lower)),
            "openingAreaMm2": float(np.sum(self.mask) * SPACING**2),
            "samplesXLUFront": rows,
        }


def load_scan(head_glb: Path | None = None, fit_json: Path | None = None):
    custom_glb = head_glb is not None
    source = head_glb if head_glb is not None else (RUNTIME / "identity-fitted-head.glb")
    source_bytes = source.read_bytes()
    sha = hashlib.sha256(source_bytes).hexdigest()
    if not custom_glb:
        assert sha == FROZEN_HEAD, f"Unexpected default head SHA256: {sha}"
    glb = Gltf(source)
    meshes = {n["name"]: Mesh(glb, n) for n in glb.doc["nodes"] if "mesh" in n}
    head_topo = build_head_topology(meshes["Head"])

    fit_path = fit_json if fit_json is not None else (RUNTIME / "identity-fit.json")
    if fit_path.exists():
        fit_data = json.loads(fit_path.read_text(encoding="utf-8"))
    else:
        fit_data = None

    eyes = {}
    if fit_data and "eyeRigidMotions" in fit_data:
        for s, m in fit_data["eyeRigidMotions"].items():
            c = np.array(m["centerMm"], dtype=float) + np.array(m["translationMm"], dtype=float)
            eyes[s] = Eye(s, c, meshes, head_topo=head_topo)
    else:
        for s in ("Left", "Right"):
            eb_v = meshes["Realtime Eyeball " + s].xyz
            c = 0.5 * (eb_v.max(0) + eb_v.min(0))
            eyes[s] = Eye(s, c, meshes, head_topo=head_topo)

    return meshes, eyes, sha


def base_binding(mesh, eye):
    p = mesh.xyz
    x, y, z = p.T
    u, l = eye.contour(x)
    mask = (x > eye.x[0] - 6.6) & (x < eye.x[-1] + 6.6) & (y > l - 9.8) & (y < u + 16.0) & (z > 0.0)
    ids = np.flatnonzero(mask)
    mask[ids] &= z[ids] - eye.optical_z(x[ids], y[ids]) > -7.8
    return np.flatnonzero(mask)


def lash_binding(mesh, eye, head):
    all_ids = np.flatnonzero((mesh.xyz[:, 0] > 0.0) == (eye.name == "Left"))
    welded, inv = np.unique(np.round(mesh.xyz, 4), axis=0, return_inverse=True)
    tr = inv[mesh.faces]
    a = tr[:, [0, 1, 2]].ravel()
    b = tr[:, [1, 2, 0]].ravel()
    _, comp = connected_components(csr_matrix((np.ones(len(a)), (a, b)), shape=(len(welded), len(welded))), directed=False)
    codes = comp[inv[all_ids]]

    head_ids = base_binding(head, eye)
    h_xyz = head.xyz[head_ids]
    h_skin = h_xyz[:, 2] > eye.skin_z(h_xyz[:, 0], h_xyz[:, 1]) - 1.35
    cand_head_ids = head_ids[h_skin]
    cand_xyz = head.xyz[cand_head_ids]
    tree = cKDTree(cand_xyz)
    distance = tree.query(mesh.xyz[all_ids])[0]

    roots, anchor_ids, weights, sides = [], [], [], []
    groups = np.zeros(len(all_ids), dtype=np.int32)
    order = np.argsort(codes)
    unique = np.flatnonzero(np.diff(codes[order])) + 1
    for group_no, group in enumerate(np.split(order, unique)):
        p = mesh.xyz[all_ids[group]]
        u, l = eye.contour(p[:, 0])
        upper = bool(np.mean(p[:, 1] - (u + l) * 0.5) > 0.0)
        margin = u if upper else l
        score = distance[group] + 0.27 * np.abs(p[:, 1] - margin)
        count = max(2, int(np.ceil(len(group) * 0.095)))
        root = p[np.argsort(score)[:count]].mean(0)
        dist, nearest = tree.query(root, k=4)
        w = 1.0 / np.maximum(0.05, dist) ** 2
        w /= w.sum()
        roots.append(root)
        anchor_ids.append(cand_head_ids[nearest])
        weights.append(w)
        sides.append(upper)
        groups[group] = group_no
    return all_ids, np.array(roots), np.array(anchor_ids, dtype=np.int32), np.array(weights), np.array(sides), groups


def wet_binding(mesh, eye, head):
    ids = base_binding(mesh, eye)
    head_ids = base_binding(head, eye)
    tree = cKDTree(head.xyz[head_ids])
    dist, nearest = tree.query(mesh.xyz[ids], k=4)
    w = 1.0 / np.maximum(0.06, dist) ** 2
    w /= w.sum(axis=1, keepdims=True)
    return ids, head_ids[nearest], w


def rotate_normals(mesh, ids, rest, local, faces, inv, normal0):
    points = mesh.local.copy()
    points[ids] = local
    tri = points[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    count = inv.max() + 1
    w = inv[faces].ravel()
    total = np.column_stack([np.bincount(w, np.repeat(normal[:, j], 3), minlength=count) for j in range(3)])
    target = unit(total[inv[ids]])
    if normal0 is None:
        return target
    axis = np.cross(normal0, target)
    dot = (normal0 * target).sum(1)
    n = mesh.normals[ids]
    return unit(n + np.cross(axis, n) + np.cross(axis, np.cross(axis, n)) / np.maximum(1.0e-6, 1.0 + dot)[:, None])


def supratarsal_uv_shifts(head, eye, bind_ids):
    """Compute per-vertex UV0 and UV1 shifts from the folded crease/margin to clean preseptal upper-lid skin."""
    rest = head.xyz[bind_ids]
    x, y, z = rest.T
    hi, lo = eye.contour(x)
    upper = y > 0.5 * (hi + lo)
    d = np.where(upper, y - hi, lo - y)
    rest_skin = eye.skin_z(x, y, 0.0, 0.0)
    outer = smooth(-1.55, -0.25, z - rest_skin)
    env, _, d_up_max, _ = eye.mobility_envelope(x, y, hi, lo, upper)

    # Sample clean preseptal reference vertices along each X column at d_ref ~ 5.6..6.8 mm
    all_x, all_y, all_z = head.xyz.T
    ref_cand = (
        (all_x > eye.x[0] - 3.5)
        & (all_x < eye.x[-1] + 3.5)
        & (all_z > eye.center[2] + 4.0)
    )
    cand_idx = np.flatnonzero(ref_cand)
    cx, cy, cz = head.xyz[cand_idx].T
    chi, _ = eye.contour(cx)
    cskin = eye.skin_z(cx, cy, 0.0, 0.0)
    clean_band = (cy - chi >= 6.0) & (cy - chi <= 8.5) & (cz > cskin - 0.6)
    if head.portrait_weight is not None:
        clean_band &= head.portrait_weight[cand_idx] > 0.20
    clean_ids = cand_idx[clean_band]
    if len(clean_ids) < 24:
        clean_ids = cand_idx[(cy - chi >= 5.5) & (cy - chi <= 8.8) & (cz > cskin - 0.8)]

    tree_x = cKDTree(head.xyz[clean_ids, :1])
    _, nn = tree_x.query(x[:, None], k=min(6, len(clean_ids)))
    if nn.ndim == 1:
        nn = nn[:, None]
    ref_uv0 = head.uv[clean_ids[nn]].mean(axis=1)
    duv0 = np.clip(ref_uv0 - head.uv[bind_ids], -0.08, 0.08)

    if head.uv1 is not None:
        ref_uv1 = head.uv1[clean_ids[nn]].mean(axis=1)
        duv1 = np.clip(ref_uv1 - head.uv1[bind_ids], -0.08, 0.08)
    else:
        duv1 = np.zeros_like(duv0)

    _, weld_inv, _, _, _ = eye.head_topo
    ant_mask = eye.anterior_weld_mask[weld_inv[bind_ids]]

    # Full-width lateral mask across medial/lateral canthal crease hood (independent of inner lid-travel taper)
    crease_lat = smooth(eye.x[0] - 4.8, eye.x[0] - 0.6, x) * (1.0 - smooth(eye.x[-1] + 0.6, eye.x[-1] + 4.8, x))
    # Crease/tarsal colour unfold mask: covers 100% of the open double-eyelid groove including lateral/medial hood
    crease_mask = (
        upper
        * crease_lat
        * ant_mask
        * smooth(-0.45, 0.25, d)
        * (1.0 - smooth(7.0, 10.2, d))
    )
    # Waterline rim attenuation mask: suppresses wet mucosal rim flash at full closure
    waterline_mask = (
        env
        * smooth(-1.8, -0.05, z - rest_skin)
        * np.where(upper, 1.0 - smooth(-0.15, 0.55, d), 1.0 - smooth(-0.20, 1.45, d))
    )
    return crease_mask, waterline_mask, duv0, duv1


class Binding:
    def __init__(self, mesh, eye, part, head):
        self.mesh, self.eye, self.part, self.head = mesh, eye, part, head
        self.lashes = part == "Lashes"
        self.wet = part == "Eye Wet"
        if self.lashes:
            self.ids, self.roots, self.anchor_ids, self.weights, self.upper, self.groups = lash_binding(mesh, eye, head)
            self.strands = len(self.roots)
        elif self.wet:
            self.ids, self.wet_host_ids, self.wet_weights = wet_binding(mesh, eye, head)
        else:
            self.ids = base_binding(mesh, eye)
        self.rest = mesh.xyz[self.ids]
        self.invmat = np.linalg.inv(mesh.matrix[:3, :3])
        if not self.lashes:
            _, self.weld = np.unique(np.round(mesh.xyz, 4), axis=0, return_inverse=True)
            active = np.zeros(len(mesh.xyz), bool)
            active[self.ids] = True
            self.faces = mesh.faces[active[mesh.faces].any(1)]
            self.normal0 = rotate_normals(mesh, self.ids, self.rest, mesh.local[self.ids], self.faces, self.weld, None)

    def shape(self, b, p):
        if b == 0.0 and p == 0.0:
            return self.rest, self.mesh.normals[self.ids]

        head_ids, head_wp = self.eye.pose_head_vertices(b, p)
        full_head_posed = self.head.xyz.copy()
        full_head_posed[head_ids] = head_wp

        if self.lashes:
            rest_anchors = (self.head.xyz[self.anchor_ids] * self.weights[:, :, None]).sum(1)
            posed_anchors = (full_head_posed[self.anchor_ids] * self.weights[:, :, None]).sum(1)
            offset = self.rest - rest_anchors[self.groups]

            t = np.clip((self.roots[:, 0] - self.eye.x[0]) / np.ptp(self.eye.x), 0.0, 1.0)
            length = np.linalg.norm(self.rest - self.roots[self.groups], axis=1)

            x = self.roots[:, 0]
            before = self.eye.contour(x - 0.60)
            after = self.eye.contour(x + 0.60)
            y0 = np.where(self.upper, before[0], before[1])
            y1 = np.where(self.upper, after[0], after[1])
            dz = (self.eye.optical_z(x + 0.60, y1) - self.eye.optical_z(x - 0.60, y0)) / 1.20
            tangent = unit(np.column_stack([np.ones(len(x)), 0.68 * (y1 - y0) / 1.20, np.clip(dz, -1.25, 1.25) * 0.78]))
            axis = tangent[self.groups]

            # Moderate root rotation (~36 deg upper, -11 deg lower) with progressive distal J-curl
            # so upper lashes sweep smoothly outward-and-downward over lower lashes without stubby clumping!
            roll = np.where(self.upper, 0.63, -0.19) * b * (0.76 + 0.24 * np.sin(np.pi * t)) - np.where(
                self.upper, 0.30, 0.15
            ) * p * (1.0 - b)
            distal = smooth(0.35, 3.8, length)
            curl_relief = np.where(self.upper[self.groups], 0.40, 0.08) * distal
            angle = roll[self.groups] * (1.0 - curl_relief)
            s, c = np.sin(angle)[:, None], np.cos(angle)[:, None]

            def swing(v):
                return c * v + s * np.cross(axis, v) + (1.0 - c) * axis * (axis * v).sum(1)[:, None]

            wp = posed_anchors[self.groups] + swing(offset)

            # Subtle lateral fan-out and anterior tip J-curl clearance so upper & lower lashes never interpenetrate
            side_sign = 1.0 if self.eye.name == "Left" else -1.0
            fan_x = side_sign * (t[self.groups] - 0.45) * 0.22 * b * distal * self.upper[self.groups]
            wp[:, 0] += fan_x
            wp[:, 2] += 0.24 * smooth(0.25, 0.95, b) * distal * self.upper[self.groups]

            # Smooth per-strand skin clearance (preserving each strand's 3D ribbon profile instead of flattening it!)
            rest_gap = self.rest[:, 2] - self.eye.skin_z(self.rest[:, 0], self.rest[:, 1])
            front = self.eye.skin_z(wp[:, 0], wp[:, 1], b, p)
            needed = np.maximum(0.0, front + 0.14 - wp[:, 2]) * smooth(-0.85, 0.15, rest_gap) * smooth(0.20, 1.2, length)
            strand_lift = np.zeros(self.strands)
            np.maximum.at(strand_lift, self.groups, needed)
            wp[:, 2] += smooth(0.12, 0.88, b) * np.minimum(0.85, strand_lift[self.groups]) * smooth(0.10, 1.15, length)

            basis = self.mesh.matrix[:3, :3]
            n = unit(swing(unit(self.mesh.normals[self.ids] @ basis.T)) @ self.invmat.T)
        elif self.wet:
            rest_host = (self.head.xyz[self.wet_host_ids] * self.wet_weights[:, :, None]).sum(1)
            posed_host = (full_head_posed[self.wet_host_ids] * self.wet_weights[:, :, None]).sum(1)
            wp = self.rest + (posed_host - rest_host)
            # Tuck tear-meniscus mesh cleanly behind the closed skin margins as blink -> 1
            skin_front = self.eye.skin_z(wp[:, 0], wp[:, 1], b, p)
            tuck = smooth(0.32, 0.92, b)
            wp[:, 2] = (1.0 - tuck) * wp[:, 2] + tuck * np.minimum(wp[:, 2] - 0.35, skin_front - 0.32)
            lp = (wp - self.mesh.matrix[:3, 3]) @ self.invmat.T
            n = rotate_normals(self.mesh, self.ids, self.rest, lp, self.faces, self.weld, self.normal0)
        else:
            wp = head_wp
            lp = (wp - self.mesh.matrix[:3, 3]) @ self.invmat.T
            n = rotate_normals(self.mesh, self.ids, self.rest, lp, self.faces, self.weld, self.normal0)
        return wp, n


def cpu_depth(meshes, eyes, bindings):
    result = {}
    for side, e in eyes.items():
        bind = bindings[("Head", side)]
        rows = []
        for b in BLINKS:
            wp, _ = bind.shape(b, 0.0)
            live = bind.mesh.xyz.copy()
            live[bind.ids] = wp
            z = e.render(bind.mesh, live)
            exposed = e.lens_surface > z + 0.012
            rows.append({"blink": float(b), "visibleLensAreaMm2": float(exposed.sum() * SPACING**2)})
        eccentric = []
        for yaw, pitch in [(0.0, 0.0), (0.5, 0.32), (-0.48, -0.30), (0.53, -0.34), (-0.52, 0.36)]:
            wp, _ = bind.shape(1.0, pitch)
            live = bind.mesh.xyz.copy()
            live[bind.ids] = wp
            eye_turn = Rotation.from_euler("y", yaw).as_matrix() @ Rotation.from_euler("x", -pitch).as_matrix()
            lens = (e.lens.xyz - e.center) @ eye_turn.T + e.center
            for angle in [0.0, -30.0, 30.0]:
                camera = Rotation.from_euler("y", -angle, degrees=True).as_matrix()
                headview = (live - e.center) @ camera.T + e.center
                lensview = (lens - e.center) @ camera.T + e.center
                zh = e.render(bind.mesh, headview)
                zl = e.render(e.lens, lensview)
                valid = zl > -100.0
                gap = zh[valid] - zl[valid]
                eccentric.append(
                    {
                        "yaw": yaw,
                        "pitch": pitch,
                        "cameraDegrees": angle,
                        "visiblePixels": int(np.sum(gap < -0.012)),
                        "minimumAxialClearanceMm": float(gap.min()),
                    }
                )
        result[side] = {"neutral": rows, "eccentricClosed": eccentric}
    return result


def export(meshes, eyes, source_sha: str, out_dir: Path):
    CACHE.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    bindings = {
        (part, side): Binding(meshes[part], eye, part, meshes["Head"])
        for part in ("Head", "Lashes", "Eye Wet")
        for side, eye in eyes.items()
    }
    data = bytearray()

    def append(a):
        data.extend(b"\0" * (-len(data) % 4))
        offset = len(data)
        data.extend(np.ascontiguousarray(a).tobytes())
        return offset

    meta = {
        "schema": "scan-eyelids.v6",
        "sourceSHA256": source_sha,
        "unit": "canonical millimetres; local glTF deltas",
        "blink": BLINKS.tolist(),
        "pitch": PITCHES.tolist(),
        "positionScaleLocal": 1.0e-6,
        "normalScale": 1.0 / 16384.0,
        "uvShiftScale": 1.0e-5,
        "eyes": {s: e.summarize() for s, e in eyes.items()},
        "meshes": [],
    }

    for (part, side), bind in bindings.items():
        rec = {
            "mesh": part,
            "side": side,
            "vertexCount": len(bind.mesh.xyz),
            "count": len(bind.ids),
            "indicesOffset": append(bind.ids.astype("<u4")),
            "samples": [],
        }
        probes = bind.ids[np.linspace(0, len(bind.ids) - 1, 5).astype(int)]
        rec["neutralProbes"] = [[int(i), *bind.mesh.local[i].tolist()] for i in probes]
        if part == "Head":
            eye = bind.eye
            x, y, z = bind.rest.T
            hi, lo = eye.contour(x)
            upper = y > (hi + lo) * 0.5
            env, d, d_up_max, _ = eye.mobility_envelope(x, y, hi, lo, upper)
            _, weld_inv, _, _, _ = eye.head_topo
            ant_mask = eye.anterior_weld_mask[weld_inv[bind.ids]]
            crease_lat = smooth(eye.x[0] - 4.8, eye.x[0] - 0.6, x) * (1.0 - smooth(eye.x[-1] + 0.6, eye.x[-1] + 4.8, x))
            zone = np.where(upper, smooth(-0.45, 0.40, d) * (1.0 - smooth(7.6, 11.0, d)), 0.20 * (1.0 - smooth(0.3, 3.2, d)))
            rec["normalMaskOffset"] = append(np.round(255.0 * crease_lat * zone * ant_mask).astype("u1"))

            crease_mask, waterline_mask, duv0, duv1 = supratarsal_uv_shifts(meshes["Head"], eye, bind.ids)
            rec["creaseMaskOffset"] = append(np.round(255.0 * crease_mask).astype("u1"))
            rec["waterlineMaskOffset"] = append(np.round(255.0 * waterline_mask).astype("u1"))
            rec["uvTangentOffset"] = append(np.round(duv0 * 1.0e5).astype("<i2"))
            rec["portraitUvShiftOffset"] = append(np.round(duv1 * 1.0e5).astype("<i2"))

        if bind.lashes:
            rec["strands"] = bind.strands

        for p in PITCHES:
            for b in BLINKS:
                if b == 0.0 and p == 0.0:
                    rec["samples"].append(None)
                    continue
                wp, n = bind.shape(b, p)
                delta = (wp - bind.rest) @ bind.invmat.T
                quantP = np.round(delta / 1.0e-6)
                quantN = np.round((n - bind.mesh.normals[bind.ids]) * 16384.0)
                if np.max(np.abs(quantP)) > 32767:
                    raise ValueError("position quantization overflow")
                rec["samples"].append(append(np.column_stack([quantP, np.clip(quantN, -32767, 32767)]).astype("<i2")))
        meta["meshes"].append(rec)

    meta["byteLength"] = len(data)
    meta["encoding"] = "gzip"
    compressed = gzip.compress(data, compresslevel=6, mtime=0)
    meta["dataSHA256"] = hashlib.sha256(compressed).hexdigest()
    meta["file"] = "scan-eyelids-v6-" + meta["dataSHA256"][:12] + ".bin"
    meta["geometryChecks"] = cpu_depth(meshes, eyes, bindings)

    bin_target = out_dir / meta["file"]
    if not bin_target.exists():
        pending = out_dir / (meta["file"] + ".tmp")
        pending.write_bytes(compressed)
        pending.replace(bin_target)
    pending_json = out_dir / "scan-eyelids-v6.json.tmp"
    pending_json.write_text(json.dumps(meta, indent=2), encoding="utf8")
    pending_json.replace(out_dir / "scan-eyelids-v6.json")

    summary = {
        s: {
            "neutralAreaMm2": [round(x["visibleLensAreaMm2"], 4) for x in v["neutral"]],
            "eccentricMaxExposedPixels": max(x["visiblePixels"] for x in v["eccentricClosed"]),
            "minimumAxialClearanceMm": min(x["minimumAxialClearanceMm"] for x in v["eccentricClosed"]),
        }
        for s, v in meta["geometryChecks"].items()
    }
    print(json.dumps({"bytes": len(compressed), "field": meta["file"], "geometry": summary}, indent=2))


if __name__ == "__main__":
    opts = argparse.ArgumentParser(description="Prepare sparse eyelid, lash, and wetline deformation fields.")
    opts.add_argument("--inspect", action="store_true")
    opts.add_argument("--head-glb", type=Path, default=None, help="Optional custom head GLB path")
    opts.add_argument("--fit-json", type=Path, default=None, help="Optional custom identity-fit.json path")
    opts.add_argument("--out-dir", type=Path, default=RUNTIME, help="Output directory for scan-eyelids-v6.json/.bin")
    args = opts.parse_args()
    meshes, eyes, sha = load_scan(args.head_glb, args.fit_json)
    if args.inspect:
        print(json.dumps({name: e.summarize() for name, e in eyes.items()}, indent=2))
    else:
        export(meshes, eyes, sha, args.out_dir)
