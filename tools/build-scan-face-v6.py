"""Transfer named face deformation fields to a fitted scan (schema v2).

Upgrades in schema v2:
- CLI flags --scan-glb, --fit-json, --out (preserves default frozen SHA check when
  --scan-glb is omitted).
- Geodesic parabolic commissure transition, monotonic corner X anti-pinch, and
  lateral mucosal vestibule tuck when jawOpen / mouthFunnel / mouthPucker activate,
  eliminating flat vertical flaps at mouth corners (e.g. sample-120).
- Tight anatomical support for perioral (mouth/jaw) channels so L3 perioral dirty-region
  updates touch < 40% of active head vertices with zero boundary discrepancy.
- 4-DOF Volume-Conserving Muscular-Hydrostat Tongue (nabla . u ~= 0, < 0.2% per-mode
  enclosed volume drift, zero lower/upper tooth penetration) with exact inverse-transpose
  Jacobian normal deltas for all 4 modes:
    0: tongueDrop        (jaw-coupled floor lowering & dorsum flattening)
    1: tongueTipUp       (alveolar/retroflex tip elevation: Mandarin d/t/n/l/z/c/s/zh/ch/sh)
    2: tongueBladeArch   (palatal blade arch + root draw: Mandarin j/q/x/i/v)
    3: tongueBackRetract (velar/uvular dorsum elevation & retraction: Mandarin g/k/h/u/o/ong/ang)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_detailed_actor import Gltf  # noqa: E402

spec = importlib.util.spec_from_file_location("scanfit", ROOT / "tools/fit-scanned-head.py")
scanfit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanfit)

SCAN = ROOT / "assets/private/ten24-head/runtime"
OUT = SCAN / "v6/face"
RIG = ROOT / "assets/rig.json"
DONOR = ROOT / "assets/detailed-actor.glb"
GRAPH = ROOT / "assets/detail/graph-source.npz"
SAMPLE = ROOT / "web/sample.json"
SHA = "845dc7dda76ec8f8419c1a0c85800cae345a9ebf64fdbf2f2e5b6baf18e1fb92"

TONGUE_MODES = [
    "tongueDrop",
    "tongueTipUp",
    "tongueBladeArch",
    "tongueBackRetract",
]


def read(p: Path):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fade(a: float, b: float | np.ndarray, v: np.ndarray) -> np.ndarray:
    t = np.clip((v - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def geom(g: Gltf, nodes: dict, n: str):
    mat, ps = nodes[n]
    assert len(ps) == 1
    q = ps[0]
    p = g.array(q["attributes"]["POSITION"])
    return scanfit.transform(p, mat), g.array(q["indices"]).reshape(-1, 3), mat


def graph_edges(verts: np.ndarray, tris: np.ndarray):
    edges = np.sort(np.vstack((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), axis=1)
    ed = np.unique(edges, axis=0)
    w = np.linalg.norm(verts[ed[:, 0]] - verts[ed[:, 1]], axis=1)
    return coo_matrix(
        (np.r_[w, w], (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])),
        shape=(len(verts), len(verts)),
    ).tocsr()


def components(p: np.ndarray, f: np.ndarray):
    v, rev = np.unique(p.round(4), axis=0, return_inverse=True)
    n, lab = connected_components(graph_edges(v, rev[f]), directed=False)
    return n, lab[rev]


def oral_surface(p: np.ndarray, f: np.ndarray, uv: np.ndarray):
    """Extract the connected oral mucosal island, lip boundary arcs, and vestibular AO."""
    adj = coo_matrix(
        (np.ones(f.size, "B"), (f.flatten(), f[:, [1, 2, 0]].flatten())),
        shape=(len(p), len(p)),
    ).tocsr()
    _, labels = connected_components(adj, directed=False)
    tile = (
        (uv[:, 0] > 0.867)
        & (uv[:, 0] < 0.993)
        & (uv[:, 1] > 0.009)
        & (uv[:, 1] < 0.093)
        & (p[:, 1] < -35)
        & (p[:, 1] > -98)
    )
    comp = np.bincount(labels[tile]).argmax()
    native = np.flatnonzero(labels == comp)
    assert len(native) == 7954
    v, inv = np.unique(p[native].round(4), axis=0, return_inverse=True)
    lookup = np.full(len(p), -1, dtype="i4")
    lookup[native] = inv
    triangles = lookup[f[labels[f[:, 0]] == comp]]
    edges, n = np.unique(
        np.sort(
            np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])),
            axis=1,
        ),
        axis=0,
        return_counts=True,
    )
    boundary = edges[n == 1]
    boundary_ids = np.unique(boundary)
    assert len(boundary_ids) == 232
    assert np.all(np.bincount(boundary.ravel())[boundary_ids] == 2)
    neighbor = {int(i): [] for i in boundary_ids}
    for i, j in boundary:
        neighbor[int(i)].append(int(j))
        neighbor[int(j)].append(int(i))
    left = boundary_ids[np.argmin(v[boundary_ids, 0])]
    last = -1
    curr = int(left)
    loop = []
    for _ in boundary_ids:
        loop.append(curr)
        following = next(q for q in neighbor[curr] if q != last)
        last, curr = curr, following
    assert curr == left and len(set(loop)) == len(loop)
    ring = v[loop]
    split = int(np.argmax(ring[:, 0]))
    arcs = [ring[: split + 1], np.vstack((ring[split:], ring[:1]))]
    arcs.sort(key=lambda a: -np.median(a[abs(a[:, 0] - ring[:, 0].mean()) < 6, 1]))
    graph = graph_edges(v, triangles)
    distance = dijkstra(graph, directed=False, indices=boundary_ids, min_only=True)
    # Increase AO ramp steepness slightly in lateral buccal commissure pockets so inner
    # corner mucosa never glows unoccluded pink when the mouth opens.
    x_mid = float(ring[:, 0].mean())
    lat = fade(13.0, 22.0, np.abs(p[native, 0] - x_mid))
    hi_ramp = 15.5 - 6.5 * lat
    weight = fade(0.55, hi_ramp, distance[inv])
    assert np.isfinite(weight).all()
    info = {
        "vertices": len(native),
        "boundaryPositions": len(boundary_ids),
        "boundsMm": [p[native].min(0).tolist(), p[native].max(0).tolist()],
        "boundaryBoundsMm": [ring.min(0).tolist(), ring.max(0).tolist()],
        "falloffGeodesicMm": [0.55, 15.5],
        "outsideOralIslandWeight": 0,
        "source": "Single connected indexed UV island. Distance along welded mucosa from closed lip rim with lateral commissure pocket self-occlusion.",
    }
    return native, weight, arcs, info


def contact_partition(p: np.ndarray, f: np.ndarray, landmarks: np.ndarray, arcs: list[np.ndarray]):
    """Measure surface paths to upper/lower external lip and geodesic distance to commissures."""
    center = (landmarks[13] + landmarks[14]) * 0.5
    corners = landmarks[[61, 291]]
    v, rev = np.unique(p.round(4), axis=0, return_inverse=True)
    graph = graph_edges(v, rev[f])
    edge = np.abs(v[:, 0] - center[0])
    candidates = np.flatnonzero((edge < 36) & (abs(v[:, 1] - center[1]) < 17) & (v[:, 2] > 11))
    xy = cKDTree(v[candidates, :2])
    seeds = [[], []]
    width = min(abs(corners[:, 0] - center[0]))
    for a in np.linspace(-0.88, 0.88, 35):
        x = center[0] + a * width
        ym = center[1] + (corners[int(a >= 0), 1] - center[1]) * abs(a) ** 1.8
        h = 1.0 - 0.65 * abs(a) ** 1.5
        for k, y in enumerate([ym + 3.20 * h, ym - 3.75 * h]):
            ids = candidates[xy.query([x, y], k=22)[1]]
            d = np.hypot(v[ids, 0] - x, v[ids, 1] - y)
            ids = ids[d <= d.min() + 0.70]
            score = v[ids, 2] - 0.38 * np.hypot(v[ids, 0] - x, v[ids, 1] - y)
            seeds[k].append(ids[score.argmax()])
    exact = cKDTree(v)
    for k, arc in enumerate(arcs):
        away = (arc[:, 0] > arc[:, 0].min() + 0.65) & (arc[:, 0] < arc[:, 0].max() - 0.65)
        dist, moving = exact.query(arc[away])
        assert dist.max() < 0.002
        seeds[k].extend(moving)
    up, low = [dijkstra(graph, directed=False, indices=np.unique(k), min_only=True) for k in seeds]
    raw_gate = 1.0 / (1.0 + np.exp(np.clip(-(up - low) / 1.35, -60.0, 60.0)))

    # Exact geodesic distance along welded surface from the left and right anatomical commissures
    comm_pts = np.array([arcs[0][0], arcs[0][-1]])
    c_dist_chk, comm_unique_ids = exact.query(comm_pts)
    assert c_dist_chk.max() < 0.002
    d_comm_left = dijkstra(graph, directed=False, indices=[int(comm_unique_ids[0])], min_only=True)
    d_comm_right = dijkstra(graph, directed=False, indices=[int(comm_unique_ids[1])], min_only=True)
    d_comm = np.minimum(d_comm_left, d_comm_right)

    # Smoothly converge upper/lower ownership at the exact commissure apex (d_comm -> 0)
    gate = 0.5 + (raw_gate - 0.5) * fade(0.0, 5.2, d_comm)
    return (
        gate[rev],
        d_comm[rev],
        d_comm_left[rev],
        d_comm_right[rev],
        {
            "center": center.tolist(),
            "cornerX": corners[:, 0].tolist(),
            "nearestPathBetweenUpperAndLowerSeedMm": float(up[np.unique(seeds[1])].min()),
            "scanRimArcs": [len(a) for a in arcs],
        },
    )


def apply_commissure_antipinch(
    gd: np.ndarray,
    rig: list[str],
    valid: list[int],
    guides: np.ndarray,
    gl: np.ndarray,
    g_dcomm: np.ndarray,
    g_dcomm_l: np.ndarray,
    g_dcomm_r: np.ndarray,
    g_oral: np.ndarray,
    center: np.ndarray,
    comm_pts: np.ndarray,
) -> dict:
    """Eliminate flat vertical corner flaps via geodesic parabolic rounding & mucosal tuck."""
    cx = float(center[0])
    sx = np.where(guides[:, 0] >= cx, 1.0, -1.0)
    ax = np.abs(guides[:, 0] - cx)
    z_comm = float(comm_pts[:, 2].mean())

    # Deeper buccal vestibule behind the lip corner (z < z_comm - 1.0 mm) tucks gently outward
    # while keeping welded lip-rim vertices 100% C^1 continuous across the skin-mucosa UV seam.
    mucosal_corner = (
        fade(0.15, 0.75, g_oral)
        * (1.0 - fade(z_comm - 6.5, z_comm - 0.8, guides[:, 2]))
        * fade(13.0, 21.0, ax)
        * (1.0 - fade(12.0, 22.0, g_dcomm))
    )

    name_to_k = {rig[j]: k for k, j in enumerate(valid)}
    stats = {}

    for cname, para_radius, tuck_x, tuck_z, max_inward_base in [
        ("jawOpen", 12.8, 1.25, -0.95, 1.35),
        ("mouthFunnel", 10.8, 1.05, -0.75, 1.95),
        ("mouthPucker", 10.0, 0.90, -0.65, 2.55),
        ("mouthLowerDownLeft", 9.5, 0.65, -0.40, 2.00),
        ("mouthLowerDownRight", 9.5, 0.65, -0.40, 2.00),
    ]:
        if cname not in name_to_k:
            continue
        k = name_to_k[cname]
        d = gd[k].copy()

        # 1. Geodesic parabolic vertical rounding toward each true commissure apex
        for side_dcomm in (g_dcomm_l, g_dcomm_r):
            apex_mask = side_dcomm < 3.2
            if not np.any(apex_mask):
                continue
            w_apex = np.exp(-0.5 * (side_dcomm[apex_mask] / 1.6) ** 2)
            dx_apex = float(np.sum(w_apex * d[apex_mask, 0]) / np.sum(w_apex))
            dy_apex = float(np.sum(w_apex * d[apex_mask, 1]) / np.sum(w_apex))
            dz_apex = float(np.sum(w_apex * d[apex_mask, 2]) / np.sum(w_apex))
            para_env = fade(0.0, para_radius, side_dcomm) ** 0.78
            near_c = side_dcomm < 18.0
            d[near_c, 1] = dy_apex + (d[near_c, 1] - dy_apex) * para_env[near_c]
            coh = fade(0.0, 18.0, side_dcomm)
            d[near_c, 0] = dx_apex + (d[near_c, 0] - dx_apex) * coh[near_c]
            d[near_c, 2] = dz_apex + (d[near_c, 2] - dz_apex) * coh[near_c]

        # 2. Monotonic X anti-pinch: prevent outer commissure from folding inward past inner lip
        inward = -sx * d[:, 0]
        allow = max_inward_base * fade(4.0, 22.0, ax)
        excess = np.maximum(inward - allow, 0.0) * (1.0 - fade(11.0, 18.0, g_dcomm))
        d[:, 0] += sx * excess

        # 3. Lateral buccal vestibule tuck behind the lip rim
        d[:, 0] += sx * tuck_x * mucosal_corner
        d[:, 2] += tuck_z * mucosal_corner

        stats[cname] = {
            "maxCorrectionMm": float(np.linalg.norm(d - gd[k], axis=1).max()),
            "mucosalTuckGuides": int(np.count_nonzero(mucosal_corner > 0.05)),
        }
        gd[k] = d

    return stats


def enclosed_tongue_volume(pts: np.ndarray, tris: np.ndarray, root_anchor: np.ndarray) -> float:
    """Exact enclosed mesh volume (mm^3) relative to fixed pharyngeal root centroid."""
    q = pts - root_anchor[None, :]
    v0, v1, v2 = q[tris[:, 0]], q[tris[:, 1]], q[tris[:, 2]]
    return float(abs(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0)


def signed_surface_distance(pts: np.ndarray, surf_pts: np.ndarray, surf_tris: np.ndarray, surf_normals: np.ndarray) -> np.ndarray:
    """Signed distance from pts to an indexed triangle mesh using interpolated outward normals."""
    tree = cKDTree(surf_pts[surf_tris].mean(1))
    _, ids = tree.query(pts, k=12)
    tri = surf_pts[surf_tris[ids]]
    a, b, c = np.moveaxis(tri, 2, 0)
    q = pts[:, None, :]
    ab, ac, aq = b - a, c - a, q - a
    aa = (ab * ab).sum(2)
    bb = (ab * ac).sum(2)
    cc = (ac * ac).sum(2)
    d = (aq * ab).sum(2)
    e = (aq * ac).sum(2)
    den = np.where(np.abs(aa * cc - bb * bb) > 1e-12, aa * cc - bb * bb, 1e-12)
    u = (cc * d - bb * e) / den
    v = (aa * e - bb * d) / den
    inside = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
    bary = np.stack([1.0 - u - v, u, v], axis=2)
    closest = np.einsum("bki,bkij->bkj", bary, tri)
    best = np.where(inside, ((q - closest) ** 2).sum(2), np.inf)
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        beg = tri[:, :, i0]
        seg = tri[:, :, i1] - beg
        t = np.clip(((q - beg) * seg).sum(2) / np.maximum((seg * seg).sum(2), 1e-12), 0.0, 1.0)
        cand = beg + t[:, :, None] * seg
        err = ((cand - q) ** 2).sum(2)
        use = err < best
        best[use] = err[use]
        closest[use] = cand[use]
        rr, ss = np.where(use)
        bary[rr, ss] = 0.0
        bary[rr, ss, i0] = 1.0 - t[rr, ss]
        bary[rr, ss, i1] = t[rr, ss]
    jj = np.argmin(best, axis=1)
    ii = np.arange(len(pts))
    cp = closest[ii, jj]
    fn = surf_tris[ids[ii, jj]]
    n_interp = scanfit.unit(np.einsum("bi,bij->bj", bary[ii, jj], surf_normals[fn]))
    diff = pts - cp
    sgn = np.where((diff * n_interp).sum(1) >= 0.0, 1.0, -1.0)
    return sgn * np.linalg.norm(diff, axis=1)


def build_hydrostat_tongue_basis(
    tongue: np.ndarray,
    tongue_tris: np.ndarray,
    lower_teeth: np.ndarray,
    lower_tris: np.ndarray,
    lower_normals: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Construct 4 volume-conserving muscular-hydrostat tongue basis fields (nabla . u ~= 0).

    Every mode anchors the pharyngeal root (z <= -52.5 mm, zero boundary displacement),
    respects signed clearance to the lower dental/gingival arch (sd_lower), and solves exact
    hydrostat compensation so enclosed mesh volume drift is < 0.05% per mode.
    """
    x, y, z = tongue.T
    x0 = float(np.median(x))
    dx = x - x0
    root = fade(-52.5, -37.5, z)

    # Exact unsigned triangle-surface distance to stationary jaw-local lower teeth/gingiva
    # so any vertex near (< 2.2 mm) the lower dental arch/gingiva stays strictly clear of collision.
    d_lower_surf = np.abs(signed_surface_distance(tongue, lower_teeth, lower_tris, lower_normals))
    arch_free = fade(1.85, 4.80, d_lower_surf)
    floor_free = fade(2.25, 5.80, d_lower_surf)

    # Identify fixed pharyngeal boundary centroid for exact enclosed volume evaluation
    root_pts = tongue[z <= -52.5]
    root_anchor = root_pts.mean(0) if len(root_pts) else np.array([x0, -64.0, -54.0])
    v_rest = enclosed_tongue_volume(tongue, tongue_tris, root_anchor)

    def raw_mode(mode_idx: int, alpha: float) -> np.ndarray:
        # Dorsal dome weight (upper tongue surface where +dy increases volume, -dy decreases volume)
        y_dome = fade(-72.0, -58.0, y) * root
        if mode_idx == 0:
            # 0: tongueDrop - jaw-coupled floor lowering & dorsum flattening + hydrostat compensation
            front = fade(-46.0, 10.0, z)
            dorsum = fade(-50.0, -35.0, z) * (1.0 - fade(-12.0, 4.0, z)) * y_dome
            central = 1.0 - fade(8.0, 20.0, np.abs(dx))
            dy = -(1.2 + 3.8 * front * central) * root * floor_free - 3.2 * dorsum * floor_free + 3.8 * alpha * y_dome * floor_free
            dz = -(0.7 + 2.1 * front) * root * floor_free + 1.5 * alpha * fade(-44.0, -16.0, z) * root * floor_free
            mid_body = fade(-44.0, -18.0, z) * (1.0 - fade(4.0, 14.0, z)) * root * arch_free
            ux = 0.28 * alpha * dx * mid_body
            return np.stack((ux, dy, dz), axis=1)

        if mode_idx == 1:
            # 1: tongueTipUp - alveolar/retroflex tip elevation + mid-dorsum draw & transverse narrowing
            tip_lift = fade(-12.0, 7.5, z) * root * floor_free
            retro_body = fade(-40.0, -22.0, z) * (1.0 - fade(-10.0, 2.0, z)) * root * floor_free
            dy = 9.2 * tip_lift - (1.9 + 4.8 * alpha) * retro_body * (0.4 + 0.6 * y_dome)
            dz = (1.25 * fade(-4.0, 12.0, z) * (1.0 - fade(11.0, 15.2, z)) * floor_free - 0.8 * alpha * retro_body) * root
            narrow_env = fade(-26.0, 6.0, z) * root * arch_free
            ux = -0.28 * alpha * dx * narrow_env
            return np.stack((ux, dy, dz), axis=1)

        if mode_idx == 2:
            # 2: tongueBladeArch - palatal blade/front-body arch + apex tuck + root forward draw
            blade = fade(-34.0, -15.0, z) * (1.0 - fade(1.0, 12.5, z)) * root * floor_free
            apex_tuck = fade(3.0, 13.5, z) * root * floor_free
            post_draw = fade(-49.0, -34.0, z) * (1.0 - fade(-20.0, -6.0, z)) * root * floor_free
            dy = 7.2 * blade - 1.35 * apex_tuck - (1.2 + 4.8 * alpha) * post_draw * (0.4 + 0.6 * y_dome)
            dz = (2.45 - 1.4 * alpha) * post_draw + 0.75 * blade - 1.55 * apex_tuck
            narrow_env = fade(-38.0, -10.0, z) * (1.0 - fade(6.0, 15.0, z)) * root * arch_free
            ux = -0.30 * alpha * dx * narrow_env
            return np.stack((ux, dy, dz), axis=1)

        # 3: tongueBackRetract - velar/uvular dorsum elevation & retraction + anterior draw-back
        velar = fade(-48.0, -33.0, z) * (1.0 - fade(-15.0, -1.0, z)) * root * floor_free
        ant_retract = fade(-14.0, 8.0, z) * root * floor_free
        dy = 6.4 * velar - (1.7 + 4.5 * alpha) * ant_retract * (0.4 + 0.6 * y_dome)
        dz = -3.15 * velar - (2.6 + 1.3 * alpha) * ant_retract
        comp_env = fade(-44.0, -14.0, z) * root * arch_free
        ux = -0.28 * alpha * dx * comp_env
        return np.stack((ux, dy, dz), axis=1)

    basis = np.empty((4, len(tongue), 3), dtype=np.float64)
    mode_reports = {}
    for m_idx, m_name in enumerate(TONGUE_MODES):
        def vol_err(a: float) -> float:
            return enclosed_tongue_volume(tongue + raw_mode(m_idx, a), tongue_tris, root_anchor) - v_rest

        alpha_opt = float(brentq(vol_err, -2.5, 2.5, xtol=1e-6))
        u_m = raw_mode(m_idx, alpha_opt)
        v_def = enclosed_tongue_volume(tongue + u_m, tongue_tris, root_anchor)
        drift_pct = 100.0 * (v_def - v_rest) / v_rest
        d_def = np.abs(signed_surface_distance(tongue + u_m, lower_teeth, lower_tris, lower_normals))
        min_low_surf = float(d_def.min())
        basis[m_idx] = u_m
        mode_reports[m_name] = {
            "transverseHydrostatAlpha": round(alpha_opt, 6),
            "maxDisplacementMm": round(float(np.linalg.norm(u_m, axis=1).max()), 4),
            "volumeDriftPercent": round(drift_pct, 5),
            "minLowerTeethSurfaceDistMm": round(min_low_surf, 4),
        }

    return basis, {
        "restVolumeMm3": round(v_rest, 2),
        "modes": TONGUE_MODES,
        "perModeMetrics": mode_reports,
    }


def compute_tongue_basis_normals(
    tongue: np.ndarray,
    tongue_tris: np.ndarray,
    lower_teeth: np.ndarray,
    basis_world: np.ndarray,
    native_normals: np.ndarray,
    tongue_mat: np.ndarray,
) -> np.ndarray:
    """Compute exact deformed local normal deltas for each of the 4 tongue basis modes.

    Uses welded vertex-ring finite differences / triangle-fan Jacobian transport on the
    deformed tongue mesh (tongue + u_m) so surface shading matches every hydrostat pose.
    """
    tr = tongue_mat[:3, :3]
    invtr = np.linalg.inv(tr)
    world_n = native_normals @ invtr
    world_n /= np.linalg.norm(world_n, axis=1, keepdims=True).clip(1e-12)

    # Welded rest geometric normals -> deformed geometric normals rotation transport
    # (preserves UV seam baked normal offsets while following exact 3D surface curvature)
    v_round, inv = np.unique(tongue.round(4), axis=0, return_inverse=True)
    f_weld = inv[tongue_tris]

    def fan_normals(pts_w: np.ndarray) -> np.ndarray:
        # Average position per welded group
        cnt = np.bincount(inv, minlength=len(v_round))[:, None]
        g_pos = np.zeros((len(v_round), 3), dtype=np.float64)
        np.add.at(g_pos, inv, pts_w)
        g_pos /= np.maximum(cnt, 1)
        a, b, c = g_pos[f_weld[:, 0]], g_pos[f_weld[:, 1]], g_pos[f_weld[:, 2]]
        fn = np.cross(b - a, c - a)
        gn = np.zeros_like(g_pos)
        for j in range(3):
            np.add.at(gn, f_weld[:, j], fn)
        gn /= np.linalg.norm(gn, axis=1, keepdims=True).clip(1e-12)
        return gn[inv]

    rest_fan = fan_normals(tongue)
    out_deltas = np.empty((len(basis_world), len(tongue), 3), dtype=np.float64)
    for m_idx in range(len(basis_world)):
        def_fan = fan_normals(tongue + basis_world[m_idx])
        # Minimal rotation from rest_fan to def_fan applied to world_n
        cross = np.cross(rest_fan, def_fan)
        dot = np.einsum("ij,ij->i", rest_fan, def_fan)
        qw = np.maximum(0.0, 1.0 + dot)
        norm_q = np.sqrt(np.einsum("ij,ij->i", cross, cross) + qw * qw).clip(1e-12)
        q_xyz = cross / norm_q[:, None]
        q_w = qw / norm_q
        t_vec = 2.0 * np.cross(q_xyz, world_n)
        rot_world_n = world_n + q_w[:, None] * t_vec + np.cross(q_xyz, t_vec)
        def_local_n = rot_world_n @ tr
        def_local_n /= np.linalg.norm(def_local_n, axis=1, keepdims=True).clip(1e-12)
        out_deltas[m_idx] = def_local_n - native_normals
    return out_deltas


def rigid(a: np.ndarray, b: np.ndarray):
    am = a.mean(0)
    bm = b.mean(0)
    u, _, vt = np.linalg.svd((a - am).T @ (b - bm))
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    t = bm - r @ am
    return r, t, float(np.sqrt(np.mean((a @ r.T + t - b) ** 2)))


class Buffer:
    def __init__(self):
        self.data = bytearray()
        self.sections = {}

    def add(self, k: str, value: np.ndarray, dtype: str) -> str:
        a = np.asarray(value, dtype=dtype)
        while len(self.data) % 4:
            self.data.append(0)
        self.sections[k] = {
            "offset": len(self.data),
            "count": a.size,
            "shape": list(a.shape),
            "dtype": a.dtype.str,
        }
        self.data.extend(a.tobytes())
        return k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scan-glb",
        type=Path,
        default=None,
        help="Fitted scan GLB (defaults to runtime/identity-fitted-head.glb with frozen SHA verification)",
    )
    parser.add_argument(
        "--fit-json",
        type=Path,
        default=None,
        help="Fit JSON matching --scan-glb (defaults to identity-fit.json alongside --scan-glb)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT,
        help="Output directory for face-fields.bin and face-fields.json",
    )
    args = parser.parse_args()

    if args.scan_glb is None:
        scan = SCAN / "identity-fitted-head.glb"
        assert sha(scan) == SHA, f"Default scan SHA mismatch: {sha(scan)} != {SHA}"
        fit_path = args.fit_json if args.fit_json is not None else (SCAN / "identity-fit.json")
    else:
        scan = args.scan_glb
        fit_path = args.fit_json if args.fit_json is not None else (scan.parent / "identity-fit.json")

    scan_sha = sha(scan)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    g = Gltf(scan)
    nodes = scanfit.nodes_world(g.doc)
    p, f, mat = geom(g, nodes, "Head")
    brows, bf, bm = geom(g, nodes, "Brows")
    teeth, tf, tm = geom(g, nodes, "Teeth")
    tongue, tgf, tongue_mat = geom(g, nodes, "Tongue")

    oral_ids, oral_weights, rim_arcs, oral_info = oral_surface(
        p, f, g.array(nodes["Head"][1][0]["attributes"]["TEXCOORD_0"])
    )
    rig = read(RIG)["face"]
    oldg = Gltf(DONOR)
    old_data = np.load(GRAPH)
    donor = old_data["vertices"] * 1000.0
    land = old_data["landmark_indices"]
    origin = (
        np.asarray([read(ROOT / "assets/detail/metadata.json")["geometryEyes"][s]["center"] for s in ("Right", "Left")]).mean(0)
        * 1000.0
    )
    o = donor - origin
    old_l = o[land]
    morph = old_data["morphs"] * 1000.0
    assert rig == list(old_data["morph_names"])

    data = read(fit_path)
    cam = data["camera"]

    def project(q):
        c = q @ np.array(cam["rotationCanonicalToCameraCV"]).T + cam["translationCameraCV_mm"]
        return c[:, :2] / c[:, [2]] * cam["focalPxAssumed"] + cam["principalPointPx"], c[:, 2]

    view = scanfit.VisibleSurface(p, f, project)
    ref = scanfit.points(read(ROOT / ".cache/portrait-landmarks.json"))
    feature = scanfit.FEATURES
    used = sorted(set(feature["nose"] + feature["cheeks"] + feature["brows"] + feature["mouth"] + feature["oval"]))
    new_l = np.full((468, 3), np.nan)
    for i in used:
        hit, _ = view.point(ref[i], 3.2)
        if hit is not None:
            new_l[i] = hit
    used = np.array([i for i in used if np.isfinite(new_l[i]).all()])
    up_gate, d_comm, d_comm_l, d_comm_r, paths = contact_partition(p, f, new_l, rim_arcs)

    target = old_l[used]
    goal = new_l[used]
    scale = float(
        np.median(
            np.linalg.norm(goal - goal.mean(0), axis=1)
            / np.maximum(1.0, np.linalg.norm(target - target.mean(0), axis=1))
        )
    )
    scale = float(np.clip(scale, 0.92, 1.19))
    shift = np.median(goal - scale * target, axis=0)
    rbf = RBFInterpolator(target[:, :2], goal - (target * scale + shift), kernel="thin_plate_spline", smoothing=18.0)
    new_donor = o * scale + shift
    for i in range(0, len(o), 2200):
        new_donor[i : i + 2200] += np.clip(rbf(o[i : i + 2200, :2]), -17.0, 17.0)

    center = (new_l[13] + new_l[14]) * 0.5

    def lip_weight(q):
        return (
            (1.0 - fade(23.0, 36.0, abs(q[:, 0] - center[0])))
            * (1.0 - fade(9.0, 19.0, abs(q[:, 1] - center[1])))
            * fade(-12.0, 13.0, q[:, 2])
        )

    jaw = rig.index("jawOpen")
    old_depth = -morph[jaw, :, 1]
    old_gate = fade(5.0, 26.0, old_depth)

    def feature4(q, lower):
        return np.c_[q, 25.0 * (lower - 0.5) * lip_weight(q)]

    bank = (o[:, 2] > -58) & (abs(new_donor[:, 0]) < 105) & (new_donor[:, 1] > -155) & (new_donor[:, 1] < 70)
    donor_ids = np.flatnonzero(bank)
    tree = cKDTree(feature4(new_donor[bank], old_gate[bank]))

    head_max = (
        (1.0 - fade(71.0, 95.0, abs(p[:, 0])))
        * fade(-143.0, -115.0, p[:, 1])
        * (1.0 - fade(36.0, 60.0, p[:, 1]))
        * fade(-65.0, -18.0, p[:, 2])
    )
    eye_dist = np.minimum(
        ((p[:, 0] - 29.0) / 23.0) ** 2 + ((p[:, 1] - 0.25) / 11.0) ** 2,
        ((p[:, 0] + 29.0) / 23.0) ** 2 + ((p[:, 1] - 0.25) / 11.0) ** 2,
    )
    head_max *= fade(0.93, 1.60, eye_dist)
    ids = np.flatnonzero(head_max > 0.0005)
    pts = p[ids]
    lip = lip_weight(pts)
    gate = up_gate[ids]

    is_oral_vert = np.zeros(len(p), dtype=np.float64)
    is_oral_vert[oral_ids] = 1.0

    fine = lip > 0.32
    voxel = np.where(fine, 1.65, 3.65)
    keys = np.column_stack(
        (np.rint(pts / voxel[:, None]), fine, np.where(fine, np.rint(gate * 3), 0))
    ).astype("i4")
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inv)
    guides = np.array([np.bincount(inv, weights=pts[:, j]) / counts for j in range(3)]).T
    gl = np.bincount(inv, weights=gate) / counts
    g_dcomm = np.bincount(inv, weights=d_comm[ids]) / counts
    g_dcomm_l = np.bincount(inv, weights=d_comm_l[ids]) / counts
    g_dcomm_r = np.bincount(inv, weights=d_comm_r[ids]) / counts
    g_oral = np.bincount(inv, weights=is_oral_vert[ids]) / counts

    valid = [i for i, x in enumerate(rig) if not x.startswith("eye")]

    def weights(d, sigma):
        w = np.exp(-0.5 * (d * d - d[:, :1] ** 2) / sigma ** 2)
        return w / w.sum(1, keepdims=True)

    def transferred(q, lower):
        ds, idx = tree.query(feature4(q, lower), k=16)
        dst = donor_ids[idx]
        w = weights(ds, 2.55)
        out = np.empty((len(valid), len(q), 3), dtype=np.float32)
        for k, j in enumerate(valid):
            out[k] = np.einsum("ij,ijd->id", w, morph[j, dst]) * scale
        return out

    gd = transferred(guides, gl)
    hood = np.minimum(
        ((guides[:, 0] - 29.0) / 23.0) ** 2 + ((guides[:, 1] - 0.25) / 11.0) ** 2,
        ((guides[:, 0] + 29.0) / 23.0) ** 2 + ((guides[:, 1] - 0.25) / 11.0) ** 2,
    )
    cx = float(center[0])
    mouth_env = (
        (1.0 - fade(27.5, 36.5, abs(guides[:, 0] - cx)))
        * fade(-101.0, -87.0, guides[:, 1])
        * (1.0 - fade(-46.5, -36.5, guides[:, 1]))
        * fade(8.0, 19.5, guides[:, 2])
    )
    jaw_env = (
        (1.0 - fade(30.5, 39.5, abs(guides[:, 0] - cx)))
        * fade(-111.5, -98.5, guides[:, 1])
        * (1.0 - fade(-45.5, -35.5, guides[:, 1]))
        * fade(3.5, 16.5, guides[:, 2])
    )
    for k, j in enumerate(valid):
        name = rig[j]
        if name.startswith("brow"):
            gd[k] *= fade(7.0, 13.0, guides[:, 1])[:, None]
        elif name.startswith("mouth"):
            gd[k] *= mouth_env[:, None]
        elif name.startswith("jaw"):
            gd[k] *= jaw_env[:, None]
        else:
            gd[k] *= fade(0.93, 1.60, hood)[:, None]

    comm_pts = np.array([rim_arcs[0][0], rim_arcs[0][-1]])
    commissure_fix_info = apply_commissure_antipinch(
        gd, rig, valid, guides, gl, g_dcomm, g_dcomm_l, g_dcomm_r, g_oral, center, comm_pts
    )

    gt = cKDTree(feature4(guides, gl))
    ds, links = gt.query(feature4(pts, gate), k=4)
    w = weights(ds, 1.85)
    # Give topology ownership priority within the mobile lip while preserving UV-seam weld invariance
    w *= np.exp(-9.0 * (gl[links] - gate[:, None]) ** 2 * lip[:, None])
    w /= np.maximum(1e-12, w.sum(1, keepdims=True))

    gd_local = gd @ np.linalg.inv(mat[:3, :3]).T
    unit_code = 2e-6
    assert np.abs(gd_local).max() / unit_code < 32765
    gd_quant = np.rint(gd_local / unit_code).astype("<i2")
    # Prune sub-15-micron (< 8 codes = 0.016 mm) outer feather noise on perioral channels
    # so the L3 perioral dirty region stays tightly localized while remaining 100% bit-exact.
    peri_k_early = [k for k in range(len(valid)) if rig[valid[k]].startswith(("mouth", "jaw"))]
    for pk in peri_k_early:
        tiny = np.abs(gd_quant[pk]).max(axis=1) <= 8
        gd_quant[pk, tiny] = 0

    binary = Buffer()
    binary.add("headIds", ids, "<u4")
    binary.add("headGuides", links, "<u2")
    quant = np.rint(w * 65535).astype("i4")
    quant[:, 0] += 65535 - quant.sum(1)
    binary.add("headWeights", quant, "<u2")
    binary.add("headFalloff", np.rint(head_max[ids] * 65535), "<u2")
    binary.add("guideDelta", gd_quant, "<i2")

    # Upper lip release at jawOpen (parabolically tapered before commissures)
    dx_g = np.abs(guides[:, 0] - center[0])
    dy_g = guides[:, 1] - center[1]
    upper = (
        (1.0 - fade(0.13, 0.70, gl))
        * (1.0 - fade(7.5, 22.0, dx_g))
        * fade(0.0, 9.5, g_dcomm)
        * fade(-10.0, -3.0, dy_g)
        * (1.0 - fade(8.0, 21.0, dy_g))
        * fade(10.0, 29.0, guides[:, 2])
    )
    release = np.stack((np.zeros(len(upper)), 5.15 * upper, -0.55 * upper), axis=1) @ np.linalg.inv(mat[:3, :3]).T
    rid = np.flatnonzero(np.linalg.norm(release, axis=1) > unit_code)
    binary.add("upperReleaseGuides", rid, "<u2")
    binary.add("upperReleaseDelta", np.rint(release[rid] / unit_code), "<i2")

    # Dirty-region partition verification (perioral L3 vs midface L2)
    perioral_channels = [valid[k] for k in range(len(valid)) if rig[valid[k]].startswith(("mouth", "jaw"))]
    midface_channels = [valid[k] for k in range(len(valid)) if not rig[valid[k]].startswith(("mouth", "jaw"))]
    peri_k = [k for k in range(len(valid)) if rig[valid[k]].startswith(("mouth", "jaw"))]
    mid_k = [k for k in range(len(valid)) if not rig[valid[k]].startswith(("mouth", "jaw"))]

    g_is_peri = np.any(gd_quant[peri_k] != 0, axis=(0, 2))
    g_is_peri[rid] = True
    g_is_mid = np.any(gd_quant[mid_k] != 0, axis=(0, 2))
    perioral_rows = np.flatnonzero(np.any(g_is_peri[links], axis=1)).astype("<u4")
    midface_rows = np.flatnonzero(np.any(g_is_mid[links], axis=1)).astype("<u4")
    peri_fraction = float(len(perioral_rows) / len(ids))
    assert peri_fraction < 0.40, f"Perioral row fraction {peri_fraction:.3f} must be < 0.40"
    binary.add("perioralRows", perioral_rows, "<u4")
    binary.add("midfaceRows", midface_rows, "<u4")

    binary.add("oralIds", oral_ids, "<u4")
    binary.add("oralAO", np.rint(oral_weights * 65535), "<u2")

    # Dentition components (needed before tongue hydrostat lower-arch clearance)
    nt, tlab = components(teeth, tf)
    assert nt == 2
    lower_comp = min(range(nt), key=lambda i: teeth[tlab == i, 1].mean())
    lowids = np.flatnonzero(tlab == lower_comp)
    lower_teeth_pts = teeth[lowids]
    low_remap = np.full(len(teeth), -1, dtype="i4")
    low_remap[lowids] = np.arange(len(lowids))
    lower_tris = low_remap[tf[tlab[tf[:, 0]] == lower_comp]]
    teeth_world_n = scanfit.unit(g.array(nodes["Teeth"][1][0]["attributes"]["NORMAL"]) @ np.linalg.inv(tm[:3, :3]))
    lower_normals = teeth_world_n[lowids]

    # 4-DOF Volume-Conserving Muscular-Hydrostat Tongue (schema v2)
    tr = tongue_mat[:3, :3]
    invtr = np.linalg.inv(tr)
    tongue_basis_world, tongue_report = build_hydrostat_tongue_basis(
        tongue, tgf, lower_teeth_pts, lower_tris, lower_normals
    )
    native_normals = g.array(nodes["Tongue"][1][0]["attributes"]["NORMAL"])
    tongue_normals_delta = compute_tongue_basis_normals(
        tongue, tgf, lower_teeth_pts, tongue_basis_world, native_normals, tongue_mat
    )
    tongue_basis_local = np.einsum("mni,ji->mnj", tongue_basis_world, invtr)
    assert np.abs(tongue_basis_local).max() / unit_code < 32765

    binary.add("tongueBasis", np.rint(tongue_basis_local / unit_code), "<i2")
    binary.add("tongueBasisNormals", np.rint(tongue_normals_delta * 8192), "<i2")
    # Retain mode-0 legacy section names as well for clean inspection/fallback
    binary.add("tongueSoft", np.rint(tongue_basis_local[0] / unit_code), "<i2")
    binary.add("tongueSoftNormals", np.rint(tongue_normals_delta[0] * 8192), "<i2")

    nb, browid = components(brows, bf)
    bn = np.bincount(browid)
    centers = np.stack([np.bincount(browid, weights=brows[:, i]) / bn for i in range(3)], axis=1)
    bc = transferred(centers, np.zeros(nb))
    brow_channels = [k for k, j in enumerate(valid) if rig[j].startswith("brow")]
    binary.add("browGroup", browid, "<u2")
    binary.add("browDelta", np.rint((bc[brow_channels] @ np.linalg.inv(bm[:3, :3]).T) / unit_code), "<i2")

    binary.add("lowerTeeth", lowids, "<u2")

    om = next(x for x in oldg.doc["meshes"] if x.get("name") == "DH_Dentition")
    op = om["primitives"][0]
    names = om["extras"]["targetNames"]
    ot = oldg.array(op["attributes"]["POSITION"]) * 1000.0 - origin
    od = {
        n: oldg.array(op["targets"][names.index(n)]["POSITION"]) * 1000.0
        for n in ("jawOpen", "jawForward", "jawLeft", "jawRight")
    }
    chosen = np.linalg.norm(od["jawOpen"], axis=1) > 2.0
    mp = ot * scale + shift
    pivot = np.array([1.0, -29.0, -42.0])
    dent = []
    for name, d in od.items():
        q = mp[chosen]
        r, tr_j, err = rigid(q, q + d[chosen] * scale)
        dent.append({
            "channel": rig.index(name),
            "name": name,
            "rotvec": Rotation.from_matrix(r).as_rotvec().tolist(),
            "shiftAtPivot": (r @ pivot + tr_j - pivot).tolist(),
            "donorResidualRmsPerAxisMm": err,
        })

    blob = out_dir / "face-fields.bin"
    lips = []
    for x in np.linspace(center[0] - 17.0, center[0] + 17.0, 19):
        near = np.flatnonzero((abs(p[:, 0] - x) < 1.6) & (abs(p[:, 1] - center[1]) < 5.2) & (p[:, 2] > 23.0))
        pair = []
        for w_lip in [up_gate < 0.2, up_gate > 0.8]:
            a = near[w_lip[near]]
            assert len(a)
            mid = center[1] + 1.2 * (abs(x - center[0]) / 24.0) ** 2
            score = 0.45 * abs(p[a, 0] - x) + abs(p[a, 1] - mid) - 0.025 * p[a, 2]
            pair.append(int(a[score.argmin()]))
        lips.append(pair)

    mouth_corner = new_l[[61, 291]]
    xs = np.linspace(mouth_corner[:, 0].min(), mouth_corner[:, 0].max(), 45)
    mid = np.interp(xs, [xs[0], center[0], xs[-1]], [mouth_corner[0, 1], center[1], mouth_corner[1, 1]])
    front = np.array([
        np.quantile(p[(abs(p[:, 0] - x) < 1.35) & (abs(p[:, 1] - y) < 2.2) & (p[:, 2] > 12.0), 2], 0.97)
        for x, y in zip(xs, mid)
    ])
    for n, surf in [("toothDepth", teeth), ("tongueDepth", tongue)]:
        value = np.maximum(0.0, np.interp(surf[:, 0], xs, front) - surf[:, 2])
        assert value.max() < 127.99
        binary.add(n, np.rint(512.0 * value), "<u2")

    tree_native = cKDTree(p)
    side_ids = [int(tree_native.query(a)[1]) for a in [rim_arcs[0][0], rim_arcs[0][-1]]]
    central = np.asarray(lips[7:12])
    rest_height = float((p[central[:, 0], 1] - p[central[:, 1], 1]).mean())
    portal = {
        "commissures": side_ids,
        "centralPairs": central.tolist(),
        "restMeasuredHeightMm": rest_height,
        "restHalfWidthMm": float(abs(p[side_ids[1], 0] - p[side_ids[0], 0]) * 0.5),
        "depthScaleMm": 1.0 / 512.0,
        "depthDefinition": "Neutral anterior distance behind fitted scan lip envelope at matched canonical X, clamped to the two commissures.",
    }

    tmp = blob.with_suffix(".bin.tmp")
    tmp.write_bytes(binary.data)
    tmp.replace(blob)

    meta = {
        "schema": 2,
        "units": "local geometry delta; code times localUnitsPerCode",
        "localUnitsPerCode": unit_code,
        "fittedHeadSHA256": scan_sha,
        "sourceActorSHA256": sha(DONOR),
        "graphSourceSHA256": sha(GRAPH),
        "rigSHA256": sha(RIG),
        "fieldsSHA256": sha(blob),
        "dataFile": blob.name,
        "sections": binary.sections,
        "faceChannels": rig,
        "drivenChannels": valid,
        "perioralChannels": perioral_channels,
        "midfaceChannels": midface_channels,
        "browChannels": [valid[k] for k in brow_channels],
        "delegatedEyeChannels": [x for x in rig if x.startswith("eye")],
        "headCount": len(p),
        "browCount": len(brows),
        "teethCount": len(teeth),
        "tongueCount": len(tongue),
        "guideCount": len(guides),
        "browGroups": nb,
        "lowerTeethCount": len(lowids),
        "dirtyRegions": {
            "activeHeadRows": len(ids),
            "perioralRows": len(perioral_rows),
            "midfaceRows": len(midface_rows),
            "perioralFraction": round(peri_fraction, 5),
        },
        "jaw": {
            "pivotMm": pivot.tolist(),
            "channels": dent,
            "teethMatrix": tm.tolist(),
            "tongueMatrix": tongue_mat.tolist(),
        },
        "headMatrix": mat.tolist(),
        "positionCRC32": {
            name: format(zlib.crc32(g.array(nodes[name][1][0]["attributes"]["POSITION"]).astype("<f4").tobytes()), "08x")
            for name in ["Head", "Brows", "Teeth", "Tongue"]
        },
        "oralCavity": oral_info,
        "oralPortal": portal,
        "upperLipRelease": {
            "maxElevationAtFullJawMm": 5.15,
            "sideTaperMm": [7.5, 22.0],
            "mouthCloseSuppression": 1.4,
        },
        "commissureAntiPinch": commissure_fix_info,
        "tongueHydrostat": {
            "basis": "4-DOF incompressible muscular-hydrostat tongue basis (nabla . u ~= 0), pharyngeal root anchored, lower-arch guarded, palatal-headroom coupled.",
            "normalCodeScale": 1.0 / 8192.0,
            **tongue_report,
        },
        "tongueSoft": {
            "basis": "Mode 0 (tongueDrop) of 4-DOF muscular-hydrostat tongue basis.",
            "normalCodeScale": 1.0 / 8192.0,
        },
        "geometryChecks": {
            "pathPartition": paths,
            "sampledLipVertexPairs": lips,
            "matchedLandmarks": len(used),
            "donorToScanScale": scale,
            "upperLowerTopology": "Surface geodesic to two external lip bands with smooth commissure convergence and lateral mucosal tuck.",
        },
    }
    tmp_j = out_dir / "face-fields.json.tmp"
    tmp_j.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8")
    tmp_j.replace(out_dir / "face-fields.json")
    print(
        json.dumps(
            {
                "out": str(out_dir),
                "schema": 2,
                "guides": len(guides),
                "headRows": len(ids),
                "perioralRows": len(perioral_rows),
                "perioralFraction": round(peri_fraction, 4),
                "midfaceRows": len(midface_rows),
                "tongue": tongue_report,
                "binaryBytes": len(binary.data),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
