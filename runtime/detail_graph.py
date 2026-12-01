"""Local skin graph in the detailed actor's glTF coordinate system (metres)."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from torch import nn


# Mediapipe indices ordered along the opposed, visible rims. Corners are shared.
RIMS = (
    ("eyeBlinkRight", [246, 161, 160, 159, 158, 157, 173], [7, 163, 144, 145, 153, 154, 155]),
    ("eyeBlinkLeft", [466, 388, 387, 386, 385, 384, 398], [249, 390, 373, 374, 380, 381, 382]),
    ("mouthClose", [191, 80, 81, 82, 13, 312, 311, 310, 415], [95, 88, 178, 87, 14, 317, 402, 318, 324]),
)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def geometry_signature(vertices, triangles):
    """FNV-1a over little-endian raw float32 XYZ then uint32 triangle indices."""
    h = 2166136261
    for data in (vertices.astype("<f4", copy=False), triangles.astype("<u4", copy=False)):
        for b in data.tobytes("C"):
            h = ((h ^ b) * 16777619) & 0xffffffff
    return f"{h:08x}"


def edge_graph(positions, edges):
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    lengths = np.maximum(1e-8, np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1))
    u, v = edges.T
    return sparse.csr_matrix((np.tile(lengths, 2), (np.r_[u, v], np.r_[v, u])), shape=(len(positions),) * 2)


def averaging(adjacency):
    weights = adjacency.copy()
    weights.data = 1 / np.maximum(weights.data, 1e-8)
    # Singleton components retain their values.
    weights += sparse.diags(np.asarray(weights.sum(axis=1)).ravel() == 0, dtype=float)
    sums = np.asarray(weights.sum(axis=1)).ravel()
    return (sparse.diags(1 / sums) @ weights).astype("f").tocsr()


def representatives(vertices, adjacency, limit, fixed=()):
    """Voxel seeds, then intrinsic mesh distances. Facing rims stay disconnected across a gap."""
    fixed = np.array(fixed, dtype=int)
    low, high = 1e-8, np.ptp(vertices, axis=0).max()
    seeds = np.arange(len(vertices))
    for _ in range(16):
        scale = (low + high) / 2
        grid = (vertices - vertices.min(0)) / scale
        cell = np.floor(grid).astype(int)
        center_distance = ((grid - cell - .5) ** 2).sum(1)
        order = np.argsort(center_distance, kind="stable")
        _, indices = np.unique(cell[order], axis=0, return_index=True)
        seeds = np.unique(np.r_[order[indices], fixed])
        if len(seeds) > limit:
            low = scale
        else:
            high = scale
    _, components = connected_components(adjacency, directed=False)
    uncovered = np.setdiff1d(np.unique(components), np.unique(components[seeds]))
    return np.sort(np.r_[seeds, [np.flatnonzero(components == i)[0] for i in uncovered]]).astype(int)


def geodesic_binding(adjacency, seeds, k=3):
    n = adjacency.shape[0]
    best = np.full((n, k), np.inf)
    ids = np.zeros((n, k), dtype=np.int32)
    for first in range(0, len(seeds), 32):
        selected = seeds[first:first + 32]
        distances = dijkstra(adjacency, directed=False, indices=selected).T
        joined = np.concatenate((best, distances), axis=1)
        indices = np.broadcast_to(np.arange(first, first + len(selected)), distances.shape)
        nearest = np.argsort(joined, axis=1, kind="stable")[:, :k]
        ids = np.take_along_axis(np.column_stack((ids, indices)), nearest, axis=1)
        best = np.take_along_axis(joined, nearest, axis=1)
    if not np.isfinite(best[:, 0]).all():
        raise ValueError("Some skin components have no guide")
    weights = 1 / np.maximum(1e-12, best) ** 2
    weights /= weights.sum(1, keepdims=True)
    ids[seeds, 0] = np.arange(len(seeds))
    weights[seeds] = (1, 0, 0) if k == 3 else (1,)
    return ids.astype("i"), weights.astype("f")


@dataclass
class SkinGraph:
    positions: np.ndarray
    morphs: np.ndarray
    normals: np.ndarray
    envelope: np.ndarray
    adjacency: sparse.csr_matrix
    coarse: sparse.csr_matrix
    coarse_owner: np.ndarray
    coarse_count: int
    guide_vertices: np.ndarray
    render_indices: np.ndarray
    render_guides: np.ndarray
    render_weights: np.ndarray
    render_fade: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    contact_channel: np.ndarray
    contact_fields: np.ndarray
    contact_depth_axes: np.ndarray
    vertex_count: int
    index_count: int
    signature: str
    span: float


def disambiguate_lip_rims(positions, jaw_open, anchors, span):
    """Resolve near-coincident upper/lower sheets by their measured GLB opening motion."""
    index = cKDTree(positions)
    _, upper, lower = RIMS[-1]
    for a, b in zip(upper, lower):
        top, bottom = positions[anchors[[a, b]]]
        center = (top + bottom) * .5
        nearby = np.asarray(index.query_ball_point(center, span * .036), dtype=int)
        if len(nearby) < 2:
            continue
        displacement = jaw_open[nearby, 1]
        low, high = np.percentile(displacement, [10, 90])
        if high - low < .001:
            continue
        candidates_top = nearby[displacement >= low + .68 * (high - low)]
        candidates_bottom = nearby[displacement <= low + .32 * (high - low)]
        u, l = positions[candidates_top], positions[candidates_bottom]
        separation = u[:, None, :] - l[None, :, :]
        cost = np.linalg.norm(u - top, axis=1)[:, None] + np.linalg.norm(l - bottom, axis=1)
        cost += .7 * abs(separation[:, :, 0]) + .45 * abs(separation[:, :, 2])
        cost += 5 * np.maximum(0, -separation[:, :, 1]) + 2 * np.maximum(0, separation[:, :, 1] - .0012)
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        anchors[a], anchors[b] = candidates_top[i], candidates_bottom[j]


def build_graph(source, face, max_nodes=640):
    with np.load(source, allow_pickle=False) as item:
        v = np.asarray(item["vertices"], "f")
        t = np.asarray(item["triangles"], "i").reshape(-1, 3)
        m = np.asarray(item["morphs"], "f")
        lm = np.asarray(item["landmark_indices"], "i").reshape(-1)
        if "morph_names" in item and item["morph_names"].astype(str).tolist() != list(face):
            raise ValueError("Morph channels differ from assets/rig.json")
    if m.shape != (len(face), len(v), 3) or len(lm) < 468 or lm.min() < 0 or lm.max() >= len(v):
        raise ValueError("Invalid graph source topology or facial channel layout")
    if not all(np.isfinite(a).all() for a in (v, m)):
        raise ValueError("Nonfinite rest geometry or morph")
    signature = geometry_signature(v, t)
    span = float(np.linalg.norm(v[lm[33]] - v[lm[263]]))
    if not .04 < span < .14:
        raise ValueError(f"Expected human eye-corner span in metres, got {span}")
    # Weld UV splits while retaining coincident sheets with different movement.
    probes = np.arange(1, len(face) + 1, dtype="f")
    fingerprint = np.einsum("c,cvd->vd", np.sin(probes), m)
    key = np.rint(np.column_stack((v, fingerprint)) * 1e6).astype(np.int32)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    pos = v[first]
    motion = m[:, first]
    anchors = inverse[lm].copy()
    disambiguate_lip_rims(pos, motion[face.index("jawOpen")], anchors, span)
    triangles = inverse[t]
    normals = np.zeros_like(pos)
    tri_normals = np.cross(pos[triangles[:, 1]] - pos[triangles[:, 0]], pos[triangles[:, 2]] - pos[triangles[:, 0]])
    for col in triangles.T:
        np.add.at(normals, col, tri_normals)
    normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=1, keepdims=True))
    rims = np.unique([i for _, up, down in RIMS for i in up + down] + [33, 133, 263, 362, 61, 291])
    regions = np.unique(np.r_[rims, [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 0, 17, 37, 267, 84, 314]])
    dist = cKDTree(pos[anchors[regions]]).query(pos)[0]
    # Radius is scaled by each identity's measured interocular span.
    mask = dist < .29 * span
    active = np.flatnonzero(mask)
    local = np.full(len(pos), -1, dtype=int)
    local[active] = np.arange(len(active))
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = local[edges[mask[edges].all(1)]]
    surface = edge_graph(pos[active], edges)
    guides = representatives(pos[active], surface, max_nodes, local[anchors[rims]])
    dense_ids, dense_weights = geodesic_binding(surface, guides)
    node_ids = active[guides]
    xyz = pos[node_ids]
    geom = edge_graph(xyz, dense_ids[edges, 0])
    small = representatives(xyz, geom, max(16, len(xyz) // 8))
    coarse_owner = geodesic_binding(geom, small, 1)[0][:, 0]
    a, b = geom.nonzero()
    coarse_geom = edge_graph(xyz[small], np.column_stack((coarse_owner[a], coarse_owner[b])))
    rim_node = {i: int(dense_ids[local[anchors[i]], 0]) for i in rims}
    upper, lower, channel, seen = [], [], [], set()
    for name, top, bottom in RIMS:
        for u, l in zip(top, bottom):
            a, b = rim_node[u], rim_node[l]
            # Duplicate landmarks on a reconstructed mesh cannot constrain a gap.
            if a in seen or b in seen or a == b or xyz[a, 1] < xyz[b, 1] - .00015:
                continue
            upper.append(a)
            lower.append(b)
            channel.append(face.index(name))
            seen.update((a, b))
    upper, lower, channel = (np.asarray(x, dtype=np.int32) for x in (upper, lower, channel))
    if not len(upper):
        raise ValueError("No usable upper/lower eyelid or lip pairs")
    fields = np.zeros((len(xyz), len(upper)), dtype="f")
    for i, (a, b) in enumerate(zip(upper, lower)):
        d = dijkstra(geom, directed=False, indices=[a, b])
        local_weight = np.exp(-.5 * (d / (span * .039)) ** 2)
        local_weight[d > span * .11] = 0
        fields[:, i] = .72 * local_weight[0] - .28 * local_weight[1]
    fields /= np.maximum(1, np.abs(fields).sum(1, keepdims=True))
    fields[upper] = 0
    fields[lower] = 0
    fields[upper, np.arange(len(upper))] = .72
    fields[lower, np.arange(len(lower))] = -.28
    depth_axes = np.tile(np.array([0, 0, 1], dtype="f"), (len(upper), 1))
    midline = (xyz[upper] + xyz[lower]) * .5
    for k in np.unique(channel):
        group = np.where(channel == k)[0]
        if len(group) > 1:
            tangent = np.gradient(midline[group], axis=0)
            axis = np.column_stack((-tangent[:, 2], np.zeros(len(group)), tangent[:, 0]))
            depth_axes[group] = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
    fade = np.clip((.29 - dist / span) / .07, 0, 1)
    fade = (fade * fade * (3 - 2 * fade)).astype("f")
    render = np.flatnonzero(mask[inverse])
    render_local = local[inverse[render]]
    interpolated_fade = (dense_weights[render_local] * fade[node_ids][dense_ids[render_local]]).sum(1)
    edge_fade = np.minimum(1, fade[inverse[render]] / np.maximum(1e-8, interpolated_fade))
    return SkinGraph(xyz, motion[:, node_ids], normals[node_ids], fade[node_ids], averaging(geom),
                     averaging(coarse_geom), coarse_owner, len(small), first[node_ids], render.astype("i"),
                     dense_ids[render_local], dense_weights[render_local], edge_fade, upper,
                     lower, channel, fields, depth_axes, len(v), t.size, signature, span)


def scipy_tensor(matrix):
    coo = matrix.tocoo()
    index = torch.as_tensor(np.stack((coo.row, coo.col)), dtype=torch.long)
    return torch.sparse_coo_tensor(index, torch.tensor(coo.data, dtype=torch.float32),
                                   coo.shape, check_invariants=True).coalesce()


def control_features(current, previous, dt):
    rate = ((current - previous) / (dt.clamp(1 / 120, .25) * 30)).clamp(-.5, .5)
    return torch.cat((current, current.square(), rate, current * rate), -1)


class DetailDecoder(nn.Module):
    """Separable action-conditioned graph convolution, compiled exactly for a fixed actor."""
    def __init__(self, graph, initial_basis, hidden=56):
        super().__init__()
        rank, nodes, _ = initial_basis.shape
        channels = graph.morphs.shape[0]
        self.rank = rank
        self.seed = nn.Parameter(torch.from_numpy(initial_basis.transpose(1, 0, 2).reshape(nodes, rank * 3).copy()))
        self.register_buffer("fine", scipy_tensor(graph.adjacency))
        self.register_buffer("coarse", scipy_tensor(graph.coarse))
        self.register_buffer("owner", torch.tensor(graph.coarse_owner, dtype=torch.long))
        self.register_buffer("counts", torch.bincount(self.owner).float().unsqueeze(1))
        self.fine_kernel = nn.Linear(rank * 3, rank * 3, bias=False)
        self.coarse_kernel = nn.Linear(rank * 3, rank * 3, bias=False)
        nn.init.zeros_(self.fine_kernel.weight)
        nn.init.zeros_(self.coarse_kernel.weight)
        size = channels * 4
        self.skip = nn.Linear(size, rank, bias=False)
        self.encode = nn.Linear(size, hidden, bias=False)
        self.decode = nn.Linear(hidden, rank, bias=False)

    def spatial_basis(self):
        pooled = self.seed.new_zeros((len(self.counts), self.seed.shape[1])).index_add(0, self.owner, self.seed)
        fine = torch.sparse.mm(self.fine, self.seed)
        coarse = torch.sparse.mm(self.coarse, pooled / self.counts)
        basis = self.seed + self.fine_kernel(fine) + self.coarse_kernel(coarse)[self.owner]
        return basis.reshape(-1, self.rank, 3).permute(1, 0, 2)

    def coefficients(self, current, previous, dt):
        feature = control_features(current, previous, dt)
        hidden = self.encode(feature).clamp(-3, 3)
        return self.skip(feature) + self.decode(hidden * hidden)

    def forward(self, current, previous, dt):
        return (self.coefficients(current, previous, dt) @ self.spatial_basis().flatten(1)).reshape(len(current), -1, 3)


def project_contacts(graph, current, residual):
    """Remove cross-over; close the normal plane but retain sliding along each rim."""
    a, b = graph.upper, graph.lower
    gap_rest = graph.positions[a, 1] - graph.positions[b, 1]
    gap_delta = graph.morphs[:, a, 1] - graph.morphs[:, b, 1]
    axis = graph.contact_depth_axes
    depth_rest = ((graph.positions[a] - graph.positions[b]) * axis).sum(1)
    depth_morph = ((graph.morphs[:, a] - graph.morphs[:, b]) * axis).sum(2)
    rim_ids = np.column_stack((a, b))
    return _contact_projection(current, residual, a, b, graph.contact_channel, gap_rest,
                               gap_delta, depth_rest, depth_morph, axis, graph.contact_fields,
                               graph.positions[rim_ids], graph.morphs[:, rim_ids])


def interpolation_map(source_x, query_x):
    order = np.argsort(source_x, kind="stable")
    high = np.searchsorted(source_x[order], query_x).clip(1, len(order) - 1)
    left, right = order[high-1], order[high]
    fraction = ((query_x - source_x[left]) / np.maximum(1e-8, source_x[right]-source_x[left])).clip(-.8, 1.8)
    return left, right, fraction[:, None]


def on_curve(values, mapping):
    left, right, fraction = mapping
    return values[left] * (1 - fraction) + values[right] * fraction


def _slide_along_contours(current, result, a, b, channels, fields, gate, rim_rest, rim_morph):
    """Meet at a shared rim location even when corresponding tissue points slide along it."""
    if not np.any(gate > 0):
        return result
    # Submillimetre corrections can be three orders smaller than absolute head height.
    base = rim_rest + (current.astype("d") @ rim_morph.reshape(len(rim_morph), -1)).reshape(len(current), *rim_rest.shape)
    posed = base + result[:, np.column_stack((a, b))]
    du = np.zeros((len(current), len(a), 2), dtype="f")
    dl = np.zeros_like(du)
    epsilon = np.array([.00012, 0], dtype="f")
    for channel in np.unique(channels):
        group = np.flatnonzero(channels == channel)
        if len(group) < 2:
            continue
        for frame in np.flatnonzero(gate[:, group[0]] > 0):
            upper, lower = posed[frame, group, 0], posed[frame, group, 1]
            read_lower = interpolation_map(lower[:,0], upper[:,0])
            read_upper = interpolation_map(upper[:,0], lower[:,0])
            u, l = upper[:, 1:].copy(), lower[:, 1:].copy()
            for _ in range(8):
                u, l = (.28 * u + .72 * (on_curve(l, read_lower) + epsilon),
                        .72 * l + .28 * (on_curve(u, read_upper) - epsilon))
            amount = gate[frame, group[0]]
            du[frame, group], dl[frame, group] = amount * (u - upper[:,1:]), amount * (l - lower[:,1:])
    upper_field, lower_field = np.maximum(fields, 0).T / .72, np.minimum(fields, 0).T / -.28
    for dim in (0, 1):
        result[:, :, dim+1] += du[:, :, dim] @ upper_field + dl[:, :, dim] @ lower_field
    return result


def _contact_projection(current, residual, a, b, contact_channel, gap_rest, gap_delta,
                        depth_rest, depth_morph, axis, fields, rim_rest, rim_morph):
    gap = gap_rest + current @ gap_delta + residual[:, a, 1] - residual[:, b, 1]
    gate = ((current[:, contact_channel] - .67) / .31).clip(0, 1)
    gate = gate * gate * (3 - 2 * gate)
    # Preserve a photographed rest contact while correcting additional cross-over.
    positive = np.maximum(np.minimum(gap_rest, 0), gap)
    desired = positive + gate * (np.minimum(positive, .00012) - positive)
    result = residual.copy()
    result[:, :, 1] += (desired - gap) @ fields.T
    depth = depth_rest + current @ depth_morph + ((residual[:, a] - residual[:, b]) * axis).sum(2)
    change = gate * (np.clip(depth, -.00014, .00014) - depth)
    for coordinate in (0, 2):
        result[:, :, coordinate] += (change * axis[:, coordinate]) @ fields.T
    return _slide_along_contours(current, result, a, b, contact_channel, fields, gate, rim_rest, rim_morph)


class LocalSkinDecoder:
    """Load a published model once, then call decode(face51, previous=..., dt=...)."""
    def __init__(self, directory):
        directory = Path(directory)
        self.manifest = json.loads((directory / "model.json").read_text(encoding="utf8"))
        m = self.manifest
        raw = (directory / m["weights"]).read_bytes()
        if m["schema"] != "actor.detail-graph.v1" or hashlib.sha256(raw).hexdigest() != m["weightsSha256"]:
            raise ValueError("Unsupported or corrupted detail graph")
        self.arrays = {}
        for name, item in m["arrays"].items():
            dtype = {"f32": "<f4", "u32": "<u4", "u16": "<u2"}[item["type"]]
            self.arrays[name] = np.frombuffer(raw, dtype, item["length"], item["byteOffset"]).reshape(item["shape"])

    def decode(self, face, previous=None, dt=1/30):
        """Return [guide, xyz] local residual metres, without changing the input channels."""
        n = len(self.manifest["channels"])
        def controls(value):
            value = np.asarray(value, dtype="f")
            if value.ndim != 1 or value.size < n:
                raise ValueError(f"Expected at least {n} controls")
            return np.where(np.isfinite(value[:n]), value[:n], 0).clip(0, 1)
        current = controls(face)
        last = current if previous is None else controls(previous)
        dt = np.clip(dt, 1/120, .25) if np.isfinite(dt) else 1/30
        speed = np.clip((current - last) / np.float32(dt * 30), -.5, .5)
        feature = np.concatenate((current, current**2, speed, current * speed))
        p = self.arrays
        h = np.clip(p["encode"] @ feature, -3, 3)
        coeff = p["skip"] @ feature + p["decode"] @ (h * h)
        raw = (p["basis"] @ coeff)[None]
        result = _contact_projection(current[None], raw, p["contactUpper"], p["contactLower"], p["contactChannels"],
                                     p["gapRest"], p["gapMorph"].T, p["depthRest"], p["depthMorph"].T,
                                     p["depthAxis"], p["contactField"], p["rimRest"], p["rimMorph"].transpose(3, 0, 1, 2))
        return result[0]
