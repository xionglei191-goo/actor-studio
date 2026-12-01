"""Fit the editable shoulder-length groom to the host's actual ears and shirt."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_reference_hair import (
    AXES,
    SOURCES,
    STAGING,
    load_strands,
    preview,
    smooth,
    stage_geometry,
)


def triangles(objects, skin=False):
    vertices, faces = [], []
    for obj in objects:
        start = len(vertices)
        coordinates = np.empty(len(obj.data.vertices) * 3, np.float32)
        obj.data.vertices.foreach_get("co", coordinates)
        transform = np.asarray(obj.matrix_world)
        world = coordinates.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]
        vertices.extend((world * AXES).tolist())
        faces.extend(
            [start + i for i in face.vertices]
            for face in obj.data.polygons
            if not skin or face.material_index == 0
        )
    return BVHTree.FromPolygons(vertices, faces)


class Surface:
    """First intersection with real skin or fabric on a regular plane, in centimetres."""

    def __init__(self, tree, us, vs, axis, side=1):
        self.us, self.vs = us, vs
        self.values = np.full((len(us), len(vs)), np.nan, np.float32)
        for i, u in enumerate(us):
            for j, v in enumerate(vs):
                if axis == 0:
                    point = tree.ray_cast((side * 20, u, v), (-side, 0, 0), 23)[0]
                else:
                    point = tree.ray_cast((u, v, 148), (0, 0, -1), 26)[0]
                if point is not None:
                    self.values[i, j] = point[axis] * side

    def at(self, u, v):
        x = np.clip(
            (u - self.us[0]) / (self.us[1] - self.us[0]), 0, len(self.us) - 1.0001
        )
        y = np.clip(
            (v - self.vs[0]) / (self.vs[1] - self.vs[0]), 0, len(self.vs) - 1.0001
        )
        i, j = x.astype(np.int32), y.astype(np.int32)
        fx, fy = x - i, y - j
        return (
            (1 - fx) * (1 - fy) * self.values[i, j]
            + fx * (1 - fy) * self.values[i + 1, j]
            + (1 - fx) * fy * self.values[i, j + 1]
            + fx * fy * self.values[i + 1, j + 1]
        )


def surfaces():
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    mesh = triangles([face], skin=True)
    ys, zs = np.arange(-6, 7.01, 0.10), np.arange(149, 159.51, 0.10)
    ears = {side: Surface(mesh, ys, zs, 0, side) for side in (-1, 1)}
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.fbx(
        filepath=str(SOURCES / "MHC_Outfit_Shoulders.fbx"),
        use_anim=False,
        use_image_search=False,
    )
    imported = set(bpy.context.scene.objects) - before
    clothes = triangles([o for o in imported if o.type == "MESH"])
    for obj in imported:
        obj.hide_render = True
        obj.hide_set(True)
    shirt = Surface(
        clothes, np.arange(-16, 16.01, 0.16), np.arange(-16.5, 11.01, 0.16), 2
    )
    return ears, shirt


def stations(strands, p):
    counts = strands[:, 0]
    end = np.cumsum(counts, dtype=np.int64) - 1
    start = end - counts + 1
    line = np.repeat(np.arange(len(strands), dtype=np.int32), counts)
    segments = np.zeros(len(p), np.float32)
    segments[1:] = np.linalg.norm(p[1:, :3] - p[:-1, :3], axis=1)
    segments[start] = 0
    distance = np.cumsum(segments, dtype=np.float64)
    along = (distance - distance[start][line]).astype(np.float32)
    length = along[end]
    t = along / np.maximum(length[line], 1e-6)
    return start, end, line, along, length, t


def refine_samples(strands, points):
    # A long segment can cross an entire ear ridge between otherwise clear
    # control points. Add cubic samples to the portions that curve around skin.
    p = points[:, :3]
    start, end, _, _, _, _ = stations(strands, p)
    idx = np.arange(len(p))
    a = np.maximum(idx - 1, 0)
    c = np.minimum(idx + 1, len(p) - 1)
    a[start], c[end] = start, end
    d = c[c]
    step = np.linalg.norm(p[c] - p, axis=1)
    middle = (p + p[c]) * 0.5
    near_ear = (
        (abs(middle[:, 0]) > 5.0)
        & (abs(middle[:, 1]) < 6.0)
        & (middle[:, 2] > 148.8)
        & (middle[:, 2] < 160)
    )
    near_collar = (middle[:, 2] > 134) & (middle[:, 2] < 152.5)
    spacing = np.where(near_ear, 0.22, np.where(near_collar, 0.45, 1.0))
    subdivisions = np.clip(np.ceil(step / spacing), 1, 10).astype(np.int32)
    subdivisions[end] = 1
    first = np.cumsum(subdivisions, dtype=np.int64) - subdivisions
    parent = np.repeat(idx, subdivisions)
    out = np.empty((len(parent), 4), np.float32)
    for begin in range(0, len(parent), 240000):
        stop = min(begin + 240000, len(parent))
        j = parent[begin:stop]
        u = ((np.arange(begin, stop) - first[j]) / subdivisions[j]).astype(np.float32)[
            :, None
        ]
        incoming = np.maximum(np.linalg.norm(p[j] - p[a[j]], axis=1), 1e-6)
        outgoing = np.maximum(np.linalg.norm(p[d[j]] - p[c[j]], axis=1), 1e-6)
        m0 = (p[c[j]] - p[a[j]]) * (step[j] / (incoming + step[j] + 1e-6))[:, None]
        m1 = (p[d[j]] - p[j]) * (step[j] / (outgoing + step[j] + 1e-6))[:, None]
        out[begin:stop, :3] = (
            (1 - u) ** 2 * (1 + 2 * u) * p[j]
            + u * (1 - u) ** 2 * m0
            + u * u * (3 - 2 * u) * p[c[j]]
            + u * u * (u - 1) * m1
        )
        out[begin:stop, 3] = points[j, 3] + u[:, 0] * (points[c[j], 3] - points[j, 3])
    rows = strands.copy()
    rows[:, 0] = np.add.reduceat(subdivisions, start)
    return rows, out


def fit_ends(strands, points, shirt, start, end, line, length, t):
    p = points[:, :3]
    tip, root = p[end].copy(), p[start]
    x, y, z = tip.T
    side = np.where(x < 0, -1.0, 1.0)
    mask = (z < 149.2) & (abs(x) > 3.6) & (length > 9.5)
    target_y = y.copy()
    # The donor has very dense separate front and back banks with only a
    # few fibres in the several centimetres between them. Redistribute their
    # terminal depth continuously, preserving the order within each bank.
    quantiles = np.linspace(0, 1, 193)
    target = np.interp(
        quantiles,
        [0, 0.07, 0.21, 0.38, 0.55, 0.71, 0.84, 0.94, 1],
        [-15.2, -12.6, -10.1, -7.4, -4.4, -1.7, 1.0, 3.1, 6.3],
    )
    for s in (-1, 1):
        render = mask & (side == s) & (strands[:, 2] == 0)
        apply = mask & (side == s)
        target_y[apply] = np.interp(y[apply], np.quantile(y[render], quantiles), target)
    ebb = np.sin(0.65 * target_y + side * 0.5 + root[:, 0] * 0.16)
    lock = np.sin(0.95 * target_y + 0.39 * root[:, 1] + side * 0.66)
    front = smooth(-4, 5, target_y)
    rounded = np.exp(-(((target_y + 4.0) / 5.1) ** 2))
    target_x = side * (
        0.40 * abs(x) + 0.60 * (7.45 + 0.92 * rounded) + 0.50 * ebb + 0.31 * lock
    )
    delta_y = target_y - y + 0.43 * lock
    fabric = shirt.at(target_x, target_y + 0.43 * lock)
    cut = 140.6 + 0.77 * front + 0.73 * ebb + 0.54 * lock
    garment = np.nan_to_num(fabric, nan=132.0) + 0.35 + 0.37 * (1 + lock)
    target_z = np.maximum(cut, garment)
    strength = mask * smooth(0, 2, 149.2 - z) * smooth(3.6, 6.4, abs(x))
    tail = smooth(0.39, 0.96, t) * (1 - smooth(144.8, 153.0, p[:, 2]))
    tail *= strength[line]
    p[:, 1] += tail * delta_y[line]
    p[:, 0] += tail * (target_x - x)[line]
    p[:, 2] += tail * (target_z - z)[line]
    # Round the perimeter into the neck. Keep the few innermost long
    # strands separate rather than stacking all cut ends on the same line.
    bend = np.sin(np.pi * smooth(0.49, 1.0, t)) * strength[line]
    p[:, 0] += bend * (side * (0.85 + 0.24 * lock))[line]
    p[:, 1] += bend * (0.50 * ebb + 0.30 * front)[line]
    return int(sum(mask & (strands[:, 2] == 0)))


def shape_banks(strands, points, start, end, line, along, length, t):
    p = points[:, :3]
    root = p[start]
    x, y, z = p.T.copy()
    face_bank = smooth(2.0, 6.8, root[:, 1]) * smooth(158.7, 163.0, root[:, 2])
    takeoff = smooth(0.14, 2.7, along) * (1 - smooth(6.9, 16.2, along))
    crest = takeoff * smooth(160.5, 165.2, z) * face_bank[line]
    crown_right = smooth(-2.6, 1.75, x)
    p[:, 2] += crest * (0.32 + 0.83 * crown_right)
    p[:, 1] -= crest * (0.47 + 0.52 * crown_right)
    p[:, 0] += crest * (0.46 * crown_right - 0.12)
    # The tuck goes behind the raised rim, arriving there from above and
    # returning to the neck below the lobe. This exposes the whole ear edge.
    left = 1 - smooth(-6.8, -4.5, x)
    zone = smooth(147.2, 151.6, z) * (1 - smooth(156.0, 160.5, z))
    depth = smooth(-7, -3.8, y) * (1 - smooth(7.0, 9.6, y))
    bound = smooth(0.5, 3.3, along) * smooth(5.0, 13.0, length)[line]
    sweep = zone * depth * left * bound
    bank_depth = -4.78 + 0.23 * (y + 1.1)
    p[:, 1] -= sweep * np.maximum(0, y - bank_depth)
    p[:, 0] += 0.32 * sweep
    # Handfuls of outside fibres break the otherwise perfectly closed crown
    # silhouette. Hold their follicles, natural length and pointed tips.
    rng = np.random.default_rng(71023)
    canopy = (root[:, 2] > 162.2) & (length > 12) & (strands[:, 2] == 0)
    lift = np.zeros(len(strands), np.float32)
    chosen = rng.choice(np.flatnonzero(canopy), 185, replace=False)
    lift[chosen] = rng.uniform(0.28, 0.81, len(chosen))
    envelope = np.sin(np.pi * smooth(0.04, 0.65, t)) ** 2 * lift[line]
    p[:, 0] += envelope * np.tanh(x / 3) * 0.81
    p[:, 1] += envelope * 0.24
    p[:, 2] += envelope * 0.88
    points[:, 3] *= np.where(lift[line] > 0, 0.67, 1.0)


def sample_curves(p, t, line, start, end, rows, wanted):
    # Each strand occupies a disjoint monotone interval in the lookup table.
    # The same interpolation is used for the comb guides and the cut layers.
    times = t.astype(np.float64) + line * 2.0
    query = rows * 2.0 + wanted
    hi = np.clip(np.searchsorted(times, query), start[rows] + 1, end[rows])
    lo = hi - 1
    f = np.clip((wanted - t[lo]) / np.maximum(1e-8, t[hi] - t[lo]), 0, 1)
    return p[lo] * (1 - f[..., None]) + p[hi] * f[..., None]


def layered_finish(strands, points, start, end, line, along, length, t):
    p = points[:, :3]
    roots, tips = p[start], p[end].copy()
    ids = np.flatnonzero((tips[:, 2] < 148.5) & (abs(tips[:, 0]) > 3.7) & (length > 10))
    stations_t = np.linspace(0.36, 1, 30, dtype=np.float32)
    paths = sample_curves(p, t, line, start, end, ids[:, None], stations_t[None, :])
    feat = np.column_stack(
        (
            paths[:, 6, 0] * 0.62,
            paths[:, 6, 1] * 0.83,
            paths[:, 15, 0] * 0.70,
            paths[:, 15, 1],
            tips[ids, 0] * 0.76,
            tips[ids, 1] * 0.88,
            roots[ids, 1] * 0.27,
        )
    )
    rng = np.random.default_rng(9243)
    membership = np.full(len(strands), -1, np.int32)
    guides = []
    cut_cm = []
    bend_phase = []
    for side in (-1, 1):
        pos = np.flatnonzero(tips[ids, 0] * side > 0)
        sample = feat[pos][::5]
        centers = sample[rng.choice(len(sample), 48, replace=False)].copy()
        for _ in range(8):
            assign = ((sample[:, None] - centers) ** 2).sum(axis=2).argmin(axis=1)
            for g in range(len(centers)):
                members = sample[assign == g]
                if len(members):
                    centers[g] = members.mean(axis=0)
        cluster = np.concatenate(
            [
                ((q[:, None] - centers) ** 2).sum(axis=2).argmin(axis=1)
                for q in np.array_split(feat[pos], 8)
            ]
        )
        base = len(guides)
        membership[ids[pos]] = base + cluster
        for g in range(len(centers)):
            chosen = pos[cluster == g]
            guides.append(paths[chosen].mean(axis=0))
            bend_phase.append(float(rng.uniform(-np.pi, np.pi)))
            cut_cm.append(0.0)
        # Two face-framing groups per bank end at different jaw heights.
        front_groups = np.argsort(
            [guide[-1, 1] + 0.30 * guide[10, 1] for guide in guides[base:]]
        )[::-1]
        cut_cm[base + front_groups[1]] = 2.35 if side < 0 else 3.45
        cut_cm[base + front_groups[3]] = 1.55 if side < 0 else 2.25

    guides = np.asarray(guides, np.float32)
    phases = np.asarray(bend_phase, np.float32)
    groups = membership[line]
    use = np.flatnonzero((groups >= 0) & (t > 0.38))
    g, u = groups[use], t[use]
    step = np.clip(
        (u - stations_t[0]) / (1 - stations_t[0]) * (len(stations_t) - 1),
        0,
        len(stations_t) - 1.0001,
    )
    k = step.astype(np.int32)
    mix = (step - k)[:, None]
    path = guides[g, k] * (1 - mix) + guides[g, k + 1] * mix
    difference = path - p[use]
    difference *= np.minimum(
        1, 1.35 / np.maximum(0.001, np.linalg.norm(difference, axis=1))
    )[:, None]
    gather = 0.37 * smooth(0.45, 0.86, u)
    p[use] += difference * gather[:, None]
    side = np.sign(p[use, 0])
    lower = (1 - smooth(148.8, 154.4, p[use, 2])) * smooth(0.40, 0.76, u)
    # Decrease the protruding volume below the tucked ear and turn the last
    # centimetres into the neck, with slightly different arcs in each lock.
    p[use, 0] += (
        lower * (side < 0) * (0.86 * np.maximum(0, abs(p[use, 0]) - 8.15) + 0.20)
    )
    phase = phases[g]
    arc = np.sin(np.pi * smooth(0.52, 0.98, u))
    p[use, 0] += (
        lower
        * side
        * (
            0.18 * np.sin(phase) * arc
            - (0.54 + 0.28 * np.cos(phase)) * smooth(0.84, 1, u)
        )
    )
    p[use, 1] += lower * (
        0.66 * np.sin(phase + 0.9) * arc + 0.25 * np.cos(phase) * smooth(0.83, 1, u)
    )
    p[use, 2] += lower * (0.29 + 0.26 * np.cos(phase)) * smooth(0.83, 1, u)
    cut = np.zeros(len(strands), np.float32)
    cut[ids] = np.asarray(cut_cm)[membership[ids]]
    trim = np.flatnonzero(cut[line] > 0)
    sel = line[trim]
    at = t[trim] * (1 - cut[sel] / np.maximum(length[sel], 1))
    p[trim] = sample_curves(p, t, line, start, end, sel, at)
    # Ease the transition from the tuck into the front layer below the lobe.
    left = 1 - smooth(-6.8, -4.8, p[:, 0])
    level = np.exp(-(((p[:, 2] - 149.2) / 2.70) ** 2))
    p[:, 1] -= 0.82 * left * level * smooth(-7.8, -2.5, p[:, 1]) * smooth(1, 4, along)
    return int(np.count_nonzero((cut > 0) & (strands[:, 2] == 0)))


def fit_clearance(p, line, along, ears, shirt):
    x, y, z = p.T.copy()
    for side, surface in ears.items():
        use = (
            (x * side > 4.9)
            & (y > -5.85)
            & (y < 6.85)
            & (z > 149.09)
            & (z < 159.4)
            & (along > 0.18)
        )
        i = np.flatnonzero(use)
        envelope = (
            smooth(149.1, 150.5, z[i])
            * (1 - smooth(157.6, 159.35, z[i]))
            * smooth(-5.8, -3.8, y[i])
            * (1 - smooth(5.2, 6.8, y[i]))
            * smooth(0.18, 0.65, along[i])
        )
        surface_x = surface.at(y[i], z[i])
        # Protect the helix between samples as well as at the samples.
        for dy, dz in ((0.12, 0), (-0.12, 0), (0, 0.12), (0, -0.12)):
            surface_x = np.fmax(surface_x, surface.at(y[i] + dy, z[i] + dz) - 0.025)
        push = np.zeros(len(p), np.float32)
        push[i] = (
            np.maximum(0, np.nan_to_num(surface_x, nan=0) + 0.14 - side * x[i])
            * envelope
        )
        # Share the displacement along individual strands, so clearance
        # looks like a combed arc rather than an imprint of the ear ridge.
        for shift, attenuation in ((1, 0.86), (2, 0.70), (3, 0.53), (4, 0.35)):
            left = line[:-shift] == line[shift:]
            raw = push.copy()
            push[shift:] = np.maximum(push[shift:], raw[:-shift] * left * attenuation)
            push[:-shift] = np.maximum(push[:-shift], raw[shift:] * left * attenuation)
        p[:, 0] += side * push * smooth(0.18, 0.65, along)
    i = np.flatnonzero(
        (abs(p[:, 0]) < 14.9)
        & (p[:, 1] > -15.8)
        & (p[:, 1] < 9.7)
        & (p[:, 2] < 144.3)
        & (along > 2)
    )
    h = np.nan_to_num(shirt.at(p[i, 0], p[i, 1]), nan=120.0)
    p[i, 2] = np.maximum(p[i, 2], h + 0.12)


def simplify(strands, points):
    # Remove redundant polyline samples in low-curvature regions. Keep short
    # chords around the raised ear rim and every original root and tip.
    for iteration in range(8):
        start, end, line, _, _, _ = stations(strands, points)
        j = np.arange(1, len(points) - 1)
        valid = (line[j - 1] == line[j + 1]) & (
            (j - start[line[j]]) % 2 == iteration % 2
        )
        j = j[valid]
        a, b, c = points[j - 1], points[j], points[j + 1]
        chord = c[:, :3] - a[:, :3]
        length2 = np.einsum("ij,ij->i", chord, chord)
        k = np.clip(
            np.einsum("ij,ij->i", b[:, :3] - a[:, :3], chord)
            / np.maximum(length2, 1e-8),
            0,
            1,
        )
        deviation = np.linalg.norm(a[:, :3] + k[:, None] * chord - b[:, :3], axis=1)
        ear = (
            (abs(b[:, 0]) > 5)
            & (b[:, 1] > -3.0)
            & (b[:, 1] < 3.1)
            & (b[:, 2] > 150.0)
            & (b[:, 2] < 157.8)
        )
        remove = (deviation < np.where(ear, 0.009, 0.025)) & (
            length2 < np.where(ear, 0.31**2, 1.7**2)
        )
        remove &= abs(a[:, 3] + k * (c[:, 3] - a[:, 3]) - b[:, 3]) < 0.000075
        keep = np.ones(len(points), bool)
        keep[j[remove]] = False
        counts = np.add.reduceat(keep.astype(np.int32), start)
        strands = strands.copy()
        strands[:, 0] = counts
        points = points[keep]
    return strands, points


def clear_segments(strands, points, ears, shirt):
    _, _, line, along, _, _ = stations(strands, points)
    p = points[:, :3]
    same = (line[:-1] == line[1:]) & (along[:-1] > 0.63)
    for _ in range(2):
        for side, field in ears.items():
            middle = (p[:-1] + p[1:]) * 0.5
            sel = np.flatnonzero(
                same
                & (side * middle[:, 0] > 4.9)
                & (abs(middle[:, 1]) < 4.0)
                & (middle[:, 2] > 149.9)
                & (middle[:, 2] < 158)
            )
            delta = np.zeros(len(sel), np.float32)
            for k in np.linspace(0.10, 0.90, 9):
                v = (1 - k) * p[sel] + k * p[sel + 1]
                valid = (
                    (v[:, 1] > -2.95)
                    & (v[:, 1] < 2.85)
                    & (v[:, 2] > 150.45)
                    & (v[:, 2] < 157.45)
                )
                surface = np.nan_to_num(field.at(v[:, 1], v[:, 2]), nan=0)
                delta = np.maximum(
                    delta, np.where(valid, surface + 0.065 - side * v[:, 0], 0)
                )
            push = np.zeros(len(p), np.float32)
            np.maximum.at(push, sel, delta)
            np.maximum.at(push, sel + 1, delta)
            p[:, 0] += side * push
        sel = np.flatnonzero(
            same & (p[:-1, 2] < 144.7) & (abs(p[:-1, 0]) < 15.4) & (p[:-1, 1] > -16)
        )
        dz = np.zeros(len(sel), np.float32)
        for k in (0.20, 0.40, 0.60, 0.80):
            v = p[sel] * (1 - k) + p[sel + 1] * k
            h = np.nan_to_num(shirt.at(v[:, 0], v[:, 1]), nan=120)
            dz = np.maximum(dz, h + 0.08 - v[:, 2])
        push = np.zeros(len(p), np.float32)
        np.maximum.at(push, sel, dz)
        np.maximum.at(push, sel + 1, dz)
        p[:, 2] += push


def measure(strands, points, ears, shirt):
    start, end, line, along, _, _ = stations(strands, points)
    p = points[:, :3]
    samples = [p]
    render = (strands[line, 2] == 0) & (along > 0.8)
    masks = [render]
    inside = line[:-1] == line[1:]
    for fraction in (0.25, 0.50, 0.75):
        samples.append(p[:-1] * (1 - fraction) + p[1:] * fraction)
        masks.append(render[1:] & render[:-1] & inside)
    ear_total = ear_cross = fabric_total = fabric_cross = 0
    worst_ear = worst_shirt = 0
    for pts, m in zip(samples, masks):
        x, y, z = pts.T
        for side, field in ears.items():
            sel = (
                m
                & (side * x > 5.4)
                & (y > -2.8)
                & (y < 2.7)
                & (z > 150.6)
                & (z < 157.3)
            )
            depth = field.at(y[sel], z[sel]) - side * x[sel]
            ear_total += len(depth)
            ear_cross += int(np.sum(depth > 0.035))
            worst_ear = max(worst_ear, float(np.max(depth, initial=0)))
        sel = (
            m & (abs(x) > 3.5) & (abs(x) < 14.5) & (y > -15.6) & (y < 9.4) & (z < 144.2)
        )
        depth = shirt.at(x[sel], y[sel]) - z[sel]
        depth = depth[np.isfinite(depth)]
        fabric_total += len(depth)
        fabric_cross += int(np.sum(depth > 0.035))
        worst_shirt = max(worst_shirt, float(np.max(depth, initial=0)))
    tip = p[end]
    low = (strands[:, 2] == 0) & (tip[:, 2] < 147) & (abs(tip[:, 0]) > 4)
    bins = [-16, -8, -4, 0, 4, 8]
    return dict(
        ear_sample_crossings=ear_cross,
        ear_samples=ear_total,
        ear_worst_mm=round(worst_ear * 10, 2),
        shirt_sample_crossings=fabric_cross,
        shirt_samples=fabric_total,
        shirt_worst_mm=round(worst_shirt * 10, 2),
        hem_depth_bins_cm=bins,
        hem_depth_counts=np.histogram(tip[low, 1], bins)[0].tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="StudioShoulder16")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--layers", action="store_true")
    args = parser.parse_args(
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    )
    hair = next(o for o in bpy.context.scene.objects if o.type == "CURVES")
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    strands, source = load_strands(
        STAGING / "StudioShoulder15" / "StudioShoulder15.curves"
    )
    ears, shirt = surfaces()
    rows, points = refine_samples(strands, source)
    report = {
        "source": "StudioShoulder15",
        "before": measure(rows, points, ears, shirt),
    }
    start, end, line, along, length, t = stations(rows, points)
    roots = points[start, :3].copy()
    report["styled_lower_strands"] = fit_ends(
        rows, points, shirt, start, end, line, length, t
    )
    shape_banks(rows, points, start, end, line, along, length, t)
    if args.layers:
        report["shorter_face_frame_strands"] = layered_finish(
            rows, points, start, end, line, along, length, t
        )
    fit_clearance(points[:, :3], line, along, ears, shirt)
    if args.layers:
        rows, points = simplify(rows, points)
        clear_segments(rows, points, ears, shirt)
        start = np.cumsum(rows[:, 0]) - rows[:, 0]
    report["after"] = measure(rows, points, ears, shirt)
    report["max_follicle_shift_mm"] = float(np.max(abs(points[start, :3] - roots)) * 10)
    report["alembic"] = stage_geometry(out, args.name, rows, points)
    (out / "fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if args.preview:
        preview(hair, out, args.name, rows, points)


if __name__ == "__main__":
    main()
