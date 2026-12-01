"""Finish the shoulder curl with overlapping locks and a few loose, tapered fibres."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dress_studio_crown import read_editable_scene, save_editable_scene
from dress_studio_shoulder_curls import (
    check_and_fit,
    collar_underlayer,
    in_portrait,
    subdivide_free_ends,
)
from fit_studio_lob import stations
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry

# Portrait-plane comb strokes, ordered across the growing hair. The depth of
# every station is sampled from the real three-dimensional outer hair surface.
STROKES = [
    (5, 0.07, [(643, 692), (640, 719), (633, 743), (624, 764), (612, 783), (605, 805)]),
    (4, 0.05, [(651, 718), (641, 742), (628, 766), (619, 793), (613, 814), (603, 826)]),
    (8, 0.10, [(654, 727), (645, 747), (629, 775), (620, 806), (619, 835), (633, 858)]),
    (6, 0.08, [(646, 739), (637, 764), (630, 788), (626, 817), (633, 846), (647, 872)]),
    (
        11,
        0.12,
        [
            (655, 711),
            (653, 744),
            (643, 773),
            (642, 796),
            (650, 823),
            (670, 848),
            (697, 861),
        ],
    ),
    (
        41,
        0.23,
        [
            (665, 708),
            (660, 741),
            (661, 767),
            (674, 792),
            (698, 816),
            (730, 838),
            (766, 850),
        ],
    ),
    (
        52,
        0.27,
        [
            (681, 704),
            (675, 736),
            (682, 767),
            (696, 792),
            (717, 811),
            (747, 829),
            (784, 832),
        ],
    ),
    (
        30,
        0.20,
        [
            (698, 720),
            (699, 746),
            (704, 770),
            (720, 795),
            (741, 811),
            (764, 823),
            (795, 822),
        ],
    ),
    (
        22,
        0.17,
        [
            (652, 762),
            (647, 788),
            (644, 812),
            (646, 836),
            (653, 860),
            (674, 882),
            (701, 888),
        ],
    ),
]


def camera(points):
    x, y, z = points[:, :3].T
    cx, cz = y - 231.5, z - 155.75
    scale = (960 / np.tan(np.deg2rad(15.912776 / 2))) / (
        -0.9998948 * cx - 0.014504 * cz
    )
    return 960 + x * scale, 540 - scale * (-0.014504 * cx + 0.9998948 * cz)


def scan(line, points, u, v, row):
    j = np.flatnonzero(
        (line[:-1] == line[1:])
        & (v[:-1] <= row)
        & (v[1:] > row)
        & (u[:-1] > 555)
        & (u[:-1] < 857)
    )
    t = (row - v[j]) / (v[j + 1] - v[j])
    return (
        j,
        t,
        u[j] + t * (u[j + 1] - u[j]),
        points[j, 1] + t * (points[j + 1, 1] - points[j, 1]),
    )


def visible_depth(col, xs, ys):
    nearest = abs(xs - col).min()
    sel = abs(xs - col) < nearest + 5.5
    return float(np.quantile(ys[sel], 0.993))


def pick_fibres(rows, points, strokes, *, guides_per_stroke=None):
    roots, tips, line, _, _, _ = stations(rows, points)
    u, v = camera(points)
    used = np.zeros(len(rows), bool)
    groups = []
    for number, (count, width, path) in enumerate(strokes):
        col, row = path[0]
        j, _, xs, ys = scan(line, points, u, v, row)
        ids = line[j]
        # Each member starts at its own follicle and joins the comb stroke
        # from the hair that was already visible at the upper station.
        available = (
            (~used[ids])
            & (v[tips[ids]] > path[-1][1] - 44)
            & (points[roots[ids], 2] > 151)
        )
        if not available.any():
            raise ValueError(f"No source hair reaches the end of stroke {number}")
        depth = visible_depth(col, xs[available], ys[available]) - (
            0.6 if count > 20 else 0.4
        )
        nearby = max(14.0, abs(xs[available] - col).min() + 5)
        close = available & (abs(xs - col) < nearby) & (abs(ys - depth) < 3.3)
        dist = ((xs - col) / (3.6 + 7 * width)) ** 2 + ((ys - depth) / 0.8) ** 2
        selected = []
        for guide in (0, 1):
            pool = np.flatnonzero(close & (rows[ids, 2] == guide))
            candidates = ids[pool[np.argsort(dist[pool])]]
            _, first = np.unique(candidates, return_index=True)
            candidates = candidates[np.sort(first)]
            guide_count = int(count >= 20) if guides_per_stroke is None else guides_per_stroke[number]
            wanted = count if guide == 0 else guide_count
            selected.extend(candidates[:wanted].tolist())
        selection = np.asarray(selected, dtype=int)
        if len(selection) < max(2, count // 3):
            raise ValueError(
                f"Could not find the visible fibres for stroke {number}: {len(selection)}/{count}"
            )
        used[selection] = True
        groups.append(selection)
    return groups, used


def spline(controls, progress):
    steps = np.r_[
        0,
        np.cumsum(np.maximum(0.005, np.linalg.norm(np.diff(controls, axis=0), axis=1))),
    ]
    steps /= steps[-1]
    tangent = np.empty_like(controls)
    tangent[0] = (controls[1] - controls[0]) / (steps[1] - steps[0])
    tangent[-1] = (controls[-1] - controls[-2]) / (steps[-1] - steps[-2])
    tangent[1:-1] = (controls[2:] - controls[:-2]) / (steps[2:] - steps[:-2])[:, None]
    j = np.clip(np.searchsorted(steps, progress) - 1, 0, len(steps) - 2)
    span = steps[j + 1] - steps[j]
    t = np.clip((progress - steps[j]) / span, 0, 1)
    t2, t3 = t * t, t * t * t
    return (
        (2 * t3 - 3 * t2 + 1)[:, None] * controls[j]
        + (t3 - 2 * t2 + t)[:, None] * span[:, None] * tangent[j]
        + (-2 * t3 + 3 * t2)[:, None] * controls[j + 1]
        + (t3 - t2)[:, None] * span[:, None] * tangent[j + 1]
    )


def dress_strokes(rows, points, groups, strokes, fine_locks):
    roots, tips, line, along, length, _ = stations(rows, points)
    u, v = camera(points)
    # Depth comes from the unmodified groom; an earlier loose wisp must
    # never become the support surface for the next lock.
    surface = points.copy()
    rng = np.random.default_rng(371128)
    diameter_updates = []
    for i, ((count, width, path), selection) in enumerate(zip(strokes, groups)):
        cols, levels = np.array(path, dtype=float).T
        depth = []
        for col, row in path:
            _, _, xs, ys = scan(line, surface, u, v, row)
            depth.append(visible_depth(col, xs, ys))
        depth = np.array(depth)
        depth[1:-1] = 0.22 * depth[:-2] + 0.56 * depth[1:-1] + 0.22 * depth[2:]
        for k in range(1, len(depth)):
            depth[k] = np.clip(depth[k], depth[k - 1] - 1.2, depth[k - 1] + 1.2)
        t = np.linspace(0, 1, len(depth))
        depth += (0.18 if fine_locks else (0.48 if count >= 20 else 0.25)) * np.sin(
            np.pi * t
        )
        depth[-1] -= 0.36 if count >= 20 else 0.12
        guide = in_portrait(cols, levels, depth)
        for strand in selection:
            seg = np.arange(roots[strand], tips[strand] + 1)
            j = seg[:-1][(v[seg[:-1]] <= levels[0]) & (v[seg[1:]] > levels[0])]
            if not len(j):
                raise ValueError("Lost the attachment of a selected strand")
            j = j[np.argmax(surface[j, 1])]
            f = (levels[0] - v[j]) / (v[j + 1] - v[j])
            anchor = surface[j, :3] + f * (surface[j + 1, :3] - surface[j, :3])
            arc = along[j] + f * (along[j + 1] - along[j])
            ids = seg[along[seg] > arc]
            s = (along[ids] - arc) / max(0.001, length[strand] - arc)
            profile = guide.copy()
            delta = anchor - guide[0]
            profile += (1 - t)[:, None] ** 2 * delta
            # The bundle loosens through its arc rather than converging on a
            # single artificial tip. Guides run through its centre.
            if rows[strand, 2] == 0:
                lateral = rng.normal(0, width)
                forward = rng.normal(0, width * 0.8)
                twist = rng.uniform(0, 2 * np.pi)
                profile[:, 0] += (
                    lateral + width * 0.33 * np.sin(4.5 * t + twist)
                ) * np.sin(0.80 * np.pi * t)
                profile[:, 1] += forward * np.sin(0.84 * np.pi * t)
                profile[:, 2] += rng.normal(0, width) * t
                reach = rng.uniform(0.85, 1.0)
            else:
                reach = 0.94
            fitted = spline(profile, s * reach)
            blend = smooth(0, 0.23, s)
            if fine_locks and i >= 4:
                blend *= 0.63 + 0.15 * np.sin(np.pi * s)
            points[ids, :3] += blend[:, None] * (fitted - points[ids, :3])
            if fine_locks and rows[strand, 2] == 0:
                # A loose fibre carries its shaft diameter almost to its end.
                # The inherited long-style taper already made many of these
                # strands finer than 15 microns several centimetres above the tip.
                amount = rng.uniform(0.67, 0.85) if i < 4 else rng.uniform(0.38, 0.57)
                shaft = np.clip(surface[roots[strand], 3] * amount, 0.0030, 0.0074)
                remaining = (
                    (1 - s)
                    * np.linalg.norm(np.diff(points[seg, :3], axis=0), axis=1).sum()
                    * (1 - arc / length[strand])
                )
                thin = rng.uniform(0.00042, 0.00105)
                profile = thin + (shaft - thin) * smooth(
                    0, rng.uniform(0.65, 1.25), remaining
                )
                original = surface[ids, 3]
                value = original + smooth(0, 0.22, s) * np.maximum(
                    0, profile - original
                )
                diameter_updates.append((ids, value))
    return diameter_updates


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--fine-locks", action="store_true")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if Path(bpy.data.filepath).stem != "StudioCurl36":
        raise ValueError("Open the editable StudioCurl36 groom")
    originals = set(bpy.context.scene.objects)
    rows, source = load_strands(STAGING / "StudioCurl36/StudioCurl36.curves")
    editable, positions = read_editable_scene()
    if (
        not np.array_equal(editable, rows)
        or not np.allclose(source[:, :3], positions[:, :3], atol=2.5e-5, rtol=0)
        or not np.allclose(source[:, 3], positions[:, 3], atol=2e-8, rtol=0)
    ):
        rows, source = editable, positions
    parent, root_style = load_strands(STAGING / "Sources/GA_StudioNape29.curves")
    if not np.array_equal(rows[:, 1:], parent[:, 1:]):
        raise ValueError(
            "The edited source no longer has the same guide and strand order"
        )
    bank, _, phase = collar_underlayer(parent, root_style)
    strokes = STROKES
    if args.fine_locks:
        counts = [10, 9, 12, 9, 15, 20, 24, 13, 14]
        strokes = [
            (counts[i], width * (1.55 if i >= 4 else 1.25), path)
            for i, (_, width, path) in enumerate(STROKES)
        ]
    groups, used = pick_fibres(rows, source, strokes)
    work = np.maximum(used, bank)
    rows, rest, original_ids = subdivide_free_ends(rows, source, used)
    points = rest.copy()
    roots, ends, line, along, length, _ = stations(rows, points)
    sg = np.flatnonzero((bank[line] > 0.02) & (points[:, 2] < 144.1) & (~used[line]))
    s = line[sg]
    t = smooth(0, 1, 1 - (length[s] - along[sg]) / 3.1)
    lift = 0.10 + 0.29 * np.sin(2.07 * phase[s]) + 0.14 * np.cos(3.16 * phase[s])
    points[sg, 2] += bank[s] * t * lift
    points[sg, 0] += bank[s] * t * 0.19 * np.cos(1.76 * phase[s])
    if args.fine_locks:
        points[sg, 0] += bank[s] * t * (0.60 + 0.37 * np.cos(0.89 * phase[s]))
        points[sg, 1] += bank[s] * t * 0.27
    widths = dress_strokes(rows, points, groups, strokes, args.fine_locks)
    report = check_and_fit(rows, rest, points, work)
    points[sg, 3] *= 1 - 0.30 * bank[s] * t
    for ids, value in widths:
        points[ids, 3] = value
    protected = (source[:, 0] >= 0) | (source[:, 2] > 151.4)
    assert np.array_equal(points[original_ids[protected]], source[protected])
    assert np.array_equal(points[roots], rest[roots]) and points[:, 3].min() > 0
    report.update(
        {
            "from": "StudioCurl36",
            "retapered_loose_fibres": len(widths),
            "stroke_render_strands": int((used & (rows[:, 2] == 0)).sum()),
            "stroke_guides": int((used & (rows[:, 2] == 1)).sum()),
            "fibres_per_stroke": [len(g) for g in groups],
            "tapered_underlayer_points": int(len(sg)),
            "unchanged_right_or_upper_points": int(protected.sum()),
        }
    )
    for obj in set(bpy.context.scene.objects) - originals:
        bpy.data.objects.remove(obj, do_unlink=True)
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    report["alembic"] = stage_geometry(out, args.name, rows, points)
    (out / "wisps.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_editable_scene(args.name, out, rows, points)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
