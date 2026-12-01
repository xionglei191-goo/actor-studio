"""Comb the visible, separated loose ends at the outside of the v57 left shoulder."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dress_studio_crown import read_editable_scene, save_editable_scene
from dress_studio_forelock import portrait
from dress_studio_shoulder_curls import check_and_fit, in_portrait, subdivide_sections
from finish_studio_curl_wisps import pick_fibres, spline
from finish_studio_loose_locks import section
from fit_studio_lob import stations
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry

PARENT = "StudioCross57"

# Count, lateral spread in centimetres, depth offset at the tip in centimetres,
# and the comb stroke in registered frontal pixels. Each stroke starts on the
# existing outer layer. Staggered members extend different distances along it.
# fmt: off
STROKES = [
    (32, .040,  .55, [(659,727),(653,748),(645,772),(637,790),(625,804),(613,814),(600,819),(584,823),(570,826)]),
    (24, .045, -.98, [(660,755),(653,780),(644,806),(632,829),(616,845),(601,852),(584,855),(571,856)]),
    (13, .060, 1.12, [(652,745),(648,769),(643,793),(630,809),(613,823),(599,834),(587,847),(578,852)]),
    (16, .053, -.42, [(646,708),(641,732),(635,753),(627,769),(617,780),(609,789),(601,801),(596,805)]),
    (13, .040,  .34, [(658,724),(653,745),(645,761),(636,771),(626,776),(616,781),(607,787),(601,793)]),
    (10, .065, -.76, [(655,766),(650,791),(640,811),(629,824),(617,833),(608,842),(601,848),(594,850)]),
    ( 7, .045,  .62, [(643,698),(641,721),(635,741),(624,754),(613,763),(606,778),(601,793),(597,805)]),
]
# fmt: on


def comb(rows, rest, groups, strokes):
    roots, tips, owner, along, length, _ = stations(rows, rest)
    u, v, _ = portrait(*rest[:, :3].T)
    result = rest.copy()
    widths = []
    rng = np.random.default_rng(582619)
    for number, ((_, spread, tip_depth, path), strands) in enumerate(
        zip(strokes, groups)
    ):
        path = np.asarray(path, dtype=float)
        col, row = path[0]
        hairs, _, depth, _, cross = section(
            rest, owner, v, u, row, (col - 36, col + 36), arc=along
        )
        lookup = dict(zip(hairs, zip(depth, cross)))
        # The control points lie on a genuine three-dimensional curve. Each
        # member carries its own original section depth into the outgoing tip.
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        t = distance / distance[-1]
        for strand in strands:
            start_depth, anchor_arc = lookup[strand]
            ids = np.arange(roots[strand], tips[strand] + 1)
            ids = ids[along[ids] > anchor_arc]
            s = (along[ids] - anchor_arc) / max(0.001, length[strand] - anchor_arc)
            before = max(roots[strand], ids[0] - 1)
            a = (anchor_arc - along[before]) / max(
                0.0001, along[ids[0]] - along[before]
            )
            start_u = u[before] + a * (u[ids[0]] - u[before])
            guide = rows[strand, 2] == 1
            phase, drift, division, reach, end_taper = rng.uniform(0, 1, 5)
            depth_curve = start_depth + tip_depth * smooth(0.18, 1, t)
            depth_curve += (0.42 + 0.20 * drift) * np.sin(np.pi * t) + 0.18 * np.sin(
                2 * np.pi * t + number
            ) * t
            directions = path.copy()
            directions[:, 0] += (start_u - col) * (1 - t) ** 2
            if not guide:
                # An end can divide into two or three fine sections. Its members
                # still share their initial bend, and do not terminate together.
                frame = np.gradient(directions, axis=0)
                normal = (
                    np.column_stack((-frame[:, 1], frame[:, 0]))
                    / np.maximum(0.1, np.linalg.norm(frame, axis=1))[:, None]
                )
                fork = (
                    -1 if division < 0.35 else 1 if division > 0.72 else 0
                ) * smooth(0.56, 0.98, t)
                offset = (
                    spread
                    * 30
                    * (
                        (drift - 0.5) * 1.5 * np.sin(0.83 * np.pi * t)
                        + fork * (1.30 + 0.40 * np.sin(4 * t + number))
                    )
                )
                offset += 0.67 * np.sin(5.6 * t + phase * 6.28) * np.sin(np.pi * t)
                directions += normal * offset[:, None]
                depth_curve += (0.27 * (drift - 0.5) + 0.33 * fork) * t + 0.14 * np.sin(
                    7 * t + phase * 6.28
                ) * np.sin(np.pi * t)
            profile = in_portrait(*directions.T, depth_curve)
            progress = s * (0.97 if guide else 0.89 + 0.11 * reach)
            fitted = spline(profile, progress)
            blend = smooth(0, 0.21, s)
            result[ids, :3] += blend[:, None] * (fitted - rest[ids, :3])
            if not guide:
                remaining = np.r_[
                    np.cumsum(
                        np.linalg.norm(np.diff(result[ids, :3], axis=0), axis=1)[::-1]
                    )[::-1],
                    0,
                ]
                shaft = np.clip(
                    rest[roots[strand], 3] * (0.66 + 0.23 * drift), 0.0034, 0.0080
                )
                tip = rest[tips[strand], 3]
                desired = tip + (shaft - tip) * smooth(
                    0, 0.28 + 0.42 * end_taper, remaining
                )
                value = np.maximum(
                    rest[ids, 3], rest[ids, 3] + blend * (desired - rest[ids, 3])
                )
                widths.append((ids, value))
    return result, widths


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--density", type=float, default=1.0)
    cli.add_argument("--fine", action="store_true")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if (
        Path(bpy.data.filepath).stem != PARENT
        or not args.name.isidentifier()
        or args.name == PARENT
    ):
        raise ValueError("Open the editable v57 source and use a distinct output name")
    if not 0 < args.density <= 3.0:
        raise ValueError("Expected a positive fibre count multiplier up to three")
    rows, source = load_strands(STAGING / "Sources" / ("GA_" + PARENT + ".curves"))
    actual, positions = read_editable_scene()
    if not (
        np.array_equal(actual, rows)
        and np.allclose(source[:, :3], positions[:, :3], atol=2.5e-5, rtol=0)
        and np.allclose(source[:, 3], positions[:, 3], atol=2e-8, rtol=0)
    ):
        rows, source = actual, positions
    recipe = STROKES
    control_guides = None
    if args.fine:
        counts = (11, 5, 8, 13, 7, 4, 4)
        control_guides = (1, 1, 1, 1, 0, 0, 0)
        recipe = [
            (n, spread * 1.08, dep, path)
            for n, (_, spread, dep, path) in zip(counts, STROKES)
        ]
        n, spread, dep, path = recipe[3]
        recipe[3] = (
            n,
            spread,
            dep,
            [*path[:4], (623, 786), (616, 792), (608, 797), (597, 803)],
        )
    strokes = [
        (max(1, round(n * args.density)), spread, dep, path)
        for n, spread, dep, path in recipe
    ]
    groups, used = pick_fibres(
        rows,
        source,
        [(n, spread, path) for n, spread, _, path in strokes],
        guides_per_stroke=control_guides,
    )
    roots, _, owner, _, _, _ = stations(rows, source)
    _, v, _ = portrait(*source[:, :3].T)
    rows, rest, old_points = subdivide_sections(
        rows, source, roots, used[owner] & (v > 685), 0.105
    )
    before = set(bpy.context.scene.objects)
    work, widths = comb(rows, rest, groups, strokes)
    contacts = check_and_fit(rows, rest, work, used)
    for obj in set(bpy.context.scene.objects) - before:
        bpy.data.objects.remove(obj, do_unlink=True)
    for ids, values in widths:
        work[ids, 3] = values
    roots, ends, owner, _, _, _ = stations(rows, rest)
    assert np.array_equal(rest[roots], work[roots]) and np.array_equal(
        rest[ends, 3], work[ends, 3]
    )
    assert np.array_equal(work[~used[owner]], rest[~used[owner]])
    assert (
        np.array_equal(source[v < 680], work[old_points[v < 680]])
        and np.isfinite(work).all()
    )
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    report = {
        "source": PARENT,
        "density": args.density,
        "fine": args.fine,
        "groups": [s.tolist() for s in groups],
        "render_fibres": int((used & (rows[:, 2] == 0)).sum()),
        "guides": int((used & (rows[:, 2] == 1)).sum()),
        "new_control_points": len(rest) - len(source),
        "contacts": contacts,
        "alembic": stage_geometry(out, args.name, rows, work),
    }
    (out / "wisps.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    save_editable_scene(args.name, out, rows, work)
    print(json.dumps({k: v for k, v in report.items() if k != "groups"}), flush=True)


if __name__ == "__main__":
    main()
