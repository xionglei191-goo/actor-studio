"""Comb overlapping front locks and graduated ends on the editable studio groom."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comb_studio_front_wave import fit_skin
from dress_studio_crown import Scalp, read_editable_scene, save_editable_scene
from dress_studio_forelock import COLUMNS, PHOTO_EDGE, Forehead, portrait
from dress_studio_shoulder_curls import check_and_fit, in_portrait
from finish_studio_loose_locks import curved_trace, section, drape_collar, fine_strokes
from fit_studio_lob import stations, surfaces
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry


PARENT = "StudioSweep49"
# A comb stroke is located by its cross-section in the existing groom. The
# last list traces the lock in the registered portrait. Depth is in native cm.
# Across the front, horizontal positions are fixed while the trace supplies Y.
CROWN_COLUMNS = [678, 711, 747, 784, 813, 835, 858, 881, 905, 927]
FRONT = [
    (91, 12, 0.44, [222, 174, 141, 112, 95, 89, 93, 104, 123, 137]),
    (119, 16, 0.31, [239, 201, 159, 128, 112, 102, 101, 111, 129, 140]),
    (143, 16, 0.55, [253, 204, 168, 146, 127, 117, 113, 120, 131, 146]),
    (165, 17, 0.15, [264, 227, 183, 157, 146, 139, 134, 127, 131, 147]),
    (188, 17, 0.65, [270, 226, 195, 175, 164, 155, 153, 146, 142, 155]),
    (207, 14, 0.26, [295, 249, 217, 188, 176, 170, 161, 151, 151, 166]),
    (225, 14, 0.13, [302, 256, 225, 201, 188, 181, 177, 171, 176, 188]),
]
# At the shoulders, the traces run down the picture and supply X. Some
# adjacent locks cross before separating again. Each has its own terminal row.
SHOULDER_ROWS = [610, 663, 702, 744, 775, 801, 824, 846, 869, 890, 914]
LEFT = [
    (642, 13, 0.49, 838, [677, 657, 641, 632, 621, 613, 615, 627, 649, 675, 710]),
    (659, 12, 0.70, 879, [694, 685, 670, 648, 637, 631, 631, 640, 657, 681, 712]),
    (676, 12, 1.05, 850, [696, 685, 673, 668, 675, 691, 718, 760, 794, 810, 812]),
    (692, 13, 0.73, 903, [705, 699, 688, 677, 665, 655, 651, 656, 672, 702, 745]),
    (712, 15, 1.28, 864, [722, 709, 702, 706, 717, 735, 759, 792, 805, 798, 783]),
    (734, 16, 0.57, 895, [744, 731, 713, 692, 680, 674, 694, 719, 753, 788, 795]),
    (754, 14, 0.65, 828, [749, 736, 725, 731, 747, 771, 793, 808, 813, 808, 798]),
    (776, 17, 0.40, 879, [770, 763, 751, 742, 743, 757, 773, 786, 785, 774, 762]),
]
RIGHT = [
    (
        1134,
        19,
        0.57,
        875,
        [1180, 1153, 1134, 1122, 1120, 1128, 1145, 1170, 1186, 1189, 1174],
    ),
    (
        1160,
        14,
        1.20,
        902,
        [1186, 1171, 1154, 1146, 1151, 1164, 1181, 1192, 1194, 1180, 1156],
    ),
    (
        1181,
        14,
        0.61,
        872,
        [1205, 1191, 1176, 1167, 1174, 1189, 1209, 1225, 1228, 1214, 1196],
    ),
    (
        1199,
        12,
        1.35,
        903,
        [1240, 1220, 1198, 1187, 1187, 1196, 1207, 1210, 1204, 1189, 1166],
    ),
    (
        1214,
        12,
        0.64,
        862,
        [1239, 1230, 1217, 1206, 1213, 1228, 1247, 1261, 1260, 1244, 1217],
    ),
    (
        1227,
        13,
        1.03,
        886,
        [1261, 1244, 1232, 1221, 1230, 1247, 1264, 1271, 1267, 1250, 1229],
    ),
    (
        1243,
        13,
        0.58,
        849,
        [1277, 1262, 1251, 1241, 1245, 1257, 1274, 1285, 1285, 1270, 1251],
    ),
    (
        1260,
        13,
        0.32,
        884,
        [1292, 1278, 1261, 1249, 1252, 1264, 1282, 1291, 1290, 1274, 1254],
    ),
]


def family(q, depth, strokes, phase):
    centers = np.asarray([s[0] for s in strokes])
    width = np.asarray([s[1] for s in strokes])
    # Nearby hairs share a comb stroke. The group boundary varies across depth.
    where = q + 1.9 * np.sin(1.8 * depth + 0.14 * q) + 1.2 * np.sin(phase)
    score = abs(where[:, None] - centers) / width
    index = score.argmin(axis=1)
    offset = q - centers[index]
    return index, offset, 1 - smooth(0.70, 1.48, score[np.arange(len(q)), index])


def comb_bank(rows, rest, work, layout, u, v, strokes, strength, front, breakup):
    roots, ends, owner, arc, length, _ = layout
    axis, normal = (u, v) if front else (v, u)
    ranges = (69, 237) if front else ((609, 805) if strokes is LEFT else (1119, 1285))
    hairs, q, depth, outer = section(
        rest, owner, axis, normal, 835 if front else 744, ranges, front
    )
    root = rest[roots[hairs], :3]
    phase = 0.77 * root[:, 0] + 1.47 * root[:, 1] + 0.33 * depth
    groups, gap, assignment = family(q, depth, strokes, phase)
    assignment *= smooth(-2.8 if front else -3.2, -0.22, depth - outer)
    assignment *= np.clip(strength, 0, 1.2)
    # Drop back-facing hair where the shoulder cross-section overlaps the neck.
    if not front:
        assignment *= smooth(-4.7, -1.2, depth)
    member = np.full(len(rows), -1, np.int32)
    member[hairs] = np.arange(len(hairs))
    idx = np.flatnonzero(
        (member[owner] >= 0) & ((rest[:, 2] > 157.2) if front else (rest[:, 2] < 149.5))
    )
    row = member[owner[idx]]
    keep = assignment[row] > 0.004
    idx, row = idx[keep], row[keep]
    tick = CROWN_COLUMNS if front else SHOULDER_ROWS
    rng = np.random.default_rng(51731 + int(front))
    strand_noise = rng.uniform(-1, 1, len(hairs))
    used = np.zeros(len(rows), bool)
    new_tips = []
    for g, stroke in enumerate(strokes):
        chosen = groups[row] == g
        ids, r = idx[chosen], row[chosen]
        if not len(ids):
            continue
        h = hairs[r]
        along = axis[ids].copy()
        t = np.clip((along - tick[0]) / (tick[-1] - tick[0]), 0, 1)
        w = assignment[r]
        subphase = 0.44 * gap[r] + 1.62 * depth[r] + 0.54 * g
        w = w * (1 - breakup * 0.48 * (0.5 + 0.5 * np.cos(subphase)))
        if front:
            w = (
                w
                * smooth(681, 739, along)
                * (1 - smooth(874, 920, along))
                * smooth(0.15, 1.7, arc[ids])
            )
            w *= smooth(157.2, 160.6, rest[ids, 2]) * (1 - smooth(14.5, 20.0, arc[ids]))
            w *= 1 - smooth(
                -32, -8, normal[ids] - np.interp(along, COLUMNS, PHOTO_EDGE)
            )
            compaction = 0.70 + 0.14 * np.sin(4.6 * t + 0.8 * g)
        else:
            w = w * smooth(628, 720, along) * smooth(8, 12, arc[ids])
            end_weight = smooth(0, 1, 1 - (length[h] - arc[ids]) / 5.8)
            target_end = (
                stroke[3]
                + 0.52 * gap[r]
                + 6.8 * np.sin(phase[r] + g)
                + 3.4 * strand_noise[r]
            )
            d_end = np.clip(target_end - v[ends[h]], -44, 65)
            along += w * end_weight * d_end
            t = np.clip((along - tick[0]) / (tick[-1] - tick[0]), 0, 1)
            compaction = 0.69 + 0.15 * np.sin(4.8 * t + 0.67 * g)
        target = curved_trace(along, tick, stroke[-1]) + compaction * gap[r]
        # Retain small differences within each lock; vary the twist along its
        # course to separate specular reflections on neighbouring curved surfaces.
        wave = np.sin(2 * np.pi * t + 0.71 * g + 0.12 * gap[r])
        target += (2.0 + 1.2 * strand_noise[r]) * wave + 1.3 * np.sin(
            phase[r] + 6.3 * t
        )
        subwave = np.sin((6.0 + 1.1 * np.cos(subphase)) * t + subphase)
        target += breakup * (6.9 if front else 9.8) * subwave * np.sin(np.pi * t)
        delta = np.clip(
            target - normal[ids], -43 if front else -76, 43 if front else 76
        )
        shape = (0.6 + 0.4 * np.sin(np.pi * t)) if front else smooth(0.15, 0.65, t)
        fold = stroke[2] * (0.50 + 0.50 * np.sin((1.15 * t + 0.18 * g) * np.pi))
        y = rest[ids, 1] + w * shape * (
            fold
            + 0.25 * wave
            + 0.13 * gap[r] / stroke[1]
            + breakup * 0.43 * np.sin(1.37 * subphase + 6.8 * t)
        )
        d = w * delta
        target_xyz = (
            in_portrait(along, normal[ids] + d, y)
            if front
            else in_portrait(normal[ids] + d, along, y)
        )
        active = w > 0.0001
        base = work[ids[active], :3]
        work[ids[active], :3] = target_xyz[active] + (1 - np.minimum(1.0, w[active]))[
            :, None
        ] * (base - rest[ids[active], :3])
        used[np.unique(h[w > 0.025])] = True
        new_tips.append(int((used & (rows[:, 2] == 0)).sum()))
    return used, {
        "strands": int((used & (rows[:, 2] == 0)).sum()),
        "guides": int((used & (rows[:, 2] == 1)).sum()),
        "per_stroke_render_counts": np.diff([0] + new_tips).tolist(),
    }


def graduate_ends(rows, rest, work, layout, u, v, amount):
    roots, ends, owner, arc, length, _ = layout
    tip = rest[ends]
    # Shorten alternating interior locks by sliding controls towards their
    # own roots along the original shafts, retaining their full topology.
    q = u[ends]
    phase = 1.82 * tip[:, 0] + 1.03 * tip[:, 1]
    isolation = 0.5 + 0.5 * np.cos(phase + 0.68 * np.sin(0.93 * tip[:, 1]))
    left = q < 889
    inside = smooth(629, 660, q) * (1 - smooth(809, 842, q)) + smooth(1100, 1143, q) * (
        1 - smooth(1251, 1285, q)
    )
    bank = inside * smooth(773, 855, v[ends]) * (1 - smooth(-0.9, 3.0, tip[:, 1]))
    bank *= 0.15 + 0.85 * smooth(0.23, 0.84, isolation)
    shift = amount * bank * np.where(left, 1.48, 1.02)
    j = np.flatnonzero(
        (shift[owner] > 0.012) & (rest[:, 2] < 144.8) & (arc > length[owner] - 7.5)
    )
    h = owner[j]
    target = arc[j] - shift[h] * smooth(0, 1, 1 - (length[h] - arc[j]) / 7.5) * smooth(
        0, 0.8, 144.8 - rest[j, 2]
    )
    # Arc length increases inside each row and the per-strand offsets keep each
    # ordered search inside the same strand, despite duplicate root stations.
    step = float(np.ceil(length.max()) + 2)
    coord = owner.astype(float) * step + arc
    k = np.searchsorted(coord, h * step + target, side="right") - 1
    k = np.clip(k, roots[h], ends[h] - 1)
    f = np.clip((target - arc[k]) / np.maximum(arc[k + 1] - arc[k], 1.0e-7), 0, 1)
    work[j, :3] = rest[k, :3] + f[:, None] * (rest[k + 1, :3] - rest[k, :3])
    return {
        "shortened_render_strands": int(((shift > 0.10) & (rows[:, 2] == 0)).sum()),
        "p95_arc_shortening_cm": round(
            float(np.quantile(shift[shift > 0.10], 0.95))
            if (shift > 0.10).any()
            else 0.0,
            3,
        ),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--crown", type=float, default=0.88)
    cli.add_argument("--ends", type=float, default=0.91)
    cli.add_argument("--graduation", type=float, default=1.0)
    cli.add_argument("--breakup", type=float, default=0.0)
    cli.add_argument("--collar", type=float, default=0.0)
    cli.add_argument("--wisps", type=float, default=0.0)
    cli.add_argument("--surface", type=float, default=0.0)
    cli.add_argument("--front-density", type=float, default=1.0)
    cli.add_argument("--turn-under", type=float, default=0.0)
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if not args.name.isidentifier() or args.name == PARENT:
        raise ValueError("Supply a distinct groom asset name")
    if not all(
        np.isfinite(v) and 0.0 <= v <= 1.25
        for k, v in vars(args).items()
        if k != "name"
    ):
        raise ValueError("Groom strengths must be between 0 and 1.25")
    if Path(bpy.data.filepath).stem != PARENT:
        raise ValueError("Open the editable " + PARENT + " groom")
    rows, rest = load_strands(STAGING / "Sources" / ("GA_" + PARENT + ".curves"))
    editable, xyz = read_editable_scene()
    if (
        not np.array_equal(rows, editable)
        or not np.allclose(rest[:, :3], xyz[:, :3], rtol=0, atol=2.5e-5)
        or not np.allclose(rest[:, 3], xyz[:, 3], rtol=0, atol=2e-8)
    ):
        rows, rest = editable, xyz
    layout = stations(rows, rest)
    roots = layout[0]
    u, v, _ = portrait(*rest[:, :3].T)
    work = rest.copy()
    report = {"source": PARENT, "settings": vars(args)}
    report["interior"] = graduate_ends(rows, rest, work, layout, u, v, args.graduation)
    for key, strokes in (("left_shoulder", LEFT), ("right_shoulder", RIGHT)):
        _, report[key] = comb_bank(
            rows, rest, work, layout, u, v, strokes, args.ends, False, args.breakup
        )
    objects = set(bpy.context.scene.objects)
    colliders = surfaces()
    if args.collar:
        report["lower_drape"] = drape_collar(
            rows, work, colliders[1], args.collar, args.surface, args.turn_under
        )
    if args.wisps:
        report["shoulder_wisps"] = fine_strokes(
            rows, rest, work, layout, u, v, args.wisps, False, args.surface
        )
    changed = (
        np.maximum.reduceat(np.linalg.norm(work[:, :3] - rest[:, :3], axis=1), roots)
        > 0
    )
    report["collisions"] = check_and_fit(rows, rest, work, changed, colliders)
    for obj in set(bpy.context.scene.objects) - objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    lower = work.copy()
    _, report["left_front"] = comb_bank(
        rows, rest, work, layout, u, v, FRONT, args.crown, True, args.breakup
    )
    if args.wisps:
        report["crown_wisps"] = fine_strokes(
            rows,
            rest,
            work,
            layout,
            u,
            v,
            args.wisps,
            True,
            args.surface,
            args.front_density,
        )
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    report["scalp"] = fit_skin(rows, lower, work, Forehead(Scalp(face)))
    if (
        report["scalp"]["controls_new_depth_over_0_35mm"]
        or report["scalp"]["midpoints_new_depth_over_0_35mm"]
    ):
        raise ValueError("The dressed forelock adds measurable scalp intersections")
    assert np.array_equal(work[roots], rest[roots]) and np.array_equal(
        work[:, 3], rest[:, 3]
    )
    assert np.isfinite(work).all()
    report["roots_unchanged"] = len(roots)
    report["diameters_unchanged"] = len(work)
    target = STAGING / args.name
    target.mkdir(exist_ok=True)
    report["alembic"] = stage_geometry(target, args.name, rows, work)
    (target / "locks.json").write_text(json.dumps(report, indent=2))
    save_editable_scene(args.name, target, rows, work)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
