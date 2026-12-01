"""Sculpt the return curl and overlapping short locks on the editable v54 shoulder."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comb_studio_front_wave import fit_skin
from dress_studio_crown import Scalp, read_editable_scene, save_editable_scene
from dress_studio_forelock import Forehead, portrait
from dress_studio_shoulder_curls import check_and_fit, in_portrait
from finish_studio_loose_locks import curved_trace, sample_depth, section, visible_depth
from fit_studio_lob import stations, surfaces
from settle_studio_locks import (
    clear_fabric,
    hem_correction,
    loosen_forelock,
    profile_limits,
    settle_profile,
    taper_loose_fibres,
)
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry


PARENT = "StudioLayers54"
SECTION_ROW = 715


@dataclass(frozen=True)
class Lock:
    width: float
    behind: float
    thickness: float
    render_count: int
    relief: float
    trace: tuple


# Centreline coordinates are in the registered portrait. The depth fields are
# real centimetres behind the section and above the local facing surface.
# The lower, longer layer turns beneath some of the shorter locks.
# fmt: off
UNDER = [
    Lock(17, 2.2, 1.15, 1550, -0.55, ((666, 715), (663, 740), (659, 769), (646, 803), (638, 836), (645, 865), (662, 882), (681, 889))),
    Lock(21, 3.0, 1.45, 2350, -0.8, ((681, 715), (683, 749), (687, 778), (678, 804), (669, 839), (674, 870), (696, 894), (725, 903), (747, 898))),
    Lock(21, 2.4, 1.12, 2200, -0.65, ((698, 715), (700, 746), (706, 777), (704, 806), (691, 840), (697, 872), (711, 895), (735, 911), (757, 906), (775, 888))),
    Lock(19, 2.5, 1.15, 1250, -0.5, ((719, 715), (721, 744), (727, 777), (736, 803), (746, 837), (748, 866), (741, 894), (729, 905))),
    Lock(21, 2.4, 1.1, 700, -0.3, ((749, 715), (755, 755), (764, 789), (775, 817), (783, 844), (781, 866), (765, 891), (745, 904))),
]
# fmt: on
# fmt: off
SURFACE = [
    Lock(10, 0.44, 0.76, 450, 0.2, ((648, 715), (650, 739), (646, 759), (636, 780), (626, 802), (619, 825), (621, 847), (631, 861))),
    Lock(13, 0.71, 0.88, 700, 0.46, ((661, 715), (665, 739), (664, 761), (655, 781), (642, 802), (632, 831), (634, 851), (647, 873))),
    Lock(12, 0.2, 0.65, 700, 0.79, ((675, 715), (670, 739), (668, 756), (675, 779), (686, 796), (703, 814), (724, 826), (751, 835), (777, 836))),
    Lock(12, 0.97, 0.75, 850, 0.36, ((681, 715), (683, 740), (687, 760), (682, 778), (673, 796), (656, 813), (644, 836), (644, 852))),
    Lock(17, 0.15, 0.8, 1100, 0.93, ((694, 715), (693, 742), (694, 765), (703, 786), (717, 804), (738, 821), (764, 832), (794, 837), (812, 833))),
    Lock(15, 0.86, 0.68, 850, 0.49, ((709, 715), (711, 744), (713, 765), (722, 788), (738, 809), (759, 824), (785, 829), (810, 825))),
    Lock(15, 0.43, 0.64, 700, 0.28, ((728, 715), (734, 740), (739, 767), (746, 790), (757, 806), (773, 816), (795, 817), (810, 812))),
    Lock(14, 0.65, 0.7, 480, 0.23, ((753, 715), (762, 746), (768, 775), (772, 800), (768, 825), (765, 848), (750, 873))),
    Lock(15, 0.45, 0.68, 400, 0.14, ((778, 715), (784, 745), (790, 773), (790, 804), (782, 832), (765, 850))),
]
# fmt: on
# fmt: off
LOOSE = [
    Lock(10, 0.25, 0.65, 16, 0.32, ((645, 715), (641, 739), (629, 764), (618, 786), (598, 810), (578, 821))),
    Lock(12, 0.6, 0.84, 25, 0.52, ((649, 715), (646, 744), (633, 772), (618, 801), (603, 820), (583, 832))),
    Lock(13, 0.9, 0.78, 37, 0.31, ((654, 715), (654, 737), (649, 761), (636, 785), (620, 808), (608, 832), (593, 849), (581, 858))),
    Lock(15, 0.42, 0.86, 38, 0.43, ((659, 715), (658, 742), (653, 766), (641, 793), (633, 821), (633, 849), (643, 880), (665, 899))),
    Lock(13, 0.35, 0.74, 52, 1.04, ((666, 715), (668, 741), (663, 765), (670, 789), (689, 809), (718, 825), (751, 833), (787, 829), (820, 818))),
    Lock(15, 0.5, 0.85, 57, 1.18, ((680, 715), (677, 744), (682, 770), (699, 793), (728, 811), (757, 819), (796, 820), (824, 815))),
    Lock(14, 0.38, 0.75, 54, 1.12, ((687, 715), (686, 743), (693, 775), (712, 803), (741, 825), (775, 840), (805, 846), (822, 844))),
    Lock(17, 0.52, 0.76, 45, 0.89, ((706, 715), (712, 747), (720, 775), (735, 804), (758, 823), (788, 839), (820, 850))),
]
# fmt: on


def photographic_path(trace, encoded, origin):
    coarse = np.asarray(trace, float)
    knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coarse, axis=0), axis=1))]
    ticks = np.linspace(0, knots[-1], max(25, round(knots[-1] / 2)))
    points = np.column_stack([curved_trace(ticks, knots, coord) for coord in coarse.T])
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    mid = (points[1:] + points[:-1]) * 0.5 - origin
    ix = np.clip(np.rint(mid[:, 0]).astype(int), 0, encoded.shape[1] - 1)
    iy = np.clip(np.rint(mid[:, 1]).astype(int), 0, encoded.shape[0] - 1)
    axes = encoded[iy, ix]
    confidence = np.linalg.norm(axes, axis=1)
    observed = 0.5 * np.arctan2(axes[:, 1], axes[:, 0])
    heading = np.arctan2(steps[:, 1], steps[:, 0])
    turn = (observed - heading + np.pi / 2) % np.pi - np.pi / 2
    angle = heading + 0.76 * smooth(0.30, 0.77, confidence) * np.clip(turn, -0.55, 0.55)
    steered = np.column_stack((np.cos(angle), np.sin(angle))) * lengths[:, None]
    correction = np.vstack(([0.0, 0.0], np.cumsum(steered - steps, axis=0)))
    correction -= (ticks / ticks[-1])[:, None] * correction[-1]
    return ticks / ticks[-1], points + np.clip(correction, -8.0, 8.0), knots[-1]


def dress_inner_layer(rows, rest, work, layout, u, v, shirt, strength, settle):
    roots, ends, owner, arc, length, _ = layout
    q, h, d = u[ends], v[ends], rest[ends, 1]
    spread = smooth(609, 656, q) * (1 - smooth(790, 832, q))
    reach = smooth(808, 858, h)
    middle = np.exp(-(((q - 726 + 14 * settle) / 49) ** 2))
    phase = 0.135 * q + 0.57 * d + 0.26 * rest[roots, 1]
    variation = 0.78 + 0.20 * np.sin(phase) + 0.08 * np.cos(1.45 * phase)
    drop = strength * spread * reach * (5.0 + 28.0 * middle) * variation
    ids = np.flatnonzero((drop[owner] > 0.025) & (v > 746) & (rest[:, 2] < 147.1))
    row = owner[ids]
    weight = smooth(753, 868, v[ids]) * smooth(0, 1, 1 - (length[row] - arc[ids]) / 6.9)
    shift = drop[row] * weight
    col = u[ids] + shift * (
        0.23 - 0.65 * (1 - smooth(636, 702, u[ids])) + 0.20 * np.cos(phase[row])
    )
    col -= (
        settle
        * weight
        * spread[row]
        * reach[row]
        * middle[row]
        * (12.5 + 2.8 * np.sin(phase[row]))
    )
    dep = (
        rest[ids, 1]
        + weight * spread[row] * reach[row] * np.clip(3.5 - d[row], 0.0, 5.8) * 0.80
    )
    work[ids, :3] = clear_fabric(col, v[ids] + shift, dep, shirt)
    return int(((drop > 3) & (rows[:, 2] == 0)).sum())


def comb(rows, rest, work, layout, u, v, shirt, npz, strength, loose_amount, settle):
    roots, ends, owner, arc, length, _ = layout
    hairs, q, depth, outer, crossing = section(
        rest, owner, v, u, SECTION_ROW, (600, 823), arc=arc
    )
    facing = visible_depth(work, False)
    envelope = profile_limits(rest) if settle else None
    used = np.zeros(len(hairs), bool)
    loose_fibres = np.zeros(len(rows), bool)
    rng = np.random.default_rng(551340)
    report = {}
    for layer, locks in (("loose", LOOSE), ("surface", SURFACE), ("under", UNDER)):
        counts = []
        for index, lock in enumerate(locks):
            center = lock.trace[0][0]
            curve, path, extent = photographic_path(
                lock.trace, npz["shoulder"], npz["origin"]
            )
            lateral = (q - center) / lock.width
            deep = (depth - outer + lock.behind) / lock.thickness
            available = (length[hairs] - crossing) * 30.0
            # Short source hairs may form a near-surface lock of their own.
            # Allocating them to the long return curl would stretch its fibres.
            eligible = (
                ~used
                & (abs(lateral) < 1.7)
                & (abs(deep) < 2.3)
                & (available > extent * 0.41)
            )
            score = (
                lateral**2
                + deep**2
                + 0.38 * (np.maximum(0, 1 - available / extent)) ** 2
            )
            score += rng.uniform(0, 0.26, len(score))
            picked = []
            for kind, count in (
                (0, lock.render_count),
                (1, max(1, round(lock.render_count * 0.039))),
            ):
                if layer == "loose":
                    count = round(count * loose_amount)
                if layer == "surface" and lock.trace[-1][0] > 759:
                    count = round(count * (1 - 0.25 * settle))
                pool = np.flatnonzero(eligible & (rows[hairs, 2] == kind))
                picked.extend(pool[np.argsort(score[pool])[:count]])
            selected = np.asarray(picked, dtype=int)
            used[selected] = True
            selected_hairs = hairs[selected]
            if layer == "loose":
                loose_fibres[selected_hairs] = True
            counts.append(
                (
                    int((rows[selected_hairs, 2] == 0).sum()),
                    int((rows[selected_hairs, 2] == 1).sum()),
                )
            )
            if not len(selected):
                continue
            ids = np.concatenate(
                [np.arange(roots[r], ends[r] + 1) for r in selected_hairs]
            )
            ix = np.repeat(np.arange(len(selected)), rows[selected_hairs, 0])
            distance = arc[ids] - crossing[selected[ix]]
            mask = (distance > 0) & (rest[ids, 2] < 150.2)
            ids, ix, distance = ids[mask], ix[mask], distance[mask]
            s = selected[ix]
            natural = np.maximum(0.1, length[hairs[s]] - crossing[s])
            noise = rng.uniform(-1, 1, (len(selected), 4))
            # Coherent locks spread gradually, with individually staggered tips.
            family = 0.20 * (q[s] - center) + 0.96 * depth[s] + 0.46 * index
            duration = np.clip(
                0.94
                + 0.072 * np.sin(family)
                + 0.044 * noise[ix, 0]
                + 0.09 * (natural * 30 / extent - 1),
                0.75,
                1.12,
            )
            across_neck = layer != "under" and lock.trace[-1][0] > 756
            if across_neck:
                duration -= (
                    settle
                    * (0.042 if layer == "loose" else 0.105)
                    * (0.84 + np.sin(family + 0.88 * noise[ix, 0]))
                )
            t = np.clip(distance / natural, 0, 1) * duration
            coords = np.column_stack([np.interp(t, curve, xy) for xy in path.T])
            direction = (path[-1] - path[-2]) / np.linalg.norm(path[-1] - path[-2])
            coords += (np.maximum(0, t - 1) * extent)[:, None] * direction
            rel = q[s] - center
            disperse = (0.71 + 0.16 * np.cos(4 * t + 0.32 * index)) * rel
            phase = family + 2.2 * noise[ix, 1]
            fan = np.sin(np.pi * np.minimum(t, 1))
            coords[:, 0] += (
                disperse
                + (2.8 + 2.4 * np.cos(family)) * np.sin(7 * t + phase) * fan
                + noise[ix, 2] * (1.0 + 4.7 * t)
            )
            coords[:, 1] += 2.1 * np.sin(5 * t + phase) * fan + t * (
                0.17 * rel + 3.0 * noise[ix, 3]
            )
            if layer == "under":
                tuck = settle * smooth(0.52, 1, t)
                coords[:, 0] -= tuck * (15 + 4 * np.sin(family))
                coords[:, 1] += tuck * (4.9 - 9 * smooth(737, 766, coords[:, 0]))
            elif across_neck:
                tuck = settle * smooth(0.64, 1, t)
                coords[:, 1] += tuck * (7.5 + 6.5 * np.sin(family + 0.7 * noise[ix, 1]))
            cu, cv = coords.T
            surface = sample_depth(facing, cu, cv)
            local = rest[ids, 1]
            arch = 0.55 * (1 - np.minimum(1, (rel / lock.width) ** 2))
            offset = (
                lock.relief
                + arch
                + 0.34 * np.cos(5.5 * t + phase)
                + 0.38 * (depth[s] - outer[s] + lock.behind)
            )
            desired = np.where(
                np.isfinite(surface), surface + offset, local + lock.relief
            )
            desired = np.clip(desired, local - 2.6, local + 5.0)
            if settle:
                xyz = settle_profile(
                    in_portrait(cu, cv, desired),
                    work[ids],
                    t,
                    phase,
                    noise[ix, 0],
                    envelope,
                    layer,
                    settle,
                )
                cu, cv, _ = portrait(*xyz.T)
                desired = xyz[:, 1]
            xyz = clear_fabric(cu, cv, desired, shirt)
            blend = np.minimum(1, strength * smooth(0, 1.50, distance))
            work[ids, :3] += blend[:, None] * (xyz - work[ids, :3])
        report[layer] = {
            "strands": sum(k[0] for k in counts),
            "guides": sum(k[1] for k in counts),
            "locks": counts,
        }
    return report, loose_fibres


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--directions", type=Path, required=True)
    cli.add_argument("--strength", type=float, default=1.0)
    cli.add_argument("--under", type=float, default=1.0)
    cli.add_argument("--loose", type=float, default=1.0)
    cli.add_argument("--settle", type=float, default=0.0)
    cli.add_argument("--forelock", type=float, default=0.0)
    cli.add_argument("--hem", type=Path)
    cli.add_argument("--taper", type=float, default=0.0)
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if (
        Path(bpy.data.filepath).stem != PARENT
        or not args.name.isidentifier()
        or args.name == PARENT
    ):
        raise ValueError("Open the v54 source and provide a distinct output name")
    if (
        not all(
            0 <= n <= 1.5
            for n in (args.strength, args.under, args.loose, args.settle, args.forelock)
        )
        or not 0 <= args.taper <= 1
    ):
        raise ValueError("Comb strengths must be finite and between 0 and 1.5")
    rows, rest = load_strands(STAGING / "Sources" / ("GA_" + PARENT + ".curves"))
    original, data = read_editable_scene()
    if not (
        np.array_equal(original, rows)
        and np.allclose(data[:, :3], rest[:, :3], rtol=0, atol=2.5e-5)
        and np.allclose(data[:, 3], rest[:, 3], rtol=0, atol=2e-8)
    ):
        rows, rest = original, data
    layout = stations(rows, rest)
    u, v, _ = portrait(*rest[:, :3].T)
    work = rest.copy()
    objects = set(bpy.context.scene.objects)
    collider = surfaces()
    with np.load(args.directions) as directions:
        inner = dress_inner_layer(
            rows, rest, work, layout, u, v, collider[1], args.under, args.settle
        )
        traces, loose_fibres = comb(
            rows,
            rest,
            work,
            layout,
            u,
            v,
            collider[1],
            directions,
            args.strength,
            args.loose,
            args.settle,
        )
    hem = {}
    if args.hem:
        with np.load(args.hem) as calibration:
            hem = hem_correction(work, layout, calibration, 0.95, collider[1])
    changed = (
        np.maximum.reduceat(
            np.linalg.norm(work[:, :3] - rest[:, :3], axis=1), layout[0]
        )
        > 0
    )
    contacts = check_and_fit(rows, rest, work, changed, collider)
    for obj in set(bpy.context.scene.objects) - objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    assert np.array_equal(work[layout[0]], rest[layout[0]]) and np.array_equal(
        rest[:, 3], work[:, 3]
    )
    assert np.array_equal(rest[u > 950], work[u > 950]) and np.array_equal(
        rest[rest[:, 2] > 151.4], work[rest[:, 2] > 151.4]
    )
    forehead = {}
    if args.forelock:
        lower = work.copy()
        forehead = loosen_forelock(rows, rest, work, layout, u, v, args.forelock)
        face = next(
            obj
            for obj in bpy.context.scene.objects
            if obj.type == "MESH" and "FaceMesh" in obj.name
        )
        scalp = fit_skin(rows, lower, work, Forehead(Scalp(face)))
        if (
            scalp["controls_new_depth_over_0_35mm"]
            or scalp["midpoints_new_depth_over_0_35mm"]
        ):
            raise ValueError("The forelock crosses the scalp")
        forehead["scalp"] = scalp
    assert np.array_equal(work[layout[0]], rest[layout[0]]) and np.array_equal(
        work[:, 3], rest[:, 3]
    )
    taper = {}
    if args.taper:
        taper = taper_loose_fibres(rows, work, loose_fibres, args.taper)
        assert np.array_equal(work[layout[0]], rest[layout[0]]) and np.array_equal(
            work[layout[1], 3], rest[layout[1], 3]
        )
    assert np.isfinite(work).all()
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    report = {
        "source": PARENT,
        "settings": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "long_inner_strands": inner,
        "layers": traces,
        "forelock": forehead,
        "hem": hem,
        "loose_fibre_taper": taper,
        "contact": contacts,
        "alembic": stage_geometry(out, args.name, rows, work),
    }
    (out / "crossed-locks.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    save_editable_scene(args.name, out, rows, work)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
