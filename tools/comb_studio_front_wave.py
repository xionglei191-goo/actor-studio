"""Sculpt the front part and its two swept banks on the editable v43 groom."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dress_studio_crown import Scalp, read_editable_scene, save_editable_scene
from dress_studio_forelock import COLUMNS, PHOTO_EDGE, Forehead, portrait
from dress_studio_shoulder_curls import in_portrait
from comb_studio_photo_flow import follow_flow
from fit_studio_lob import stations
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry

PARENT = "StudioForelock43"


def shift_follicles(root, scalp, slide, infill, frame):
    rx, ry, rz = root.T
    centre = np.interp(ry, [-3, 1, 5, 8, 10], [-1.9, -2.04, -1.7, -1.25, -0.65])
    patch = np.exp(-0.5 * ((rx - centre) / 2.75) ** 2)
    patch *= smooth(-1.3, 5.7, ry) * smooth(157.7, 160.5, rz)
    edge = smooth(5.85, 8.45, ry) * smooth(157.4, 160.9, rz)
    spread = 0.63 * smooth(1.55, 4.9, rx) - 0.27 * smooth(2.0, 5.3, -rx)
    if frame:
        patch *= 1 - 0.75 * smooth(1.7, 4.8, rx) * edge
    shift = np.zeros_like(root)
    turn = np.zeros_like(root)
    alignment = np.ones(len(root), np.float32)
    errors = []
    repaired = []
    for i in np.flatnonzero(
        ((patch * slide) > 0.013) | infill | ((frame * edge) > 0.025)
    ):
        pos, normal = scalp.outward_surface(tuple(root[i]))
        if normal[2] < 0.04 or normal[1] < -0.3:
            continue
        delta = np.array(
            [
                -slide * patch[i] + frame * edge[i] * spread[i],
                0.0,
                frame * 0.19 * edge[i],
            ]
        )
        tangent = delta - normal * np.dot(delta, normal)
        target, new_normal = scalp.outward_surface(tuple(pos + tangent))
        dot = np.dot(normal, new_normal)
        if dot < 0.85:
            continue
        original_depth = np.dot(root[i] - pos, normal)
        depth = original_depth
        if infill[i] and 0.0005 < depth <= 0.016:
            depth = -depth
        planted = target + depth * new_normal
        for _ in range(2):
            check, n = scalp.outward_surface(tuple(planted))
            planted += (depth - np.dot(planted - check, n)) * n
        check, n = scalp.outward_surface(tuple(planted))
        signed = float(np.dot(planted - check, n))
        errors.append(abs(signed - depth))
        if depth != original_depth:
            repaired.append((original_depth, signed))
        shift[i] = planted - root[i]
        turn[i] = np.cross(normal, new_normal)
        alignment[i] = dot
    planting = {
        "max_distance_to_intended_depth_mm": round(
            10 * float(max(errors, default=0)), 4
        ),
        "replanted_v43_infill": len(repaired),
        "scalp_bvh_winding": scalp.outward_sign,
    }
    if repaired:
        planting["before_after_outward_offset_mm_min_median_max"] = np.round(
            10 * np.percentile(repaired, [0, 50, 100], axis=0).T, 4
        ).tolist()
    return shift, turn, alignment, planting


def form_wave(
    rows, rest, scalp, slide, roll, forward, variation, infill, layers, frame
):
    starts, ends, line, along, length, _ = stations(rows, rest)
    root = rest[starts, :3]
    shift, turn, alignment, planting = shift_follicles(
        root, scalp, slide, infill, frame
    )
    arc = np.cumsum(
        np.r_[0, np.linalg.norm(np.diff(rest[:, :3], axis=0), axis=1)], dtype=np.float64
    )
    at = np.minimum(ends, np.searchsorted(arc, arc[starts] + np.minimum(5.7, length)))
    right = rest[at, 0] > root[:, 0]
    rx, ry, rz = root.T
    # Neighbouring follicles form one lock, with a small amount of independent
    # variation. Short existing fibres remain between the main banks.
    rng = np.random.default_rng(112844)
    noise = rng.uniform(-1, 1, len(rows))
    phase = 2.43 * ry + 0.50 * rx + 0.74 * np.sin(0.84 * ry - 0.28 * rx) + 0.19 * noise
    centre = np.where(right, -0.72, -2.56)
    side_weight = np.exp(-0.5 * ((rx - centre) / np.where(right, 2.7, 2.05)) ** 2)
    outer = (
        side_weight
        * smooth(0.4, 4.45, ry)
        * smooth(157.8, 161.1, rz)
        * smooth(4.1, 9.5, length)
    )
    outer *= 0.82 + 0.16 * noise + 0.12 * np.sin(phase)
    if layers:
        # Neighbouring roots feed overlapping locks while the undercoat
        # holds the original hairline between them.
        neighbours = 0.5 + 0.5 * np.sin(
            2.68 * ry + 0.47 * rx + 0.64 * np.sin(0.77 * ry - 0.28 * rx)
        )
        family = smooth(0.16, 0.86, neighbours)
        fraction = 0.16 + 0.48 * family
        chosen = (noise + 1) * 0.5 < fraction
        outer *= np.where(chosen, 0.65 + 0.39 * family, 0.11 + 0.12 * family)
    work = rest.copy()
    idx = np.flatnonzero(
        (rest[:, 2] > 157.0)
        & (along < 16.8)
        & ((outer[line] > 0.0001) | (np.linalg.norm(shift, axis=1)[line] > 0.0001))
    )
    j = line[idx]
    s = along[idx]
    radial = rest[idx, :3] - root[j]
    axis = np.cross(turn[j], radial)
    rotated = axis + np.cross(turn[j], axis) / (1 + alignment[j, None])
    upper = smooth(157.0, 158.4, rest[idx, 2])
    shift_w = (1 - smooth(4.4, 15.7, s)) * upper
    work[idx, :3] += shift_w[:, None] * (
        shift[j] + (1 - smooth(1.8, 5.75, s))[:, None] * rotated
    )
    front = outer[j] * (1 - smooth(9.0, 16.5, s)) * upper
    sign = np.where(right[j], 1.0, -1.0)
    bank = right[j]
    # The shaft first leans inward over the part. Once it clears the roots
    # it rolls forward, then fans back outward into the existing temple.
    rise = smooth(0, 1.30, s)
    bend = np.exp(
        -0.5 * ((s - np.where(bank, 2.25, 1.65)) / np.where(bank, 2.05, 1.42)) ** 2
    )
    arch = np.exp(-0.5 * ((s - 4.9) / 3.4) ** 2)
    fold = np.sin(phase[j] + 0.16 * s + 0.3 * np.sin(0.35 * s))
    shoulder = np.sin(0.68 * phase[j] - 0.19 * s)
    _, v, _ = portrait(*work[idx, :3].T)
    headroom = smooth(45, 127, v)
    work[idx, 0] += (
        front
        * rise
        * (
            -sign * roll * (np.where(bank, 2.09, 0.82) * bend + 0.54 * arch)
            + variation * 0.30 * fold * arch
        )
    )
    work[idx, 1] += (
        front
        * rise
        * (
            forward * np.where(bank, 2.48, 1.32) * (arch + 0.18 * bend)
            + variation * (0.58 * fold + 0.22 * shoulder) * arch
        )
    )
    work[idx, 2] += (
        front
        * rise
        * headroom
        * (
            roll * np.where(bank, 0.65, 0.38) * bend
            + variation * (0.33 * fold + 0.12 * shoulder) * arch
        )
    )
    work[starts, :3] = root + shift
    return work, dict(
        planting,
        **{
            "follicles_shifted": int((np.linalg.norm(shift, axis=1) > 0.001).sum()),
            "max_follicle_slide_cm": round(
                float(np.linalg.norm(shift, axis=1).max()), 4
            ),
            "raised_render_fibres": int(((outer > 0.34) & (rows[:, 2] == 0)).sum()),
        },
    )


def tuck_below_crest(rows, rest, work, envelope, amount, ribbons):
    starts, _, line, along, _, _ = stations(rows, rest)
    root = rest[starts, :3]
    idx = np.flatnonzero(
        (rest[:, 2] > 159.0)
        & (work[:, 1] > 1.35)
        & (root[line, 1] > 1.15)
        & (along > 0.045)
        & (along < 16.2)
    )
    j = line[idx]
    s = along[idx]
    x, y, z = work[idx, :3].T
    u, v, _ = portrait(x, y, z)
    old_u, old_v, _ = portrait(*rest[idx, :3].T)
    rx, ry, _ = root[j].T
    phase = 2.11 * ry + 0.41 * rx + 0.68 * np.sin(0.82 * ry) + 0.14 * s
    envelope_u = smooth(830 if ribbons else 849, 894 if ribbons else 887, u) * (
        1 - smooth(1070, 1180, u)
    )
    edge = np.interp(old_u, COLUMNS, PHOTO_EDGE)
    # Keep the last centimetre above the existing forehead in place while
    # the surface curls over it. The follicles stay planted separately.
    anchor = (
        smooth(0.045, 1.42, s) * (1 - smooth(11.4, 16.2, s)) * smooth(159, 161.2, z)
    )
    edge_guard = smooth(edge - 32, edge - 3, old_v) * anchor * envelope_u
    u = u + 0.84 * edge_guard * (old_u - u)
    v = v + 0.91 * edge_guard * (old_v - v)
    y = y + 0.75 * edge_guard * (rest[idx, 1] - y)
    curve_u = [846, 873, 894, 917, 943, 968, 988, 1012, 1040, 1070, 1110, 1150]
    curve_v = [183, 164, 146, 130, 118, 111, 113, 121, 134, 151, 176, 207]
    ridge = np.interp(u, curve_u, curve_v) + 4.4 * np.sin(phase)
    if ribbons:
        ridge += 9.2 * np.sin(1.43 * ry + 0.68 * rx) + 3.2 * np.cos(
            0.81 * phase + 0.10 * s
        )
    from_crest = v - ridge
    crest = np.exp(-0.5 * (from_crest / 23) ** 2)
    hollow = np.exp(-0.5 * ((from_crest - 48) / 18) ** 2)
    strength = (
        amount * anchor * envelope_u * smooth(1.4, 5.0, ry) * smooth(1.35, 5.3, y)
    )
    strength *= 1 - 0.93 * smooth(edge - 24, edge + 2, old_v)
    raised = np.minimum(np.maximum(10.65 - y, 0), 2.42 + 0.45 * np.sin(phase))
    recess = 1.01 + 0.25 * np.cos(phase)
    if ribbons:
        # Adjacent locks turn at different heights, leaving some overlapping
        # strands in the shadow under the main wave.
        family = 0.5 + 0.5 * np.cos(1.73 * ry - 0.48 * rx + 0.29 * np.sin(0.2 * s))
        raised *= 0.55 + 0.52 * family
        recess *= 0.48 + 0.51 * (1 - family)
    move = strength * (raised * crest - recess * hollow)
    skin = envelope.front_y(x, z)
    safe = np.where(np.isfinite(skin), np.minimum(y, skin + 0.095), -20)
    target_y = np.maximum(y + move, safe)
    changed_v = v + strength * crest * (4.1 * np.sin(phase) + 1.6 * np.sin(2.3 * phase))
    affected = (edge_guard > 0.0001) | (
        (strength > 0.0001) & ((crest > 0.0001) | (hollow > 0.0001))
    )
    if affected.any():
        work[idx[affected], :3] = in_portrait(
            u[affected], changed_v[affected], target_y[affected]
        )


def loosen_surface(rows, work, amount):
    roots, _, owner, arc, length, _ = stations(rows, work)
    u, v, _ = portrait(*work[:, :3].T)
    root = work[roots, :3]
    rng = np.random.default_rng(4701128)
    use = (
        (arc > 1.35)
        & (arc < 13.2)
        & (work[:, 2] > 163)
        & (root[owner, 1] > -4)
        & (root[owner, 1] < 7.8)
    )
    chosen = {}
    for centre in (745, 771, 797, 818, 837, 854, 872, 892, 951, 983, 1012, 1062, 1100):
        sample = np.flatnonzero(use & (abs(u - centre) < 5.6))
        if len(sample) < 12:
            continue
        edge = np.quantile(v[sample], 0.013)
        outer = sample[
            (v[sample] < edge + 7.0)
            & (v[sample] > edge - 0.8)
            & (rows[owner[sample], 2] == 0)
        ]
        if not len(outer):
            continue
        mid = outer[rng.integers(len(outer))]
        donor = owner[mid]
        neighbours = np.unique(owner[outer])
        neighbours = neighbours[rows[neighbours, 1] == rows[donor, 1]]
        close = np.linalg.norm(root[neighbours] - root[donor], axis=1)
        count = int(rng.integers(3, 7))
        selected = neighbours[np.argsort(close)[:count]]
        for j in selected:
            if j in chosen:
                continue
            positions = outer[owner[outer] == j]
            point = positions[np.argmin(abs(u[positions] - centre))]
            chosen[int(j)] = (
                arc[point],
                rng.uniform(1.25, 2.3),
                rng.uniform(0.36, 0.72),
                rng.uniform(-0.43, 0.15),
                rng.uniform(-0.22, 0.35),
            )
        guides = sample[(rows[owner[sample], 2] == 1) & (abs(v[sample] - edge) < 9.0)]
        if len(guides) and centre in (818, 872, 1012):
            p = guides[np.argmin(abs(v[guides] - edge))]
            chosen[int(owner[p])] = (arc[p], 1.8, 0.44, -0.1, 0.1)
    for j, (centre, span, height, dx, dy) in chosen.items():
        interval = slice(roots[j], roots[j] + rows[j, 0])
        s = arc[interval]
        shape = (
            amount * np.exp(-0.5 * ((s - centre) / span) ** 2) * smooth(0.15, 1.55, s)
        )
        shape *= smooth(158.5, 162.5, work[interval, 2]) * (1 - smooth(12.6, 17, s))
        work[interval, :3] += shape[:, None] * np.array([dx, dy, height])
    return {
        "raised_silhouette_strands": sum(int(rows[j, 2] == 0) for j in chosen),
        "raised_silhouette_guides": sum(int(rows[j, 2] == 1) for j in chosen),
    }


def frame_forehead(rows, rest, work, amount):
    starts, _, line, along, _, _ = stations(rows, rest)
    i = np.flatnonzero(
        (rest[:, 2] > 157.0)
        & (work[:, 1] > 3.0)
        & (rest[starts[line], 1] > 1.0)
        & (along > 0.03)
        & (along < 15.5)
    )
    u, v, _ = portrait(*work[i, :3].T)
    old_u, old_v, _ = portrait(*rest[i, :3].T)
    photo = np.interp(old_u, COLUMNS, PHOTO_EDGE)
    margin = old_v - photo
    window = (
        smooth(-96, -20, margin)
        * (1 - smooth(48, 106, margin))
        * smooth(733, 770, u)
        * (1 - smooth(1137, 1200, u))
    )
    window *= (
        smooth(3.0, 6.0, work[i, 1])
        * smooth(0.03, 1.8, along[i])
        * (1 - smooth(10.5, 15.5, along[i]))
    )
    window *= smooth(157.0, 158.1, rest[i, 2]) * amount
    keep = window > 0.0001
    i = i[keep]
    u = u[keep]
    v = v[keep]
    window = window[keep]
    # Comb the steep edges towards the temples; a small upward lift is enough
    # in the flatter centre. Blend the leading lengths into their own locks.
    arc = along[i]
    rx, ry, _ = rest[starts[line[i]], :3].T
    lock = 0.94 + 0.09 * np.sin(2.23 * ry + 0.5 * rx + 0.16 * arc)
    du = 27.2 * smooth(1019, 1102, u) - 12.5 * (1 - smooth(777, 859, u))
    dv = 5.8 + 3.9 * smooth(1027, 1105, u) + 2.8 * (1 - smooth(777, 828, u))
    target = in_portrait(u + window * lock * du, v - window * lock * dv, work[i, 1])
    work[i, :3] = target


def fit_skin(rows, rest, work, envelope):
    starts, ends, line, _, length, _ = stations(rows, rest)
    free = np.any(abs(work[:, :3] - rest[:, :3]) > 0, axis=1)
    free[starts] = False
    editable = np.flatnonzero(free)
    for _ in range(3):
        fitted = work[editable].copy()
        envelope.fit(rest[editable], fitted)
        work[editable] = fitted
    near = np.flatnonzero((line[1:] == line[:-1]) & (free[1:] | free[:-1]))
    before = (rest[near] + rest[near + 1]) * 0.5
    for _ in range(12):
        middle = (work[near] + work[near + 1]) * 0.5
        gap = envelope.worse(before, middle)
        hits = gap > 0.018
        if not hits.any():
            break
        active = near[hits]
        _, front = envelope.clearance(middle[hits])
        for dim, selection in ((1, front), (2, ~front)):
            push = np.zeros(len(work), np.float32)
            amount = (gap[hits][selection] + 0.019) * 1.3
            for end in (0, 1):
                target = active[selection] + end
                permitted = free[target]
                np.maximum.at(push, target[permitted], amount[permitted])
            work[:, dim] += push
    gap0 = envelope.worse(rest[editable], work[editable])
    gap1 = envelope.worse(before, (work[near] + work[near + 1]) * 0.5)
    displacement = np.linalg.norm(work[:, :3] - rest[:, :3], axis=1)
    moved = np.maximum.reduceat(displacement, starts) > 0.1
    assert np.array_equal(rest[:, 3], work[:, 3]) and np.array_equal(
        rest[rest[:, 2] <= 157.0], work[rest[:, 2] <= 157.0]
    )
    return {
        "controls_checked": len(editable),
        "midpoints_checked": len(near),
        "controls_new_depth_over_0_35mm": int((gap0 > 0.035).sum()),
        "midpoints_new_depth_over_0_35mm": int((gap1 > 0.035).sum()),
        "max_added_depth_mm": round(
            10 * max(float(gap0.max(initial=0)), float(gap1.max(initial=0))), 4
        ),
        "original_controls_below_157cm_exact": int((rest[:, 2] <= 157.0).sum()),
        "render_fibres_moved_over_1mm": int((moved & (rows[:, 2] == 0)).sum()),
        "guides_moved_over_1mm": int((moved & (rows[:, 2] == 1)).sum()),
        "p95_length_change_cm": round(
            float(np.percentile(abs(stations(rows, work)[4] - length)[moved], 95)) if moved.any() else 0., 4
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--slide", type=float, default=1.08)
    parser.add_argument("--roll", type=float, default=1.0)
    parser.add_argument("--forward", type=float, default=1.0)
    parser.add_argument("--variation", type=float, default=1.0)
    parser.add_argument("--layers", action="store_true")
    parser.add_argument("--undercut", type=float, default=0.0)
    parser.add_argument("--ribbons", action="store_true")
    parser.add_argument("--loose", type=float, default=0.0)
    parser.add_argument("--frame-edge", type=float, default=0.0)
    parser.add_argument("--photo-flow", type=float, default=0.0)
    parser.add_argument(
        "--photo-guide",
        default=str(
            Path(__file__).resolve().parents[1]
            / "evidence/groom-realism-20261128/sweep44/photo-flow.npz"
        ),
    )
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if Path(bpy.data.filepath).stem != PARENT:
        raise ValueError("Open the editable " + PARENT + " groom first")
    rows, rest = load_strands(STAGING / "Sources" / ("GA_" + PARENT + ".curves"))
    published_count = len(rows)
    infill_data = json.loads((STAGING / PARENT / "forelock.json").read_text())["infill"]
    old_count = (
        published_count - infill_data["new_render_strands"] - infill_data["new_guides"]
    )
    artist_rows, artist_points = read_editable_scene()
    if (
        not np.array_equal(artist_rows, rows)
        or not np.allclose(artist_points[:, :3], rest[:, :3], atol=2.5e-5, rtol=0)
        or not np.allclose(artist_points[:, 3], rest[:, 3], atol=2e-8, rtol=0)
    ):
        rows, rest = artist_rows, artist_points
    face = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    scalp = Scalp(face)
    index = np.arange(len(rows))
    infill = (index >= old_count) & (index < published_count)
    work, report = form_wave(
        rows,
        rest,
        scalp,
        args.slide,
        args.roll,
        args.forward,
        args.variation,
        infill,
        args.layers,
        args.frame_edge,
    )
    envelope = Forehead(scalp)
    if args.undercut:
        tuck_below_crest(rows, rest, work, envelope, args.undercut, args.ribbons)
    if args.frame_edge:
        frame_forehead(rows, rest, work, args.frame_edge)
    if args.photo_flow:
        with np.load(args.photo_guide) as reference:
            report.update(follow_flow(rows, work, reference, args.photo_flow))
    if args.loose:
        report.update(loosen_surface(rows, work, args.loose))
    report.update(fit_skin(rows, rest, work, envelope))
    report.update(
        parent=PARENT,
        parameters=vars(args),
        render_strands=int((rows[:, 2] == 0).sum()),
        guides=int((rows[:, 2] == 1).sum()),
        points=len(work),
    )
    target = STAGING / args.name
    target.mkdir(exist_ok=True)
    report["alembic"] = stage_geometry(target, args.name, rows, work)
    (target / "wave.json").write_text(json.dumps(report, indent=2))
    save_editable_scene(args.name, target, rows, work)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
