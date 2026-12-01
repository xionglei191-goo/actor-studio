"""Spread the backward turn of the studio's temple locks over the real ear surface."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dress_studio_crown import read_editable_scene, save_editable_scene
from dress_studio_forelock import portrait
from dress_studio_shoulder_curls import in_portrait
from dress_studio_temples import downward_section
from finish_studio_loose_locks import (
    curved_trace,
    projected_depth,
    sample_depth,
    section,
)
from fit_studio_lob import stations, Surface, triangles
from style_reference_hair import STAGING, load_strands, smooth, stage_geometry

PARENT = "StudioCrownFold63"

# Visible paths through the left temple of the portrait. The centre part of
# each section remains tied to the original shafts passing through row 305.
ROWS = np.array([218, 250, 277, 305, 338, 371, 405, 435, 465, 491], float)
LOCKS = (
    (5.5, [709, 697, 686, 676, 665, 654, 643, 637, 631, 626]),
    (7.5, [724, 713, 704, 695, 684, 675, 670, 669, 670, 670]),
    (4.2, [738, 729, 721, 714, 707, 702, 695, 685, 678, 673]),
)


def strand_section(rows, points, owner, heights):
    """Use the farthest available sampling height on short as well as long shafts."""
    values = np.full((len(rows), 3), np.nan, np.float32)
    for z in heights:
        xy = downward_section(rows, points, owner, z)
        valid = np.isfinite(xy[:, 0])
        values[valid, :2], values[valid, 2] = xy[valid], z
    return values


def comb(rows, rest, strength, spread):
    starts, ends, owner, arc, length, _ = stations(rows, rest)
    mid = downward_section(rows, rest, owner, 158.15)
    lower = strand_section(
        rows, rest, owner, (157.4, 156.4, 155.5, 154.3, 153.2, 152.5)
    )
    upper = strand_section(
        rows, rest, owner, (158.9, 159.7, 160.7, 161.9, 163.0, 164.2)
    )
    sx, sy = mid.T
    delta = upper[:, 1] - lower[:, 1]
    selected = (
        np.isfinite(sx + delta)
        & (abs(sx) > 5.9)
        & (sy > -7)
        & (sy < 7.7)
        & (delta > 2.0)
        & (upper[:, 2] - lower[:, 2] > 3.5)
    )
    indices = np.flatnonzero(
        selected[owner]
        & (rest[:, 2] > lower[owner, 2])
        & (rest[:, 2] < upper[owner, 2])
    )
    s = owner[indices]
    z = rest[indices, 2]
    side = np.sign(sx[s])
    depth = sy[s]
    span = upper[s, 2] - lower[s, 2]
    t = (z - lower[s, 2]) / span
    # Locks sharing a follicle neighbourhood turn at related heights. The outer
    # and inner layers cross at different depths as they pass over the ear.
    bank = 0.66 * np.sin(
        0.88 * depth + 0.21 * rest[starts[s], 2] + 0.64 * side
    ) + 0.34 * np.sin(1.53 * depth + 0.64 * abs(sx[s]) - 0.62 * side)
    height_shift = spread * (1.2 * bank + 0.40 * np.tanh((abs(sx[s]) - 8.1) * 1.4))
    progress = np.clip(t + 4 * t * (1 - t) * height_shift / span, 0, 1)
    # A near-linear centre distributes the front-to-back displacement along
    # the shaft. The smooth endpoints meet the existing upper and lower locks.
    progress = 0.57 * progress + 0.43 * smooth(0, 1, progress)
    destination = lower[s, 1] + progress * delta[s]
    envelope = (
        smooth(0.0, 0.19, t)
        * (1 - smooth(0.81, 1, t))
        * smooth(0.16, 1.65, arc[indices])
        * smooth(0.13, 0.85, length[s] - arc[indices])
        * smooth(5.9, 8.15, abs(sx[s]))
        * smooth(2.0, 4.8, delta[s])
        * smooth(-7, -4.6, depth)
        * (1 - smooth(5.4, 7.7, depth))
    )
    envelope *= np.where(side < 0, 1.0, 0.72)
    work = rest.copy()
    work[indices, 1] += strength * envelope * (destination - rest[indices, 1])
    relief = 0.15 * spread * bank + 0.06 * np.sin((z - 157.0) * 0.78 + 0.84 * depth)
    work[indices, 0] += side * strength * envelope * relief
    work[starts], work[ends] = rest[starts], rest[ends]
    return work


def surface_locks(rows, work, amount):
    starts, ends, owner, arc, length, _ = stations(rows, work)
    u, v, _ = portrait(*work[:, :3].T)
    hairs, col, depth, outer = section(work, owner, v, u, 305, (654, 744))
    lookup = np.full(len(rows), -1, int)
    lookup[hairs] = np.arange(len(hairs))
    grid = projected_depth(work[rows[owner, 2] == 0, :3], (590, 200, 792, 505))
    jobs = []
    for group, (width, cols) in enumerate(LOCKS):
        dx = col - cols[3]
        eligible = (abs(dx) < width * 1.25) & (depth >= outer - 1.2)
        members = hairs[eligible]
        picked = np.zeros(len(rows), bool)
        picked[members] = True
        ids = np.flatnonzero(
            picked[owner]
            & (v > ROWS[0])
            & (v < ROWS[-1])
            & (work[:, 2] > 152.5)
            & (work[:, 2] < 164.2)
        )
        if not len(ids):
            continue
        s = owner[ids]
        ref = lookup[s]
        y = v[ids]
        rank = np.clip((depth[ref] - outer[ref] + 1.2) / 1.45, 0, 1)
        fan = 0.65 + 0.62 * smooth(286, 424, y)
        wave = np.sin(0.83 * work[starts[s], 0] + 0.5 * work[starts[s], 1])
        row_end = 452 + 19 * wave + 9 * np.sin(dx[ref] * 0.47)
        envelope = (
            smooth(226, 297, y)
            * (1 - smooth(row_end, row_end + 32, y))
            * smooth(0.15, 1.55, arc[ids])
            * smooth(0.2, 1.25, length[s] - arc[ids])
            * smooth(152.5, 153.2, work[ids, 2])
            * (1 - smooth(163.1, 164.2, work[ids, 2]))
        )
        envelope *= (
            amount
            * (1 - smooth(0.70, 1.25, abs(dx[ref]) / width))
            * smooth(0, 0.58, rank)
        )
        sample_cols = np.asarray(cols, dtype=float)
        sections = np.stack(
            [sample_depth(grid, sample_cols + offset, ROWS) for offset in (-3, 0, 3)],
            axis=1,
        )
        measured = np.isfinite(sections).any(axis=1)
        levels = np.median(
            np.where(
                np.isfinite(sections[measured]),
                sections[measured],
                np.nanmedian(sections[measured], axis=1)[:, None],
            ),
            axis=1,
        )
        profile = np.interp(ROWS, ROWS[measured], levels)
        centre = (
            curved_trace(y, ROWS, sample_cols)
            + fan * dx[ref]
            + 1.35 * wave * np.sin((y - 305) * 0.022)
        )
        front = curved_trace(y, ROWS, profile)
        relief = (
            0.17
            + 0.48 * rank
            + 0.13 * wave
            + 0.21 * np.cos((y - 358) * 0.029 + 0.9 * group)
        )
        d = front + relief + (depth[ref] - outer[ref]) * 0.35
        target = in_portrait(centre, y, d)
        jobs.append((ids, envelope, target))
    for ids, envelope, target in jobs:
        work[ids, :3] += envelope[:, None] * (target - work[ids, :3])
    return [int((env > 0.45).sum()) for _, env, _ in jobs]


def fit_side(rows, rest, work):
    starts, ends, owners, _, original_length, _ = stations(rows, rest)
    free = np.any(work[:, :3] != rest[:, :3], axis=1)
    changed = np.flatnonzero(free)
    if not len(changed):
        raise ValueError("No temple shafts were selected")
    adjacent = np.flatnonzero((owners[:-1] == owners[1:]) & (free[:-1] | free[1:]))
    mesh = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and "FaceMesh" in o.name
    )
    skin = triangles([mesh], skin=True)
    worst, violations = 0, 0
    for side in (-1, 1):
        field = Surface(
            skin, np.arange(-12, 13.01, 0.075), np.arange(150, 166.01, 0.075), 0, side
        )

        def intrusion(xyz):
            return (
                np.nan_to_num(field.at(xyz[:, 1], xyz[:, 2]), nan=-30.0)
                - side * xyz[:, 0]
            )

        edits = changed[side * rest[changed, 0] > 0]
        links = adjacent[side * rest[adjacent, 0] > 0]
        fractions = (0.25, 0.50, 0.75)
        allowance = [
            np.maximum(0, intrusion(rest[links] * (1 - f) + rest[links + 1] * f))
            for f in fractions
        ]
        original = np.maximum(0, intrusion(rest[edits]))
        work[edits, 0] += side * np.maximum(
            0, intrusion(work[edits]) - original + 0.035
        )
        for _ in range(12):
            push = np.zeros(len(work), np.float32)
            for f, allowed in zip(fractions, allowance):
                gap = intrusion(work[links] * (1 - f) + work[links + 1] * f) - allowed
                hits = gap > 0.012
                if not hits.any():
                    continue
                for index in (links[hits], links[hits] + 1):
                    permitted = free[index]
                    np.maximum.at(
                        push, index[permitted], (gap[hits][permitted] + 0.022) * 1.35
                    )
            if push.max() == 0:
                break
            work[:, 0] += side * push
        for gaps in [
            intrusion(work[edits]) - original,
            *(
                intrusion(work[links] * (1 - f) + work[links + 1] * f) - v
                for f, v in zip(fractions, allowance)
            ),
        ]:
            violations += int((gaps > 0.035).sum())
            worst = max(worst, float(gaps.max(initial=0)))
    displacement = np.linalg.norm(work[:, :3] - rest[:, :3], axis=1)
    moved = np.maximum.reduceat(displacement, starts) > 0.1
    assert (
        np.array_equal(work[starts], rest[starts])
        and np.array_equal(work[ends], rest[ends])
        and np.array_equal(work[:, 3], rest[:, 3])
        and np.array_equal(work[rest[:, 2] <= 152.5], rest[rest[:, 2] <= 152.5])
        and np.array_equal(work[rest[:, 2] >= 164.2], rest[rest[:, 2] >= 164.2])
        and np.isfinite(work).all()
    )
    if violations:
        raise ValueError(
            f"{violations} additional skin penetrations over 0.35 mm; maximum {worst * 10:.3f} mm"
        )
    return {
        "controls_checked": len(changed),
        "segment_quarter_samples_checked": 3 * len(adjacent),
        "new_penetrations_over_0_35mm": violations,
        "max_added_penetration_mm": round(worst * 10, 4),
        "render_strands_moved_over_1mm": int((moved & (rows[:, 2] == 0)).sum()),
        "guides_moved_over_1mm": int((moved & (rows[:, 2] == 1)).sum()),
        "p95_changed_length_difference_cm": round(
            float(
                np.percentile(abs(stations(rows, work)[4] - original_length)[moved], 95)
            ),
            4,
        ),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--strength", type=float, default=0.84)
    cli.add_argument("--spread", type=float, default=1.0)
    cli.add_argument("--drape", type=float, default=0.0)
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if (
        Path(bpy.data.filepath).stem != PARENT
        or not args.name.isidentifier()
        or args.name == PARENT
        or not (
            0 < args.strength <= 1.2
            and 0 <= args.spread <= 2
            and 0 <= args.drape <= 1.1
        )
    ):
        raise ValueError(
            "Supply the editable v63 source, a new name and a bounded sweep"
        )
    rows, rest = load_strands(STAGING / "Sources" / ("GA_" + PARENT + ".curves"))
    editable, xyz = read_editable_scene()
    if not (
        np.array_equal(rows, editable)
        and np.allclose(xyz[:, :3], rest[:, :3], atol=2.5e-5, rtol=0)
        and np.allclose(xyz[:, 3], rest[:, 3], atol=2e-8, rtol=0)
    ):
        rows, rest = editable, xyz
    work = comb(rows, rest, args.strength, args.spread)
    locks = surface_locks(rows, work, args.drape) if args.drape else []
    contacts = fit_side(rows, rest, work)
    out = STAGING / args.name
    out.mkdir(exist_ok=True)
    report = {
        "source": PARENT,
        "settings": vars(args),
        "draped_controls_above_0_45_weight": locks,
        "contacts": contacts,
        "alembic": stage_geometry(out, args.name, rows, work),
    }
    (out / "ear-sweep.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    save_editable_scene(args.name, out, rows, work)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
