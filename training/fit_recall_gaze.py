"""Estimate speaking gaze dwell times from the 20 Questions dual-eye-tracking annotations."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

LEVELS = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95]
SOURCE = "https://doi.org/10.1371/journal.pone.0136905.s001"


def intervals(archive, name):
    import xlrd

    sheet = xlrd.open_workbook(file_contents=archive.read(name)).sheet_by_index(0)
    if sheet.row_values(0)[:2] != ["start", "stop"]:
        raise ValueError(f"Unrecognized gaze interval sheet in {name}")
    out = []
    for i in range(1, sheet.nrows):
        start, end = sheet.row_values(i)[:2]
        if isinstance(start, (float, int)) and isinstance(end, (float, int)) and 0 <= start < end:
            out.append((start / 1000.0, end / 1000.0))
    merged = []
    for a, b in sorted(out):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def corpus(path, game="20q"):
    rows = []
    with ZipFile(path) as data:
        for person in range(1, 41):
            on_face = intervals(data, f"gaze/{person:02}_{game}_game_direct.xls")
            talking = intervals(data, f"talking/{person:02}_{game}_game_talking.xls")
            if len(on_face) < 3 or not talking:
                continue
            # Both ends of a dwell must be coded. A direct gaze is anywhere
            # on the partner's face. No emotion or direction is annotated.
            spans = [("partner", a, b) for a, b in on_face[1:-1]]
            spans += [("away", b, c) for (_, b), (c, _) in zip(on_face, on_face[1:])]
            for kind, a, b in spans:
                if b - a < 0.12 or not any(lo <= a < hi for lo, hi in talking):
                    continue
                rows.append(dict(person=person, pair=(person + 1) // 2, kind=kind, seconds=b - a))
    return rows


def train(rows, pairs):
    selected = [r for r in rows if r["pair"] in pairs]
    output = {}
    for kind in ("partner", "away"):
        by_person = defaultdict(list)
        for r in selected:
            if r["kind"] == kind:
                by_person[r["person"]].append(r["seconds"])
        # Each participant contributes the same weight at every percentile.
        # This avoids basing the avatar on whichever person switched most often.
        q = [np.quantile(sample, LEVELS) for sample in by_person.values() if len(sample) >= 3]
        if not q:
            raise ValueError(f"No usable speaking dwell times for {kind}")
        output[kind] = np.median(q, axis=0).round(6).tolist()
    return dict(
        format="recall-gaze-v1",
        quantiles=LEVELS,
        **output,
        source=SOURCE,
        task="20 Questions",
        training_pairs=sorted(pairs),
    )


def partition(rows):
    pairs = sorted(
        {r["pair"] for r in rows}, key=lambda i: hashlib.sha256(f"recall-gaze-20261129/{i}".encode()).digest()
    )
    split = round(0.63 * len(pairs))
    return set(pairs[:split]), set(pairs[split:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Published S1 ZIP. The optional reader is xlrd.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    observations = corpus(args.archive)
    training, _ = partition(observations)
    model = train(observations, training)
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf8")
    print(model)
