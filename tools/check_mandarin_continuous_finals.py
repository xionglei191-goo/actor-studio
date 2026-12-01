"""Check visible vowel shapes at audio-aligned syllable times in running Mandarin speech."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from runtime.phonetics import text_to_pinyin
from tools.check_mandarin_visible_contacts import read_track


def summarize(rows):
    per_final = defaultdict(list)
    for r in rows:
        per_final[r["final"]].append(r)
    out = {}
    for name, examples in sorted(per_final.items()):
        numbers = dict(
            words=len({(r["id"], r["syllable"]) for r in examples}),
            speakers=len({r["speaker"] for r in examples}),
            model_observations=len(examples),
        )
        for version in ("before", "candidate"):
            points = np.array([np.subtract(r[version], r["human"]) for r in examples])
            movement = [
                np.subtract(r[version + "_change"], r["human_change"])
                for r in examples
                if r["human_change"] is not None
            ]
            numbers[version] = dict(
                median_absolute_error_pct_eye_distance=(100 * np.median(abs(points), axis=0)).round(3).tolist(),
                matched_aperture_change_events=len(movement),
                movement_error_pct_eye_distance=(100 * np.median(abs(np.array(movement)), axis=0))
                .round(3)
                .tolist()
                if movement
                else None,
            )
        out[name] = numbers
    return out


def compare(case, human, before, candidate, anchors, words):
    syllables = [s for s in text_to_pinyin(case["text"]) if not s["is_pause"]]
    if [s["char"] for s in syllables] != list(words):
        raise ValueError(f"Syllable sequence differs from the reference audio alignment in {case['id']}")
    streams = dict(human=human, before=before, candidate=candidate)

    def visible(j):
        return all(j in frames and np.isfinite(frames[j][[0, 5]]).all() for frames in streams.values())

    out = []
    for i, at in anchors:
        if not np.isfinite(at) or int(i) != i or not 0 <= int(i) < len(syllables):
            continue
        i = int(i)
        choices = [
            j for j in range(int(np.floor(at)) - 1, int(np.ceil(at)) + 2) if abs(j - at) <= 1.25 and visible(j)
        ]
        if not choices:
            continue
        j = min(choices, key=lambda t: (abs(t - at), t))
        phon = syllables[i]
        final = phon["nucleus"] if phon["nucleus"].startswith("apical_") else phon["final"]
        row = dict(
            id=case["id"],
            speaker=case["speaker"],
            syllable=i,
            char=phon["char"],
            pinyin=phon["pinyin"],
            final=final,
            initial=phon["initial"],
            audio_anchor_frame=float(at),
            frame=j,
        )
        paired = visible(j - 2) and visible(j + 2)
        for k, frames in streams.items():
            row[k] = frames[j][[0, 5]].round(6).tolist()
            row[k + "_change"] = (frames[j + 2] - frames[j - 2])[[0, 5]].round(6).tolist() if paired else None
        out.append(row)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("tracks", type=Path, help="Folder containing human/, base/ and release/ tracks")
    parser.add_argument("model", choices=("h", "v"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--anchors", type=Path, help="Directory of source word clocks, one NPZ per recording")
    args = parser.parse_args()
    rows = []
    for case in json.loads(args.index.read_text(encoding="utf8")):
        ident = case["id"] + ".npz"
        if args.anchors is not None:
            wav_clock = args.anchors / ident
        elif "folder" in case:
            wav_clock = Path(case["folder"]) / "stream.npz"
        else:
            wav_clock = args.tracks.parent / "reference-anchors" / ident
        if not wav_clock.exists():
            continue
        with np.load(wav_clock, allow_pickle=False) as d:
            rows += compare(
                case,
                read_track(args.tracks / "human" / ident),
                read_track(args.tracks / "base" / args.model / ident),
                read_track(args.tracks / "release" / args.model / ident),
                d["clock"],
                d["words"],
            )
    if not rows:
        parser.error("No shared camera times and word clocks were found. Check the model, tracks and anchors.")
    args.output.write_text(
        json.dumps(
            dict(
                measurements=["central lip gap", "inner lip corner width"],
                summary=summarize(rows),
                observations=rows,
            ),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        ),
        encoding="utf8",
    )
