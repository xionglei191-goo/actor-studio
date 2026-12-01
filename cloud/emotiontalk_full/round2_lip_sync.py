"""Measure audio-to-picture offsets with the authors' frozen SyncNet and shifted controls."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import requests
import torch

import measure_audiovisual_offset as clock


AUTHOR = "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/"
MODEL = "https://raw.githubusercontent.com/joonson/syncnet_python/907c0b579c2e2d83f0eae1b2ac9e720cde4e5623/SyncNetModel.py"
FILES = {"syncnet_v2.model": (AUTHOR+"syncnet_v2.model", "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"),
         "example.avi": (AUTHOR+"example.avi", "1724121b3a50141cfc9e77c034f7de914024d015b92762ae12d3e1a7151b8621"),
         "SyncNetModel.py": (MODEL, "41b85aed0006546cb2d6dc9180c5bc3dac737ab80eff643022e397a349c30c22")}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def measure(expert, file, shift, tracker=None):
    command = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(file), "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    pcm = np.frombuffer(subprocess.check_output(command), "<i2").astype("f")
    tiles = clock.video_tiles(file, tracker)
    result = clock.offset_curve(*expert.features(tiles, pcm), max_shift=shift)
    result["reliable_delay_seconds"] = clock.reference_delay(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("fetch", "controls", "movies"))
    ap.add_argument("model", type=Path)
    ap.add_argument("--media", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--landmarker", type=Path)
    ap.add_argument("--controls-key", type=Path)
    ap.add_argument("--locked-visual", type=Path)
    args = ap.parse_args()
    args.model.mkdir(exist_ok=True, parents=True)
    for name, (url, checksum) in FILES.items():
        dest = args.model / name
        if not dest.exists():
            with requests.get(url, stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(".download")
                with tmp.open("wb") as out:
                    for chunk in r.iter_content(1 << 20):
                        out.write(chunk)
                if digest(tmp) != checksum:
                    raise IOError("Downloaded reference material failed its checksum")
                tmp.replace(dest)
        if digest(dest) != checksum:
            raise IOError("Reference material differs from the pinned copy: " + name)
    if args.action == "fetch":
        return
    if not args.media or not args.out or not args.landmarker:
        ap.error("Media, output, and a face landmarker are required")
    sys.path.insert(0, str(args.model / "deps"))
    torch.set_num_threads(2)
    expert = clock.ClockExpert(args.model, "cpu")
    reference = measure(expert, args.model / "example.avi", 15)
    if reference["audio_minus_video_frames"] != -3 or reference["confidence"] < 8:
        raise ValueError("The authors' timing reference did not reproduce")
    count, prefix = (12, "C") if args.action == "controls" else (168, "A")
    if args.action == "movies" and (not args.locked_visual or json.loads(args.locked_visual.read_bytes())["count"] != 168):
        raise ValueError("Lock all silent ballots before the audiovisual run")
    from tools.landmarks import detector
    rows = {}
    with detector(args.landmarker) as tracker:
        for n in range(1, count+1):
            name = f"{prefix}{n:03d}"
            source = args.media / (name + ".mp4")
            cache = args.model / (args.action+"-results") / (name+".json")
            sha = digest(source)
            if cache.is_file():
                record = json.loads(cache.read_bytes())
                if record["sha256"] != sha:
                    raise IOError("Source changed for " + name)
            else:
                record = dict(sha256=sha, measurement=measure(expert, source, 22, tracker))
                save(cache, record)
            rows[name] = record
    summary = dict(reference=reference, max_shift_frames=22, fps=25, scores=rows)
    if args.action == "controls":
        keys = json.loads(args.controls_key.read_bytes())
        by_original = {}
        for key in keys:
            r = rows[key["id"]]
            if r["sha256"] != key["sha256"]:
                raise ValueError("Control does not match its registered source")
            by_original.setdefault(key["original"], {})[key["mode"]] = (key, r["measurement"])
        recovered = frozen_ambiguous = 0
        for group in by_original.values():
            original = group["aligned"][1]["reliable_delay_seconds"]
            shifted = group["offset"][1]["reliable_delay_seconds"]
            expected = group["offset"][0]["offset_seconds"]
            if original is not None and shifted is not None and abs(shifted-original-expected) <= .081:
                recovered += 1
            frozen_ambiguous += group["frozen"][1]["reliable_delay_seconds"] is None
        summary.update(shift_recovered_within_two_frames=recovered, frozen_classed_ambiguous=frozen_ambiguous,
                       four_paired_actors=len(by_original), calibrated=len(by_original)==4 and min(recovered,frozen_ambiguous)>=3)
    save(args.out, summary)


if __name__ == "__main__":
    main()
