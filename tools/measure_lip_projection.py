"""Measure signed lip advancement from UE MetaHuman world-space bone captures."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


LIP_BONES = ("FACIAL_C_LipUpper", "FACIAL_C_LipLower")


def measure_track(rows, rest_frame):
    """Remove head rotation and translation. Local +Y points forward on the studio head."""
    poses = np.array([[row["bones"][bone] for bone in LIP_BONES] for row in rows])
    origins = np.array([row["bones"]["head"] for row in rows])
    inverse = Rotation.from_quat([row["head_q"] for row in rows]).inv()
    lip_positions = poses - origins[:, None, :]
    forward_mm = 10 * np.column_stack([inverse.apply(lip_positions[:, i])[:, 1] for i in range(2)])
    forward_mm -= forward_mm[rest_frame].copy()
    corner_spans = [np.subtract(row["bones"]["FACIAL_L_LipCorner"], row["bones"]["FACIAL_R_LipCorner"]) for row in rows]
    width_mm = 10 * np.linalg.norm(corner_spans, axis=1)
    return np.column_stack((forward_mm, width_mm))


def measure_capture(capture, rest_frame):
    tracks = {}
    for row in capture["rows"]:
        prefix, index = row["label"].rsplit("-", 1)
        group = tracks.setdefault(prefix, {})
        frame = int(index)
        if frame in group:
            raise ValueError(f"Duplicate frame {row['label']}")
        group[frame] = row
    measured = {}
    for name, group in tracks.items():
        indices = sorted(group)
        if rest_frame not in group:
            raise ValueError(f"Missing neutral frame {rest_frame} in {name}")
        values = measure_track([group[i] for i in indices], indices.index(rest_frame))
        measured[name] = [[i, *v] for i, v in zip(indices, values.round(3).tolist())]
    return {"columns": ["frame", "upper_forward_mm", "lower_forward_mm", "corner_width_mm"], "tracks": measured}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="UE bone capture (.json or .json.gz)")
    parser.add_argument("--rest-frame", type=int, required=True, help="Matched neutral frame within every take")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.capture.suffix == ".gz" else open
    with opener(args.capture, "rt", encoding="utf-8") as stream:
        result = measure_capture(json.load(stream), args.rest_frame)
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
