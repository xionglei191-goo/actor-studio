"""Learn lower vermilion motion relative to the chin, sides and outer edge."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training.fit_visible_speech import STUDY, fit, records

CHANNELS = ("relative_chin", "arc", "thickness", "relative_corner", "absolute")


def landmarks(xy):
    mid = 0.5 * (xy[:, [33, 263]] + xy[:, [133, 362]])
    across = mid[:, 1] - mid[:, 0]
    dist = np.maximum(np.linalg.norm(across, axis=1), 1.0e-6)
    down = np.column_stack((-across[:, 1], across[:, 0])) / dist[:, None]
    y = np.einsum("nki,ni->nk", xy - xy[:, 2:3], down) / dist[:, None]
    center = y[:, 14]
    chin = y[:, [148, 152, 377]].mean(1)
    sides = y[:, [178, 402]].mean(1)
    corners = y[:, [61, 291]].mean(1)
    return np.column_stack(
        (center - chin, center - sides, y[:, 17] - center, center - corners, center)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=36)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(exist_ok=True, parents=True)
    rows = list(records(args.study, lead=1, landmarks=landmarks))
    print("Accepted", len(rows), "utterances", flush=True)
    weights, report = fit(rows, "cpu", args.epochs, channels=CHANNELS)
    report["lead_frames"] = 1
    np.savez_compressed(args.output / "lower-lip.npz", **weights)
    (args.output / "lower-lip.json").write_text(
        json.dumps(
            report, indent=2, allow_nan=False, default=lambda value: value.tolist()
        ),
        encoding="utf8",
    )
    print(report["trials"], report["dev"]["corr"], report["test"]["corr"])


if __name__ == "__main__":
    main()
