"""Fit local response priors from registered 60 Hz BEAT face tracks.

Run from the repository root using python -m training.fit_facial_response.
Two complete takes per speaker are excluded from fitting. The penultimate
take gates individual parameters. The last one is for evaluation only.
"""

import json
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths

from runtime.rig import FACE, ROOT

NAMES = ("rise_s", "fall_s", "cheek_gain", "lid_gain", "skew", "travel")
SCALE = np.array([0.12, 0.14, 0.25, 0.30, 0.08, 0.18])
BOUNDS = np.array([[0.06, 0.44], [0.08, 0.58], [0.0, 0.8], [0.0, 0.85], [-0.16, 0.16], [0.045, 0.56]])


def describe(path):
    raw = json.loads(path.read_bytes())
    if raw["names"] != FACE:
        raise ValueError(f"Unexpected channels in {path}")
    t = np.array([p["time"] for p in raw["frames"]])
    x = np.array([p["weights"] for p in raw["frames"]], dtype=np.float64)
    if len(x) < 60 or x.shape[1] != len(FACE) or not np.isfinite(x).all() or not np.isfinite(t).all():
        raise ValueError(f"Invalid track in {path}")
    dt = float(np.median(np.diff(t)))
    if not 0.01 < dt < 0.04 or np.any(np.diff(t) <= 0):
        raise ValueError(f"Non-monotonic timestamps in {path}")
    # A recorded rest offset is not a preference for a crooked smile.
    y = gaussian_filter1d(x[:, [43, 44, 6, 7, 18, 19]], 0.055 / dt, axis=0)
    y -= np.quantile(y, 0.12, axis=0)
    smile = y[:, :2].mean(1)
    travel = np.quantile(smile, 0.90)
    steady = (x[:, 8:10].max(1) < 0.28) & (x[:, [31, 35, 36, 37]].max(1) < 0.36)
    has_support = steady.sum() >= 40
    if not has_support:
        steady[:] = True
    # Ridge fit of expression-dependent recruitment with a separate intercept.
    z = np.column_stack((y[:, 2:4].mean(1), y[:, 4:6].mean(1), 0.5 * (y[:, 0] - y[:, 1])))[steady]
    v = smile[steady] - smile[steady].mean()
    gains = v @ (z - z.mean(0)) / (v @ v + 0.03)
    peaks, _ = find_peaks(smile, distance=0.23 / dt, prominence=max(0.025, travel * 0.30))
    # A restrained take remains informative about range. Do not manufacture
    # rise/fall times or left-right coupling from sub-threshold movement.
    times = [np.nan, np.nan]
    if len(peaks) >= 3:
        *_, start, end = peak_widths(smile, peaks, rel_height=0.65)
        times = np.median(np.column_stack((peaks - start, end - peaks)) * dt, axis=0)
    if travel < 0.025 or not has_support:
        gains[:] = np.nan
    return np.clip([*times, *gains, travel], *BOUNDS.T), len(x), len(peaks)


def fit(records):
    groups = defaultdict(list)
    for speaker, key, row in sorted(records, key=lambda item: item[:2]):
        groups[speaker].append((key, np.asarray(row)))
    if not groups or any(len(rows) < 5 for rows in groups.values()):
        raise ValueError("Need multiple complete takes per speaker")
    centers = {
        k: np.ma.median(np.ma.masked_invalid([v for _, v in rows[:-2]]), axis=0).filled(np.nan)
        for k, rows in groups.items()
    }
    common = np.nanmedian(list(centers.values()), axis=0)
    if not np.isfinite(common).all():
        raise ValueError("Insufficient global coverage")
    styles = {}
    validation = []
    for k, rows in groups.items():
        dev = rows[-2][1]
        held = rows[-1][1]
        proposal = common + 0.72 * (centers[k] - common)
        use = np.abs(proposal - dev) < np.abs(common - dev)
        personal = np.where(use, proposal, common)
        styles[k] = personal.round(6).tolist()
        validation.append([np.abs(common - held), np.abs(personal - held)])
    errors = np.ma.masked_invalid(validation)
    return {"version": 1, "channels": NAMES, "generic": common.round(6).tolist(), "profiles": styles}, {
        "fit": len(records) - 2 * len(groups),
        "development": len(groups),
        "test": len(groups),
        "held_out": [rows[-1][0] for rows in groups.values()],
        "mae": errors.mean(0).round(6).tolist(),
        "observations": errors[:, 0].count(0).tolist(),
        "scaled_mae": (errors / SCALE).mean((0, 2)).round(6).tolist(),
        "speakers_improved": int((np.diff((errors / SCALE).mean(2), axis=1) < 0).sum()),
    }


def main():
    paths = sorted((ROOT / ".cache/turn-expression/beat-pauses").glob("*/face.json"))
    rows = []
    total = events = 0
    for path in paths:
        values, n, count = describe(path)
        key = path.parent.name
        rows.append((f"beat-{int(key.split('_')[0]):02d}", key, values))
        total += n
        events += count
    model, report = fit(rows)
    print(json.dumps(dict(report, frames=total, events=events), ensure_ascii=False))
    if report["scaled_mae"][1] >= report["scaled_mae"][0]:
        raise RuntimeError("Individual priors did not beat the population baseline")
    dest = ROOT / "assets/facial-response.json"
    dest.write_text(json.dumps(model, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
