"""Compare streamed release commands to measured lip separation on held SAIT-EMA words."""

import argparse
import json
from math import gcd
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

from runtime import labial_timing
from runtime.labial_duration import duration_calibration
from runtime.speech_alignment import aligner_recognizer
from tools.check_mandarin_connected_contacts import contact_track
from tools.measure_mandarin_ema import phone_intervals, sensor_track


def physical_release(times, gap, start, end, threshold):
    # Search for the opening branch of this phone. The absolute distance between the
    # two sensors along the vertical axis differs with their placement, so use a local minimum for each token.
    near = np.flatnonzero((times >= start - 0.045) & (times <= end + 0.035))
    if not len(near) or not np.isfinite(gap[near]).all():
        return None
    lowest = near[np.argmin(gap[near])]
    after = np.flatnonzero((times >= times[lowest]) & (times <= end + 0.18))
    if len(after) < 6 or not np.isfinite(gap[after]).all():
        return None
    crossed = gap[after] >= gap[lowest] + threshold
    stable = max(2, round(0.020 / np.median(np.diff(times))))
    if len(crossed) < stable or gap[after].max() - gap[lowest] < threshold + 0.75:
        return None
    indices = np.flatnonzero(np.convolve(crossed.astype(int), np.ones(stable, int), "valid") == stable)
    if not len(indices):
        return None
    return float(times[lowest]), float(times[after[indices[0]]])


def control_release(times, seal, minimum, release):
    high = seal >= 0.5
    anchors = np.flatnonzero(high & (times >= minimum - 0.085) & (times <= release + 0.030))
    if not len(anchors):
        return None
    anchor = anchors[np.argmin(abs(times[anchors] - minimum))]
    opening = np.flatnonzero((np.arange(len(times)) > anchor) & ~high & (times <= release + 0.30))
    return float(times[opening[0]] - release) if len(opening) else None


def measure(selection, media, grids, calibrated, base_lead=1.5, *, splits=("test",)):
    recognizer = aligner_recognizer()
    if recognizer is None or calibrated is None:
        raise ValueError("A Mandarin recognizer and a duration calibration are required")
    results = []
    with ZipFile(grids) as archive:
        for row in selection:
            if row["split"] not in splits or row["length"] not in ("phrase", "word"):
                continue
            sp, ident = row["speaker"], row["id"]
            folder = media / sp
            phones = phone_intervals(archive.read(f"TextGrids/{sp}/{ident}.TextGrid").decode("utf-8-sig"))
            relevant = [(a, b, ph) for a, b, ph in phones if ph in ("p", "pʰ", "m")]
            if not relevant:
                continue
            rate, values = sensor_track(folder / (ident + ".pos"), sp)
            sensor_time = np.arange(len(values)) / rate
            gap = median_filter(values[:, 2], size=5)
            sr, pcm = wavfile.read(folder / (ident + ".wav"))
            pcm = pcm.astype("f") / 32768.0
            if pcm.ndim == 2:
                pcm = pcm.mean(axis=1)
            divisor = gcd(sr, 24000)
            pcm = resample_poly(pcm, 24000 // divisor, sr // divisor).astype("f")
            if abs(len(pcm) / 24000 - len(gap) / rate) > 0.05:
                raise ValueError(f"Audio and sensor durations disagree for {ident} and {sp}")
            start = max(0, round((phones[0][0] - 0.18) * 24000))
            end = round((phones[-1][1] + 0.20) * 24000)
            commands = {}
            for version, model in (("before", None), ("after", calibrated)):
                with patch.object(labial_timing, "duration_calibration", return_value=model):
                    commands[version] = contact_track(pcm[start:end], row["text"], recognizer)
            clock = (np.arange(len(commands["before"])) + base_lead) / 30 + start / 24000
            for a, b, ph in relevant:
                for delta in (1.0, 1.5, 2.0):
                    measured = physical_release(sensor_time, gap, a, b, delta)
                    errors = (
                        {k: control_release(clock, s, *measured) for k, s in commands.items()}
                        if measured
                        else {}
                    )
                    results.append(
                        dict(
                            speaker=sp,
                            id=ident,
                            text=row["text"],
                            ipa=ph,
                            start_s=a,
                            end_s=b,
                            separation_rise_mm=delta,
                            reference_s=measured,
                            release_error_s=errors,
                        )
                    )
    summaries = []
    for delta in (1.0, 1.5, 2.0):
        rows = [r for r in results if r["separation_rise_mm"] == delta]
        eligible = [r for r in rows if r["reference_s"] is not None]
        paired = [r for r in eligible if all(e is not None for e in r["release_error_s"].values())]
        summary = dict(
            rise_mm=delta,
            annotated=len(rows),
            measurable=len(eligible),
            paired=len(paired),
            speakers=sorted({r["speaker"] for r in eligible}),
        )
        for key in ("before", "after"):
            errors = [abs(r["release_error_s"][key]) for r in paired]
            summary[key] = dict(
                matched=sum(r["release_error_s"][key] is not None for r in eligible),
                paired_mae_ms=round(1000 * float(np.mean(errors)), 2) if errors else None,
            )
        summaries.append(summary)
    return dict(actuator_lead_frames=base_lead, summary=summaries, events=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("selection", "media", "grids", "model", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "dev", "test"),
        default=["test"],
        help="SAIT-EMA strata. The contact duration fit uses a separate video corpus.",
    )
    args = parser.parse_args()
    rows = json.loads(args.selection.read_text(encoding="utf8"))
    data = measure(rows, args.media, args.grids, duration_calibration(args.model), splits=args.splits)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(data["summary"], ensure_ascii=False))
