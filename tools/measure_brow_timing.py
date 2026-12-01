"""Measure speaking brow gestures in the local participant-disjoint Seamless Interaction excerpts."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
FPS = 30
NAMES = ("inner_raise", "outer_raise", "lower")


def active_speaker_masks(audio, frame_count):
    """Use relative mic levels so a quieter microphone can still identify its speaker."""
    edges = np.arange(frame_count + 1) * 16000 // FPS
    if audio.shape != (2, edges[-1]):
        raise ValueError("Expected two synchronized 16 kHz microphone tracks")
    energy = np.add.reduceat(np.square(audio, dtype=np.float64), edges[:-1], axis=1)
    db = 10 * np.log10(np.maximum(energy / np.diff(edges), 1e-12))
    db -= np.percentile(db, 90, axis=1, keepdims=True)
    return (db > -16) & (db > db[::-1] + 3)


def measure(source, *, all_regions=False):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    assert manifest["rate"] == FPS and manifest["audio_rate"] == 16000
    assert manifest["selected_action_units"][:3] == ["InnerBrowRaiser", "OuterBrowRaiser", "BrowLowerer"]
    channels_to_measure = manifest["selected_action_units"] if all_regions else NAMES
    result = {}
    speakers_seen = set()
    for part in ("train", "dev", "test"):
        records = [r for r in manifest["records"] if r["part"] == part]
        speakers = {speaker for r in records for speaker in r["actors"]}
        if speakers & speakers_seen:
            raise ValueError("Participants overlap across the reference splits")
        speakers_seen.update(speakers)
        events = {name: [] for name in channels_to_measure}
        speaking = 0
        for rec in records:
            with np.load(source / (rec["scene"] + ".npz")) as data:
                aus, valid = data["au"], data["valid"]
                active = active_speaker_masks(data["audio"], aus.shape[1]) & valid
            speaking += int(active.sum())
            for person in range(2):
                mask = active[person]
                if mask.sum() < FPS:
                    continue
                for channel, name in enumerate(channels_to_measure):
                    raw = aus[person, :, channel]
                    signal = gaussian_filter1d(raw, 1.5)
                    span = np.ptp(np.percentile(signal[mask], [10, 90]))
                    peaks, info = find_peaks(signal, prominence=max(.20, .35 * span),
                                             width=2, distance=8)
                    previous = None
                    for j, peak in enumerate(peaks):
                        left, right = info["left_ips"][j], info["right_ips"][j]
                        interval = slice(int(left), int(np.ceil(right)) + 1)
                        if not (mask[peak] and valid[person, interval].all() and mask[interval].mean() >= .5):
                            continue
                        gap = None
                        if previous is not None and mask[previous:peak].mean() >= .6:
                            gap = (peak - previous) / FPS
                        previous = peak
                        events[name].append(((peak-left)/FPS, (right-peak)/FPS, gap))
        channels = {}
        for name, group in events.items():
            gaps = [g[2] for g in group if g[2] is not None]
            channels[name] = dict(peaks=len(group),
                                  rise_half_s=round(float(np.median([g[0] for g in group])), 3) if group else None,
                                  fall_half_s=round(float(np.median([g[1] for g in group])), 3) if group else None,
                                  interval_s=round(float(np.median(gaps)), 3) if gaps else None)
        result[part] = dict(scenes=len(records), speakers=len(speakers),
                            active_frames=speaking, gestures=channels)
    return dict(source=manifest["source"], revision=manifest["repository_revision"], fps=FPS,
                method="Median half-prominence times of valid FAU peaks while that participant is speaking.",
                splits=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / ".cache/listener-natural")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-regions", action="store_true", help="Measure all eight face action units stored in the captures")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(measure(args.source, all_regions=args.all_regions), indent=2), encoding="utf8")
