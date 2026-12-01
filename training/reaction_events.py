"""Derive reviewable short facial excursions and quiet intervals from 30 Hz motion capture."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter, minimum_filter1d
from scipy.signal import find_peaks

from runtime.reaction_spec import FACE_NAMES


@dataclass(frozen=True)
class Event:
    onset: int
    peak: int
    offset: int  # First frame after the excursion
    channel: int
    displacement: float


def face_events(face):
    """Use future frames only in supervision, to check that an excursion actually returns."""
    if not len(face) or face.shape[1] != len(FACE_NAMES) or not np.isfinite(face).all():
        raise ValueError("Expected a finite 30 Hz expressive face track")
    return channel_events(face)


def channel_events(face):
    """Find complete excursions in physically bounded expressive channels from one uninterrupted track."""
    bounded = np.clip(face, 0, 1)
    smooth = gaussian_filter1d(median_filter(bounded, size=(3, 1), mode="nearest"),
                               sigma=0.85, axis=0, mode="nearest")
    span = maximum_filter1d(smooth, 9, axis=0, mode="nearest") - minimum_filter1d(
        smooth, 9, axis=0, mode="nearest")
    quiet = span.max(axis=1) < 0.055
    candidates = []
    for channel in range(smooth.shape[1]):
        for sign in (-1, 1):
            trace = sign * smooth[:, channel]
            peaks, props = find_peaks(trace, prominence=(0.055, 0.24), width=(2, 10),
                                      wlen=25, rel_height=0.75)
            for i, peak in enumerate(peaks):
                onset = int(np.floor(props["left_ips"][i]))
                offset = int(np.ceil(props["right_ips"][i])) + 1
                if onset < 1 or offset >= len(face) or offset - onset > 13:
                    continue
                candidates.append(Event(onset, int(peak), offset, channel,
                                        float(sign * props["prominences"][i])))
    # Several channels can carry the same twitch. Keep its strongest measured excursion.
    events = []
    occupied = np.zeros(len(face), dtype=bool)
    for event in sorted(candidates, key=lambda e: -abs(e.displacement)):
        left = max(0, event.onset - 2)
        right = min(len(face), event.offset + 2)
        if not occupied[left:right].any():
            occupied[event.onset:event.offset] = True
            events.append(event)
    return sorted(events, key=lambda e: e.onset), quiet & ~occupied
