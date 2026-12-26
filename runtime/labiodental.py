"""Locate Mandarin /f/ airflow without advancing the shared syllable clock."""

import numpy as np


def labiodental_cues(windows, center, first_frame, indices, anchors):
    """Return support for scheduled gestures and an independent, timed lip effort.

    Use the existing 30 Hz windows only. A newly recognized initial may be
    several words behind the extrapolated cursor after a pause. Recover its
    lip motion without replaying the intervening syllables.
    """
    n = len(windows)
    support = np.ones(n, dtype=np.float32)
    effort = np.zeros(n, dtype=np.float32)
    if not n or not indices or not anchors:
        return support, effort

    # The strongest visible response follows the command by about a frame.
    # Roll in ahead of the constriction and release into the voiced nucleus.
    envelope = np.array([0.38, 0.94, 0.72, 0.20], dtype=np.float32)
    x = windows[:, center : center + len(envelope)]
    level, voice = x[:, :, 64], x[:, :, 66]
    high = x[:, :, 32:64].mean(axis=2)
    low = x[:, :, :16].mean(axis=2)
    spectral = x[:, :, :64].std(axis=2).max(axis=1) > 0.06
    # Compare to the adjoining vowel. A voiced or breathy /f/ in a loud
    # recording can be louder than a soft vowel in a different utterance.
    dip = windows[:, :, 64].max(axis=1, keepdims=True) - level
    noise = (high > -1.15) & (high < 0.26) & (level > -1.2) & (high > low - 1.35)
    air = (
        spectral[:, None]
        & noise
        & (level < 0.55)
        & ((voice < 0.48) | ((dip > 0.55) & (high > low - 0.55)))
    )
    # An unconfirmed extrapolation needs nearby frication, not just a dip
    # in voicing. Preserve the phonetic fallback on loudness-only input.
    weak = (level[:, 0] < 0.63) & (high[:, 0] < 0.25) & (dip[:, 0] > 0.28)
    # A weak dip alone can prepare the lip, but must not make a second
    # visible catch before the recognizer identifies the syllable.
    support[spectral] = np.maximum(air[:, :2].any(axis=1), 0.36 * weak)[spectral]

    frames = first_frame + np.arange(n)
    samples = frames[:, None] + np.arange(len(envelope))
    history = frames[:, None] + np.arange(-center, len(envelope))
    past = windows[:, : history.shape[1]]
    nucleus = (past[:, :, 64] > 0.58) & (past[:, :, 66] > 0.48)
    transition = np.ptp(level, axis=1) > 0.31
    for index in indices:
        mark = anchors.get(index)
        if mark is None or mark < frames[0] - 7 or mark > frames[-1] + 8:
            continue
        start = max(mark - 4, anchors.get(index - 1, -np.inf) + 1)
        end = min(mark + 7, anchors.get(index + 1, np.inf) - 1)
        # A later hiss following a voiced nucleus belongs to another phone.
        past_vowel = np.maximum.accumulate(nucleus & (history >= mark), axis=1)
        eligible = air & (samples >= start) & (samples <= end) & ~past_vowel[:, center:]
        eligible &= (samples <= mark + 2) | ((voice < 0.34) & (level < 0.0))

        # Sustained /f/ uses less pressure than a brief catch between vowels.
        # Let the lip follow the strength of the moving air.
        strength = np.where(
            eligible.sum(axis=1) > 1,
            0.73 + 0.18 * np.clip(level[:, 1] + 0.6, 0.0, 1.0),
            1.0,
        )
        matched = (eligible * envelope).max(axis=1) * strength
        # Preserve a softer catch for a recognized but partly voiced /f/.
        # Require an energy transition and keep it close to its word.
        near = (frames >= start) & (frames <= min(end, mark + 0.5))
        weak_catch = near & spectral & transition & (level[:, 0] > -1.0)
        fallback = np.clip(0.60 - 0.18 * np.abs(frames - mark + 1.65), 0.0, 0.55)
        effort = np.maximum(
            effort, np.maximum(matched, weak_catch * fallback).astype(np.float32)
        )
        support[near] = 1.0
    support[effort > 0] = 1.0
    return support, effort


class LabiodentalRelease:
    """Do not initiate a second catch while releasing the same /f/."""

    def __init__(self):
        self.index = None
        self.last = -1

    def apply(self, effort, start, f_indices, anchors):
        if not f_indices or not anchors:
            return
        nearby = [
            (j, anchors[j])
            for j in f_indices
            if j in anchors and start - 7 <= anchors[j] < start + len(effort) + 7
        ]
        if not nearby:
            return
        for i in np.flatnonzero(effort > 0.35):
            frame = int(start + i)
            # Adjacent /f/ initials, e.g. 方法, may be just a few frames apart.
            idx, mark = min(nearby, key=lambda pair: abs(frame + 1 - pair[1]))
            if not -5 <= frame - mark <= 7:
                continue
            if self.index == idx and frame - self.last > 1:
                effort[i] = 0.0
            else:
                self.index, self.last = idx, frame
