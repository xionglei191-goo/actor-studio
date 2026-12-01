"""Short-context acoustic landmarks for Mandarin tongue-tip gestures."""
from bisect import bisect_left
from math import exp

import numpy as np

from runtime.features import AUDIO_DIM, FPS

# The released network shares the frame encoder across all eleven acoustic frames.
FRAME_WIDTH = 36
SCHEDULE_WIDTH = 16
APICAL_CONTEXTS = 8


def apical_class(initial, final):
    """n/l and the initial vowel or glide. Other vowels share a pooled reference."""
    return (4 if initial == "l" else 0) + {"a":0, "i":1, "u":2}.get(final[:1],3)


class ApicalSchedule:
    """Locate planned n/l initials relative to recognized syllables on the live audio clock."""
    def __init__(self, syllables):
        self.initials = frozenset(i for i, s in enumerate(syllables) if s["initial"] in ("n", "l"))
        self.contexts = {i:apical_class(syllables[i]["initial"],syllables[i].get("final","")) for i in self.initials}
        self.count = len(syllables)

    def sample(self, output, index, phase, frame, pace, timing, context=None):
        if not self.initials:
            return
        duration = FPS / max(2.5, min(pace, 8.5))
        indices = set(range(max(0, index-2), min(self.count, index+3)))
        anchors = getattr(timing, "anchors", {})
        known = getattr(timing, "indices", ())
        if known:
            nearest = bisect_left(timing.centers, frame)
            for i in known[max(0,nearest-2):nearest+2]:
                indices.update((i-1,i,i+1))
        # Each triplet describes an early, centered, and late observation. Separate
        # confirmed token times from interpolated, extrapolated, and script-only times.
        def mark(group, delta, syllable):
            if abs(delta) > 12.:
                return
            if context is not None:
                slot = 4*self.contexts[syllable]+group
                context[slot] = max(context[slot], exp(-.5*(delta/3.5)**2))
            for j, center in enumerate((-3., 0., 3.)):
                k = 3*group+j
                output[k] = max(output[k], exp(-.5*((delta-center)/2.)**2))
        for k in self.initials.intersection(indices):
            mark(0, (index + phase - k - .22)*duration, k)
            if k in anchors:
                mark(1, frame - anchors[k], k)
                continue
            pos = bisect_left(known, k)
            lo = known[pos-1] if pos else None
            hi = known[pos] if pos < len(known) else None
            if lo is not None and hi is not None and hi-lo <= 3:
                span = (anchors[hi]-anchors[lo])/(hi-lo)
                if .08*FPS <= span <= .5*FPS:
                    mark(2, frame - anchors[lo] - (k-lo)*span, k)
            if lo == k-1:
                mark(3, frame - anchors[lo] - duration, k)
            if hi == k+1:
                mark(3, frame - anchors[hi] + duration, k)
        output[12] = float(index in self.initials)
        output[13] = float(index-1 in self.initials)
        output[14] = float(index+1 in self.initials)
        if known:
            distances = [abs(frame-anchors[k]) for k in known[max(0,nearest-2):nearest+2] if k not in self.initials]
            if distances:
                output[15] = exp(-.5*(min(distances)/2.)**2)


def acoustic_frames(audio):
    audio = np.asarray(audio, dtype=np.float32)
    bands = audio[..., :64].reshape(*audio.shape[:-1], 32, 2).mean(axis=-1)
    level = bands.mean(axis=-1, keepdims=True)
    return np.concatenate((bands-level, level, audio[..., 64:]), axis=-1)


def onset_posterior(windows, weights):
    from runtime.phonetics import OFFSETS
    frames = np.asarray(windows, dtype=np.float32).reshape(-1, len(OFFSETS), AUDIO_DIM)
    x = (acoustic_frames(frames) - weights["onset_mean"]) / weights["onset_scale"]
    x = np.maximum(0., np.einsum("ntf,fh->nth", x.clip(-5.,5.), weights["onset_frame_w"], optimize=False)
                   + weights["onset_frame_b"])
    hidden = np.maximum(0., np.einsum("nf,fh->nh", x.reshape(len(frames), len(OFFSETS)*x.shape[-1]),
                                      weights["onset_time_w"], optimize=False) + weights["onset_time_b"])
    logits = np.einsum("nf,fh->nh", hidden, weights["onset_readout_w"], optimize=False) + weights["onset_readout_b"]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def clock_evidence(windows, phon, probability, posteriors):
    from runtime.phonetics import CENTER_POS, OFFSETS
    w = np.asarray(windows).reshape(-1, len(OFFSETS), AUDIO_DIM)
    rms = w[:,[CENTER_POS-2, CENTER_POS, CENTER_POS+2],64]
    voiced = w[:,[CENTER_POS-1, CENTER_POS, CENTER_POS+1],66]
    schedule = phon.get("apical_landmarks")
    if schedule is None:
        schedule = np.zeros((len(w), SCHEDULE_WIDTH),dtype=np.float32)
    window = phon.get("apical_window")
    if window is None:
        window = candidate = np.zeros(len(w),dtype=np.float32)
    else:
        candidate = phon["apical_candidate"]
    return np.column_stack((schedule, window, candidate,
                            np.sqrt(probability), np.sqrt(posteriors), rms, voiced)).astype("f")


def clock_trajectory(evidence, support, weights):
    x = evidence[:,weights["clock_indices"]]
    x = ((x - weights["clock_mean"]) / weights["clock_scale"]).clip(-6.,6.)
    h = np.tanh(np.einsum("nf,fh->nh", x, weights["clock_w1"], optimize=False) + weights["clock_b1"])
    logit = np.einsum("nf,f->n", h, weights["clock_w2"], optimize=False) + weights["clock_b2"]
    if "clock_calibration" in weights:
        offset, slope = weights["clock_calibration"]
        logit = (logit-offset)*slope
    active = evidence[:,:15].max(axis=1) > .01
    return (support * active / (1. + np.exp(-logit.clip(-35.,35.)))).astype("f")
