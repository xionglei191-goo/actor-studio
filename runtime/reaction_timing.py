"""Causal duplex speech activity and timing of short listening responses."""
from functools import lru_cache
import hashlib
import json
import math

import numpy as np
from scipy.signal import butter, sosfilt

from runtime.reaction_spec import STRIDE
from runtime.reaction_turns import TurnSampler, eligible as turn_eligible, load_turn_model
from runtime.rig import ROOT

TIMING_PATH = ROOT / "assets/reactions/models/listener-timing.json"
RATE = 16000
PAUSE_FRAMES = 15
SPEECH_FILTER = butter(2, 110, btype="highpass", fs=RATE, output="sos")
LEVEL_RATES = np.array([[.32], [.08], [.022]], dtype=np.float32)


class DuplexActivity:
    """Read synchronized 16 kHz microphone chunks and emit completed 30 Hz decisions."""
    # A 62 ms history at quarter rate serves the inter-microphone correlation test.
    history_samples = 248 * 4

    def __init__(self):
        import webrtcvad

        self.detectors = (webrtcvad.Vad(2), webrtcvad.Vad(2))
        self.filter_state = np.zeros((len(SPEECH_FILTER), 2, 2))
        self.buffer = np.zeros((2, self.history_samples))
        self.origin = -self.history_samples
        self.samples = 0
        self.blocks = 0
        self.frames = 0
        self.last_voice = np.zeros(2, bool)

    def push(self, partner, own):
        audio = np.asarray([partner, own], dtype=np.float32)
        if audio.ndim != 2:
            raise ValueError("Expected two synchronized mono tracks")
        if not audio.shape[1]:
            return np.empty((0, 2), bool)
        filtered, self.filter_state = sosfilt(SPEECH_FILTER, audio, axis=1, zi=self.filter_state)
        self.buffer = np.concatenate((self.buffer, filtered), axis=1)
        self.samples += audio.shape[1]
        complete = self.samples // 160
        # A frame just after a chunk boundary may still refer to the last complete 10 ms VAD block.
        voice = np.empty((complete - self.blocks + 1, 2), bool)
        voice[0] = self.last_voice
        chunk = self.buffer[:, self.blocks * 160 - self.origin : complete * 160 - self.origin]
        pcm = np.rint(np.clip(chunk, -1, 32767 / 32768) * 32768).astype("<i2")
        for role, detector in enumerate(self.detectors):
            blocks = pcm[role].reshape(-1, 160)
            voice[1:, role] = np.fromiter((detector.is_speech(b.tobytes(), RATE) for b in blocks), bool, len(blocks))
        frames = ((self.samples + 1) * 30 - 1) // RATE
        ends = np.arange(self.frames + 1, frames + 1) * RATE // 30
        result = voice[ends // 160 - self.blocks]
        for i in np.flatnonzero(result.all(axis=1)):
            end = ends[i] // 4 * 4 - self.origin
            self.suppress_echo(result[i], self.buffer[:, end-self.history_samples:end:4])
        self.last_voice = voice[-1].copy()
        self.frames, self.blocks = frames, complete
        origin = self.samples // 4 * 4 - self.history_samples
        self.buffer = self.buffer[:, origin - self.origin:].copy()
        self.origin = origin
        return result

    @staticmethod
    def suppress_echo(flags, wave):
        # Reject a quieter copy only when both its energy and its delay fit microphone bleed.
        energy = np.mean(wave * wave, axis=1)
        weak = int(np.argmin(energy))
        strong = 1 - weak
        if energy[strong] < 12 * max(energy[weak], 1e-10):
            return
        reference = wave[weak, 40:-40]
        correlations = np.correlate(wave[strong], reference, mode="valid")
        norm = np.sqrt(np.dot(reference, reference) * np.convolve(
            wave[strong] ** 2, np.ones(len(reference)), mode="valid")).clip(1e-9)
        if np.max(np.abs(correlations) / norm) > 0.44:
            flags[weak] = False


def duplex_activity(partner, own):
    """Batch callers and microphone streams use the same detector and sample clock."""
    return DuplexActivity().push(partner, own)


class TimingFeatures:
    """Recent conversational evidence; no actor identity, future audio or observed motion is an input."""
    def __init__(self):
        self.levels = np.zeros((3, 16), dtype=np.float32)
        self.age = np.zeros(2, dtype=int)
        self.since = np.full(2, 120, dtype=int)
        self.flags = np.zeros(2, dtype=bool)
        self.features = None

    def observe(self, partner, own, flags):
        flags = np.asarray(flags, dtype=bool)
        self.age = np.where(flags == self.flags, np.minimum(120, self.age + 1), 1)
        self.since = np.where(flags, 0, np.minimum(120, self.since + 1))
        self.flags = flags
        level = np.clip((np.array([partner[64], own[64]]) + 1.5) / 2.8, 0, 1)
        # Keep the sub-voiced energy and spectrum: a soft intake and the end of an
        # emphatic syllable can precede a change even while the voice switch is off.
        pair = np.stack((partner, own))
        bands = pair[:, :64].reshape(2, 4, 16).mean(axis=-1)
        color = np.clip(np.diff(bands, axis=1), -2, 2)
        pitch = np.clip(pair[:, 65], -2, 2) * pair[:, 66]
        values = np.asarray([*flags, *level, *(level * flags), *pitch, *pair[:, 66], *color.ravel()],
                            dtype=np.float32)
        self.levels += (values - self.levels) * LEVEL_RATES
        self.features = np.concatenate((values, self.levels.ravel(), np.log1p(self.age) / 4.8,
                                        np.log1p(self.since) / 4.8)).astype("f")
        return self.features

    @property
    def eligible(self):
        return not self.flags[1] and self.since[0] <= PAUSE_FRAMES


class ListeningClock:
    """Draw once per available proposal, then play one complete rise and recovery."""
    def __init__(self, config, seed):
        self.config = config
        self.weights = np.asarray(config["weights"])
        self.length_weights = np.asarray(config["length_weights"])
        self.rng = np.random.default_rng(seed)
        self.start = -1000
        self.end = -1000
        self.pending = -1000
        self.peak = 0
        self.turn_model = load_turn_model() if config.get("policy") == "turn-aware" else None
        self.turn_sampler = TurnSampler(self.turn_model.config,seed) if self.turn_model is not None else None

    def start_event(self, hop, features):
        length = int(np.clip(round(features @ self.length_weights + self.config["length_bias"]), 4, 13))
        self.start = hop
        self.end = hop + length
        self.peak = max(1, min(length - 1, round(length * self.config["peak_fraction"])))
        return True

    def propose(self, hop, features, eligible, anchor=False):
        if self.turn_model is not None:
            allowed = turn_eligible(features)
            if not allowed:
                return False
            event, still = self.turn_model.scores(features)
            if self.turn_sampler.accept(hop, allowed, event, still, self.end):
                return self.start_event(hop, features)
            return False
        if self.config.get("policy") == "original-onset":
            return self.start_event(hop, features) if anchor else False
        if anchor:
            self.pending = hop
        if not eligible or hop < self.end + self.config["rest_frames"]:
            return False
        logit = float(features @ self.weights + self.config["bias"])
        p = 1 / (1 + math.exp(-max(-30., min(30., logit))))
        prior = self.config["train_positive_fraction"]
        anchored = hop - self.pending <= self.config["wait_frames"]
        if anchored:
            self.pending = -1000
            if p < self.config["anchor_min"] * prior:
                return False
        else:
            chance = min(1., self.config["gain"] * prior * (p / prior) ** self.config.get("contrast", 1.))
            if self.rng.random() >= chance:
                return False
        return self.start_event(hop, features)

    def cancel(self, hop):
        if self.start <= hop < self.end:
            self.end = hop

    def envelope(self, hop):
        if not self.start <= hop < self.end:
            return 0.
        elapsed = hop - self.start
        if elapsed <= self.peak:
            return .5 - .5 * math.cos(math.pi * elapsed / self.peak)
        width = self.end - self.start - self.peak
        return .5 + .5 * math.cos(math.pi * (elapsed - self.peak) / width)


@lru_cache(maxsize=1)
def load_timing():
    config = json.loads(TIMING_PATH.read_bytes())
    if (config["format"] != 1 or len(config["weights"]) != 68 or len(config["length_weights"]) != 68
            or config["small_sha256"] != hashlib.sha256((TIMING_PATH.parent / "small.pt").read_bytes()).hexdigest()):
        raise ValueError("Unsupported listener timing checkpoint")
    return config
