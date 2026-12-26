"""Opt-in single-microphone listener. Only completed audio may drive a response."""

import re
import threading
from collections import deque
from functools import lru_cache

import numpy as np

from runtime.phrase_intent import infer_local, primary
from runtime.rig import ROOT
from runtime.reaction_spec import BODY_LIMIT


@lru_cache(maxsize=1)
def _gestures():
    with np.load(
        ROOT / "assets/reactions/models/listener-mono.npz", allow_pickle=False
    ) as f:
        motions = f["motions"]
        if (
            int(f["version"]) != 2
            or motions.shape[1:] != (36, 21)
            or not len(motions)
            or not np.isfinite(motions).all()
        ):
            raise ValueError("Unsupported single-microphone gesture library")
        motions.setflags(write=False)
        return motions


@lru_cache(maxsize=1)
def _gesture_axes():
    # Select existing captured trajectories by their dominant motion. Do not
    # manufacture gestures by rotating a single nod onto another axis.
    motion = _gestures() * BODY_LIMIT
    travel = np.abs(motion[:, :, :3] + motion[:, :, 3:6]).max(axis=1)
    return np.argmax(travel, axis=1)


class MonoMotion:
    """Only a confirmed interpretation with recent speech may invite body motion."""

    def __init__(self, seed):
        self.motions = _gestures()
        self.recent = deque(maxlen=36)
        self.rng = np.random.default_rng(seed)
        self.begin = -180
        self.selected = None
        self.count = 0
        self.accents = deque(maxlen=36)
        self.gain = 1.

    def observe(self, x, active, tick, confirmed=False, *, attitude=None):
        voiced = active and x[66] > 0.32 and x[64] > -0.65
        self.recent.append(bool(voiced))
        self.accents.append(float(x[64]) if voiced else 0.)
        if not confirmed or tick - self.begin < 180 or sum(self.recent) < 5:
            return
        self.begin = tick
        if attitude is None:
            self.selected = int(self.rng.integers(len(self.motions)))
            self.gain = 1.
        else:
            arousal, valence, _ = attitude
            axis = 0 if arousal >= .48 else 2 if abs(valence) > .25 else 1
            choices = np.flatnonzero(_gesture_axes() == axis)
            if len(choices) < 2:
                choices = np.arange(len(self.motions))
            if self.selected is not None:
                choices = choices[choices != self.selected]
            # Vary even the first response of a newly opened listener with
            # the accent already heard. Packet sizes and socket IDs do not enter.
            accent = int(round(10 * sum(self.accents)))
            self.selected = int(choices[(int(self.rng.integers(len(choices))) + accent) % len(choices)])
            self.gain = float(np.clip(.46 + .55 * arousal, .45, .87))
        self.count += 1
        self.recent.clear()

    def mix(self, tick, body):
        # Interpolate the 30 Hz take at 60 Hz. Both ends are at rest.
        i, half = divmod(tick - self.begin, 2)
        if self.selected is None or i < 0 or i >= 35:
            return body
        motion = self.motions[self.selected]
        delta = motion[i] if not half else 0.5 * (motion[i] + motion[i + 1])
        return (body + self.gain * delta).clip(-1.0, 1.0)


def appraisal(text, *, contextual=False):
    """Conservative response policy. Avoid assuming agreement or mirroring distress."""
    if not text or re.search("如果|假如|听说|别人|介绍一下|他|她", text):
        return None
    if re.search("先别|等一下|停一下|等一等|稍等|等等|先不要", text):
        return "留意", 0.51, -0.06, primary(7, 0.32)
    if contextual:
        from runtime.dialogue_intent import mixed_outcome, partner_event, uncertain_event
        if mixed_outcome(text):
            return None
        event = partner_event(text)
        if event is not None:
            return event
        if uncertain_event(text):
            return None
    if re.search("吗|么[？?]|是不是|能不能|可不可以|为什么|哪里|怎么回事|[？?]", text):
        return "询问", 0.38, 0.04, primary(7, 0.28)
    value = infer_local(None, text)
    if value is None:
        if re.search("没错|找到了|解决了|没事了|谢谢你|成功了", text) and not re.search(
            "没找到|不|并非|没解决", text
        ):
            return "宽心", 0.34, 0.56, primary(1, 0.40)
        return None
    kind = int(value[:8].argmax())
    if value[kind] <= 0.12:
        return None
    if kind in (0, 1):
        return "欣慰", 0.38, 0.65, primary(0, 0.34)
    if kind in (2, 4, 5, 6):
        return "关切", 0.43, -0.54, primary(4, 0.29)
    return "留意", 0.44, 0.03, primary(7, 0.32)


_decode_lock = threading.Lock()


@lru_cache(maxsize=1)
def prepare_decoder():
    """Load only after opt-in. Browser clients call this before capturing audio."""
    from runtime.reaction_words import speech_recognizer

    with _decode_lock:
        speech_recognizer("zh", True, 2)
    _gestures()


def recognize(samples):
    from runtime.reaction_words import speech_recognizer

    with _decode_lock:
        decoder = speech_recognizer("zh", True, 2)
        stream = decoder.create_stream()
        stream.accept_waveform(16000, samples)
        decoder.decode_stream(stream)
        return stream.result.text.strip()


class SpeechSegments:
    """Keep at most a short spoken phrase and leading context in RAM. No recording."""

    def __init__(self):
        self.pending = np.empty(0, "f")
        self.prefix = deque(maxlen=6)
        self.speech = []
        self.samples = self.voiced = self.quiet = 0

    def push(self, pcm):
        x = np.concatenate((self.pending, pcm))
        size = len(x) // 320 * 320
        self.pending = x[size:].copy()
        for block in x[:size].reshape(-1, 320):
            self.samples += 320
            active = np.mean(block * block) >= 0.006**2
            if not self.speech and not active:
                self.prefix.append(block)
                continue
            if not self.speech:
                self.speech.extend(self.prefix)
                self.prefix.clear()
            self.speech.append(block)
            self.quiet = 0 if active else self.quiet + 1
            self.voiced += int(active)
            if self.quiet >= 13 or len(self.speech) >= 250:
                if self.voiced >= 12:
                    yield self.samples, np.concatenate(self.speech)
                self.voiced = self.quiet = 0
                self.speech.clear()
