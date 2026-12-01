"""Streaming character-time observations for a known Mandarin script."""
from bisect import bisect_left
from difflib import SequenceMatcher
from functools import lru_cache
from math import gcd
import logging

import numpy as np
from scipy.signal import resample_poly

from runtime.features import FPS
from runtime.phonetics import text_to_pinyin
from runtime.reaction_words import speech_recognizer


@lru_cache(maxsize=1)
def aligner_recognizer():
    """Use the optional, locally installed SenseVoice assets. The motion path also works without them."""
    try:
        return speech_recognizer("zh", False, 2)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


@lru_cache(maxsize=1024)
def _sound(token):
    words = text_to_pinyin(token)
    return words[0]['plain'] if len(words) == 1 and not words[0]['is_pause'] else ''


def analysis_packets(source, cancelled):
    """Keep acoustic and facial inference on the same 320 ms grid for every speech source."""
    pending = np.empty(0, np.float32)
    rate = None
    for pcm, new_rate in source:
        if cancelled.is_set():
            return
        if rate is not None and new_rate != rate:
            raise ValueError("TTS sample rate changed during this line")
        rate = new_rate
        count = max(1, round(rate * .32))
        pcm = np.asarray(pcm, np.float32).reshape(-1)
        samples = np.concatenate((pending, pcm)) if len(pending) else pcm
        complete = len(samples) // count * count
        for start in range(0, complete, count):
            yield samples[start:start+count], rate, False
        pending = samples[complete:].copy()
    if len(pending) and not cancelled.is_set():
        yield pending, rate, True


class SpeechAlignment:
    """Match a short rolling PCM window to the planned words. All times are absolute audio frames."""
    def __init__(self, syllables, recognizer):
        self.words = [s['plain'] for s in syllables]
        self.recognizer = recognizer
        self.pcm = np.empty(0, np.float32)
        self.samples = 0
        self.last_decode = 0
        self.anchors = {}  # syllable index -> observed vowel center, in 30 Hz frames
        self.indices = []
        self.centers = []

    def finish(self, rate, cursor):
        """Decode any unobserved speech before the buffered final facial poses are released."""
        if self.recognizer is not None and self.samples > self.last_decode:
            self.push(np.empty(0, dtype=np.float32), rate, cursor, final=True)

    def push(self, pcm, rate, cursor, *, final=False):
        if self.recognizer is None:
            return
        self.samples += len(pcm)
        window = round(3.6 * rate)
        if final and len(pcm) < round(.010 * rate):
            # A sub-hop tail can finish an analysis packet. Keep the preceding
            # acoustic window's origin while including every trailing sample.
            window += len(pcm)
        self.pcm = np.concatenate((self.pcm, pcm))[-window:]
        if not len(self.pcm) or (not final and self.samples - self.last_decode < rate * .60):
            return
        if final and self.samples == self.last_decode:
            return
        self.last_decode = self.samples
        start = (self.samples - len(self.pcm)) / rate
        g = gcd(rate, 16000)
        waveform = resample_poly(self.pcm, 16000//g, rate//g) if rate != 16000 else self.pcm
        try:
            stream = self.recognizer.create_stream()
            stream.accept_waveform(16000, waveform)
            self.recognizer.decode_stream(stream)
        except (OSError, RuntimeError, ValueError):
            logging.getLogger(__name__).warning("Speech timing unavailable for this utterance", exc_info=True)
            self.recognizer = None
            return
        result = stream.result
        tokens, times = result.tokens, result.timestamps
        if not tokens or len(tokens) != len(times):
            return
        heard = [_sound(t) if len(t) == 1 else '' for t in tokens]
        # Anchor the overlapping window to earlier observations of the same audio.
        older = [i for i,t in self.anchors.items() if t < start*FPS]
        first = max(0, max(older, default=0) - 2) if self.anchors else max(0, cursor - 30)
        last = min(len(self.words), max(cursor + 14, first + len(heard) + 8))
        blocks = SequenceMatcher(None, self.words[first:last], heard, autojunk=False).get_matching_blocks()
        for a,b,n in blocks:
            if n < 2:
                continue
            for j in range(n):
                idx = first + a + j
                # The token peaks lead the centers in the calibration TextGrids by 55 ms.
                frame = (start + times[b+j] + .055) * FPS
                if not heard[b+j] or frame < 0:
                    continue
                if not final and start > 0 and times[b+j] < .10:
                    continue
                if idx in self.anchors:
                    if abs(self.anchors[idx] - frame) > 3.:
                        continue
                if any((i < idx and t >= frame) or (i > idx and t <= frame) for i,t in self.anchors.items()):
                    continue
                self.anchors[idx] = frame
        self.indices = sorted(self.anchors)
        self.centers = [self.anchors[i] for i in self.indices]

    def _adjacent(self, right):
        return (0 < right < len(self.centers)
                and self.indices[right] == self.indices[right - 1] + 1
                and self.centers[right] - self.centers[right - 1] <= FPS * .5)

    def between_word_centers(self, frame):
        return self._adjacent(bisect_left(self.centers, frame))

    def stop_window(self, index):
        """Plausible closure times around a confirmed vowel center, in 30 Hz frames."""
        center = self.anchors.get(index)
        previous = self.anchors.get(index-1)
        if center is None:
            # Streaming recognition can confirm the preceding vowel one packet
            # before the stop's own vowel is available.
            return (previous - 1., float('inf')) if previous is not None else None
        earliest = center - .30 * FPS
        if previous is not None:
            earliest = max(earliest, previous - 1.)
        return earliest, center + 1.5

    def position(self, frame, pace):
        if not self.anchors:
            return None
        i = bisect_left(self.centers, frame)
        if self._adjacent(i):
            lo, hi = self.centers[i-1:i+1]
            return self.indices[i-1] + .53 + (frame-lo)/(hi-lo)
        nearest = min((j for j in (i-1,i) if 0 <= j < len(self.centers)),
                      key=lambda j:abs(frame-self.centers[j]))
        delta = frame - self.centers[nearest]
        if abs(delta) <= FPS * .30:
            return self.indices[nearest] + .53 + delta * pace / FPS
        return None
