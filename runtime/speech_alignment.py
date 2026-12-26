"""Streaming character-time observations for a known Mandarin script."""
from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from functools import lru_cache
from math import gcd
import logging

import numpy as np
from scipy.signal import resample_poly

from runtime.features import AudioFrames, FPS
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


def _possible_air(features):
    """A quiet unvoiced attack, not a known consonant or an isolated silent hop."""
    level, periodic = features[:, 64], features[:, 66]
    return (np.count_nonzero(level > -.55) >= 2 and level.max() < .44
            and not np.any((periodic > .54) & (level > -.68)))


def opening_air(features, *, final=False):
    """Count only an isolated nonlexical burst before the first syllable.

    Ask for a distinct quiet valley. A sustained aspirate, a whispered
    consonant running into a vowel and a voiced hesitation all keep the
    original clock. Indices stay relative to the untrimmed audio.
    """
    level = features[:, 64]
    audible = np.flatnonzero(level > -.55)
    if not len(audible):
        return 0
    first = int(audible[0])
    quiet = level < -.90
    gaps = np.flatnonzero(quiet[:-2] & quiet[1:-1] & quiet[2:])
    for end in gaps:
        if end <= first:
            continue
        if final and audible[-1] <= end:
            return 0
        burst = features[first:end]
        if not _possible_air(burst) or burst[:, 48:64].mean(axis=1).max() > .52:
            return 0
        return int(end)
    return 0


def articulation_packets(source, cancelled, coarticulator):
    """Keep the PCM grid. Only an ambiguous first packet can wait for one more."""
    extractor = pending = None
    for pcm, rate, final in analysis_packets(source, cancelled):
        first = extractor is None
        if first:
            extractor = AudioFrames(rate)
        features = extractor.push(pcm)
        packet = pcm, rate, final, features
        if first and not final and coarticulator.syllables and _possible_air(features):
            pending = packet
            continue
        if pending is not None:
            prefix = np.concatenate((pending[3], features))
            coarticulator.initial_air_frames = opening_air(prefix, final=final)
            yield pending
            pending = None
        if cancelled.is_set():
            return
        yield packet
    if pending is not None and not cancelled.is_set():
        yield pending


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
        self._apply(self._recognize(pcm, rate, final), cursor)

    def pipelined(self, packets, cancelled, coarticulator):
        """Overlap the rolling audio decode with movement, without seeing a future anchor.

        There is one recognition thread. It owns the raw PCM window until joined.
        Only the consumer changes the phonetic timeline, just before each packet.
        Two slots cover the 640 ms between recognizer calls. Never fetch an entire line.
        """
        def read():
            if cancelled.is_set():
                return None
            packet = next(packets, None)
            if packet is None or cancelled.is_set():
                return None
            pcm, rate, final, _ = packet
            return packet, self._recognize(pcm, rate, final)

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="actor-align") as worker:
            pending = deque([worker.submit(read)])
            try:
                while not cancelled.is_set():
                    block = pending.popleft().result()
                    if block is None or cancelled.is_set():
                        return
                    while len(pending) < 2:
                        pending.append(worker.submit(read))
                    packet, observation = block
                    self._apply(observation, coarticulator.syl_idx)
                    yield packet
            finally:
                for future in pending:
                    future.cancel()

    def _recognize(self, pcm, rate, final):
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
        return start, tuple(tokens), tuple(times), final

    def _apply(self, observation, cursor):
        if observation is None:
            return
        start, tokens, times, final = observation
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

    def restart_index(self, frame, quiet_frames, cursor, pause_after):
        """Recover the first word of a new burst from observations available now."""
        # Exclude peaks inside the gap (e.g. an early mark on a quiet /f/).
        end = frame - quiet_frames
        right = bisect_left(self.centers, end + 1.)
        if not right:
            return None
        last = self.indices[right - 1]
        target = last + 1
        if target >= len(self.words) or not -1 <= cursor - target <= 3:
            return None
        center = self.anchors.get(target)
        if center is not None:
            # A script jump, or a confirmed center still far in the future,
            # is not evidence that this particular sound starts that word.
            return target if -4. <= center - frame <= 7. and center - self.centers[right - 1] >= 7. else None
        if (last in pause_after and end - self.centers[right - 1] <= .65 * FPS
                and right == len(self.centers)):
            return target
        return None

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
