"""Speech cues become visible only after the corresponding samples have arrived."""
from functools import lru_cache
from math import gcd
import os
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly

from runtime.rig import ROOT
from runtime.v9_performance import affect_vector_from_plan


@lru_cache(maxsize=2)
def speech_recognizer(language, use_itn, num_threads):
    base = Path(os.environ.get("ACTOR_SPEECH_TOOLS", ROOT.parent / "speech-performance"))
    modules = str(base / ".runtime")
    if Path(modules).is_dir() and modules not in sys.path:
        sys.path.append(modules)
    import sherpa_onnx
    directory = base / "models/asr"
    for name in ("model.int8.onnx", "tokens.txt"):
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(directory / "model.int8.onnx"), tokens=str(directory / "tokens.txt"),
        num_threads=num_threads, language=language, use_itn=use_itn)


@lru_cache(maxsize=1)
def language_tools():
    from runtime.action_director import ActionDirector
    from runtime.semantics import Semantics
    return speech_recognizer("auto", True, 3), ActionDirector(Semantics())


def plan_values(plan):
    return [float(plan.arousal), float(plan.valence), float(plan.restraint)]


def segment_ends(active):
    """Close a segment after a pause or a bounded prefix, without future context."""
    start = None
    quiet = 0
    for i, talking in enumerate(active):
        if talking:
            if start is None:
                start = max(0, i - 2)
            quiet = 0
        elif start is not None:
            quiet += 1
        if start is not None and (quiet >= 7 or i + 1 - start >= 72):
            if i + 1 - start - quiet >= 7:
                yield start, i + 1
            start = None
            quiet = 0
    if start is not None and len(active) - start - quiet >= 7:
        yield start, len(active)


def recognize_commits(pcm, rate, acoustic, history=""):
    recognizer, director = language_tools()
    events = []
    for start, end in segment_ends(acoustic[:, 64] > -0.48):
        segment = pcm[start * rate // 30:end * rate // 30]
        if rate != 16000:
            factor = gcd(rate, 16000)
            segment = resample_poly(segment, 16000 // factor, rate // factor)
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, np.asarray(segment, dtype=np.float32))
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        if text:
            plan = director.direct(text, history[-480:])
            events.append({"frame": end - 1, "text": text, "affect": plan_values(plan),
                           "affect_14": affect_vector_from_plan(plan).tolist()})
            history = (history + " " + text)[-480:]
    return events
