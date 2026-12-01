"""Replay unchanged PCM through the normal performance path to compare facial drive and breathing."""
import argparse
import base64
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import threading

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("recordings", type=Path, help="directory containing phrases.json and Mandarin PCM WAVs")
parser.add_argument("--baseline", type=Path, help="frozen runtime directory from before the change")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--surface-input", type=Path, help="write input for the rendered lip-gap check")
args = parser.parse_args()
if args.baseline:
    import runtime
    runtime.__path__ = [str(args.baseline.resolve()), *runtime.__path__]

from runtime import serve
from runtime.rig import FACE, JOINTS

# Before and after receive identical L0 inputs, including on runtimes predating the style selector.
STYLES = {"calm": (.20, .03, .20), "held_smile": (.46, .72, .75), "held_displeasure": (.46, -.72, .75)}


class FixedVoice:
    def __init__(self, pcm, rate):
        self.pcm, self.rate = pcm, rate

    def stream(self, *_, **__):
        for offset in range(0, len(self.pcm), 4800):
            yield self.pcm[offset:offset + 4800], self.rate


class Output:
    """Capture what the native renderer receives without disturbing the running studio."""
    def start_utterance(self, *_, **__):
        self.faces = []
        return "fixed-audio"

    def push_speech_chunk(self, uid, motion, *_, **__):
        self.faces.extend(motion[:, :51].copy())

    def finish_utterance(self, *_):
        pass

    def interrupt(self, *_):
        pass


def measure(motion, native, seals):
    def pair(prefix):
        return motion[:, [FACE.index(prefix + s) for s in ("Left", "Right")]].mean(axis=1)
    contact = seals > .5
    jaw = native[:, FACE.index("jawOpen")]
    close = native[:, FACE.index("mouthClose")]
    active = np.repeat(contact, len(native) // len(motion))
    spine = motion[:, 51:].reshape(len(motion), -1, 4)[:, ["Head", *JOINTS].index("Spine2")]
    pose = Rotation.from_quat(spine)
    speeds = np.degrees((pose[:-1].inv() * pose[1:]).magnitude()) * 30
    return dict(frames=len(motion), native_frames=len(native), strong_contact_frames=int(active.sum()),
                seal_violations=int(np.sum(active & ((jaw > .15001) | (jaw > close + 1e-5)))),
                jaw_step_p95=float(np.percentile(np.abs(np.diff(jaw)), 95)),
                lip_stretch=float(pair("mouthStretch").mean()), smile=float(pair("mouthSmile").mean()),
                cheek=float(pair("cheekSquint").mean()), brow=float(pair("browDown").mean()),
                spine_speed_deg_s_p95=float(np.percentile(speeds, 95)))


def collect():
    import torch
    torch.set_num_threads(2)
    serve.encoder = serve.Semantics()
    director = serve.ActionDirector(serve.encoder)
    out = Output()
    result = []
    surface_input = []
    args.output.mkdir(parents=True, exist_ok=True)
    for index, entry in enumerate(json.loads((args.recordings / "phrases.json").read_text("utf8")), 1):
        wav = args.recordings / entry["file"]
        sha = hashlib.sha256(wav.read_bytes()).hexdigest()
        assert sha == entry["sha256"]
        rate, pcm = wavfile.read(wav)
        assert pcm.dtype == np.int16 and pcm.ndim == 1
        serve.voice = FixedVoice(pcm.astype(np.float32) / 32768, rate)
        for model in ["H-w128-s23", serve.V10_MODEL_NAME]:
            for style, (ar, val, rest) in STYLES.items():
                class Director:
                    def direct(self, *a, **kw):
                        return replace(director.direct(*a, **kw), arousal=ar, valence=val, restraint=rest,
                                       breathing_hz=.22 + .10 * ar)
                serve.director = Director() if args.baseline else director
                packets = []
                serve.perform(dict(text=entry["text"], history="", seed=23, model=model, expression_style=style,
                                   include_bioframe=True), threading.Event(), packets.append, out)
                if packets[-1]["type"] != "end":
                    raise RuntimeError(str(packets[-1]))
                chunks = [p for p in packets if p["type"] == "chunk" and p["count"]]
                bfs = [bf for p in chunks for bf in p["bioframe"]]
                seals = np.array([b["l3_organs"]["bilabial_seal"] for b in bfs])
                motion = np.concatenate([np.frombuffer(base64.b64decode(p["motion"]), "<f4").reshape(p["count"], -1) for p in chunks])
                native = np.asarray(out.faces)
                row = dict(model=model, phrase=index, style=style, sha256=sha, **measure(motion, native, seals))
                result.append(row)
                if args.surface_input:
                    multiple = len(native) // len(motion)
                    surface_input.append(dict(model=model, style=style, phrase=index, fps=30 * multiple,
                                              frames=native.tolist(), seals=np.repeat(seals, multiple).tolist()))
                # Enough to reproduce a three-way fixed-camera render with the original sound.
                np.savez_compressed(args.output / f"{index}-{model}-{style}.npz", motion=motion, native=native,
                                    seals=seals, breath=np.array([[b["l0_affect"].get(k, 0) for k in
                                               ("breath_volume", "nasal_inhale")] for b in bfs], dtype=np.float32),
                                    organs=np.array(json.dumps([b["l3_organs"] for b in bfs], separators=(",", ":"))))
    if args.surface_input:
        args.surface_input.write_text(json.dumps(surface_input, separators=(",", ":")), encoding="utf8")
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(f"{len(result)} takes, {sum(r['native_frames'] for r in result)} native frames")


if __name__ == "__main__":
    collect()
