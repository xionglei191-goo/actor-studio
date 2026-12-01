"""Check both voice detectors against publisher turn spans, and render the installed listener versions."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from runtime.features import offline
from runtime.reaction_api import RECORDINGS, catalogue, mix_wav
from runtime.reaction_replay import make_take, render_take
from runtime.reaction_spec import Appraisal
from runtime.reaction_timing import DuplexActivity, duplex_activity
from runtime.rig import ROOT
from training.mandarin_review import CACHE as SOURCE, turns
from training.train_reactions import write_json

DEST = ROOT / "evidence/reactions"
RENDER = ROOT / ".cache/listener-preview"


def check(render):
    torch.set_num_threads(2)
    total = {s:np.zeros(5, dtype=int) for s in ("previous","updated","publisher")}
    rows = []
    callback_ms = []
    for i,(key,row) in enumerate(catalogue().items()):
        wav = [sf.read(RECORDINGS/t["file"],dtype="float32") for t in row["tracks"]]
        acoustic = [offline(*w) for w in wav]
        old = Appraisal()
        old_flags = np.array([old.step(a,b)[-9:-7] for a,b in zip(*acoustic)]).astype(bool)
        flags = duplex_activity(wav[0][0],wav[1][0])
        mic = DuplexActivity()
        incremental = []
        for start in range(0, len(wav[0][0]), 160):
            a, b = [samples[start:start+160] for samples, _ in wav]
            before = time.perf_counter()
            emitted = mic.push(a, b)
            callback_ms.append((time.perf_counter()-before)*1000)
            incremental.extend(emitted)
        np.testing.assert_array_equal(incremental, flags)
        t = row["start_s"] + (np.arange(len(flags)) + 1)/30
        truth = np.zeros_like(flags)
        for role,track in enumerate(row["tracks"]):
            src = Path(track["source_file"]).with_suffix(".txt")
            for a,b,_ in turns(SOURCE/"TXT"/src, speaker=row["actors"][role]):
                truth[:,role] |= (t>=a) & (t<b)
        for name,y in (("previous",old_flags),("updated",flags),("publisher",truth)):
            total[name] += [(y & truth).sum(), (y & ~truth).sum(), (~y & truth).sum(),
                            y.all(axis=1).sum(),len(y)]
        if render:
            take = make_take(*wav)
            if i == 0:
                RENDER.mkdir(parents=True,exist_ok=True)
                (RENDER/"comparison-audio.wav").write_bytes(mix_wav(take))
            modes = ("small","small-timing","small-duplex")
            for mode in modes:
                packets, stats, trace = render_take(take,mode)
                micro = trace[:,8]
                rows.append(dict(recording=key,mode=mode,frames=len(packets),events=stats["micro_events"],
                                 peak=float(micro.max()), own_speech_residual_max=float(micro[trace[:,2]>0].max(initial=0)),
                                 calls=stats["model_calls"]))
                if i == 0:
                    frames = [f.to_dict() for f in packets[::2]]
                    (RENDER/f"take-0-{mode}.json").write_text(json.dumps(frames,separators=(",",":")),encoding="utf8")
                    write_json(RENDER/"preview.json",[dict(frame_count=len(frames),preroll_frames=0,
                                                           modes=list(modes))])
            print(key,flush=True)
    def summarize(counts):
        tp,fp,fn,both,n = map(int, counts)
        return dict(ticks=n,tp=tp,fp=fp,fn=fn,overlap_rate=both/n,
                    precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))
    voice = {name:summarize(data) for name,data in total.items()}
    write_json(DEST/"listener-mandarin-voice.json", dict(source="Magic Data",clips=len(catalogue()),
               ground_truth="Named speaker transcript intervals excluding standalone acoustic markers; includes within-turn pauses",
               metrics=voice, incremental=dict(input_chunk_ms=10, measured_chunks=len(callback_ms),
               same_flags_as_whole_recording=True, local_cpu_callback_p50_ms=float(np.median(callback_ms)),
               local_cpu_callback_p95_ms=float(np.percentile(callback_ms,95)))))
    if render:
        write_json(DEST/"listener-mandarin-playback.json", dict(seed=23, recordings=rows))
    print(voice,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render", action="store_true")
    check(p.parse_args().render)
