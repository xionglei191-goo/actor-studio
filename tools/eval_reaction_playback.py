"""Measure causal reaction control and create renderer inputs for the first fixed Mandarin holdout."""
import json
import time

import numpy as np
import soundfile as sf
import torch

from runtime.features import offline
from runtime.reaction_api import RECORDINGS, catalogue, mix_wav
from runtime.reaction_control import ReactionController, load_decoder
from runtime.reaction_replay import make_take, render_take
from runtime.rig import ROOT


def benchmark(take, model):
    # Use an identical timeline and checkpoint for both paths. The tail represents an idle call.
    quiet = offline(np.zeros(16000,dtype="f"),16000)[-1]
    tail = 150
    ticks = list(zip(take.other_x,take.own_x)) + [(quiet,quiet)]*tail
    def run(dense):
        controller = ReactionController(model,dense=dense)
        start = time.perf_counter()
        for i,(other,own) in enumerate(ticks):
            a,b = take.other_words.get(i),take.own_words.get(i)
            controller.observe(other,own, a["affect"] if a else None,b["affect"] if b else None)
            controller.sample(2*i)
            controller.sample(2*i+1)
        wall = time.perf_counter()-start
        return dict(**controller.stats(),control_wall_s=wall)
    run(False)
    measurements = {name:[] for name in ("event","dense")}
    for dense in (False,True,True,False,False,True):
        measurements["dense" if dense else "event"].append(run(dense))
    return {"extra_silence_s":tail/30,"repetitions_per_mode":3,
            "median":{key:{field:float(np.median([v[field] for v in values]))
                           for field in ("compute_opportunities","model_calls","idle_model_calls","idle_opportunities",
                                         "model_wall_ms","inference_p95_ms","control_wall_s")}
                      for key,values in measurements.items()}}


def main():
    torch.set_num_threads(2)
    tmp = ROOT/".cache/reaction-review"
    out = ROOT/"evidence/reactions"
    for folder in (tmp,out):
        folder.mkdir(exist_ok=True,parents=True)
    key = next(iter(catalogue()))
    row = catalogue()[key]
    take = make_take(*(sf.read(RECORDINGS/t["file"],dtype="float32") for t in row["tracks"]))
    (tmp/"comparison-audio.wav").write_bytes(mix_wav(take))
    model_meta = ROOT/"assets/reactions/models"
    run = json.loads((model_meta/"run.json").read_bytes())
    result = {"recording":key,"duration_s":take.duration,"seed":23,"training_hardware":run["hardware"],
              "inference_device":"CPU","torch_threads":torch.get_num_threads(),"metrics":{}}
    for mode in ("legacy","small","large"):
        frames,stats,trace = render_take(take,mode)
        samples = [f.to_dict() for f in frames[::2]]
        (tmp/f"take-0-{mode}.json").write_text(json.dumps(samples,separators=(",",":")),encoding="utf8")
        stats.update(peak_listening_micro=float(trace[:,8].max()),
                     peak_feedback_face=float(trace[:,6].max()),peak_feedback_body=float(trace[:,7].max()))
        stats.pop("trace_columns")
        if mode!="legacy":
            stats["checkpoint_sha256"]=json.loads((model_meta/(mode+".json")).read_bytes())["sha256"]
            stats["benchmark"]=benchmark(take,load_decoder(mode))
        result["metrics"][mode] = stats
        print(mode,stats["frames60"],stats["model_calls"],flush=True)
    (tmp/"preview.json").write_text(json.dumps([dict(frame_count=len(samples),preroll_frames=0)]),"utf8")
    (out/"playback.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    # Audit every utterance with the same seed and authority limits. No preference votes are generated.
    audit = []
    for ident, recording in catalogue().items():
        pair = take if ident==key else make_take(*(sf.read(RECORDINGS/t["file"],dtype="float32")
                                                  for t in recording["tracks"]))
        for name in ("small","large"):
            ctrl = ReactionController(load_decoder(name),seed=23)
            peak = own_peak = 0.0
            for i,(partner,own) in enumerate(zip(pair.other_x,pair.own_x)):
                partner_cue,own_cue = pair.other_words.get(i),pair.own_words.get(i)
                ctrl.observe(partner,own,partner_cue["affect"] if partner_cue else None,
                             own_cue["affect"] if own_cue else None)
                for k in (2*i,2*i+1):
                    micro = ctrl.sample(k)[2]
                    if not ctrl.appraisal.self_speaking:
                        peak = max(peak,float(np.max(np.abs(micro))))
                    else:
                        # The renderer gives native V10 the entire speaking residual.
                        own_peak = max(own_peak,float(np.max(np.abs(micro))))
            audit.append(dict(recording=ident,model=name,listener_micro_events=ctrl.micro_events,
                              peak_listener_residual=peak,peak_controller_residual_before_speaker_mask=own_peak,
                              partner_commits=len(pair.other_words),own_commits=len(pair.own_words)))
        print(ident,flush=True)
    (out/"mandarin-control.json").write_text(json.dumps(audit,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
