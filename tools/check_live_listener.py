"""Feed real Mandarin PCM at microphone speed and compare the frames returned by the live service."""
import argparse
import asyncio
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
from websockets.asyncio.client import connect

from runtime.reaction_api import RECORDINGS
from runtime.reaction_replay import RATE,make_take,render_take
from runtime.rig import ROOT
from training.train_reactions import write_json


async def check(base, recording, mode, silence_seconds=0, seed=23):
    pcm,rate=sf.read(RECORDINGS/(recording+"-partner.wav"),dtype="int16")
    if rate!=RATE:
        raise ValueError("Expected 16 kHz microphone")
    pcm=pcm[:6*RATE]
    if silence_seconds:
        pcm=np.r_[pcm[:3*RATE],np.zeros(silence_seconds*RATE,"int16")]
    take=make_take((pcm.astype("f")/32768,RATE),words=([],[]))
    ref,stats,_=render_take(take,mode,seed=seed)
    block=320
    sent=[]
    measured={}
    async with connect(base+"/api/bioframe?fps=60",proxy=None) as bio:
        async with connect(base+f"/api/reactions/listen?mode={mode}&seed={seed}",proxy=None) as mic:
            handshake=json.loads(await mic.recv())
            async def receive():
                async for message in bio:
                    pkt=json.loads(message)
                    if pkt.get("clock",{}).get("utterance_id")!=handshake["id"]:
                        continue
                    sample=pkt["clock"]["sample_index"]
                    k=round(sample*60/RATE)
                    if k not in measured and k < len(ref):
                        stamped=time.perf_counter()
                        err=np.abs(np.asarray(pkt["l2_face"])-ref[k].l2_face).max()
                        body=np.asarray([pkt["l1_body"][name] for name in ref[k].l1_body])
                        pose=np.asarray(list(ref[k].l1_body.values()))
                        measured[k]=(stamped-sent[sample//block],err,np.abs(body-pose).max())
            collector=asyncio.create_task(receive())
            begin=time.perf_counter()
            for i in range(0,len(pcm),block):
                await asyncio.sleep(max(0,begin+(i+block)/RATE-time.perf_counter()))
                sent.append(time.perf_counter())
                await mic.send(pcm[i:i+block].astype("<i2",copy=False).tobytes())
            await asyncio.sleep(.15)
            collector.cancel()
            try:
                await collector
            except asyncio.CancelledError:
                pass
    if len(measured)<len(ref)*.75:
        raise ValueError(f"Too few aligned distinct display frames for {mode}: {len(measured)} of {len(ref)}")
    lag,face,body=np.asarray(list(measured.values())).T
    if max(face.max(),body.max())>2e-4:
        raise ValueError(f"{mode} diverged from microphone-equivalent replay: {face.max()}, {body.max()}")
    return dict(mode=mode,recording=recording,seed=seed,seconds=len(pcm)/RATE,appended_silence_seconds=silence_seconds,
                pause_events=stats.get("pause_events"),block_ms=block*1000/RATE,
                expected_frames=len(ref),received_distinct=len(measured),scheduled_events=stats["micro_events"],
                face_max_error=float(face.max()),body_quaternion_max_error=float(body.max()),
                block_send_to_bioframe_ms_p50=float(np.median(lag)*1000),
                block_send_to_bioframe_ms_p95=float(np.percentile(lag,95)*1000))


async def main(base, output, condition, pause=False):
    torch.set_num_threads(2)
    if pause:
        results=[await check(base,r,"small-hold",6) for r in ("zh-04","zh-15")]
        results += [await check(base,r,"small-pause",6,seed) for r in ("zh-04","zh-15") for seed in (23,47,89)]
    else:
        results=[await check(base,r,m) for r,m in (("zh-04","small-timing"),("zh-15","small-turns"))]
    write_json(output,dict(condition=condition,
        protocol="Paced real mono PCM via production /api/reactions/listen and independent /api/bioframe client; acoustic-only replay with the same samples, mode and seed",
        clock="First arrival of each distinct sampled display frame minus sending its input block. Hardware capture and display are outside this timing.",
        results=results))
    print(results,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",default="ws://127.0.0.1:8764")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--pause",action="store_true")
    parser.add_argument("--condition",default="Local workbench")
    args=parser.parse_args()
    output=args.output or ROOT/"evidence/reactions"/("listener-pause-live.json" if args.pause else "listener-live.json")
    asyncio.run(main(args.base,output,args.condition,args.pause))
