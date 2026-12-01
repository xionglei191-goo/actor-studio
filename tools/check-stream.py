"""Time real server chunks and check the audio-clock alignment and pause budget."""
import base64
import json
import time
from pathlib import Path

import numpy as np
import requests
from websockets.sync.client import connect

ROOT=Path(__file__).resolve().parents[1]
meta=requests.get("http://127.0.0.1:8764/api/meta",timeout=5).json()
trials=[]
for seed,words in [(23,"今天终于见到你了。你一路还顺利吗？"),(71,"你慢慢说，我在听。"),(27,"你回来了。我刚才还在想，你今天过得怎么样？")]:
    started=time.perf_counter();rows=[];runs=[]
    with connect("ws://127.0.0.1:8764/api/perform",open_timeout=15) as ws:
        ws.send(json.dumps(dict(text=words,history="她在门口见到久别重逢的朋友。",seed=seed,model=meta["default"])))
        for raw in ws:
            message=json.loads(raw)
            if message["type"]=="chunk":
                n=len(base64.b64decode(message["pcm"]))//2
                rows.append([time.perf_counter()-started,message["sample"]/message["rate"],n/message["rate"]])
                runs.append(np.frombuffer(base64.b64decode(message["motion"]),dtype="<f4").reshape(-1,219))
            if message["type"]=="error":raise RuntimeError(message["message"])
            if message["type"]=="end":break
    first=rows[0][0]
    debt=max(arrival-first-source for arrival,source,duration in rows)
    tracks=np.concatenate(runs); assert np.isfinite(tracks).all()
    assert abs(len(tracks)/30-sum(r[2] for r in rows))<.034
    trials.append(dict(first_pcm_s=first,extra_start_buffer_s=max(0,debt),chunks=rows,frames=len(tracks),
                       audio_s=sum(r[2] for r in rows),nonlip_range=float(np.ptp(tracks[:,:22],axis=0).max())))
target=ROOT/"evidence/stream-timing.json";target.write_text(json.dumps(trials,indent=2))
print([(round(t["first_pcm_s"],3),round(t["extra_start_buffer_s"],3),t["frames"]) for t in trials])
