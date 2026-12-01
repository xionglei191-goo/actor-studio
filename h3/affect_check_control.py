"""Test switching neutral, fear and sadness on two fresh, identical-within-speaker real Mandarin recordings."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import secrets
import sys
import time
import wave

import numpy as np
import requests

from h3.affect_replay import CH, FF, ROOT, RIG, WORK, ff, read, stage, write


AREA=WORK/"control-check"
HISTORY=Path("F:/colab/emotiontalk-full-20261129")
LABELS=("neutral","fear","sadness")


def voices():
    sys.path.insert(0,str(ROOT/"cloud/emotiontalk_full"))
    import round2_voices as corpus
    from round6_panel import digest
    target=AREA/"voices"
    target.mkdir(exist_ok=True,parents=True)
    if (target/"voices.json").is_file():
        return read(target/"voices.json")
    prior=[]
    for path in ("round6/excluded-voices.json","round6/external/voices/voices.json","round7/confirmation/voices/voices.json"):
        prior.extend(read(HISTORY/path)["voices"])
    used_people={v["speaker"] for v in prior}
    used_words={digest(corpus.norm(v["text"]).encode()) for v in prior}
    with (ROOT/"evidence/emotiontalk-v10-20261129/emotiontalk-full-manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        used_words.update(r["script_sha256"] for r in csv.DictReader(f))
    chosen=[]
    with requests.Session() as session:
        tree=json.loads(corpus.get(session,corpus.TEST_TREE.removesuffix("/test")+"/dev"))
        people=sorted({Path(r["path"]).name for r in tree if r["type"]=="directory"}-used_people,
                      key=lambda x:digest(("r8-switch/speaker/"+x).encode()))
        lines=[r.split() for r in corpus.get(session,corpus.TRANSCRIPTS).decode("utf-8-sig").splitlines()]
        for actor in people:
            candidates=sorted((r for r in lines if len(r)>1 and r[0].startswith("BAC009"+actor)),
                              key=lambda r:digest(("r8-switch/text/"+r[0]).encode()))
            for row in candidates:
                uid=row[0]
                words="".join(row[1:])
                key=digest(corpus.norm(words).encode())
                if not 9<=len(words)<=15 or key in used_words:
                    continue
                url=corpus.WAV_ROOT.removesuffix("/test")+f"/dev/{actor}/{uid}.wav"
                try:
                    raw=corpus.get(session,url)
                except requests.HTTPError as error:
                    if error.response.status_code==404:
                        continue
                    raise
                with wave.open(io.BytesIO(raw)) as wav:
                    seconds=wav.getnframes()/wav.getframerate()
                    if not (2.3<=seconds<=4.5 and (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==(16000,1,2)):
                        continue
                (target/(uid+".wav")).write_bytes(raw)
                chosen.append(dict(id=uid,speaker=actor,text=words,sha256=digest(raw),seconds=seconds,url=url))
                used_words.add(key)
                break
            if len(chosen)==2:
                break
    if len(chosen)!=2:
        raise ValueError("Two archived-corpus speakers outside all earlier panels are required")
    write(target/"voices.json",chosen)
    print("Two new evaluation speakers",[(r["speaker"],round(r["seconds"],2)) for r in chosen],flush=True)
    return chosen


def packets(model):
    import onnxruntime as ort
    import soundfile
    import torch
    from runtime.features import offline
    from runtime.speaking_intent import primary_choices
    from tools.check_speech_transitions import performance,serve
    from training.v10_capture_affect.replay import PCM
    torch.set_num_threads(2)
    serve.encoder=serve.Semantics()
    serve.director=serve.ActionDirector(serve.encoder)
    inference=ort.InferenceSession(str(model),providers=["CPUExecutionProvider"])
    spec=voices()
    key=AREA/"review-key.json"
    if not key.exists():
        rng=secrets.SystemRandom()
        permutations=rng.sample(range(1000,9999),len(spec)*len(LABELS))
        write(key,[dict(code=f"W{permutations[3*i+j]}",id=r["id"],label=k) for i,r in enumerate(spec) for j,k in enumerate(LABELS)])
    check=[]
    for line in spec:
        path=AREA/"voices"/(line["id"]+".wav")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=line["sha256"]:
            raise ValueError("Evaluation audio changed")
        pcm=PCM(path)
        serve.voice=pcm
        times,base=performance(serve.V10_MODEL_NAME,line["text"],primary_choices()["neutral"]["affect"],pcm,history="")
        signal,rate=soundfile.read(path,dtype="float32")
        audio=offline(signal,rate).astype("f4")
        n=min(len(audio),int(len(pcm.pcm)*30//pcm.rate))
        # Apply the actual causal 33-frame descriptors, repeating the first audio frame at startup.
        windows=audio[np.maximum(0,np.arange(n)[:,None]+np.arange(-32,1))]
        ix=np.rint((np.arange(n)/30-times[0])*60).astype(int)
        assert np.allclose(times[ix],np.arange(n)/30)
        for j,label in enumerate(LABELS):
            row=next(r for r in read(key) if r["id"]==line["id"] and r["label"]==label)
            signed=inference.run(None,{"audio":windows,"emotion":np.full(n,j,dtype="int64")})[0]
            unchanged=[c for c in range(51) if c not in CH]
            jobs=[]
            for frame,k in enumerate(ix):
                original=base[k]
                face=np.asarray(original["l2_face"],dtype=float).copy()
                face[CH]=np.clip(face[CH]+signed[frame],0,1)
                if not np.array_equal(face[unchanged],np.asarray(original["l2_face"])[unchanged]):
                    raise RuntimeError("Protected channel changed")
                jobs.append(dict(tag=f"{row['code']}-{frame:04}",p={**original,"l2_face":face.tolist()}))
            if j==0 and np.abs(signed).max()>1e-7:
                raise ValueError("Neutral should reproduce the frozen production speech path")
            write(AREA/"jobs"/(row["code"]+".json"),jobs)
            check.append(dict(code=row["code"],frames=n,max_residual=float(np.abs(signed).max()),protected=38))
    write(AREA/"checks.json",check)
    print("Prepared",len(check),"anonymous switch videos",flush=True)


def render():
    dest=AREA/"blind"
    dest.mkdir(exist_ok=True)
    for job in sorted((AREA/"jobs").glob("W*.json")):
        target=AREA/"renders"/job.stem
        result=target/"result.json"
        n=len(read(job))
        if not result.exists():
            src=str(Path(stage.__file__).resolve())
            cmd=f"import pathlib; ns={{'__name__':'r8_switch'}}; exec(compile(pathlib.Path({src!r}).read_bytes(),{src!r},'exec'),ns); ns['capture']({str(job)!r},{str(target)!r},{str(RIG)!r})"
            stage.call(RIG,cmd,multicast_port=27766,command_port=27776)
            end=time.monotonic()+max(180,4*n)
            while not result.exists():
                if time.monotonic()>end:
                    raise TimeoutError(job.stem)
                time.sleep(1)
        detail=read(result)
        if detail["error"] or detail["images"]!=n or detail["camera"]["lens_mm"]!=85:
            raise RuntimeError("Invalid native camera capture")
        ff("-framerate","30","-start_number","0","-i",target/(job.stem+"-%04d.png"),"-frames:v",n,"-an",
           "-map_metadata","-1","-c:v","libx264","-pix_fmt","yuv420p","-crf","17",dest/(job.stem+".mp4"))
        print("Native switch clip",job.stem,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("voices","build","render"))
    cli.add_argument("--model",type=Path,default=ROOT/"evidence/h3-affect-round8-20261130/h3-expression-control.onnx")
    opt=cli.parse_args()
    if opt.action=="voices": voices()
    if opt.action=="build": packets(opt.model)
    if opt.action=="render": render()
