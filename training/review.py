"""Evaluate the released networks and author anonymous, same-soundtrack comparisons."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from h3.pilot import takes
from runtime.articulation import JawRefiner, jaw_session
from runtime.rig import quaternions
from runtime.serve import encode_array, models, session
from runtime.student import build_student
from training.train import data, evaluate, vectors


def predict_with_tongue(model,audio,embedding,seed,text=""):
    report=models()[model]
    noise=np.random.default_rng(seed).standard_normal((1,12)).astype("f")
    y=session(report).run(None,{"audio": audio[None].astype("f"),"embedding": embedding[None].astype("f"),
                        "style_noise": noise,"state": np.zeros((2,1,report["width"]),"f")})[0][0]
    quat=quaternions(y[:,51:].reshape(len(y),-1,6)).reshape(len(y),-1)
    return JawRefiner(text=text).push_with_tongue(audio,np.column_stack([y[:,:51],quat]),final=True)


def predict(model,audio,embedding,seed):
    track,_=predict_with_tongue(model,audio,embedding,seed)
    return track


def build_clean_v2(total_pairs=24):
    """Build clean-v2 24-pair blind evaluation manifest excluding cer > 0.3 / unmatched H3 takes."""
    cache=ROOT/".cache"
    avail=models()
    if "H-w128-s23" not in avail:
        raise RuntimeError("H-w128-s23 ONNX model not found in assets/models/")
    rows=[r for r in data(cache,"C") if r["source"]=="H3"]
    table=vectors(rows,cache/"text-vectors")
    pool=[
        r for r in rows
        if r["split"]!="train" and float(r.get("cer",1.0))<=0.3 and bool(r.get("context_matched",False))
    ]
    if not pool:
        raise RuntimeError("No clean non-train H3 rows found (cer <= 0.3 & context_matched)")
    pool=sorted(pool,key=lambda r:r["id"])
    rng=np.random.default_rng(42318)
    rng.shuffle(pool)

    out_dir=ROOT/"web/blind/clean-v2"
    out_dir.mkdir(parents=True,exist_ok=True)
    opponents=("B-w128-s71","A-w128-s23","C-w128-s23")
    listing=[];answers=[]
    for i in range(total_pairs):
        r=pool[i%len(pool)]
        seed=(23,71)[i%2]
        opponent=opponents[i%len(opponents)]
        if opponent not in avail:
            opponent="B-w128-s23" if "B-w128-s23" in avail else next(iter(avail))
        codes=["H-w128-s23",opponent]
        if rng.integers(2):codes.reverse()
        with np.load(r["path"]) as f:aud=f["audio"].astype("f")
        wav=subprocess.check_output([
            "F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe","-v","error","-i",
            str(cache/"teacher"/r["id"]/"performance.mp4"),"-vn","-ar","16000","-ac","1","-f","s16le","pipe:1"
        ])
        pcm=np.frombuffer(wav,dtype="<i2")
        preds=[predict_with_tongue(k,aud,table[r["semantic"]],seed,text=r.get("transcript","")) for k in codes]
        tracks=[encode_array(t,"<f4") for t,_ in preds]
        tongues=[encode_array(t4,"<f4") for _,t4 in preds]
        num=f"{i+1:02d}"
        (out_dir/(num+".json")).write_text(json.dumps({
            "pcm": encode_array(pcm,"<i2"),"count": len(aud),"samples": len(pcm),"rate": 16000,
            "motions": tracks,"tongues": tongues,
        },separators=(",",":")),encoding="utf8")
        listing.append({"id": num,"text": r["transcript"],"history": r["history"]})
        answers.append({"id": num,"take": r["id"],"models": codes,"split": r["split"],"seed": seed,"cer": float(r.get("cer",0.0))})
    version_hash=hashlib.sha256(json.dumps(answers,sort_keys=True).encode())
    if jaw_session() is not None:
        version_hash.update((ROOT/"assets/articulation.onnx").read_bytes())
    version="clean-v2-"+version_hash.hexdigest()[:12]
    (out_dir/"index.json").write_text(json.dumps({"version": version,"pairs": listing},ensure_ascii=False),encoding="utf8")
    (ROOT/"evidence/blind-key-v2.json").write_text(json.dumps({"version": version,"pairs": answers},indent=2),encoding="utf8")
    print("Clean-v2 blind manifest",version,"pairs",len(listing),"unique_clean_takes",len(pool),flush=True)


def main():
    parser=argparse.ArgumentParser(description="Evaluate networks and generate blind evaluation manifests.")
    parser.add_argument("--clean-v2",action="store_true",help="Generate web/blind/clean-v2/ without modifying legacy v1.")
    args=parser.parse_args()
    if args.clean_v2:
        build_clean_v2()
        return
    torch.set_num_threads(2)
    directory=ROOT/"assets/models";cache=ROOT/".cache"
    rows=[r for r in data(cache,"C") if r["source"]=="H3"]
    table=vectors(rows,cache/"text-vectors")
    reports={};validation={}
    for name,r in models().items():
        if r.get("revision") not in (2,3) or r.get("scope")=="cloud_pilot":continue
        model=build_student(r["width"],variant=r.get("variant","B"))
        model.load_state_dict(torch.load(directory/(name+".pt"),map_location="cpu")["state"])
        observations={}
        for split in ("val","test"):
            captures={k:v for k,v in r["metrics"][split].items() if not k.startswith("H3")}
            observations[split]={**captures,**evaluate(model,[x for x in rows if x["split"]==split],table,"cpu")}
        reports[name]=observations
        validation[name]=observations["val"]
    if len([r for r in reports if "w128" in r])!=6:raise RuntimeError("Missing matched two-seed experiments")
    reference=validation["A-w128-s23"]
    # Each captured domain and semantic body region has one vote regardless of frame count or units.
    priorities=["BEAT/nonlip","BEAT/lips","BEAT/head6d","BEAT/body6d","CAVFA/lips","H3/nonlip","H3/head6d"]
    total={key:float(np.mean([mm[k]/max(reference[k],1e-6) for k in priorities])) for key,mm in validation.items()}
    family={name:np.mean([total[f"{name}-w128-s{seed}"] for seed in (23,71)]) for name in "ABC"}
    chosen=min(family,key=family.get)
    default=min([f"{chosen}-w128-s{s}" for s in (23,71)],key=total.get)
    (directory/"selection.json").write_text(json.dumps({"default":default,"validation_ratio_by_family":family,
                  "validation_score":total,"selection_metrics":priorities},indent=2))
    (ROOT/"evidence/model-comparison.json").write_text(json.dumps(reports,indent=2))
    # Same sound, same prompt and same random style for each pair. B vs C isolates feature distillation.
    pool=[r for r in rows if r["split"]!="train"]
    rng=np.random.default_rng(42317);rng.shuffle(pool)
    actual={r["id"]:r for r in takes()}
    web=ROOT/"web/blind";web.mkdir(exist_ok=True)
    listing=[];answers=[]
    for i,r in enumerate(pool[:24]):
        seed=(23,71)[i%2];variants=("A","C") if i%3==0 else ("A","B") if i%3==1 else ("B","C")
        pair=list(variants)
        if rng.integers(2):pair.reverse()
        with np.load(r["path"]) as f:aud=f["audio"].astype("f")
        wav=subprocess.check_output(["F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe","-v","error","-i",
                str(cache/"teacher"/r["id"]/"performance.mp4"),"-vn","-ar","16000","-ac","1","-f","s16le","pipe:1"])
        pcm=np.frombuffer(wav,dtype="<i2")
        codes=[f"{variant}-w128-s{seed}" for variant in pair]
        tracks=[encode_array(predict(k,aud,table[r["semantic"]],seed),"<f4") for k in codes]
        num=f"{i+1:02d}"
        (web/(num+".json")).write_text(json.dumps({"pcm": encode_array(pcm,"<i2"),"count": len(aud),
                "samples": len(pcm),"rate": 16000,"motions": tracks},separators=(",",":")))
        listing.append({"id": num,"text": r["transcript"],"history": r["history"]})
        answers.append({"id": num,"take": r["id"],"models": codes,"split": r["split"],"seed": seed})
    version_hash=hashlib.sha256(json.dumps(answers).encode())
    if jaw_session() is not None:
        version_hash.update((ROOT/"assets/articulation.onnx").read_bytes())
    version=version_hash.hexdigest()[:16]
    (web/"index.json").write_text(json.dumps({"version": version,"pairs": listing},ensure_ascii=False),encoding="utf8")
    (ROOT/"evidence/blind-key.json").write_text(json.dumps({"version": version,"pairs": answers},indent=2))
    # Matched seed/words with changed preceding circumstances, keeping the acoustic input fixed.
    samples=[]
    for r in rows:
        other=next((v for v in rows if v["speaker"]==r["speaker"] and v["script"]==r["script"] and
                    v["seed"]==r["seed"] and v["condition"]!=r["condition"]),None)
        if not other or r["condition"]!=0 or not(r["context_matched"] and other["context_matched"]):continue
        from runtime.semantics import Semantics
        if not samples:encoder=Semantics()
        with np.load(r["path"]) as f:aud=f["audio"].astype("f")
        a=predict(default,aud,encoder.encode(r["text"],actual[r["id"]]["history"]),23)
        b=predict(default,aud,encoder.encode(r["text"],actual[other["id"]]["history"]),23)
        samples.append(float(np.mean(np.abs(a[:,:22]-b[:,:22]))))
    (ROOT/"evidence/context-effect.json").write_text(json.dumps({"model": default,"matched_pairs": len(samples),
                "mean_nonlip_change": float(np.mean(samples)) if samples else None,"per_pair": samples},indent=2))
    print("Default",default,family,"blind pairs",len(listing),flush=True)


if __name__=="__main__":main()
