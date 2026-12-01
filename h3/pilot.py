"""Generate, checkpoint and resume H3 performances on this project's private ComfyUI."""
import argparse
import copy
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import requests

ROOT=Path(__file__).resolve().parents[1]
LINES=[
    ("你回来了。",[("等候很久的亲人终于平安到家。","A loved one finally made it home safely."),
                ("刚发生了争执，两个人又在门口见面。","They meet again after an unresolved disagreement.")]),
    ("我知道了。",[("对方告诉她一件期待已久的好事。","Someone just gave her the good news she had hoped for."),
                 ("她刚刚听见一个令她失望的决定。","Someone just told her a disappointing decision.")]),
    ("真的啊？",[("老朋友突然带来旅行的好消息。","A friend surprised her with a trip."),
                ("她听到一个不太可信的解释。","She just heard an unconvincing explanation.")]),
    ("你慢慢说。",[("她安慰坐在面前的朋友。","She is listening to a distressed close friend."),
                 ("她在听一个令人费解的故事。","She is listening to an unexpected and puzzling story.")])]
PEOPLE=["A fictional adult woman, short dark hair, wearing a gray pullover",
        "A different fictional adult man, cropped hair, wearing a blue shirt"]


def takes():
    # Interleave contrasting contexts and identities even when only the first batch is ready.
    for seed in (1931,8701):
        for person,description in enumerate(PEOPLE):
            for line,(words,contexts) in enumerate(LINES):
                for context,(history,english) in enumerate(contexts):
                    name=f"l{line}_c{context}_p{person}_s{seed}"
                    # Keep the identity description and noise fixed for a within-pair comparison.
                    prompt=(f"{description}. Medium closeup at a table, both shoulders visible, hands near chest. "
                            f"Fixed camera, front-facing, natural face and eye detail, soft lighting. {english} "
                            f'This single person clearly says in Mandarin Chinese: “{words}”. '
                            "One continuous take showing the pause before and after speaking, synchronized natural speech, "
                            "no narrator, no music, no captions, no cuts.")
                    yield dict(id=name,history=history,text=words,actor=person,line=line,condition=context,
                               seed=seed,prompt=prompt,source="H3 generated audio and video")


def performance_graph(row, graph):
    graph=copy.deepcopy(graph)
    graph["104"]["inputs"].update(prompt=row["prompt"],width=512,height=384,length=100)
    graph["15"]["inputs"]["noise_seed"]=row["seed"]
    graph["actor_probe"]={"class_type":"ActorH3Features","inputs":{"model":graph["16"]["inputs"]["model"],
                          "take":row["id"],"ablate_layer":row.get("ablate_layer",-1)}}
    graph["16"]["inputs"]["model"]=["actor_probe",0]
    graph["92"]["inputs"]["filename_prefix"]="actor/"+row["id"]
    return graph


def render(row,graph,server,destination,timeout):
    done=destination/row["id"]/"take.json"
    if done.exists() and (done.parent/"performance.mp4").is_file():return
    done.parent.mkdir(parents=True,exist_ok=True)
    graph=performance_graph(row, graph)
    request=requests.post(server+"/prompt",json={"prompt":graph,"client_id":uuid.uuid4().hex},timeout=30)
    if not request.ok:raise RuntimeError(request.text[:2500])
    ident=request.json()["prompt_id"];started=time.monotonic()
    while time.monotonic()-started<timeout:
        history=requests.get(server+"/history/"+ident,timeout=20).json().get(ident)
        if history:
            if history["status"].get("status_str")=="error":raise RuntimeError(str(history["status"]["messages"])[-1800:])
            output=history["outputs"]["92"]
            item=next(v[0] for v in output.values() if isinstance(v,list) and v and isinstance(v[0],dict) and "filename" in v[0])
            with requests.get(server+"/view",params={k:item[k] for k in ("filename","subfolder","type")},
                              stream=True,timeout=120) as response:
                response.raise_for_status()
                temp=done.parent/"clip.partial"
                with temp.open("wb") as f:shutil.copyfileobj(response.raw,f)
                temp.replace(done.parent/"performance.mp4")
            if not list(done.parent.glob("layer*_step*.npz")):raise RuntimeError("H3 clip has no synchronized internal features")
            done.write_text(json.dumps({**row,"job":ident,"wall_s":time.monotonic()-started,
                "fps":24,"width":512,"height":384},ensure_ascii=False,indent=2),encoding="utf8")
            print(row["id"],"complete",flush=True);return
        time.sleep(3)
    raise TimeoutError(f"H3 job {ident} exceeded runtime cap")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--server",default="http://127.0.0.1:8216")
    parser.add_argument("--workflow",type=Path,default=ROOT/"h3/workflow.json")
    parser.add_argument("--out",type=Path,default=ROOT/".cache/teacher")
    parser.add_argument("--limit",type=int,default=32)
    parser.add_argument("--timeout",type=int,default=2400)
    args=parser.parse_args()
    requests.get(args.server+"/object_info/ActorH3Features",timeout=8).raise_for_status()
    graph=json.loads(args.workflow.read_text(encoding="utf-8-sig"))
    for item in list(takes())[:args.limit]:
        render(item,graph,args.server,args.out,args.timeout)
