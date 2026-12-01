"""Small paired first-frame diagnostic. Its three scripts and all outputs are disjoint from the teacher panel."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

import requests

from h3.affect_colab import COMFY, HTTP, LOCAL, STORE
from h3.affect_pilot import WORKFLOW, checkpointed_take, read, save, sha
from h3.label import make_asr, prepare


HOME = STORE / "anchor-probe"
LINES = ("杯子放在桌上。", "我把窗户关上了。", "我刚走到楼下。")
CUES = {
    "neutral": "She keeps a resting brow and relaxed eyelids and mouth corners throughout. Ordinary matter-of-fact speech.",
    "fear": "Sudden danger. Before she speaks both eyes open wide and the brows draw together and rise. Her lips stretch sideways, tense. She holds this fearful expression while speaking, then takes a short breath.",
    "sadness": "Quiet grief. Before she speaks only the inner brows lift, eyelids droop and both mouth corners turn down. She holds this sorrowful expression while speaking, then lowers her gaze.",
}


def run():
    reference = Path("/content/r8-anchor-neutral.png")
    HOME.mkdir(parents=True, exist_ok=True)
    dest = COMFY / "input" / reference.name
    shutil.copyfile(reference, dest)
    template = read(WORKFLOW)
    template["anchor"] = {"class_type": "LoadImage", "inputs": {"image": reference.name}}
    template["104"]["inputs"]["first_frame"] = ["anchor", 0]
    takes = []
    for index, line in enumerate(LINES):
        for condition, (label, cue) in enumerate(CUES.items()):
            ident = hashlib.sha256(f"r8-anchor-v1/{index}/{label}".encode()).hexdigest()
            takes.append(dict(id="ra_"+ident[:16], blind_code="V"+ident[18:23].upper(),
                              script_index=index, actor=0, line=index+4, condition=condition, emotion=label,
                              history=cue, text=line, seed=79331+index,
                              prompt=f"One continuous live-action close-up of precisely the same woman, clothes, framing and lighting as in the first frame. "
                                     f"{cue} In her own Mandarin voice she says just once: “{line}”. "
                                     "The shot begins and ends quietly. Only her face and voice, plain unobstructed image."))
    takes.sort(key=lambda r: r["id"])
    scheme = {"reference_sha256":sha(reference), "workflow_sha256":sha(WORKFLOW), "takes":takes,
              "fit_scripts":[0,1], "held_out_script":2,
              "purpose":"Separate first-frame and visible-cue diagnostic; never mixed into the registered 24.",
              "student_probe":"Freeze the real-only audio trunk. Fit a label-free readout of actual visible movement and a layer-24 auxiliary target on the first two scripts only. Evaluate the third script before any use of its feedback."}
    save(HOME / "design.json", scheme, immutable=True)
    shutil.copyfile(reference, HOME / reference.name)
    os.environ["ACTOR_ASR"] = str(LOCAL / "asr")
    asr = make_asr()
    traces = HOME / "tracks"
    traces.mkdir(exist_ok=True)
    with requests.Session() as session:
        for i,take in enumerate(takes):
            save(HOME/"progress.json", dict(completed=i,total=len(takes),stage="生成和提取",utc=time.time()))
            folder = STORE / "teacher" / take["id"]
            checkpointed_take(session, HTTP, folder, take, template, timeout=3600)
            prepare(folder/"take.json",traces,asr,"ffmpeg",require_single_face=True)
    archive = HOME / "anchor-review.zip"
    temp = archive.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for take in takes:
            z.write(STORE/"teacher"/take["id"]/"performance.mp4", take["blind_code"]+".mp4")
    temp.replace(archive)
    save(HOME/"progress.json",dict(stage="等待匿名复核",completed=len(takes),total=len(takes),
                                   archive_sha256=sha(archive),utc=time.time()))


if __name__ == "__main__":
    run()
