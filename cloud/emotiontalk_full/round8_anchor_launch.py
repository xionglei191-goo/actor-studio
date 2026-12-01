"""Start the isolated H3 motion readout on the existing classroom notebook."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def run(kind="student"):
    if kind not in ("student","control"):
        raise ValueError("Invalid fixed-portrait experiment")
    base=Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round8")
    home=base/"anchor-probe"
    if (home/f"anchor-{kind}.zip").exists():
        print("独立 H3 动作蒸馏已完成",flush=True)
        return
    program=Path("/content")/f"round8_anchor_{kind}.py"
    dest=home/program.name
    if program.is_file():
        shutil.copyfile(program,dest)
    else:
        shutil.copyfile(dest,program)
    root=Path("/content")/("actor-affect-"+json.loads((base/"real-process.json").read_bytes())["bundle"][:16])
    stamp=home/f"{kind}-process.json"
    if stamp.exists():
        pid=json.loads(stamp.read_bytes())["pid"]
        cmdline=Path("/proc")/str(pid)/"cmdline"
        if cmdline.is_file() and str(program).encode() in cmdline.read_bytes().split(b"\0"):
            print("动作蒸馏正在运行",pid,flush=True)
            return
    if not (home/"blind-qc.json").is_file():
        raise FileNotFoundError("Missing the completed anonymous quality review")
    with (home/f"{kind}.log").open("a") as log:
        proc=subprocess.Popen([sys.executable,"-u",str(program)],cwd=root,env=dict(os.environ,PYTHONPATH=str(root)),
                              stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    stamp.write_text(json.dumps(dict(pid=proc.pid)),encoding="utf8")
    print("开始训练 H3 可见动作、第 24 层对齐和打乱对照，进程",proc.pid,flush=True)


if __name__=="__main__":
    run(os.environ.get("R8_PROBE","student"))
