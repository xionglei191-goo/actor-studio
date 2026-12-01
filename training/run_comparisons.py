"""Resume the matched A/B/C schedule once labeling of the complete pilot is durable."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
env={**os.environ,"OPENBLAS_NUM_THREADS":"1","PYTHONUTF8":"1"}


def run(job):
    variant,seed=job
    name=f"{variant}-w128-s{seed}"
    release=ROOT/"assets/models"/(name+".json")
    if release.exists() and json.loads(release.read_text()).get("revision",0)>=2:return
    with (ROOT/".cache"/("train-"+name+".log")).open("w",encoding="utf8") as log:
        subprocess.run([sys.executable,"-u","training/train.py","--variant",variant,"--seed",str(seed),
                        "--steps","600","--threads","2"],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print("Finished",name,flush=True)


if __name__=="__main__":
    manifest=ROOT/".cache/h3-prepared/manifest.json"
    for _ in range(240):
        if manifest.exists() and len(json.loads(manifest.read_text(encoding="utf8"))["recordings"])==32:break
        time.sleep(5)
    else:raise TimeoutError("The 32 H3 performances have not been labeled")
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run,[(v,s) for s in [23,71] for v in ["A","B","C"]]))
