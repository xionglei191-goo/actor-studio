"""Verify this run's persisted results and give back its confirmed GPU assignment."""
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

from requests import RequestException

import health
from round6_watch import ARMS, ROOT, SESSION, STAGE
import round6_verify


def release():
    root, name = ROOT, SESSION
    receipt=root/"runtime-released.json"
    if receipt.exists():
        record=json.loads(receipt.read_bytes())
        assert record["session"]==name and record["absent_after"]
        print("already recorded",record["shanghai"])
        return
    v=json.loads((root/"verified-training.json").read_bytes())
    assert (root/"sadness-dynamics.json").is_file() and len(v["comparisons"]) == 2
    tr=json.loads((root/"trained.json").read_bytes())
    assert v["steps"]==tr["steps"]==17472 and v["source_lists"]==48
    assert len(v["trials"])==4 and all(len(g)==12 for g in v["curves"].values())
    for k,r in v["trials"].items():
        assert hashlib.sha256((root/"models"/(k+".onnx")).read_bytes()).hexdigest()==r["onnx_sha256"]
    assert hashlib.sha256((root/"candidate.onnx").read_bytes()).hexdigest()==v["trials"]["trace-8173"]["onnx_sha256"]
    def cmd(*args):
        return subprocess.run(["bash","/mnt/f/colab/colab.sh",*args],capture_output=True,text=True,timeout=120)
    pre=cmd("sessions")
    assert pre.returncode==0 and name in pre.stdout, "The expected active assignment was not listed"
    res=cmd("stop","-s",name)
    if res.returncode: raise RuntimeError("Colab stop failed for this session: "+res.stderr[-350:])
    for _ in range(6):
        post=cmd("sessions")
        gone=post.returncode==0 and name not in post.stdout
        if gone: break
        time.sleep(5)
    assert gone, "Colab still lists the assignment"
    lines=[s.strip() for s in (res.stdout+"\n"+res.stderr).splitlines() if ("stop" in s.lower() or "released" in s.lower() or name in s) and len(s)<260]
    now=time.time()
    record={"session":name,"gpu":"NVIDIA L4","shanghai":datetime.fromtimestamp(now,timezone(timedelta(hours=8))).isoformat(timespec="seconds"),"time":now,"total_steps":v["steps"],"verification_sha256":hashlib.sha256((root/"verified-training.json").read_bytes()).hexdigest(),"training_id":v["training"],"listed_before":True,"stop_exit":res.returncode,"response":lines,"absent_after":True}
    tmp=receipt.with_suffix(".partial")
    tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(receipt)
    print("Released the verified L4 assignment",record["shanghai"],flush=True)


def ready():
    if not (ROOT/"trained.json").is_file() or not all((ROOT/key/"sadness-dev.json").is_file()
            and (ROOT/"models"/(key+".onnx")).is_file() for key in ARMS):
        return False
    with health.drive.session() as client:
        health.drive.check_account(client)
        top=health.contents(client,health.FOLDER)
        names=health.contents(client,top[STAGE]["id"])
        return {"sadness-dynamics.json","sadness-duration.json"} <= names.keys()


def main():
    guard=(ROOT/"verify-release.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (ROOT/"runtime-released.json").is_file():
        try:
            if not ready():
                time.sleep(40)
                continue
            if not (ROOT/"verified-training.json").is_file():
                round6_verify.verify()
            release()
        except RequestException:
            time.sleep(30)


if __name__=="__main__":
    main()
