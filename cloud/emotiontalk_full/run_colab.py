"""Execute the submitted CPU -> GPU Colab job, including runtime replacement and verified release."""

from collections import Counter
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

sys.path.insert(0, "/mnt/f/colab/drive-colab-move-20261119")
import drive_access as drive
from colab_cli.common import state
from health import check_if_due


FOLDER = "1dfL6_U8m85nUTnSYDxshEbVU7rwPqnmO"
SESSIONS = {"prepare": "et-full-cpu-20261129", "train": "et-full-gpu-20261129", "extend": "et-full-gpu-20261129"}
CLI = ["bash", "/mnt/f/colab/colab.sh"]
METER = [sys.executable, "/mnt/f/colab/colab-ultra-workstation/scripts/colab_meter.py"]
REMOTE = Path(__file__).with_name("remote_cmd.py").resolve()
RECEIPTS = Path("/mnt/f/colab/emotiontalk-full-20261129")
EXPECTED = "c690a520b2bad32399497e87a9dc842f5f0b20736b8577350026af2522e6d5ce"


def report(**data):
    data["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
    temp=RECEIPTS/"controller.partial"
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    temp.replace(RECEIPTS/"controller.json")
    print(data["utc"],data.get("phase"),data.get("state"),data.get("detail",""),flush=True)
    try:
        check_if_due(data)
    except Exception as err:
        # The durable audit is independent of worker recovery and GPU dispatch.
        print("Health record:",type(err).__name__,str(err)[-300:],file=sys.stderr,flush=True)


def command(args, timeout=165):
    proc=subprocess.run(args,capture_output=True,text=True,timeout=timeout)
    if proc.returncode:
        raise RuntimeError((proc.stdout+" "+proc.stderr).strip()[-1000:])
    return proc.stdout


def assigned(name):
    entry=state.store.get(name)
    return bool(entry and any(a.endpoint==entry.endpoint for a in state.client.list_assignments()))


def ensure_session(phase):
    name=SESSIONS[phase]
    if not assigned(name):
        if state.store.get(name):
            state.prune_session(name)
        hardware="CPU"
        if phase=="prepare":
            command(CLI+["new","-s",name,"--high-mem"])
        else:
            try:
                command(CLI+["new","-s",name,"--gpu","L4"])
                hardware="L4"
            except (RuntimeError, subprocess.TimeoutExpired):
                if not assigned(name):
                    command(CLI+["new","-s",name,"--gpu","T4"])
                    hardware="T4"
                else:
                    hardware="L4"
        if not assigned(name):
            raise RuntimeError("Requested Colab assignment is not yet present")
        command(METER+["start","-s",name,"-g",hardware])
        command(CLI+["dfs","mount","-s",name],180)
    return name


def remote(name,phase,action):
    script=REMOTE.with_name("remote_extend.py") if phase=="extend" else REMOTE
    args=CLI+["exec","-s",name,"-f",str(script),"--env","ET_FULL_PHASE="+phase,
              "--env","ET_FULL_ACTION="+action,"--timeout","100"]
    if phase=="extend" and action=="start":
        source=REMOTE.with_name("extend.py").read_bytes()
        args+=["--env","ET_EXT_SOURCE="+base64.b64encode(source).decode(),
               "--env","ET_EXT_SHA="+hashlib.sha256(source).hexdigest()]
    out=command(args,150)
    for line in reversed(out.splitlines()):
        if "ET_FULL_RESULT=" in line:
            return json.loads(line.split("ET_FULL_RESULT=",1)[1])
    raise RuntimeError("Remote command produced no receipt: "+out[-850:])


def remote_item(client, parent, name):
    matches=drive.children(client,parent,name=name)
    if not matches:
        return None
    if len(matches)!=1:
        raise ValueError("Ambiguous cloud result "+name)
    return matches[0]["id"]


def verified_json(client, parent, name):
    fid=remote_item(client,parent,name)
    if not fid:
        return None
    url=drive.API+"/"+fid
    metadata=drive.get(client,url,fields="sha256Checksum,size").json()
    content=drive.get(client,url,alt="media").content
    if hashlib.sha256(content).hexdigest()!=metadata.get("sha256Checksum"):
        raise IOError("Waiting for complete Drive upload of "+name)
    return json.loads(content)


def is_ready(client):
    prepared=verified_json(client,FOLDER,"prepared.json")
    if prepared is None:
        return False
    records=prepared["records"]
    count=Counter(r["role"] for r in records)
    if len(records)!=len({r["id"] for r in records}) or len(records)!=19250 or count["train_full"]!=15413 or prepared["manifest_sha256"]!=EXPECTED:
        raise ValueError("Invalid full-corpus completion report")
    if sum(not r.get("reason") for r in records if r["role"]=="train_full")!=prepared["accepted"]["train_full"]:
        raise ValueError("Wrong number of usable official training clips")
    shard_dir=remote_item(client,FOLDER,"shards")
    if not shard_dir:
        return False
    files={}
    page=None
    while True:
        params={"q":f"'{shard_dir}' in parents and trashed=false","pageSize":1000,
                "fields":"nextPageToken,files(name,size,sha256Checksum)"}
        if page:
            params["pageToken"]=page
        res=drive.get(client,drive.API,**params).json()
        for v in res["files"]:
            if v["name"] in files and v["name"].endswith(".zip"):
                raise ValueError("Ambiguous shard name")
            files[v["name"]]=v
        page=res.get("nextPageToken")
        if not page:
            break
    for shard in prepared["shards"]:
        meta=files.get(shard["name"],{})
        if meta.get("sha256Checksum")!=shard["sha256"] or int(meta.get("size",0))!=shard["bytes"]:
            return False
    return True


def release(phase):
    name=SESSIONS[phase]
    if assigned(name):
        receipt=command(METER+["stop","-s",name])
        (RECEIPTS/f"{phase}-release.txt").write_text(receipt)


def completed(client):
    final=verified_json(client,FOLDER,"training-complete.json")
    if not final:
        return False
    formal=final.get("full_trials",[])
    controls=final.get("controls",[])
    expected={f"full-{arm}-{seed}" for arm in ("head","last_block","full") for seed in (8173,8174,8175)}
    if len(formal)!=len(expected) or {r["folder"] for r in formal}!=expected or any(r["epochs"]<4 for r in formal):
        raise ValueError("Incomplete formal experiment")
    expected_controls={"quarter-head-8173","strict-head-8173"}
    if len(controls)!=len(expected_controls) or {r["folder"] for r in controls}!=expected_controls:
        raise ValueError("Incomplete data controls")
    progress=verified_json(client,FOLDER,"train-progress.json")
    if not progress or progress.get("state")!="complete":
        return False
    training=remote_item(client,FOLDER,"training")
    if not training:
        return False
    for trial in [*formal,*controls]:
        folder=remote_item(client,training,trial["folder"])
        if not folder or verified_json(client,folder,"complete.json")!=trial:
            return False
    for filename, key in (("locked-selection.json","selection"),("test.json","test")):
        if not final.get(key) or verified_json(client,training,filename)!=final[key]:
            return False
    target=remote_item(client,training,"candidate")
    if not target:
        return False
    for ext,key in (("pt","pt_sha256"),("onnx","onnx_sha256")):
        fid=remote_item(client,target,"v10-dualpath-60hz."+ext)
        if not fid or drive.get(client,drive.API+"/"+fid,fields="sha256Checksum").json().get("sha256Checksum")!=final["export"][key]:
            return False
    receipt=RECEIPTS/"training-receipt.json"
    tmp=receipt.with_suffix(".partial")
    tmp.write_text(json.dumps(final,ensure_ascii=False,indent=2))
    tmp.replace(receipt)
    return True


def extension_completed(client):
    ext=remote_item(client,FOLDER,"extensions")
    if not ext:
        return False
    final=verified_json(client,ext,"complete.json")
    if not final:
        return False
    progress=verified_json(client,ext,"train-progress.json")
    if not progress or progress.get("state")!="complete":
        return False
    plan=verified_json(client,ext,"plan.json")
    if plan!=final["plan"] or plan["initial_cap"]!=12 or plan["maximum_extra_epochs"]!=4 or plan["minimum_gain"]!=0.002:
        raise ValueError("Unverified continuation plan")
    official=json.loads((RECEIPTS/"training-receipt.json").read_text())
    training=remote_item(client,FOLDER,"training")
    eligible=set()
    for trial in official["full_trials"]:
        folder=remote_item(client,training,trial["folder"])
        curve=verified_json(client,folder,"history.json")
        if not curve:
            return False
        scores=[e["dev"]["contrast_skill"] for e in curve]
        if trial["epochs"]==plan["initial_cap"] and scores[-1]>=max(scores[:-1])+plan["minimum_gain"]:
            eligible.add(trial["folder"])
    results=final["results"]
    if set(plan["eligible"])!=eligible or len(results)!=len(eligible) or {t["folder"] for t in results}!=eligible:
        raise ValueError("Missing eligible continuation")
    trials=remote_item(client,ext,"trials")
    for row in results:
        folder=remote_item(client,trials,row["folder"])
        trial=verified_json(client,folder,"complete.json") if folder else None
        if not trial or trial["epochs"]!=row["epochs"] or not 12<row["epochs"]<=16 or row["best"]!=trial["best"]:
            return False
        best=remote_item(client,folder,trial["best"]["file"])
        if not best or drive.get(client,drive.API+"/"+best,fields="sha256Checksum").json().get("sha256Checksum")!=trial["best"]["sha256"]:
            return False
    receipt=RECEIPTS/"extension-receipt.json"
    tmp=receipt.with_suffix(".partial")
    tmp.write_text(json.dumps(final,ensure_ascii=False,indent=2))
    tmp.replace(receipt)
    return True


def supervise():
    RECEIPTS.mkdir(parents=True,exist_ok=True)
    with (RECEIPTS/"controller.lock").open("a+") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Full training job already has an executor.",flush=True)
            return
        ready=False
        formal_done=False
        failed_workers=Counter()
        transient=0
        while True:
            phase="extend" if formal_done else ("train" if ready else "prepare")
            try:
                # drive.session() takes a snapshot of the current access token. Each
                # poll obtains a fresh snapshot from the workstation's token cache.
                with drive.session() as client:
                    drive.check_account(client)
                    prepared_now = not ready and is_ready(client)
                    if not formal_done and (ready or prepared_now):
                        formal_done=completed(client)
                    finished=formal_done and extension_completed(client)
                if prepared_now:
                    release("prepare")
                    ready=True
                    phase="train"
                if formal_done:
                    phase="extend"
                if finished:
                    release("train")
                    report(phase=phase,state="complete",detail="Verified formal trials, controls, model exports and validation continuations in Drive")
                    return
                name=ensure_session(phase)
                try:
                    info=remote(name,phase,"status")
                except RuntimeError as exc:
                    if "No such file" in str(exc):
                        command(CLI+["dfs","mount","-s",name,"--force"],180)
                        info=remote(name,phase,"status")
                    else:
                        raise
                if not info.get("alive") and info.get("state")!="complete":
                    if info.get("state")=="failed":
                        detail=info.get("error_log",info.get("error","failed"))
                        key=(phase,detail.splitlines()[-1])
                        failed_workers[key]+=1
                        if failed_workers[key]>=3:
                            if phase=="prepare":
                                release("prepare")
                                report(phase=phase,state="failed",detail=detail)
                                return
                            # Keep the allocated GPU while retrying from the last checkpoint.
                            report(phase=phase,state="recovering",session=name,alive=False,
                                   detail=detail,attempt=failed_workers[key],host_pid=os.getpid())
                            time.sleep(min(300,30*failed_workers[key]))
                    info=remote(name,phase,"start")
                report(phase=phase,state=info.get("state"),session=name,alive=info.get("alive"),
                       progress=info.get("progress"),worker_pid=info.get("pid"),host_pid=os.getpid())
                transient=0
                time.sleep(90)
            except (OSError,RuntimeError,TimeoutError,subprocess.SubprocessError,ValueError) as err:
                transient+=1
                report(phase=phase,state="recovering",detail=f"{type(err).__name__}: {str(err)[-1100:]}",attempt=transient)
                time.sleep(min(300,20*transient))
            except Exception as err:
                transient+=1
                report(phase=phase,state="recovering",detail=f"{type(err).__name__}: {str(err)[-600:]}",attempt=transient)
                traceback.print_exc()
                time.sleep(min(300,20*transient))


if __name__=="__main__":
    supervise()
