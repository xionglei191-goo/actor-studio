"""Synchronize verified models and write the private experiment's half-hour and browser status."""

from datetime import datetime
import fcntl
import html
import json
from pathlib import Path
import shutil
import subprocess
import time

import health
from round3_watch import fetch, live_json, save


ROOT = health.HOME/"round6"
ARMS = ("trace-8173","mean-8173","trace-8174","mean-8174")
STAGE = "round6-trajectories"
SESSION = "et-round6-20261130"


def probe():
    args = ["bash","/mnt/f/colab/colab.sh","exec","-s",SESSION,"-f",str(Path(__file__).with_name("round6_status.py")),"--timeout","30"]
    res = subprocess.run(args,capture_output=True,text=True,timeout=48)
    for line in res.stdout.splitlines():
        if "R6STATUS={" in line:
            return json.loads(line.split("R6STATUS=",1)[1])
    raise RuntimeError("Colab 暂未返回进度")


def sync(fallback):
    with health.drive.session() as c:
        health.drive.check_account(c)
        top = health.contents(c,health.FOLDER)
        if STAGE not in top:
            return {}
        stage = health.contents(c,top[STAGE]["id"])
        remote = {}
        for name in ("target-support.json","plan.json","trained.json","candidate-export.json"):
            if name in stage and not (ROOT/name).is_file():
                fetch(c,stage[name],ROOT/name)
        if fallback:
            remote.update(queue=live_json(c,stage["queue.json"]) if "queue.json" in stage else {},
                          source="private_drive",gpu="NVIDIA L4 · Drive",time=time.time(),shards=301,
                          steps_by_arm={},completed=0,trained="trained.json" in stage)
        for key in ARMS:
            model = ROOT/"models"/(key+".onnx")
            saved = ROOT/key
            ready = (model.is_file() and (saved/"sadness-dev.json").is_file() and (saved/"export.json").is_file()
                     and (saved/"coverage.json").is_file() and (key!=ARMS[0] or (ROOT/"candidate.onnx").is_file()))
            if key not in stage or (not fallback and ready):
                continue
            items = health.contents(c,stage[key]["id"])
            if fallback:
                progress = live_json(c,items["train-progress.json"]) if "train-progress.json" in items else {}
                remote["steps_by_arm"][key] = 4368 if "coverage.json" in items else progress.get("step",0)
                remote["completed"] += int("export.json" in items)
                if key == remote["queue"].get("arm"):
                    remote["progress"] = progress
            if ready or not {"export.json","sadness-dev.json","coverage.json"} <= items.keys():
                continue
            for name in ("export.json","coverage.json","sadness-dev.json"):
                fetch(c,items[name],saved/name)
            receipt = json.loads((saved/"export.json").read_bytes())
            if key != f"{receipt['registered_arm']}-{receipt['seed']}":
                raise ValueError("Incorrect arm in Drive")
            exports = health.contents(c,items["export"]["id"])
            for ext in ("onnx","pt"):
                if exports["v10-dualpath-60hz."+ext]["sha256Checksum"] != receipt["export"][ext+"_sha256"]:
                    raise IOError("Incorrect exported model")
            fetch(c,exports["v10-dualpath-60hz.onnx"],model)
            if key == ARMS[0]:
                temp = ROOT/"candidate.partial"
                shutil.copyfile(model,temp)
                temp.replace(ROOT/"candidate.onnx")
        if fallback:
            remote["steps"] = sum(remote["steps_by_arm"].values())
        return remote


def page(state):
    rt = state.get("runtime",{})
    q = rt.get("queue",{})
    stages = {"verifying_trajectories":"核对全量轨迹","computing_actor_targets":"计算真人悲伤目标",
              "training":"全参数训练","exporting":"验证权重与开发集动作","trained":"四组训练完成"}
    rows = [("北京时间",state["shanghai"]),("阶段",stages.get(q.get("state"),"恢复并校验训练轨迹")),
            ("Colab",rt.get("gpu","正在读取")),("轨迹分片",f"{rt.get('shards',0)} / 301"),
            ("当前实验",q.get("arm") or "—"),("已导出模型",f"{rt.get('completed',0)} / 4"),
            ("优化步数",f"{rt.get('steps',0):,} / 17,472"),("独立回放",f"{state['movies']} / 168"),
            ("已记录盲评分",f"{state['ballots']} / 168")]
    if state.get("issue"):
        rows.append(("最近一次检查",state["issue"]))
    table = "".join("<tr><th>"+html.escape(k)+"</th><td>"+html.escape(str(v))+"</td></tr>" for k,v in rows)
    text = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="60">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><title>第六轮表情训练</title>'
            '<style>body{max-width:650px;margin:6vh auto;padding:0 24px;color:#163632;font:17px system-ui}h1{font-size:28px}'
            'table{border-collapse:collapse;width:100%}th,td{padding:10px 4px;text-align:left;border-bottom:1px solid #dce5e3}'
            'th{font-weight:500;color:#476260}a{color:#006c61}</style><h1>第六轮表情训练</h1><table>'+table+'</table>'
            '<p><a href="https://drive.google.com/file/d/1OCM46UGJ_XHY-Lzl8SnJNozUgmQeHObx/view">训练与盲评方案</a></p></html>')
    p = ROOT/"status-web/index.html"
    tmp = p.with_suffix(".partial")
    tmp.write_text(text,encoding="utf8")
    tmp.replace(p)


def main():
    guard = (ROOT/"watch.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger = ROOT/"half-hour-checks.jsonl"
    due = json.loads(ledger.read_bytes().splitlines()[-1])["time"]+1800 if ledger.is_file() and ledger.stat().st_size else 0
    while not (ROOT/"round-closed.json").is_file():
        now = time.time()
        state = dict(time=now,shanghai=datetime.fromtimestamp(now,health.SHANGHAI).isoformat(timespec="seconds"))
        cache = ROOT/"last-runtime.json"
        rt = json.loads(cache.read_bytes()) if cache.is_file() else {}
        try:
            if (ROOT/"runtime-released.json").is_file():
                rt["gpu"] = "NVIDIA L4 已释放"
            else:
                try:
                    rt = probe()
                except (OSError,RuntimeError,subprocess.TimeoutExpired,ValueError):
                    cloud = sync(True)
                    if not cloud:
                        raise RuntimeError("等候 Colab 或 Drive 返回新进度")
                    rt.update(cloud)
                else:
                    rt["source"] = "colab"
                    sync(False)
                save(cache,rt)
        except Exception as exc:
            state["issue"] = str(exc)[-180:]
        state["runtime"] = rt
        ext = ROOT/"external"
        state["movies"] = 7*len(list((ext/"organizer").glob("*/*/movies.json")))
        state["ballots"] = sum(len(json.loads(p.read_bytes())) for p in (ext/"ballots").glob("silent-part-*.json"))
        save(ROOT/"latest.json",state)
        page(state)
        if now >= due:
            with ledger.open("a",encoding="utf8") as stream:
                stream.write(json.dumps(state,ensure_ascii=False)+"\n")
            due = due+1800 if due and now-due<1800 else now+1800
        time.sleep(45)


if __name__ == "__main__":
    main()
