"""Monitor the fifth-round L4, keep half-hour receipts, and retrieve its selected models."""

from datetime import datetime
import fcntl
import html
import json
from pathlib import Path
import subprocess
import time

import health
from round3_watch import fetch, live_json, save


ROOT = health.HOME / "round5"
SESSION = "et-round5-20261130"
ARMS = ("camera-8173", "identity-8173", "camera-8174", "identity-8174")


def probe():
    result = subprocess.run(["bash", "/mnt/f/colab/colab.sh", "exec", "-s", SESSION, "-f",
                           str(Path(__file__).with_name("round5_status.py")), "--timeout", "40"],
                           capture_output=True, text=True, timeout=55)
    for line in result.stdout.splitlines():
        if "R5STATUS={" in line:
            return json.loads(line.split("R5STATUS=", 1)[1])
    raise RuntimeError("Runtime did not return a fifth-round probe")


def synchronize(fallback=None):
    with health.drive.session() as c:
        health.drive.check_account(c)
        project = health.contents(c, health.FOLDER)
        if "round5-camera" not in project:
            return {}
        folder = project["round5-camera"]["id"]
        items = health.contents(c, folder)
        if fallback is not None and "queue.json" in items:
            queue = live_json(c, items["queue.json"])
            steps, active, completed = {}, {}, 0
            for arm in ARMS:
                group = health.contents(c, items[arm]["id"]) if arm in items else {}
                progress = live_json(c, group["train-progress.json"]) if "train-progress.json" in group else {}
                steps[arm] = 4368 if "coverage.json" in group else progress.get("step", 0)
                if arm == queue.get("arm"):
                    active = progress
                completed += int("export.json" in group)
            fallback.update(queue=queue, progress=active, steps=sum(steps.values()), steps_by_arm=steps,
                            completed=completed, trained="trained.json" in items, worker=None,
                            gpu=queue.get("gpu","L4") + " · Drive 进度", source="private_drive")
        for name in ("plan.json", "candidate-export.json", "trained.json"):
            if name in items and not (ROOT / name).exists():
                fetch(c, items[name], ROOT / name)
        links = {"folder": folder}
        for arm in ARMS:
            local = ROOT / "models" / (arm + ".onnx")
            stamp = ROOT / arm / "export.json"
            coverage = ROOT / arm / "coverage.json"
            if arm not in items or (local.exists() and stamp.exists() and coverage.exists()
                                    and (arm != ARMS[0] or (ROOT / "candidate.onnx").exists())):
                continue
            group = health.contents(c, items[arm]["id"])
            if "export.json" not in group:
                continue
            fetch(c, group["export.json"], stamp)
            receipt = json.loads(stamp.read_bytes())
            if arm != f"{receipt['registered_arm']}-{receipt['seed']}":
                raise ValueError("Mismatched experiment arm")
            exports = health.contents(c, group["export"]["id"])
            for ext in ("pt", "onnx"):
                if exports["v10-dualpath-60hz." + ext]["sha256Checksum"] != receipt["export"][ext + "_sha256"]:
                    raise IOError("Drive export differs from signed receipt")
            item = exports["v10-dualpath-60hz.onnx"]
            fetch(c, item, local)
            fetch(c, group["coverage.json"], coverage)
            if arm == ARMS[0]:
                import shutil
                tmp = ROOT / "candidate.partial"
                shutil.copyfile(local, tmp)
                tmp.replace(ROOT / "candidate.onnx")
        return links


def public_status(state):
    rt = state.get("runtime", {})
    progress = rt.get("progress", {})
    trials = rt.get("completed", 0)
    steps = rt.get("steps", trials * 4368 + (progress.get("step", 0) if trials < 4 else 0))
    phase = rt.get("queue", {}).get("state", "restoring")
    title = {"restoring":"校验训练轨迹", "verifying_trajectories":"核对训练集", "computing_actor_targets":"计算演员表情对比",
             "awaiting_driver_response":"等待驱动标定", "training":"全参数训练", "exporting":"验证选中权重", "trained":"训练结束"}.get(phase, phase)
    rows = [("北京时间", state["shanghai"]), ("当前阶段", title), ("Colab", rt.get("gpu", "读取中")),
            ("轨迹分片", f"{rt.get('shards',0)} / 301"), ("驱动标定回放", f"{state['perturbation_runs']} / 126"),
            ("当前实验", rt.get("queue",{}).get("arm") or "—"), ("已完成模型", f"{trials} / 4"),
            ("更新步数", f"{min(17472,steps):,} / 17,472"), ("当前 epoch", str(progress.get("epoch", "—"))),
            ("独立回放", f"{state['movies']} / 168"), ("锁定评分", f"{state['ballots']} / 168")]
    if state.get("issue"):
        rows.append(("最近一次检查", state["issue"]))
    body = "".join("<tr><th>"+html.escape(k)+"</th><td>"+html.escape(str(v))+"</td></tr>" for k,v in rows)
    page = ROOT / "status-web/index.html"
    page.parent.mkdir(exist_ok=True)
    tmp = page.with_suffix(".partial")
    tmp.write_text('<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="60"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第五轮训练</title><style>body{max-width:640px;margin:7vh auto;padding:0 20px;color:#172d34;font:17px system-ui}h1{font-size:28px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px;border-bottom:1px solid #ddd}th{font-weight:500;color:#43616b}</style><h1>第五轮表情训练</h1><table>'+body+'</table></html>', encoding="utf8")
    tmp.replace(page)


def main():
    guard = (ROOT / "watch.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ledger = ROOT / "half-hour-checks.jsonl"
    previous = json.loads(ledger.read_text().splitlines()[-1])["time"] if ledger.exists() and ledger.stat().st_size else 0
    due = previous + 1800 if previous else 0
    while not (ROOT / "round-closed.json").exists():
        now = time.time()
        state = dict(time=now, shanghai=datetime.fromtimestamp(now, health.SHANGHAI).isoformat(timespec="seconds"))
        cache = ROOT / "last-runtime.json"
        try:
            if (ROOT / "runtime-released.json").exists():
                state["runtime"] = json.loads(cache.read_bytes())
                state["runtime"]["gpu"] = "L4 已释放"
            else:
                try:
                    state["runtime"] = probe()
                    state["runtime"]["source"] = "colab"
                    save(cache, state["runtime"])
                except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError):
                    state["runtime"] = json.loads(cache.read_bytes()) if cache.exists() else {}
                    state["drive"] = synchronize(state["runtime"])
                    if state["runtime"].get("source") != "private_drive":
                        raise RuntimeError("Neither Colab nor Drive has provided current progress")
                else:
                    state["drive"] = synchronize()
        except Exception as exc:
            state["issue"] = f"{type(exc).__name__}: {str(exc)[-180:]}"
            if "runtime" not in state and cache.exists():
                state["runtime"] = json.loads(cache.read_bytes())
        root = ROOT / "external"
        state["movies"] = 7 * len(list((root / "organizer").glob("*/*/movies.json")))
        state["ballots"] = sum(len(json.loads(p.read_bytes())) for p in (root / "ballots").glob("silent-part-*.json"))
        state["perturbation_runs"] = len(list((ROOT / "driver-calibration/runs").glob("*.json")))
        save(ROOT / "latest.json", state)
        public_status(state)
        if now >= due:
            with ledger.open("a",encoding="utf8") as stream:
                stream.write(json.dumps(state, ensure_ascii=False)+"\n")
            due = due + 1800 if due and now - due < 1800 else now + 1800
        time.sleep(60)


if __name__ == "__main__":
    main()
