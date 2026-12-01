"""Read-only probe executed inside the fifth-round Colab notebook kernel."""


def r5status():
    import json
    from pathlib import Path
    import shutil
    import subprocess
    import time

    base = Path("/content/emotiontalk-full")
    local = base / "round5"
    stage = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round5-camera")
    def read(path):
        return json.loads(path.read_bytes()) if path.is_file() else {}
    queue = read(stage / "queue.json")
    arm = queue.get("arm")
    arms = ("camera-8173","identity-8173","camera-8174","identity-8174")
    by_arm = {key: (4368 if (stage / key / "coverage.json").exists() else
                    read(stage / key / "train-progress.json").get("step", 0)) for key in arms}
    pidfile = local / "round5_train.pid"
    pid = pidfile.read_text().strip() if pidfile.exists() else "0"
    cmd = Path("/proc") / pid / "cmdline"
    log = local / "round5_train.log"
    return dict(time=time.time(), queue=queue, progress=read(stage / str(arm) / "train-progress.json"),
                shards=len(list((base / "shards").glob("*.unpacked"))), restored=(local / "restored").exists(),
                worker=bool(cmd.exists() and cmd.read_bytes()), pid=pid, log=log.read_bytes()[-620:].decode(errors="replace") if log.exists() else "",
                disk_gib=round(shutil.disk_usage(base).free/2**30, 1), gpu=subprocess.check_output([
                    "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"], text=True).strip(),
                completed=sum((stage / k / "export.json").exists() for k in arms), steps=sum(by_arm.values()), steps_by_arm=by_arm,
                trained=(stage / "trained.json").is_file())


import json as r5json
print("R5STATUS=" + r5json.dumps(r5status()))
