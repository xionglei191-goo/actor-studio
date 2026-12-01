"""Read sixth-round Colab state without interrupting the detached training process."""

import json
from pathlib import Path
import subprocess
import time


def status():
    base = Path("/content/emotiontalk-full")
    local = base/"round6"
    stage = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round6-trajectories")
    def read(path):
        return json.loads(path.read_bytes()) if path.is_file() else {}
    def tail(path):
        return path.read_bytes()[-640:].decode(errors="replace") if path.is_file() else ""
    queue = read(stage/"queue.json")
    arms = ("trace-8173","mean-8173","trace-8174","mean-8174")
    by_arm = {key:(4368 if (stage/key/"coverage.json").is_file() else read(stage/key/"train-progress.json").get("step",0))
              for key in arms}
    pf = local/"round6_train.pid"
    pid = pf.read_text().strip() if pf.is_file() else "0"
    cmd = Path("/proc")/pid/"cmdline"
    return dict(time=time.time(),queue=queue,progress=read(stage/str(queue.get("arm"))/"train-progress.json"),
                restored=(local/"restored").is_file(),shards=len(list((base/"shards").glob("*.unpacked"))),
                worker=bool(cmd.is_file() and cmd.read_bytes()),log=tail(local/"round6_train.log"),
                restore_log=tail(local/"restore.log"),steps_by_arm=by_arm,steps=sum(by_arm.values()),
                completed=sum((stage/key/"export.json").is_file() for key in arms),trained=(stage/"trained.json").is_file(),
                gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,utilization.gpu,memory.used","--format=csv,noheader"],text=True).strip())


print("R6STATUS="+json.dumps(status()))
