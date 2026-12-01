"""Start or inspect the isolated validation-only continuation on the same Colab GPU."""

import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

local = Path("/content/emotiontalk-full")
root = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129")
code = local / "code-extend"
script = code / "extend.py"
pidfile = local / "extend.pid"
log = local / "extend.log"


def status():
    pid = int(pidfile.read_text()) if pidfile.is_file() else 0
    try:
        alive = str(script).encode() in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        alive = False
    progressfile = root / "extensions/train-progress.json"
    progress = json.loads(progressfile.read_text()) if progressfile.is_file() else {}
    done = (root / "extensions/complete.json").is_file() and progress.get("state") == "complete"
    state = "complete" if done else ("working" if alive else ("failed" if pid else "absent"))
    info = {"pid": pid, "alive": alive, "state": state, "progress": progress}
    if state == "failed" and log.is_file():
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 1400))
            info["error_log"] = f.read().decode(errors="replace")
    return info


local.mkdir(parents=True, exist_ok=True)
with (local / "extend-launch.lock").open("a+") as guard:
    fcntl.flock(guard, fcntl.LOCK_EX)
    info = status()
    if os.environ["ET_FULL_ACTION"] == "start" and not info["alive"] and info["state"] != "complete":
        code.mkdir(exist_ok=True)
        body = base64.b64decode(os.environ["ET_EXT_SOURCE"], validate=True)
        if hashlib.sha256(body).hexdigest() != os.environ["ET_EXT_SHA"]:
            raise ValueError("Extension source checksum mismatch")
        script.write_bytes(body)
        for name in ("bootstrap.py", "trainer.py"):
            shutil.copyfile(root / name, code / name)
        env = dict(os.environ, PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        with log.open("a") as out:
            worker = subprocess.Popen([sys.executable, "-u", str(script)], env=env, stdout=out,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        pidfile.write_text(str(worker.pid))
        time.sleep(.25)
        info = status()
print("ET_FULL_RESULT=" + json.dumps(info, ensure_ascii=False))
