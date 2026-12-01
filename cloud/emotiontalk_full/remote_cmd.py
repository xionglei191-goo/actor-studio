"""Small Jupyter command used by the host to inspect or launch the detached Colab worker."""

import json
import os
from pathlib import Path
import subprocess
import sys

phase = os.environ["ET_FULL_PHASE"]
action = os.environ.get("ET_FULL_ACTION", "status")
if phase not in {"prepare", "train", "control"} or action not in {"start", "status"}:
    raise ValueError("Unknown full training command")
home = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129")
result = subprocess.run([sys.executable, str(home/"launcher.py"), action, phase],
                        capture_output=True, text=True, timeout=90)
if result.returncode:
    raise RuntimeError(result.stderr[-1200:])
info = json.loads(result.stdout.strip().splitlines()[-1])
if info.get("state") == "failed":
    path = Path("/content/emotiontalk-full") / (phase + ".log")
    if path.is_file():
        with path.open("rb") as source:
            source.seek(max(0, path.stat().st_size-2200))
            info["error_log"] = source.read().decode(errors="replace")[-1500:]
print("ET_FULL_RESULT=" + json.dumps(info,ensure_ascii=False))
