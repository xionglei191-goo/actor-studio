"""Read a bounded health snapshot from the already connected teacher-validation VM."""

import json
from pathlib import Path
import shutil
import subprocess
import time


store = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/wheel72")
local = Path("/content/h3-affect-runtime")
progress = store/"progress.json"
result = dict(checked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
              progress=json.loads(progress.read_bytes()) if progress.is_file() else {},
              movies=sum(1 for p in (store/"teacher").glob("*/take.json")),
              tracks=sum(1 for p in (store/"trajectories").glob("*.npz")),
              weights=sum(1 for p in (local/"weights").rglob("*.safetensors")),
              partial_gib=round(sum(p.stat().st_size for p in (local/"weights").rglob("*.partial"))/2**30,2),
              free_gib=round(shutil.disk_usage("/content").free/2**30,1),
              gpu=subprocess.run(["nvidia-smi","--query-gpu=name,utilization.gpu,memory.used,memory.total",
                                  "--format=csv,noheader"],capture_output=True,text=True).stdout.strip())
for key,path in (("work",store/"worker.log"),("comfy",local/"comfy.log")):
    if path.is_file():
        with path.open("rb") as f:
            f.seek(max(0,path.stat().st_size-500))
            result[key+"_tail"]=f.read().decode(errors="replace")[-400:]
if (store/"teacher-ready.json").is_file():
    result["archive"]=json.loads((store/"teacher-ready.json").read_bytes())
print("WHEEL72_STATUS "+json.dumps(result,ensure_ascii=False))
