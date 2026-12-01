"""Run this source inside the dedicated Colab T4 and return a trained checkpoint with its actual metrics."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    os.chdir(ROOT)
    if not torch.cuda.is_available():raise RuntimeError("This pilot needs the selected Colab GPU")
    props=torch.cuda.get_device_properties(0);print("GPU",props.name,props.total_memory,flush=True)
    # Precomputed frozen text vectors accompany every captured training and evaluation passage.
    for package in ("onnx","onnxruntime","onnxscript"):
        try:__import__(package)
        except ImportError:subprocess.run([sys.executable,"-m","pip","install","-q",package],check=True)
    started=time.time()
    process=subprocess.run([sys.executable,"-u","training/train.py","--variant","A","--seed","101","--steps","600",
                "--device","cuda","--threads","2","--out","artifacts"],text=True,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,timeout=1200)
    print(process.stdout[-3500:],flush=True);process.check_returncode()
    path=ROOT/"artifacts"
    metric=json.loads((path/"A-w128-s101.json").read_text())
    weights=path/metric["onnx"]
    report=dict(gpu=props.name,vram_bytes=props.total_memory,torch=torch.__version__,training_wall_s=time.time()-started,
                model=metric,sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),source="Google Colab runtime")
    (path/"cloud-result.json").write_text(json.dumps(report,indent=2))
    with zipfile.ZipFile("/content/Actor_Studio_T4_Result.zip","w",zipfile.ZIP_DEFLATED) as z:
        for file in path.iterdir():z.write(file,file.name)
    print("ACTOR_T4_COMPLETE",json.dumps(report),flush=True)


if __name__=="__main__":main()
