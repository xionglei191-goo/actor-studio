"""Verify the returned Colab archive and make its trained checkpoint selectable locally."""
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[1]
PACKAGE="e0718b58858a2805f61b9383cdc9676bbf34647e8e90961c27a73dfb0eda9df1"
ONNX="219a8c9e1afabd458f40a417aee04d35d1b924fccb66ca9d80e36cb4b828b76b"
with zipfile.ZipFile(ROOT/"evidence/Actor_Studio_T4_Result.zip") as z:
    with (ROOT/"evidence/Actor_Studio_T4_Result.zip").open("rb") as archive:
        assert hashlib.file_digest(archive,"sha256").hexdigest()==PACKAGE
    receipt=json.loads(z.read("cloud-result.json"));model=receipt["model"]
    raw=z.read(model["onnx"]);assert hashlib.sha256(raw).hexdigest()==ONNX==receipt["sha256"]
    options=ort.SessionOptions();options.intra_op_num_threads=1
    run=ort.InferenceSession(raw,options,providers=["CPUExecutionProvider"])
    motion,state=run.run(None,{"audio":np.zeros((1,8,67),"f"),"state":np.zeros((2,1,128),"f"),
                    "embedding":np.zeros((1,512),"f"),"style_noise":np.zeros((1,12),"f")})
    assert motion.shape==(1,8,303) and np.isfinite(motion).all() and state.shape==(2,1,128)
    folder=ROOT/"assets/models";name=model["name"]
    for ext in [".onnx",".pt"]:
        dest=folder/(name+ext);temp=dest.with_suffix(".incoming"+ext);temp.write_bytes(z.read(name+ext));temp.replace(dest)
    (folder/(name+".json")).write_text(json.dumps({**model,"scope":"cloud_pilot","training_device":receipt["gpu"]},indent=2))
    receipt.update(local_onnx_test={"frames":8,"channels":303},zip_sha256=PACKAGE,
        notebook="https://colab.research.google.com/drive/1X1J-KBV5Aa1p1mDMBY-OhZjbS5LEWm_w",
        account="leige.tkr@gmail.com",balance_before=2493.7128197319985,balance_after=2493.586177223909,
        hourly_rate_ccu=1.24,assignments_before=0,assignments_after=0,final_rate_ccu=0,
        ccu_used=2493.7128197319985-2493.586177223909)
    (ROOT/"evidence/colab-run.json").write_text(json.dumps(receipt,indent=2))
    print(name,receipt["gpu"],receipt["ccu_used"],ONNX)
