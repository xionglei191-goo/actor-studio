"""Export the best student and verify the shipped residual on CPU before handing it over."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def export(arm="real", seed=8173):
    base = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round8")
    bundle = json.loads((base/f"{arm}-process.json").read_bytes())["bundle"]
    root = Path("/content") / ("actor-affect-" + bundle[:16])
    sys.path.insert(0,str(root))
    for pkg in ("onnx", "onnxruntime"):
        if importlib.util.find_spec(pkg) is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from h3.affect_student import Student, CONFIG, LABELS, CHANNELS
    from runtime.rig import FACE
    output = base/"student"/f"{arm}-{seed}"
    checkpoint = torch.load(output/"best.pt",map_location="cpu",weights_only=True)
    net = Student().eval()
    net.load_state_dict(checkpoint["model"])
    class StreamingResidual(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, audio, emotion):
            return self.model(audio, emotion)[1][:, -1]
    infer = StreamingResidual(net).eval()
    torch.manual_seed(5291)
    torch.set_num_threads(2)
    audio = torch.randn(7, CONFIG["window"], 67)
    label = torch.arange(7)
    path = output/"facial-residual.onnx"
    tmp = path.with_suffix(".tmp.onnx")
    with torch.no_grad():
        torch.onnx.export(infer, (audio,label), str(tmp), input_names=["audio","emotion"], output_names=["residual"],
                          dynamic_axes={"audio":{0:"batch"},"emotion":{0:"batch"},"residual":{0:"batch"}},
                          opset_version=17, dynamo=False, external_data=False)
        onnx.checker.check_model(str(tmp))
        session = ort.InferenceSession(str(tmp),providers=["CPUExecutionProvider"])
        errors = []
        for n in (1,7,16):
            x, y = torch.randn(n,33,67), torch.arange(n)%7
            pred = session.run(None,{"audio":x.numpy(),"emotion":y.numpy()})[0]
            if pred.shape != (n,13) or np.max(np.abs(pred[y.numpy()==0])) > 1e-6:
                raise ValueError("Bad neutral residual or incorrect output dimensions")
            errors.append(float(np.max(np.abs(pred-infer(x,y).numpy()))))
        if max(errors)>1e-5:
            raise ValueError("CPU ONNX output does not match the PyTorch student")
        seq = torch.randn(1,64,67)
        y = torch.tensor([5])
        delta = net(seq,y)[1]
        rolling_error = float((delta[:,-1]-infer(seq[:,-33:],y)).abs().max())
        if rolling_error > 1e-5:
            raise ValueError("A 33-frame streaming window does not match the full-sequence endpoint")
    tmp.replace(path)
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    epochs = [json.loads((output/f"epoch-{i:02}.json").read_bytes()) for i in range(1,13)]
    if any(row["unique_real_clips"]!=11640 or row["steps"]!=364 for row in epochs):
        raise ValueError("Per-epoch training coverage incomplete")
    report = dict(arm=arm,seed=seed,epochs=12,total_steps=sum(row["steps"] for row in epochs),
                  unique_real_clips_per_epoch=11640,validation_clips=598,best_epoch=checkpoint["epoch"],
                  best_dev=checkpoint["scores"],parameters=sum(p.numel() for p in net.parameters()),
                  inference_initializers=sum(int(np.prod(w.dims)) for w in onnx.load(str(path)).graph.initializer),
                  onnx_sha256=sha(path),pytorch_sha256=sha(output/"best.pt"),onnx_bytes=path.stat().st_size,
                  onnx_max_abs_error=max(errors),rolling_window_error=rolling_error,neutral_delta_exact=True,
                  inputs={"audio":"float32 [batch, 33, 67] causal 30 Hz runtime.features.offline",
                          "emotion":"int64 [batch]; order below"},output="signed additive residual, 13 face channels, latest frame",
                  emotion=list(LABELS),channels=[FACE[i] for i in CHANNELS],bundle=bundle)
    report_path = output/"export.json"
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    dest = base/f"student-{arm}-{seed}.zip"
    scratch = dest.with_suffix(".partial")
    with zipfile.ZipFile(scratch,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in (path,output/"best.pt",report_path,output/"config.json",*sorted(output.glob("epoch-*.json"))):
            z.write(p,p.name)
    scratch.replace(dest)
    print("ROUND8_EXPORTED",json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    export(os.environ.get("R8_ARM","real"))
