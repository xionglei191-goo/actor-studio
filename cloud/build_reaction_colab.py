"""Package the paired features and the reproducible, project-account Colab notebook."""
import hashlib
import json
from pathlib import Path
import zipfile

from runtime.rig import ROOT

DATA = ROOT/".cache/reaction-prepared"
OUT = ROOT/"cloud"
SOURCES = ("assets/rig.json","runtime/rig.py","runtime/reaction_spec.py","runtime/reaction_model.py",
           "training/train_reactions.py","cloud/guard.py")


def build():
    rows = json.loads((DATA/"manifest.json").read_bytes())["records"]
    bundle = OUT/"reaction-training-input.zip"
    with zipfile.ZipFile(bundle.with_suffix(".tmp"),"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in SOURCES:
            z.write(ROOT/name,name)
        for name in ["manifest.json"]+[r["file"] for r in rows]:
            z.write(DATA/name,"features/"+name)
    bundle.with_suffix(".tmp").replace(bundle)
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    cells = []
    def cell(kind,source):
        row = dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
        if kind=="code":
            row.update(outputs=[],execution_count=None)
        cells.append(row)
    cell("markdown","# 双人录音反应模型容量对照\n在项目账号的 GPU 运行时执行。上传同目录的 reaction-training-input.zip。数据包包含配对特征、动作标签、识别文本和校验清单。两档模型使用相同演员隔离、随机窗、种子和训练步数。")
    cell("code",'''from pathlib import Path
from google.colab import files, drive
from hashlib import sha256
import os, subprocess, sys, zipfile
root = Path("/content/actor-reaction")
root.mkdir(exist_ok=True)
bundle = Path("/content/reaction-training-input.zip")
if not bundle.is_file():
    uploaded = files.upload()
    bundle = Path(next(n for n in uploaded if n.endswith(".zip")))
if sha256(bundle.read_bytes()).hexdigest() != "CHECKSUM":
    raise ValueError("训练包 SHA-256 与笔记本不匹配")
with zipfile.ZipFile(bundle) as z:
    z.extractall(root)
os.chdir(root)
sys.path.insert(0,str(root))
print("已校验并解包配对数据")'''.replace("CHECKSUM",sha))
    cell("code",'''from cloud import guard
import torch
http, owner = guard.credentials()
print(owner, torch.cuda.get_device_name(0))
balance_before, rate = guard.usage(http)
drive.mount("/content/drive")
out = Path("/content/drive/MyDrive/ActorStudio/reaction-comparison")
out.mkdir(parents=True,exist_ok=True)
meter = guard.Meter(http,out)
meter.start()
print("项目账号余额和当前小时消耗",balance_before,rate)''')
    cell("code",'''import json
subprocess.run([sys.executable,"-u","-m","training.train_reactions","--data","features",
                "--out",str(out),"--steps","500","--batch","16","--seed","731"],check=True)
balance_after,rate_after = guard.usage(http)
meter.tick()
meter.stop.set()
(out/"cloud-run.json").write_text(json.dumps(dict(account=owner,hardware=torch.cuda.get_device_name(0),
    balance_before=balance_before,balance_after=balance_after,rate=rate_after)),encoding="utf8")
print("已保存",out)
for size in ("small","large"):
    result=json.loads((out/(size+".json")).read_text())
    print(size,result["parameters"],result["test"]["mean"])''')
    cell("code",'''import hashlib, zipfile
package = Path('/content/reaction-colab-result.zip')
names = ['small.pt','large.pt','large-time-matched.pt','small.json','large.json','run.json','cloud-run.json']
with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
    for name in names:
        archive.write(out/name,name)
print(package.name,package.stat().st_size,hashlib.sha256(package.read_bytes()).hexdigest())
print((out/'cloud-run.json').read_text())''')
    cell("markdown","结果保存在当前项目账号的 MyDrive/ActorStudio/reaction-comparison。下载完成后释放本次运行时。")
    cell("code",'''from google.colab import runtime
runtime.unassign()''')
    nb = dict(nbformat=4,nbformat_minor=4,cells=cells,
              metadata=dict(accelerator="GPU",colab=dict(name="双人录音反应模型容量对照",gpuType="T4"),
                            kernelspec=dict(name="python3",display_name="Python 3")))
    (OUT/"reaction-comparison.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf8")
    print(bundle,sha,flush=True)


if __name__=="__main__":
    build()
