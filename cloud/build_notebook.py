"""Build a private, standalone CPU-prep/GPU-training Colab notebook with importable sources."""
import ast
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def build(destination=None):
    bundle=io.BytesIO()
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
        for pattern in ["runtime/features.py","runtime/rig.py","runtime/semantics.py","runtime/student.py",
                        "training/prepare.py","training/train.py","training/align_text.py","training/fetch*.py",
                        "training/requirements.txt","assets/rig.json","cloud/guard.py"]:
            for f in sorted(ROOT.glob(pattern)):z.write(f,f.relative_to(ROOT).as_posix())
    data=bundle.getvalue();sha=hashlib.sha256(data).hexdigest()
    cells=[]
    def add(kind,id,body):
        src=textwrap.dedent(body).strip()+"\n"
        cell=dict(cell_type=kind,id=id,metadata={},source=src.splitlines(keepends=True))
        if kind=="code":cell.update(execution_count=None,outputs=[]);ast.parse(src)
        cells.append(cell)
    add("markdown","title","""
        # 声形 · 语音与表情训练
        使用指定私人帐号的独立运行时。先以 CPU 运行环境和真人数据单元，数据保存在该帐号的云端硬盘。换到 GPU 后重新执行环境单元与计量单元，再选训练版本。A 学习真人动捕，B 加入 H3 生成的表演，C 同时学习 H3 的内部特征。H3 试验包在支持的地区单独导入。
    """)
    payload=base64.b64encode(data).decode()
    add("code","setup",f'''
        from pathlib import Path
        import os, sys, base64, hashlib, io, zipfile, subprocess, shutil, json
        root = Path('/content/actor-studio')
        root.mkdir(exist_ok=True)
        package = base64.b64decode("{payload}")
        assert hashlib.sha256(package).hexdigest() == "{sha}"
        with zipfile.ZipFile(io.BytesIO(package)) as z:
            z.extractall(root)
        os.chdir(root)
        sys.path.insert(0, str(root))
        from cloud.guard import ACCOUNT, Meter, credentials, region, h3_allowed
        session, account = credentials()
        from google.colab import drive
        drive.mount('/content/drive')
        storage = Path('/content/drive/MyDrive/colab/actor-studio')
        storage.mkdir(exist_ok=True, parents=True)
        zone = region()
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        print(account, gpu or 'CPU', zone, '可用磁盘 GB', round(shutil.disk_usage(root).free/1e9,1))
        if gpu:
            if 'meter' not in globals() or meter.stop.is_set():
                meter = Meter(session, storage)
                meter.start()
            print('帐户实时费率上界',meter.row['rate'],'CCU/h')
        subprocess.run([sys.executable,'-m','pip','install','-q','-r','training/requirements.txt'],check=True)
        (root/'evidence').mkdir(exist_ok=True)
        cache=root/'.cache'
        cache.mkdir(exist_ok=True)
        for name in ['captures','prepared','text-vectors','bge-small-zh']:
            (storage/name).mkdir(exist_ok=True)
            if not (cache/name).exists():
                (cache/name).symlink_to(storage/name,target_is_directory=True)
    ''')
    add("code","prepare","""
        #@title 真人语音、逐词文本与动捕
        if not (cache/'prepared/manifest.json').is_file():
            subprocess.run([sys.executable,'training/fetch_models.py','--with-captures'],check=True)
            subprocess.run([sys.executable,'training/fetch_captures.py'],check=True)
            subprocess.run([sys.executable,'training/prepare.py'],check=True)
        print(json.loads((cache/'prepared/manifest.json').read_text())['seconds'])
    """)
    add("code","train","""
        #@title 训练并导出 ONNX
        variant = "A" #@param ["A","B","C"]
        width = 128 #@param [128,256] {type:"raw"}
        steps = 600 #@param {type:"integer"}
        seed = 23 #@param {type:"integer"}
        if variant in ('B','C'):
            if not h3_allowed(zone):
                raise ValueError('当前运行时地区未核实为 H3 适用地区，请在本机运行 B/C。')
            from google.colab import files
            offered = files.upload()
            expected=SOURCE_PILOT_SHA
            contents=next(v for v in offered.values() if hashlib.sha256(v).hexdigest()==expected)
            with zipfile.ZipFile(io.BytesIO(contents)) as z:
                z.extractall(cache)
        if gpu:
            meter.tick()
        dest=storage/'models'
        subprocess.run([sys.executable,'-u','training/train.py','--variant',variant,'--steps',str(steps),
                        '--seed',str(seed),'--width',str(width),'--device','cuda' if gpu else 'cpu',
                        '--out',str(dest)],check=True)
        print((dest/f'{variant}-w{width}-s{seed}.json').read_text())
    """)
    add("code","release","""
        #@title 核验本次输出并释放当前专用运行时
        from google.colab import runtime
        try:
            if 'storage' in globals():
                for model in sorted((storage/'models').glob('*.onnx')):
                    print(model.name, model.stat().st_size, hashlib.sha256(model.read_bytes()).hexdigest())
            if 'meter' in globals():
                meter.stop.set()
                print('训练阶段累计 CCU 上界',meter.tick())
        finally:
            runtime.unassign()
    """)
    folder=ROOT/"cloud";path=folder/"H3-pilot-private.zip"
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
        records=ROOT/".cache/h3-prepared/manifest.json"
        for r in json.loads(records.read_text(encoding="utf8"))["recordings"]:
            f=records.parent/r["file"];z.write(f,"h3-prepared/"+f.name)
        z.write(records,"h3-prepared/manifest.json")
    pilot=hashlib.sha256(path.read_bytes()).hexdigest()
    cells[1]["source"].append("SOURCE_PILOT_SHA = "+repr(pilot)+"\n")
    if (ROOT/"evidence/colab-run.json").exists():
        receipt=json.loads((ROOT/"evidence/colab-run.json").read_text())
        input_report=json.loads((ROOT/"evidence/cloud-input.json").read_text())
        add("code","t4-pilot",f"""
            # 可选：T4 真人动捕试训。将 Actor_Studio_Real_Pilot.zip 上传到本运行时的文件侧栏。
            from pathlib import Path
            import hashlib, io, zipfile, subprocess, sys
            from google.colab import auth, files
            source = Path('/content/Actor_Studio_Real_Pilot.zip')
            if source.is_file():
                import google.auth
                from googleapiclient.discovery import build
                auth.authenticate_user()
                credentials, _ = google.auth.default()
                owner = build('drive','v3',credentials=credentials,cache_discovery=False).about().get(fields='user(emailAddress)').execute()
                if owner['user']['emailAddress'].casefold() != 'leige.tkr@gmail.com':
                    raise RuntimeError('本试训使用 leige.tkr@gmail.com，请切换至指定帐号。')
                payload = source.read_bytes()
                assert hashlib.sha256(payload).hexdigest() == '{input_report["sha256"]}'
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    archive.extractall('/content/actor-real')
                subprocess.run([sys.executable, '-u', '/content/actor-real/cloud/run_pilot.py'], check=True)
                files.download('/content/Actor_Studio_T4_Result.zip')
            else:
                print('完整训练从环境单元开始。单独复现实测时，可上传 836 个动作窗口的试训包。')
        """)
        add("code","t4-receipt","""
            from pathlib import Path
            import hashlib,json
            report_path=Path('/content/actor-real/artifacts/cloud-result.json')
            if report_path.exists():
                r=json.loads(report_path.read_text())
                print('云端训练实测',r['gpu'],r['model']['steps'],'步',round(r['training_wall_s'],2),'秒')
                print('保留集',r['model']['metrics']['test'])
                print('ONNX SHA-256',r['sha256'])
                print('ZIP SHA-256',hashlib.sha256(Path('/content/Actor_Studio_T4_Result.zip').read_bytes()).hexdigest())
        """)
        cells[-1]["outputs"]=[{"output_type":"stream","name":"stdout","text":[
            f"云端训练实测 {receipt['gpu']} {receipt['model']['steps']} 步 {receipt['training_wall_s']:.2f} 秒\n",
            "保留集 "+str(receipt["model"]["metrics"]["test"])+"\n","ONNX SHA-256 "+receipt["sha256"]+"\n",
            "ZIP SHA-256 "+receipt["zip_sha256"]+"\n"]}]
        cells[-1]["execution_count"]=3
        cells[1:]=cells[-2:]+cells[1:-2]
    notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3"},
                  "language_info":{"name":"python"},"colab":{"name":"声形数字人训练.ipynb"}})
    target=folder/"Actor_Studio_Training.ipynb"
    target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding="utf8")
    if destination:
        from shutil import copy2
        destination.mkdir(exist_ok=True,parents=True);copy2(target,destination/target.name)
    print(target, "source",sha,"pilot",pilot)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--colab-workspace",type=Path);build(p.parse_args().colab_workspace)
