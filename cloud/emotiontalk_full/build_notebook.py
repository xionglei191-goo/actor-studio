"""Build the Colab entry point for the already submitted full-corpus experiment."""

from pathlib import Path
from textwrap import dedent

import nbformat as nb


def build():
    output=Path(__file__).resolve().parents[1]/"EmotionTalk_V10_Full.ipynb"
    book=nb.v4.new_notebook()
    book.metadata.update(kernelspec={"name":"python3","language":"python","display_name":"Python 3"},
                         language_info={"name":"python"},colab={"name":output.name,"provenance":[]})
    def append(kind, key, text):
        factory=nb.v4.new_code_cell if kind=="code" else nb.v4.new_markdown_cell
        cell=factory(dedent(text).strip())
        cell.id=key
        cell.metadata["id"]=key
        book.cells.append(cell)
    append("md","intro","""
        # EmotionTalk 七类全量训练

        使用官方训练集全部 15,413 段候选视频。Colab 逐段提取真人轨迹并记录剔除原因，每轮遍历全部合格训练片段。三组模型分别微调表情输出、最后一个 Transformer 块与表情输出、全部 V10 参数，每组使用三个随机种子。

        作业已通过 Colab 提交。默认运行本笔记本可查看私人 Drive 中的进度，最后一个单元可以随时重新运行。数据准备和正式训练分别使用 CPU 和 GPU 实例，分片和训练断点保存在同一项目目录。[实验文件](https://drive.google.com/drive/folders/1dfL6_U8m85nUTnSYDxshEbVU7rwPqnmO) · [官方数据](https://huggingface.co/datasets/BAAI/Emotiontalk)
    """)
    append("code","setup","""
        #@title 连接项目并核对训练清单
        import csv, hashlib, json, os, subprocess, sys, time
        from collections import Counter
        from pathlib import Path
        from google.colab import drive

        mount = Path("/content/drive")
        if not (mount / "MyDrive").is_dir():
            drive.mount(str(mount))
        run = mount / "MyDrive/ActorStudio-EmotionTalk/full-20261129"
        manifest = run / "emotiontalk-full-manifest.csv"
        assert hashlib.sha256(manifest.read_bytes()).hexdigest() == "c690a520b2bad32399497e87a9dc842f5f0b20736b8577350026af2522e6d5ce"
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            assignments = list(csv.DictReader(stream))
        roles = Counter(row["role"] for row in assignments)
        assert len({row["id"] for row in assignments}) == len(assignments) == 19250
        assert (roles["train_full"], roles["dev_select"], roles["test_primary"]) == (15413, 926, 1861)
        def receipt(name):
            path = run / name
            return json.loads(path.read_text()) if path.is_file() else {}
        print(f"原始片段 {len(assignments):,}，训练候选 {roles['train_full']:,}，选模验证 {roles['dev_select']:,}，主测试 {roles['test_primary']:,}")
    """)
    append("code","resume","""
        #@title 已提交作业或恢复当前实例
        ACTION = "查看已提交作业" #@param ["查看已提交作业", "恢复当前阶段"]
        if ACTION == "恢复当前阶段":
            import torch
            phase = "train" if (run / "prepared.json").is_file() else "prepare"
            progress = receipt("train-progress.json" if phase == "train" else "prepare-progress.json")
            own_path = Path("/content/emotiontalk-full") / (phase + "-worker.json")
            if receipt("training-complete.json"):
                print("正式实验已完成。")
            elif not own_path.is_file() and progress.get("updated", 0) > time.time() - 1800:
                print("另一实例正在运行该阶段，请在下方查看其进度。")
            elif phase == "train" and not torch.cuda.is_available():
                print("正式训练阶段需要 GPU。已提交的队列会分配运行实例。")
            else:
                subprocess.run([sys.executable, str(run / "launcher.py"), "start", phase], check=True)
        else:
            print("已选择查看进度。")
    """)
    append("code","progress","""
        #@title 刷新数据、训练和候选模型进度
        prep = receipt("prepare-progress.json")
        if prep:
            print(f"轨迹提取已保存 {prep.get('processed',0):,}/{prep['total']:,} 段，当前分片已处理 {prep.get('in_current_shard',0)} 段。")
            print(f"已校验分片 {prep.get('committed_shards',0)} 个，分片内初筛通过 {prep.get('valid_before_dedup',0):,} 段。")
        control = receipt("controls/steps-pilot-8173/complete.json")
        if control:
            print("旧样本步数对照（验证误差）", [(s, round(v,4)) for s,v in control["dev"] if s >= 160])
        gradient = receipt("full-gradient-check.json")
        if gradient:
            print("全量训练入口的真实梯度核查", {k:v["trainable"] for k,v in gradient["arms"].items()})
        training = receipt("train-progress.json")
        if training:
            print("正式训练", training)
        elif prep:
            print("正式训练已排队，将在全部轨迹分片通过校验后开始。")
        final = receipt("training-complete.json")
        if final:
            print("完成的全量训练次数", len(final["full_trials"]))
            print("选定模型", final["selection"]["selected"]["folder"])
            print("候选文件", str(run / "training/candidate"))
    """)
    nb.validate(book)
    nb.write(book,output)
    print(output)


if __name__=="__main__":
    build()
