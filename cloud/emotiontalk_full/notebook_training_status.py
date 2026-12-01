"""Read-only Colab output for the training and paired animation experiments."""

from datetime import datetime
from html import escape
import json
from pathlib import Path
import socket
from zoneinfo import ZoneInfo

from google.colab import output
from IPython.display import HTML, JSON, Javascript, display


RUN = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129")
LOCAL = Path("/content/emotiontalk-full")
AV = Path("/content/emotiontalk-av-review")
NAMES = {"original":"原损失对照", "contrast":"情绪对比损失", "agreement":"按标签一致性加权", "velocity":"连续帧速度监督"}


def get(file):
    return json.loads(file.read_bytes()) if file.is_file() else {}


def training(stage, local, program, part):
    queue = get(stage / "queue.json")
    arm, seed = queue.get("arm"), queue.get("seed")
    if not arm or seed is None:
        return part + "正在载入数据。"
    progress = get(stage / arm / "train-progress.json")
    done = len(queue.get("completed", []))
    label = f"{part}{NAMES[arm]}，种子 {seed}。"
    if queue.get("state") == "paired_validation":
        return label + f"已跑完 4,368 步，正在用 598 段做配对验证。已完成 {done} 组。"
    current = "正在准备首批训练片段。"
    if progress.get("trial") == f"full-full-{seed}":
        current = f"第 {progress['epoch']}/12 轮，第 {progress['step']:,}/4,368 步。"
    pid = local.read_text().strip() if local.is_file() else ""
    cmd = Path("/proc") / pid / "cmdline"
    live = bool(pid and cmd.is_file() and program.encode() in cmd.read_bytes())
    return label + current + f"已完成 {done} 组。" + (f"本机训练进程 {pid} 正在运行。" if live else "正在复查训练进程。")


def read_progress():
    r2, r3 = RUN / "round2-contrast", RUN / "round3-supervised"
    if (r3 / "result.json").is_file():
        winner = get(r3 / "result.json").get("selected")
        label = f"入围方案为{NAMES[winner]}，已导出评测权重。" if winner else "两项实验均未达到入围标准。"
        return "第三轮训练和配对验证已完成。" + label, False
    if (r2 / "batch-complete.json").is_file():
        return training(r3, LOCAL/"round3/worker.pid", "round3_supervised.py", "第三轮 · "), True
    if (r2 / "evaluation.json").is_file():
        ws = get(RUN / "v10-workstation-review-progress.json")
        clips = ws.get("published", 0) + ws.get("candidate", 0)
        response = f"第二轮训练和自动验证已完成。两版动画已渲染并核验 {clips}/168 段，静音已评 {ws.get('silent',0)}/168 段。"
        audio = get(r2 / "audio-review/progress.json")
        if audio.get("state") == "calibration":
            response += f"带声工具已评 {len(list((AV/'calibration-votes').glob('C[0-9][0-9][0-9].json')))}/12 段校验片。"
        elif audio.get("state") == "scoring_animations":
            response += f"带声已评 {len(list((AV/'animation-votes').glob('A[0-9][0-9][0-9].json')))}/168 段。"
        elif audio.get("state") == "complete":
            response += "带声 168 票已写入私人 Drive。"
        return response, True
    if (r2 / "trained.json").is_file():
        return "第二轮四组训练均已完成。正在核对情绪条件和真实连续帧速度。", True
    return training(r2, LOCAL/"round2/train.pid", "round2_contrast.py", "第二轮 · "), True


def payload():
    try:
        line, active = read_progress()
    except (OSError, ValueError, KeyError):
        line, active = "正在读取下一份实验记录。", True
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%H:%M:%S")
    return {"line": f"{now} 北京时间　{line}", "active": active}


output.register_callback("v10.current_training_progress", lambda: JSON(payload()))
print("训练主机 " + socket.gethostname())
display(HTML('<div id="v10-round2-status" role="status">' + escape(payload()["line"]) + '</div>'))
display(Javascript("""
(async function () {
  const label = document.getElementById('v10-round2-status');
  let last = label.textContent;
  async function refresh() {
    if (!label.isConnected) return;
    try {
      const reply = await google.colab.kernel.invokeFunction('v10.current_training_progress', [], {});
      let row = reply.data['application/json'];
      if (typeof row === 'string') row = JSON.parse(row);
      if (!row || typeof row.line !== 'string') throw new Error('No progress');
      last = row.line;
      label.textContent = last;
      if (!row.active) return;
    } catch {
      label.textContent = last + '　连接恢复后会继续刷新。';
    }
    window.setTimeout(refresh, 45000);
  }
  await refresh();
})();
"""))
