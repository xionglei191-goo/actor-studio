"""Display persisted fourth-round progress on this workstation's loopback interface."""

import argparse
from functools import lru_cache
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path


NAMES = {"cue": "愤怒、悲伤与中性", "timing": "动作时序", "context-control": "已有惊讶短窗口", "context-new": "新增惊讶短片"}
BUDGET = dict(zip(NAMES, (4368, 4368, 4452, 4452)))
STATES = {"checking_restored_data": "校验数据", "computing_training_targets": "建立训练目标", "training": "训练中",
          "exporting_blind_candidate": "导出盲评模型", "checking_short_features": "核对短片轨迹", "trained": "训练完成"}


@lru_cache(maxsize=32)
def frame_total(job, modified):
    return len(json.loads(job.read_bytes())["settings"]["images"])


def active_camera(root):
    organizer = root / "external/organizer"
    for name in ("published", "candidate"):
        for job in (organizer / name).glob("*/camera-job.json"):
            if (job.parent / "movies.json").is_file():
                continue
            folders = list(job.parent.glob("frames-*"))
            if folders:
                folder = max(folders, key=lambda p: p.stat().st_mtime)
                frames = sum(1 for _ in folder.glob("*.png"))
                total = frame_total(job, job.stat().st_mtime_ns)
                edition = "发布版" if name == "published" else "候选版"
                return f"<p>{edition}当前录音已拍摄 {frames:,} / {total:,} 帧。</p>"
    return ""


def page(root):
    data = json.loads((root / "latest.json").read_bytes())
    r = data.get("runtime", {})
    q, p = r.get("queue", {}), r.get("progress", {})
    current = q.get("arm")
    done = set(r.get("covered_arms", q.get("committed_before", [])))
    if r.get("finished", {}).get("trained.json"):
        done = set(NAMES)
    progress = {a: BUDGET[a] if a in done else (p.get("step", 0) if a == current else 0) for a in NAMES}
    total = sum(progress.values())
    rows = "".join(f"<tr><th>{name}</th><td>{progress[a]:,} / {BUDGET[a]:,}</td><td>{'完成' if a in done else '进行中' if a == current else '待运行'}</td></tr>"
                   for a, name in NAMES.items())
    external = root / "external"
    movies = {k: 7 * sum(1 for _ in (external / "organizer" / k).glob("*/movies.json")) for k in ("published", "candidate")}
    ballots = sum(len(json.loads(file.read_bytes())) for file in (external / "ballots").glob("silent-part-*.json"))
    issue = "运行状态读取暂时中断。" if "probe_error" in data else ""
    end = root / "runtime-released.json"
    phase = STATES.get(q.get("state"), "正在读取主机状态")
    if end.is_file():
        phase = "云端训练与验证已完成，L4 已释放"
        if (external / "ballots/camera-controls.json").is_file() and (external / "ballots/summary.json").is_file():
            phase = "训练、验证与盲评已完成，L4 已释放"
    checked = escape(data.get("shanghai", "").replace("T", " ").replace("+08:00", ""))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="45"><title>第四轮全量训练进度</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f5f7f5;color:#182e29;font:16px/1.6 Inter,"Microsoft YaHei",sans-serif}}
main{{max-width:760px;margin:6vh auto;padding:0 24px}}h1{{font-size:clamp(26px,5vw,38px);margin:0}}h2{{font-size:17px;margin:28px 0 6px}}
p{{margin:5px 0}}small{{color:#52645e}}strong{{font-size:36px;font-variant-numeric:tabular-nums}}progress{{width:100%;accent-color:#087765}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:9px 0;border-bottom:1px solid #c8d1cb}}th{{font-weight:500}}
a{{color:#056154}}</style><main><h1>第四轮全量训练</h1><p>{phase}　{escape(issue)}</p>
<h2>已完成优化步数</h2><strong>{total:,}</strong> / 17,640<progress max="17640" value="{total}"></progress>
<table><thead><tr><th>实验</th><th>步数</th><th>状态</th></tr></thead><tbody>{rows}</tbody></table>
<h2>短片轨迹与原生回放</h2><p>新增真人短片已校验 {r.get('short', {}).get('restored', 0)} / 227 段。</p>
<p>发布版动画 {movies['published']} / 84，候选动画 {movies['candidate']} / 84。已评分 {ballots} / 168 段。</p>{active_camera(root)}
<h2>最近云端核查</h2><p>{checked} 北京时间</p><small>页面每 45 秒刷新。训练期间每 30 分钟保留一份核查记录。</small>
<p><a href="https://drive.google.com/drive/folders/1dm09A4kwGhSqooxqHR6--0GFTJx3bbnk">私人 Drive 实验目录</a></p></main></html>"""


class Status(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        body = page(self.server.root).encode("utf8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", 56753), Status) as server:
        server.root = args.root
        server.serve_forever()
