"""Show persisted private replay progress, and record health checks on demand."""
from datetime import datetime,timezone,timedelta
from functools import lru_cache
from html import escape
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys

ROOT=Path("F:/colab/emotiontalk-full-20261129/round7")
TZ=timezone(timedelta(hours=8))


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=32)
def target_count(path,modified):
    return len(read(path)["settings"]["images"])


def phase(name):
    root=ROOT/name
    work=root/"organizer/captures"
    votes=sum(len(read(f)) for f in (root/"ballots").glob("w*-s*.json"))
    verified=sum(len(read(p)) for p in work.glob("*/movies.json"))
    capture=None
    for job in work.glob("*/camera-job.json"):
        if (job.parent/"movies.json").is_file():
            continue
        folders=list(job.parent.glob("frames-*"))
        if folders:
            folder=max(folders,key=lambda d:d.stat().st_mtime)
            count=len(list(folder.glob("*.png")))
            capture=[count,target_count(job,job.stat().st_mtime_ns)]
    return dict(movies=verified,votes=votes,camera=capture,
                waves=len(list((root/"blind-waves").glob("wave-*/index.json"))),
                locked=(root/"ballots/lock.json").is_file())


def snapshot():
    selected=read(ROOT/"selection.json")["selected"] if (ROOT/"selection.json").is_file() else None
    return dict(time=datetime.now(TZ).isoformat(timespec="seconds"),diagnosis=phase("diagnosis"),
        confirmation=phase("confirmation"),selected=selected,input_pairs=len(list((ROOT/"confirmation/organizer/inputs").glob("*/C.sha256"))),
        speech=(ROOT/"phonetics/gate.json").is_file(),result=read(ROOT/"results.json")["continue_full_training"] if (ROOT/"results.json").is_file() else None)


def page(data):
    groups=[]
    for key,title in (("diagnosis","同句诊断"),("confirmation","新说话人确认")):
        numbers=data[key]
        limit=102 if key=="diagnosis" else {"PC":208,"CP":224}.get(data["selected"])
        total=str(limit) if limit else "208 或 224"
        line=f"<p>已核验 {numbers['movies']} / {total} 段，已盲评 {numbers['votes']} 段。</p>"
        if limit:
            line+=f"<progress max='{limit}' value='{numbers['movies']}'></progress>"
        if numbers["camera"]:
            current,target=numbers["camera"]
            line+=f"<p>当前录音已拍摄 {current:,} / {target:,} 帧。</p>"
        if numbers["locked"]:
            line+="<p>本阶段评分已封存。</p>"
        groups.append(f"<section><h2>{title}</h2>{line}</section>")
    state="正在两组冻结权重之间交换眉眼姿态和情绪动作。"
    if data["selected"]:
        state=f"入选组合 {escape(data['selected'])}。"
    if data["result"] is not None:
        state="独立确认达到了继续训练的条件。" if data["result"] else "独立确认已完成。保留发布版，结束本训练方向。"
        metrics=read(ROOT/"results.json")
        m=metrics["selected"]
        rows=[]
        for e,zh in (("neutral","中性"),("joy","喜悦"),("anger","愤怒"),("sadness","悲伤"),("surprise","惊讶"),("fear","恐惧"),("disgust","厌恶")):
            hits=[metrics["tallies"][k][e]["hits"] for k in ("PP",m)]
            rows.append(f"<tr><td>{zh}</td><td>{hits[0]} / 16</td><td>{hits[1]} / 16</td></tr>")
        head="<thead><tr><th>指令</th><th>发布版</th><th>回放组合</th></tr></thead>"
        groups.insert(0,"<section><h2>新录音静音盲评</h2><table>"+head+"<tbody>"+"".join(rows)+"</tbody></table></section>")
        published=read(ROOT/"handover/publication.json")
        links=[]
        for k,caption in (("第七轮同句表情回放结果.md","完整报告"),("v10-round7-paired-expression-demo.mp4","同句有声对照")):
            if k in published:
                links.append(f"<a href='https://drive.google.com/file/d/{escape(published[k]['id'])}/view'>{caption}</a>")
        if links:
            groups.insert(0,"<p>"+"　".join(links)+"</p>")
    ph="已完成" if data["speech"] else "待完成"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="30"><title>第七轮表情回放</title><style>*{{box-sizing:border-box}}body{{font:17px/1.6 Inter,'Microsoft YaHei',sans-serif;color:#23322f;background:#fafbf9;margin:0}}main{{max-width:720px;padding:40px 24px;margin:auto}}h1{{font-size:32px}}h2{{font-size:21px}}p{{margin:5px 0}}section{{margin:28px 0}}progress,table{{width:100%}}progress{{accent-color:#087766}}small{{color:#586862}}th,td{{text-align:left;padding:5px;border-bottom:1px solid #d5dfdb}}a{{color:#086356}}</style><main><h1>第七轮表情回放</h1><p>{state}</p>{''.join(groups)}<p>新录音的两套驱动已生成 {data['input_pairs']} / 16 组。普通话口型保护复查{ph}。</p><small>北京时间 {escape(data['time'][:19].replace('T',' '))}，每 30 秒刷新。</small></main></html>"""


class Status(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/","/status.json"):
            self.send_error(404)
            return
        data=snapshot()
        is_json=self.path=="/status.json"
        body=(json.dumps(data,ensure_ascii=False) if is_json else page(data)).encode()
        self.send_response(200)
        self.send_header("Content-Type",("application/json" if is_json else "text/html")+"; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self,*args):
        pass


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        data=snapshot()
        folder=ROOT/"checks"
        folder.mkdir(exist_ok=True)
        stamp=datetime.now(TZ).strftime("%Y%m%d-%H%M%S")
        (folder/(stamp+".json")).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
        print(json.dumps(data,ensure_ascii=False))
    else:
        with ThreadingHTTPServer(("127.0.0.1",56756),Status) as server:
            server.serve_forever()

