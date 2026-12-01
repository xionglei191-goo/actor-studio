"""Loopback-only view of the verified Colab job receipts for the submitting workstation."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit


HOME = Path(sys.argv[1]).resolve()
HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V10 · L4 训练进度</title>
<style>
:root{color-scheme:light dark;--ink:#172a37;--back:#f4f7f7;--muted:#526674;--line:#c8d3d6;--accent:#12665f}
@media(prefers-color-scheme:dark){:root{--ink:#e2ecee;--back:#152127;--muted:#aebfc5;--line:#40515b;--accent:#76ccbb}}
*{box-sizing:border-box}body{margin:0;padding:clamp(20px,7vw,66px) clamp(18px,6vw,60px);font:16px/1.6 Inter,"Microsoft YaHei",sans-serif;color:var(--ink);background:var(--back)}
main{max-width:760px;margin:auto}header{border-bottom:1px solid var(--line);padding-bottom:15px}h1{font-size:clamp(1.65rem,5vw,2.4rem);margin:0 0 4px}
header p,p,h2{margin:0}section{margin:27px 0}h2{font-size:1.1rem;margin-bottom:5px}.num{font-size:clamp(2.25rem,8vw,4rem);line-height:1.25;font-weight:650;font-variant-numeric:tabular-nums}
progress{width:100%;height:14px;accent-color:var(--accent);margin:8px 0}small,.muted{color:var(--muted)}
dl{display:grid;grid-template-columns:minmax(7rem,auto) 1fr;gap:8px 18px;border-top:1px solid var(--line);padding-top:16px;margin:0}dt{color:var(--muted)}dd{margin:0}
a{color:var(--accent)}#warning{color:var(--muted);margin:8px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:5px;border-bottom:1px solid var(--line)}
</style><main><header><h1>V10 全量训练进度</h1><p>EmotionTalk · NVIDIA L4</p></header>
<section aria-live="polite"><h2 id="stage">正在读取训练记录</h2><p class="num" id="step">—</p><progress id="bar" value="0" max="4368"></progress><p id="coverage"></p></section>
<dl><dt>进度写入时间</dt><dd id="updated">—</dd><dt>最近监督检查</dt><dd id="check">—</dd><dt>第二轮训练</dt><dd id="done">—</dd><dt>真人素材静音盲评</dt><dd id="audit">—</dd><dt>数字人动画</dt><dd id="movies">—</dd><dt>带声评分校验</dt><dd id="calibration">—</dd><dt>第三轮训练</dt><dd id="next">—</dd></dl>
<p id="warning"></p><section id="result" hidden><h2>三个种子的验证得分</h2><table><thead><tr><th>种子</th><th>原损失</th><th>情绪对比损失</th></tr></thead><tbody id="pairs"></tbody></table><p id="outcome"></p></section>
<footer><small>训练每 20 步写入进度。监督程序约每 75 秒读取一次，本页自动刷新。北京时间。</small><br>
<a href="https://drive.google.com/drive/folders/1IJV60eMvWQVJSEyKHBrDbtSAwWyntFJo" target="_blank" rel="noopener">查看私人 Drive 实验目录</a></footer></main>
<script>
const $=id=>document.getElementById(id);
const txt=(id,s)=>{$(id).textContent=s};
const fmt=v=>v==null?'—':Number(v).toLocaleString('zh-CN');
const stamp=v=>v?new Intl.DateTimeFormat('zh-CN',{timeZone:'Asia/Shanghai',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false}).format(new Date(v*1000)):'—';
function label(s){return s?.startsWith('contrast-')?'情绪对比 '+s.slice(9):s?.startsWith('original-')?'原损失 '+s.slice(9):s}
async function refresh(){try{
const resp=await fetch('/state',{cache:'no-store'});if(!resp.ok)throw Error();const data=await resp.json(),s=data.status||{},q=s.queue||{},p=s.progress||{},a=s.audit||{};
const fresh=p.trial==='full-full-'+q.seed; const step=fresh?p.step:0; const trained=!!data.trained||q.state==='trained';
let title=q.state==='training'?(q.arm==='contrast'?'情绪对比损失':'原损失对照')+' · 种子 '+q.seed:'正在准备';
if(trained)title=s.complete?'训练和自动验证已完成':'训练已完成，正在验证';
txt('stage',title);txt('step',trained?'已完成':fmt(step)+' / 4,368 步');$('bar').value=trained?4368:(step||0);
txt('coverage',trained?'每个实验均已跑满 12 轮':fresh?'第 '+p.epoch+' / 12 轮，本轮已用 '+fmt(p.covered)+' / 11,640 段'+(p.state==='validating'?'，正在验证':''):'等候新阶段写入首步');
txt('updated',stamp(trained?(s.evaluation?.updated||q.updated):(fresh?p.updated:q.updated)));txt('check',stamp(s.timestamp));
const total=data.run_total||4, finished=q.completed||[];
txt('done',finished.length+' / '+total+' 组已完成'+(data.run_total?'':'，另有 2 组依设备对照结果决定')+(finished.length?'。'+finished.map(label).join('、'):''));
const m=data.movies||{};
txt('movies',m.silent===168?(m.sound===168?'168 段静音分类及带声自然度评分已锁定。':'168 段静音分类已锁定，带声自然度已评 '+fmt(m.sound||0)+' 段。'):
   (m.encoded===168?'168 段均已渲染并校验，静音已评 '+fmt(m.silent||0)+' 段。':'已渲染并校验 '+fmt(m.encoded||0)+' / 168 段动画。'));
const audits={staging_source_on_colab:'正在 Colab 读取训练素材',packing_silent_clips:'正在准备静音视频',awaiting_independent_ratings:'140 段已就绪，等待独立评分'};
const review=data.ai_review;
txt('audit',review?'AI 已评完 '+fmt(review.total)+' 段，与原视觉标注一致 '+fmt(review.visual)+' 段，另有 '+fmt(review.unclear)+' 段看不出。':(audits[a.state]||'正在准备')+(a.state==='packing_silent_clips'?' · '+a.clips+'/140':''));
if(review){const link=document.createElement('a');link.href='https://drive.google.com/file/d/15uEv5ETCTNIjtd1phDggCfTFlwgNLR89/view';link.target='_blank';link.rel='noopener';link.textContent='逐段评分';$('audit').append(link)}
let age=Date.now()/1000-(s.timestamp||0);
txt('warning',!s.timestamp?'正在等候首份巡检记录。':age>300&&!s.complete?'最新巡检已超过 5 分钟，请以最后写入时间为准。':'');
if(data.trained){$('result').hidden=false;$('pairs').replaceChildren();for(const x of data.trained.pairs){let row=document.createElement('tr');for(const v of [x.seed,x.original_best.toFixed(5),x.contrast_best.toFixed(5)]){let td=document.createElement('td');td.textContent=v;row.append(td)}$('pairs').append(row)}
if(data.evaluation)txt('outcome',data.evaluation.advance_to_blind_review?'候选达到预设的自动复核条件，可由 AI 盲评动画。':'候选未达到预设的全部自动复核条件。')}
if(data.animation_review){const a=data.animation_review;txt('outcome','静音盲评，原版命中 '+a.published+'/84，候选命中 '+a.candidate+'/84。'+(a.passed?'候选通过动画验收。':'候选未通过动画验收。'));}
const n=data.next||{}, nr=n.runtime||{}, na=n.audio||{}, cq=data.audio_calibration;
txt('calibration',cq?'原始音画分数高于错位对照 '+cq.aligned_scored_higher.offset+'/4、高于定格对照 '+cq.aligned_scored_higher.frozen+'/4。'+(cq.qualified?'评分工具通过校验。':'带声分数仅供观察。'):
    (na.state==='calibration'?'已评 '+fmt(nr.audio?.calibration_votes||0)+'/12 段对照':'已准备 12 段匿名对照，第二轮训练和验证完成后评分。'));
if(na.state==='scoring_animations' && m.sound!==168)txt('movies','静音 168 票已锁定，带声模型已写入 '+fmt(nr.audio?.animated_votes||0)+'/168 票。');
const names={agreement:'按标签一致性加权',velocity:'连续帧速度监督'}, nq=n.queue||{}, np=n.progress||{};
txt('next',n.complete?(n.selected?'训练已完成，入围方案为'+names[n.selected]:'两项探索均已结束，未产生入围候选'):(nq.arm?(names[nq.arm]+' · 种子 '+nq.seed+'。已完成配对验证 '+(nq.completed||[]).length+' 组。'):(n.round2_closed?'第二轮已收齐，正在载入第三轮数据。':'第二轮动画复核完成后开始两项全量监督微调。')));
if(n.short_clip_audit){const a=n.short_clip_audit;$('next').append(' 短片复核已测 '+fmt(a.measured)+'/392 段，对照 '+fmt(a.controls)+'/13 段。');}
if(n.round2_evaluated){
  txt('check',stamp(n.timestamp));
  if(!n.round2_closed){
    txt('stage',na.state==='scoring_animations'?'第二轮 · 带声评分':'第二轮 · 动画复核');
    const count=na.state==='scoring_animations'?(nr.audio?.animated_votes||0):m.encoded===168?m.silent:m.encoded;
    const task=na.state==='scoring_animations'?'带声评分':m.encoded===168?'静音评分':'已渲染';
    txt('step',fmt(count||0)+' / 168 段'+task);$('bar').max=168;$('bar').value=count||0;
    txt('coverage',m.capture?'当前一组已输出 '+fmt(m.capture.frames)+' 帧，完成编码和解码校验后计入段数。':'6 位说话人，每人 2 句。两版使用相同语音与驱动。');
    txt('updated',stamp(m.capture?.updated||n.timestamp||na.updated));
  }else if(nq.state && nq.state!=='complete'){
    const valid=np.trial==='full-full-'+nq.seed, step=valid?np.step:0;
    txt('stage','第三轮 · '+names[nq.arm]+' · 种子 '+nq.seed);txt('step',nq.state==='paired_validation'?'正在配对验证':fmt(step)+' / 4,368 步');
    $('bar').max=4368;$('bar').value=step;
    txt('coverage',valid?'第 '+np.epoch+' / 12 轮，本轮已用 '+fmt(np.covered)+' / 11,640 段':'等待首步写入');txt('updated',stamp(valid?np.updated:nq.updated));
  }else if(n.complete){txt('stage','第三轮监督微调');txt('step','已完成');txt('coverage',n.selected?'已导出入围候选':'两项探索均未达到复验条件');}
}
}catch{txt('warning','暂时无法读取监督记录，本页会自动重试。')}}
refresh();setInterval(refresh,10000);
</script></html>"""


class StatusHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            body, mime = HTML.encode("utf8"), "text/html"
        elif path == "/state":
            data = {}
            for key, name in (("status", "latest.json"), ("trained", "trained.json"), ("evaluation", "evaluation.json")):
                file = HOME / name
                if file.is_file():
                    data[key] = json.loads(file.read_text(encoding="utf8"))
            review = HOME / "ai-score/stats.json"
            if review.is_file():
                data["ai_review"] = json.loads(review.read_text(encoding="utf8"))["overall"]
            calibration = HOME / "calibration-8173.json"
            if calibration.is_file():
                paired = json.loads(calibration.read_text(encoding="utf8"))
                data["run_total"] = 6 if paired["need_extra_controls"] else 4
            following = HOME.parent / "round3/latest.json"
            if following.is_file():
                data["next"] = json.loads(following.read_bytes())
            clips = HOME / "animated"
            summary = clips / "ballots/summary.json"
            if summary.is_file():
                result = json.loads(summary.read_bytes())
                data["animation_review"] = {edition: item["correct"] for edition, item in result["by_edition"].items()}
                data["animation_review"]["passed"] = result["passes_animation_gate"]
            audio_calibration = clips / "ballots/calibration.json"
            if audio_calibration.is_file():
                calibrated = json.loads(audio_calibration.read_bytes())
                data["audio_calibration"] = {k: calibrated[k] for k in ("qualified", "aligned_scored_higher")}
            data["movies"] = {"encoded": sum(len(json.loads(file.read_bytes()))
                                  for model in ("published", "candidate")
                                  for file in (clips / "organizer" / model).glob("*/movies.json"))}
            if data["movies"]["encoded"] < 168:
                newest = None
                for folder in (clips / "organizer").glob("*/*/frames-*"):
                    if folder.parent.parent.name not in ("published", "candidate") or (folder.parent / "movies.json").is_file():
                        continue
                    times = [path.stat().st_mtime for path in folder.glob("*.png")]
                    if times and (newest is None or max(times) > newest["updated"]):
                        newest = {"frames": len(times), "updated": max(times)}
                if newest:
                    data["movies"]["capture"] = newest
            for phase in ("silent", "sound"):
                locked = clips / "ballots" / (phase + ".lock.json")
                if locked.is_file():
                    data["movies"][phase] = json.loads(locked.read_bytes())["count"]
                else:
                    rated = {r["id"] for file in (clips / "ballots").glob(phase + "-part-*.json")
                             for r in json.loads(file.read_bytes())}
                    data["movies"][phase] = len(rated)
            body, mime = json.dumps(data, ensure_ascii=False).encode("utf8"), "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2]) if len(sys.argv) > 2 else 0), StatusHandler)
(HOME / "preview-url.txt").write_text(f"http://127.0.0.1:{server.server_port}/", encoding="ascii")
server.serve_forever()
