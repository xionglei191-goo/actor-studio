"""Write the Chinese experiment readout from the sealed ballots and independently verified metrics."""

from pathlib import Path
import sys
import json


LABELS = ("中性","喜悦","愤怒","悲伤","惊讶","恐惧","厌恶")
CUES = {"browInnerUp":"内眉上抬","browOuterUp":"外眉上抬","browDown":"压眉","eyeSquint":"眯眼",
        "mouthFrown":"嘴角下拉","mouthSmile":"嘴角上扬"}


def read(path):
    return json.loads(path.read_bytes())


def report(root, dest):
    verified, assess, support, dynamics, timing, released = [read(root/f) for f in (
        "verified-training.json","assessment.json","target-support.json","sadness-dynamics.json","training-times.json","runtime-released.json")]
    ballot = read(root/"external/ballots/summary.json")
    panel = read(root/"external/voices/voices.json")
    sampling = read(root/"sadness-sampling.json")
    duration = read(root/"sadness-duration.json")["trials"]
    media = read(root/"handover/publication.json")
    def media_link(name, caption):
        return f"[{caption}](https://drive.google.com/file/d/{media[name]['id']}/view)"
    plan = f"https://drive.google.com/file/d/{verified['plan']}/view"
    train,dev = support["train"],support["dev"]
    by_actor_label = support["general"]["clips_per_actor_label"]
    anger_count = sum(n for key,n in by_actor_label.items() if key.endswith("/anger"))
    anger_actors = sum(key.endswith("/anger") and n > 0 for key,n in by_actor_label.items())
    a,b = (ballot["editions"][x] for x in ("published","candidate"))
    grade = "达到" if assess["advances"] else "未达到"
    internal = sum(row["passes"] for row in verified["comparisons"].values())
    internal_text = "两个种子均通过了" if internal == 2 else f"{internal} 个种子通过了"
    def by(ed,l,x):
        return ed["by_label"][l].get(x,0)
    out = ["# 第六轮表情训练与静音盲评","",
        f"逐帧学习真人悲伤动作的模型{grade}预先登记的晋级条件。{internal_text}开发集的真人动作检验。独立回放中，候选悲伤命中 {by(b,'悲伤','悲伤')}/12，发布版 {by(a,'悲伤','悲伤')}/12。愤怒由发布版 {by(a,'愤怒','愤怒')}/12 降至候选 {by(b,'愤怒','愤怒')}/12。七类合计分别为候选 {b['correct']}/84 和发布版 {a['correct']}/84。两版对同一语音和同一情绪指令生成数字人表情，命中记为评分者从无声画面认出指令。 "+media_link("v10-round6-paired-expression-demo.mp4","同句有声对照"),"",
        "## 实验与来源","",
        f"两组从发布版权重开始，均开放 V10 的 17,070,343 个参数。每组每个种子跑满 12 轮和 4,368 步，每轮独立核验 11,640 个训练 ID。四组共 17,472 次优化更新。598 段开发轨迹用于选轮，按说话人、对话和规范化台词与训练分开。优化和轨迹校验在 Colab L4 上进行。四组从首次训练配置到最后导出共 {timing['first_configuration_to_training_receipt_minutes']:.1f} 分钟。GPU 于北京时间 {released['shanghai'][11:19]} 释放。","",
        f"两个模型分支均学习真人面部和同演员情绪对比。逐帧组另学习相距 133 毫秒的真实悲伤动作，均值组在同两个时点拟合同演员的平均悲伤。训练集中 {train['eligible']} 段悲伤覆盖 {train['actors']} 名演员，共 {train['available_frame_pairs']:,} 对可选时点。愤怒有 {anger_count:,} 段，覆盖 {anger_actors} 名训练演员。开发集中 {dev['eligible']} 段悲伤覆盖 {dev['actors']} 名演员。训练和开发各有 {train['scene_matched']}、{dev['scene_matched']} 段悲伤能找到同演员、同场的中性参照。每轮每段合格悲伤抽一对时点，其余训练片段继续提供通用损失。 [预先登记的目标与晋级门槛]({plan})","",
        "## 真人动作误差","",
        "动作误差用训练端确定的六项尺度归一化，先逐片段取平均，再对两名开发演员等权。数值越小越好。水平误差衡量每个时点偏离实测表情的幅度，变化误差衡量约 133 毫秒内的动作差值。","",
        "| 种子与监督目标 | 最佳轮次 | 最佳通用对比分数 | 末轮通用对比分数 | 悲伤水平误差 | 悲伤变化误差 | 最佳权重 |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for seed in (8173,8174):
        for arm,name in (("trace","逐帧"),("mean","演员均值")):
            k=f"{arm}-{seed}"
            info=verified["trials"][k]
            m=verified["development"][k]
            links=f"[ONNX](https://drive.google.com/file/d/{info['onnx']}/view) · [PyTorch](https://drive.google.com/file/d/{info['pt']}/view)"
            out.append(f"| {seed} {name} | {info['best']['epoch']} | {info['best']['score']:.4f} | {verified['curves'][k][-1]['skill']:.4f} | {m['level_mae']:.4f} | {m['motion_mae']:.4f} | {links} |")
    base=dynamics["models"]["published"]
    out += ["",f"同一开发集上，发布版的水平和变化误差为 {base['level_mae']:.4f} 和 {base['motion_mae']:.4f}，固定预测零变化的误差为 {m['fixed_motion_mae']:.4f}。预先要求逐帧组在两个种子上的水平误差都下降至少 2%，同时变化误差的增幅都不超过 2%。",""]
    for seed,row in verified["comparisons"].items():
        outcome="通过" if row["passes"] else "未通过"
        out.append(f"- 种子 {seed} 的水平误差相对变化 {(row['level_ratio']-1)*100:+.2f}%，变化误差相对变化 {(row['motion_ratio']-1)*100:+.2f}%，{outcome}。")
    stationary = verified["development"]["trace-8173"]["fixed_motion_mae"]
    better = sum(m["motion_mae"] < stationary for m in verified["development"].values())
    out += ["",f"四个最佳权重中，{better} 个在 133 毫秒动作变化上优于固定预测零变化。这个对照只评价真人动作的短时变化，对悲伤姿态的绝对水平另行计分。"]
    cases=read(root/"trace-8173/sadness-dev.json")["cases"]
    out += ["","| 开发演员 | 悲伤片段 | 有效评估时点对 | 种子 | 水平误差（逐帧 / 均值） | 变化误差（逐帧 / 均值） |","|---|---:|---:|---:|---:|---:|"]
    for actor in sorted({r["speaker"] for r in cases}):
        own=[r for r in cases if r["speaker"]==actor]
        for seed in (8173,8174):
            x,y=(verified["development"][f"{mode}-{seed}"]["actors"][actor] for mode in ("trace","mean"))
            out.append(f"| {actor} | {len(own)} | {sum(r['pairs'] for r in own)} | {seed} | {x[0]:.4f} / {y[0]:.4f} | {x[1]:.4f} / {y[1]:.4f} |")
    counts=sampling["by_seed"]
    out += ["","### 首轮与末轮","",
        "为了判断延长训练是否还在改善悲伤，另在同一批开发片段上评估了第一轮和第十二轮，所用样本和尺度相同。这项补充分析不参与权重选择。","",
        "| 组别 | 首轮水平误差 | 末轮水平误差 | 首轮变化误差 | 末轮变化误差 |","|---|---:|---:|---:|---:|"]
    for key,stages in duration.items():
        name=key.replace("trace","逐帧").replace("mean","演员均值")
        first,last=stages["first"],stages["last"]
        out.append(f"| {name} | {first['level_mae']:.4f} | {last['level_mae']:.4f} | {first['motion_mae']:.4f} | {last['motion_mae']:.4f} |")
    out += ["","### 悲伤时点覆盖","",
        f"每组在每个种子下完整遍历全部训练片段 12 次，其中每段悲伤每轮抽取一对时点。两组共用同一抽样，每个种子共抽 {counts['8173']['draws']:,} 对，实际不同的时点对分别有 {counts['8173']['distinct']:,} 和 {counts['8174']['distinct']:,}，占可取时点的 {counts['8173']['share']:.1%} 和 {counts['8174']['share']:.1%}。这些比例专指额外的悲伤轨迹损失，通用面部损失每段每轮另取五个窗口。"]
    out += ["","## 独立数字人回放","",
        f"固定逐帧组种子 8173 的开发集最佳权重，每版对六名新 AISHELL-1 开发集说话人的 12 句话发出七类情绪指令，共 168 段。使用同一套冻结的面孔、镜头和驱动，每句的 14 个条件在解码后具有相同的 PCM。评分时隐藏模型和指令，单个 Codex 评分者每段看至少九个发音时点，模糊时可选“看不出”。全部评分封存后才解盲。 [AISHELL-1 来源]({panel['source']})","",
        "| 指令 | 发布版命中（共 12 段） | 候选命中（共 12 段） |","|---|---:|---:|"]
    for label in LABELS:
        out.append(f"| {label} | {by(a,label,label)} | {by(b,label,label)} |")
    out += ["",media_link("v10-round6-silent-ballot.csv","168 份原始静音判断")+" · "+media_link("v10-round6-anonymous-animations.zip","168 段匿名动画")]
    lo,hi=assess["ci95"]
    pairs = {}
    for row in read(root/"external/ballots/decoded.json"):
        pairs.setdefault((row["recording"],row["target"]),{})[row["edition"]] = row["correct"]
    rescued = sum(r["candidate"] and not r["published"] for r in pairs.values())
    lost = sum(r["published"] and not r["candidate"] for r in pairs.values())
    lost_focus = sum(r["published"] and not r["candidate"] for (_,tag),r in pairs.items() if tag in ("愤怒","悲伤"))
    out += ["",f"84 对相同指令和语音中，有 {rescued} 对从错变对，{lost} 对从对变错，其中 {lost_focus} 对属于愤怒和悲伤。悲伤被判为中性的次数从 {by(a,'悲伤','中性')} 变为 {by(b,'悲伤','中性')}。七类合计相差 {100*ballot['paired_gain']:+.2f} 个百分点。按说话人配对重采样 20,000 次，95% 区间为 {100*lo:+.2f} 至 {100*hi:+.2f} 个百分点。晋级要求悲伤至少增加两段、悲伤误判为中性减少、愤怒最多减少一段、总命中增幅至少五个百分点且区间下界大于零。"]
    if by(a,"悲伤","中性") == 0:
        out += ["","发布版在这批新录音上的悲伤转中性误判已是零，预先登记的“次数严格减少”没有改善空间。另按悲伤、愤怒和总体命中三项逐项判断，候选均低于预定要求。"]
    out += ["",
        "## 实际画面与发音","",
        f"每版独立回放共核对 {assess['camera_frames']['published']:,} 帧。对中性、愤怒和悲伤的 {assess['visible_frames']}/648 个配对画面测量了眉高、眼裂和嘴角，以下数值为同句悲伤相对中性的变化，占双眼间距的比例。","",
        "| 像素几何 | 发布版 | 候选 |","|---|---:|---:|"]
    for k,label in (("inner_brow_height","内眉高度"),("outer_brow_height","外眉高度"),("eye_aperture","眼裂高度"),("mouth_corner_drop","嘴角下垂")):
        out.append(f"| {label} | {assess['geometry']['published']['sadness']['from_neutral'][k]:+.4f} | {assess['geometry']['candidate']['sadness']['from_neutral'][k]:+.4f} |")
    visible = read(root/"external/ballots/visible-geometry.json")
    inner = visible["cues"].index("inner_brow_height")
    lip = visible["cues"].index("mouth_corner_drop")
    def difference(row, edition, label, index):
        values = row["means"][edition]
        return values[label][index] - values["neutral"][index]
    observed = visible["recordings"]
    rise = [sum(difference(r, edition, "sadness", inner)>0 for r in observed) for edition in ("published","candidate")]
    lower_lip = sum(difference(r,"candidate","sadness",lip)<difference(r,"published","sadness",lip) for r in observed)
    less_anger = sum(difference(r,"candidate","anger",inner)>difference(r,"published","anger",inner) for r in observed)
    base_shift = (assess["geometry"]["candidate"]["neutral"]["absolute"]["inner_brow_height"]
                  - assess["geometry"]["published"]["neutral"]["absolute"]["inner_brow_height"])
    out += ["",f"逐句看，悲伤时内眉高于同句中性的画面，发布版有 {rise[0]}/12 句，候选有 {rise[1]}/12 句。候选中性表情本身的内眉高度比发布版高 {100*base_shift:.2f}% 的眼距。悲伤的嘴角下拉幅度在 {lower_lip}/12 句变小。愤怒时内眉相对中性的下压量在 {less_anger}/12 句变小。"]
    phon=assess["phonetics"]
    paired_open=[r["opening_delta_ms"] for r in phon if r["opening_delta_ms"] is not None]
    seal=[r for r in phon if r["phone"]=="p"]
    seal_flags=[sum(int(r["seal_errors"][i] or 0) for r in seal) for i in (0,1)]
    opening_text=f"{min(paired_open):+.1f} 至 {max(paired_open):+.1f} 毫秒" if paired_open else "无可配对开口"
    out += ["",f"三段普通话发音、三种表情共九个条件，复核了 378 张口型图像。{len(paired_open)} 个条件两版都检出了开口，候选相对发布版的首次开口差为 {opening_text}。双唇闭合规则错误合计分别为 {seal_flags[0]} 和 {seal_flags[1]}，最大视线方向差为 {max(r['gaze_max_deg'] for r in phon):.2f}°。","",
            "## 六组真实动作的幅度","",
            "下表是辅助诊断。幅度为相距四帧的平均绝对变化，先按片段、再按演员等权。候选列使用预先指定的种子 8173。","",
            "| 控制量 | 真人变化幅度 | 发布版变化幅度 | 逐帧候选变化幅度 | 演员均值组变化幅度 |","|---|---:|---:|---:|---:|"]
    for key,label in CUES.items():
        ref,trace,mean=[dynamics["models"][k]["by_cue"][key] for k in ("published","trace-8173","mean-8173")]
        out.append(f"| {label} | {trace['real_abs_motion']:.5f} | {ref['predicted_abs_motion']:.5f} | {trace['predicted_abs_motion']:.5f} | {mean['predicted_abs_motion']:.5f} |")
    movement = dynamics["models"]["trace-8173"]["by_cue"]
    out += ["",f"在这两名开发演员上，候选内眉的短时变化幅度为实测的 {movement['browInnerUp']['motion_amplitude_ratio']:.1%}，眯眼为 {movement['eyeSquint']['motion_amplitude_ratio']:.1%}，嘴角下拉为 {movement['mouthFrown']['motion_amplitude_ratio']:.1%}。眉眼变化受到压缩，嘴角的短时变化则被放大。这里测的是 133 毫秒内的真人动作，和数字人悲伤相对中性的平均嘴角位置分属两个量。"]
    out += ["","## 五个模型在同句语音上的表情输出","",
        "解盲后，补做了发布版和四个最佳权重的数值回放。三个表情条件共享录音与逐帧时钟。下表采用最终驱动送往相机的表情系数，对每句的每个发音画面取平均，再对 12 句等权平均。所有数值都是相对同句中性的差值。该分析用于定位变化出现在哪些模型，晋级仍按预先登记的动作误差与原有盲评判定。","",
        "| 模型 | 愤怒压眉 | 愤怒眯眼 | 悲伤内眉上抬 | 悲伤嘴角下拉 |","|---|---:|---:|---:|---:|"]
    for key,name in (("published","发布版"),("trace-8173","逐帧 8173"),("mean-8173","演员均值 8173"),
                     ("trace-8174","逐帧 8174"),("mean-8174","演员均值 8174")):
        replay = read(root/"playback-audit"/(key+".json"))
        anger,sad = (replay["contrasts"][k] for k in ("anger","sadness"))
        out.append(f"| {name} | {anger['browDown']:+.4f} | {anger['eyeSquint']:+.4f} | {sad['browInnerUp']:+.4f} | {sad['mouthFrown']:+.4f} |")
    out += ["","发布版与盲评候选的这些回放经过逐帧比对，分别复现了原始相机任务的面部输入。另三组是同一冻结驱动的数值输出，仅发布版与预定候选具有本轮独立静音评分。","",
        f"开发集悲伤直接依据 {dev['eligible']} 段素材估计。真人中性参照来自同场的其他台词，发音和口型差异也可能进入悲伤目标。外部回放覆盖一张数字人面孔、六名新说话人和一位 AI 评分者，区间反映这六名说话人的抽样变化。判定适用于本次镜头、驱动和指令条件。完整混淆、逐演员误差、逐段观察和核验清单随证据包保存。",""]
    dest.write_text("\n".join(out),encoding="utf8")
    print(dest.name,dest.stat().st_size)


if __name__=="__main__":
    report(Path(sys.argv[1]),Path(sys.argv[2]))
