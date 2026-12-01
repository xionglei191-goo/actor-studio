"""Describe the two sealed teacher-panel evaluations using the original eight-take denominators."""

import csv
import json
from pathlib import Path
from statistics import median

from h3.affect_pilot import read
from h3.wheel_review import EVIDENCE, WORK
from h3.wheel_teacher import CONDITIONS


MATRIX_NAME = "原片与回放混淆矩阵.png"


def confusion_figure(stages, labels, dest):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle

    font = FontProperties(fname=str(Path("C:/Windows/Fonts/msyh.ttc")))
    choices = [*labels, "看不出"]
    palette = LinearSegmentedColormap.from_list("counts", ["#f4f7fa", "#8fb7cf", "#457e9f", "#184662"])
    fig = Figure(figsize=(14.5, 7.5), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=.065, right=.975, bottom=.16, top=.78, wspace=.20)
    fig.text(.055,.95,"同一段表演，在 H3 原片和数字人回放中分别被读成什么？",
             fontproperties=font, fontsize=23, va="top", color="#182c3a")
    fig.text(.055,.875,"每行是一种表演指令，共 8 段。列是观察者静音看画面后给出的判断，方框标出指令与判断一致的位置。",
             fontproperties=font, fontsize=12, va="top", color="#425765")
    for ax, phase, title in zip(fig.subplots(1,2), ("source","ue"), ("H3 原片","正式数字人回放"), strict=True):
        counts = []
        for label in labels:
            row = stages[phase][label]["confusion"]
            values = [row.get(choice, 0) for choice in choices]
            if set(row).difference(choices) or any(n < 0 or not isinstance(n,int) for n in values) or sum(values) != 8:
                raise ValueError("Unexpected confusion counts")
            if values[choices.index(label)] != stages[phase][label]["raw_hits"]:
                raise ValueError("Ballot count differs from reported accuracy")
            counts.append(values)
        ax.imshow(counts, vmin=0, vmax=8, cmap=palette, interpolation="nearest", aspect="equal")
        ax.set_title(title, fontproperties=font, loc="left", pad=12, fontsize=16, color="#182c3a")
        ax.set_xticks(range(len(choices)), choices, fontproperties=font, fontsize=10)
        ax.set_yticks(range(len(labels)), labels, fontproperties=font, fontsize=11)
        ax.set_xlabel("观察者判断", fontproperties=font, fontsize=11, labelpad=10)
        if phase == "source":
            ax.set_ylabel("表演指令", fontproperties=font, fontsize=11, labelpad=8)
        ax.tick_params(length=0, pad=5, labelcolor="#243846")
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row_index, values in enumerate(counts):
            for column_index, value in enumerate(values):
                if row_index == column_index:
                    ax.add_patch(Rectangle((column_index-.49,row_index-.49),.98,.98,fill=False,
                                           edgecolor="#324653",linewidth=.85))
                ax.text(column_index,row_index,str(value),ha="center",va="center",fontsize=11,
                        color="white" if value >= 5 else "#173246" if value else "#73828b")
    fig.text(.055,.045,"每个数字表示片段数。两幅图使用相同色阶，并保留全部 72 段。两套匿名选票均由同一位 AI 观察者填写。",
             fontproperties=font, fontsize=11, color="#425765")
    fig.savefig(dest, format="png", dpi=150)


def write_report():
    result=read(EVIDENCE/"验证结果.json")
    stages=result["phases"]
    source, native=stages["source"],stages["ue"]
    labels=[text[0] for text in CONDITIONS.values()]
    quality=result["quality"]
    with (EVIDENCE/"逐段盲评.csv").open(encoding="utf-8-sig",newline="") as f:
        votes=list(csv.DictReader(f))
    assert len(votes)==144 and all(sum(row["n"] for row in section.values())==72 for section in stages.values())
    sources=[r for r in votes if r["phase"]=="source"]
    def names(values):
        return "、".join(values) or "无"
    def total(section,column):
        return sum(row[column] for row in section.values())
    def mistaken(actual,guess):
        return source[actual]["confusion"].get(guess,0),native[actual]["confusion"].get(guess,0)
    tables=[]
    for label in labels:
        h,u=source[label],native[label]
        tables.append(f"| {label} | {h['raw_hits']} | {h['usable']} | {h['qualified_hits']} | {u['raw_hits']} | {u['qualified_hits']} |")
    actor_table = []
    for label in labels:
        cells = [f"{block[label]['by_actor'][i]}/{block[label]['raw_by_actor'][i]}"
                 for block in (source,native) for i in range(2)]
        actor_table.append("| "+" | ".join([label,*cells])+" |")
    line1="、".join(f"“{line}”" for line in read(WORK/"registration.json")["lines"])
    cutoff={phase:[key for key,stats in block.items() if stats["passed"]] for phase,block in stages.items()}
    raw_hits=[label for label in labels if source[label]["raw_hits"]>=6 and min(source[label]["raw_by_actor"])>=2]
    perfect=[label for label in labels if source[label]["raw_hits"]==8]
    raw_to_native=sum(r.get("source_hit_ue_hit",0) for r in result["paired_raw"].values())
    recovered=sum(r.get("source_miss_ue_hit",0) for r in result["paired_raw"].values())
    checks=read(WORK/"retarget-checks.json")
    assert len(checks["records"])==72 and all(v["protected_channels"]==38 for v in checks["records"])
    input_fps={round(read(p)["fps"],2) for p in (WORK/"input/records").glob("*/track.json")}
    input_frames=[read(p)["video_frames"] for p in (WORK/"input/records").glob("*/track.json")]
    asr=[float(r["source_cer"]) for r in sources]
    clip_rate=100*median(r["fraction_clipped"] for r in checks["records"])
    trust_joy=mistaken("信任","喜悦")
    expect_neutral=mistaken("期待","中性")
    expect_surprise=mistaken("期待","惊讶")
    fear_sad=mistaken("恐惧","悲伤")
    sad_fear=mistaken("悲伤","恐惧")
    content=[
        "# 72 段 H3 情绪轮教师验证",
        f"两位虚拟人物各说四句普通话，每句话各做九种预先登记的表演。H3 原片按画面认出 {total(source,'raw_hits')}/72，正式数字人回放认出 {total(native,'raw_hits')}/72。将语音、单脸和画面质量也纳入后，两端分别命中 {total(source,'qualified_hits')}/72 和 {total(native,'qualified_hits')}/72。",
        "## 九种指令",
        "各数字的分母均为八，每位人物各占四段。原片可用数统计通过技术质检的片段。合格命中同时要求技术质量通过、画面判断与指令相同。",
        "\n".join(["| 指令 | H3 原片命中 | 原片可用 | 原片合格命中 | 数字人回放命中 | 回放合格命中 |",
                   "| --- | ---: | ---: | ---: | ---: | ---: |",*tables]),
        f"原片达到预定扩大条件的类别为 {names(cutoff['source'])}。回放达到条件的类别为 {names(cutoff['ue'])}。预定条件为每类合格且命中至少 6/8，并且两位人物均至少 2/4。仅以画面辨识计算，原片达到相同数值要求的类别为 {names(raw_hits)}。",
        "## 对表演控制训练的判断",
        f"{names(perfect)}在 H3 原片中各认出 8/8。悲伤和愤怒转到正式角色后，各有 {native['悲伤']['confusion'].get('中性',0)}/8 和 {native['愤怒']['confusion'].get('中性',0)}/8 被读成中性。两端按同一指令成对比较，可以把教师本身已表达清楚的样本单独拿出来检查角色转移。",
        f"按登记标准，{total(source,'usable')}/72 段原片通过技术质检，其中 {total(source,'qualified_hits')} 段还认对了指令。这些合格原片只覆盖{names([label for label in labels if source[label]['usable']])}。原登记将可见字幕作为排除项，上表保留该口径。用于面部轨迹监督时，还需检查字幕是否遮脸、是否影响捕获和标注；字幕的存在本身不足以判定轨迹不可用。新的质量口径应独立登记，另报结果。",
        "## 2026-12-01 结论复核",
        "这 72 段回放直接把教师捕获的 13 路增量叠到中性 V10 动作上，未调用 H3 学生模型，也未评价 L0 的语境判断。18/72 描述这条受限转移路径的结果，不能据此给 L0、生产情绪模型或角色绑定单独定责。应先对齐原片、捕获轨迹、中心化增量、截断前后控制值和角色响应，定位动作信号在哪一步损失，再确定训练或校正对象。",
        "H3 的提示同时指定情绪和具体动作线索，原片的 59/72 只支持这些提示下的可辨识度。两套匿名选票均出自同一位 AI 观察者，采用按时间抽帧的静音查看，尚无独立多观察者复核或完整运动知觉评价。两位人物、四句台词和单一强度也不足以说明人物、语境和强度泛化。后续应将教师轨迹适用性、学生在未见样本上的表现和角色呈现分别评价。",
        "## 两位人物的差异",
        "每位教师人物每类各有四段。两组都回放在同一个正式数字人上。每格依次给出合格命中数和画面命中数，例如 1/3 表示画面认出三段，其中一段同时通过质检。",
        "\n".join(["| 指令 | H3 人物一 | H3 人物二 | 回放人物一 | 回放人物二 |","| --- | ---: | ---: | ---: | ---: |",*actor_table]),
        "## 易混淆的表演",
        f"信任被读成喜悦，原片 {trust_joy[0]}/8，回放 {trust_joy[1]}/8。期待被读成中性，分别为 {expect_neutral[0]}/8 和 {expect_neutral[1]}/8。期待被读成惊讶，分别为 {expect_surprise[0]}/8 和 {expect_surprise[1]}/8。",
        f"恐惧被读成悲伤，原片 {fear_sad[0]}/8，回放 {fear_sad[1]}/8。悲伤被读成恐惧，分别为 {sad_fear[0]}/8 和 {sad_fear[1]}/8。在画面上读对的 {total(source,'raw_hits')} 段 H3 原片中，{raw_to_native} 段在对应的数字人回放也读对。另外有 {recovered} 段原片未能认出、回放认出。",
        f"![九种表演在 H3 原片和数字人回放中的完整盲评混淆表]({MATRIX_NAME})",
        "## 画面和声音质量",
        f"原片中有 {quality['subtitles']}/72 段出现可见字幕。{quality['asr_within_limit']}/72 段的普通话字符错误率在 25% 以内，中位数 {median(asr):.1%}。{quality['single_face_within_limit']}/72 段通过单脸覆盖检验。其他可见画面问题记录在逐段盲评表中，原始画面命中保留所有计划片段。",
        f"实际原片共 {sum(input_frames):,} 个视频帧，帧率为 {'、'.join(str(x) for x in sorted(input_fps))} fps。四句台词为{line1}。同一人物同一句话的九段采用相同首帧和种子，每段保留 H3 实际生成的语音。",
        "## 评分和转移方法",
        "H3 原片和数字人回放使用独立随机编号。Codex 作为唯一观察者，按时间顺序查看静音画面，在动作含糊时放大细看，从九种指令或“看不出”中选一项并写下依据。两份选票都封存后才揭晓条件。这批结果只覆盖两位虚拟人物、四句台词和中等强度的表演。",
        f"正式角色用 85 mm 相机重放每段真实生成的声轨。眉眼和嘴角 13 路沿用现有转移方法，每段的零点来自同一人物另外三句的中性参考。其他 38 路面部通道沿用同一条声音的中性动作。每段越界并被截断的通道帧比例中位数为 {clip_rate:.1f}%。鼻皱、张口、头部前倾和目光方向等原片动作没有直接转入这 13 路。同一段原片与对应回放共用原声，同句不同情绪的各段使用各自生成的声音，因此情绪条件间还混有韵律差异。",
        "第一人物第一句的示例按预定顺序收录完整九种指令。压缩包包含所有 72 段 H3 原片及其 72 段带原声的数字人回放。逐段盲评表记录两个阶段的判断、画面依据、字幕和语音质检。",
    ]
    recovery_log = WORK/"cloud-recovery.jsonl"
    if recovery_log.is_file():
        for line in recovery_log.read_text(encoding="utf-8-sig").splitlines():
            entry = json.loads(line)
            content.append(f"Colab 恢复时从云盘核对了此前的 {entry['confirmed_on_drive']} 段，接续运行的显卡为 {entry['new_gpu']}。已归档的片段保留首个完整版本。")
    confusion_figure(stages,labels,EVIDENCE/MATRIX_NAME)
    (EVIDENCE/"教师验证结果.md").write_text("\n\n".join(content)+"\n",encoding="utf-8")


if __name__=="__main__":
    write_report()
