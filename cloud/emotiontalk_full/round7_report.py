"""Write the readout from the two sealed ballots, native camera evidence and decision gates."""
from pathlib import Path

import round7_results as r

EVIDENCE=Path(__file__).resolve().parents[2]/"evidence/emotiontalk-v10-20261129"
EMOTIONS=r.LABELS


def main():
    result=r.read(r.ROOT/"results.json")
    selection=r.read(r.ROOT/"selection.json")
    geometry=r.read(r.ROOT/"diagnosis/geometry.json")
    fresh=r.read(r.ROOT/"confirmation/geometry.json")
    repeated=r.read(r.ROOT/"diagnosis/native-repeat.json")
    remote=r.read(r.DROP/"publication.json")
    mode=result["selected"]
    title={"PC":"发布版中性眉眼，配第六轮的情绪动作","CP":"第六轮中性眉眼，配发布版的情绪动作"}[mode]
    def link(file,name):
        return "["+name+"](https://drive.google.com/file/d/"+remote[file]["id"]+"/view)"
    def photos(x,model,e,ch,measure="from_neutral"):
        return 100*x["aggregate"][model][e][measure][ch]
    total=result["totals"]
    tally=result["tallies"]
    net=result["net_hits"]
    wins=result["speakers_improved"]
    ci=result["paired_bootstrap"]
    planlink=link("第七轮同句回放方案.md","已封存的方案")
    ballotlink=link("v10-round7-confirmation-votes.csv","新录音匿名评分")
    pairlink=link("v10-round7-heldout-pairs.csv","逐句配对结果")
    demo=link("v10-round7-paired-expression-demo.mp4","同句有声对照")
    state=("已达到预定的全量训练条件。" if result["continue_full_training"] else "沿用发布版，结束本次姿态与动作互换的训练探索。")
    out=["# 第七轮同句表情回放与独立确认","",
         f"{state} 独立确认选用“{title}”（{mode}）。八名新说话人各提供两句普通话，每句各回放七种表情。发布版命中 {total['PP']}/112，组合命中 {total[mode]}/112。{demo}","",
         "## 八名新说话人的独立确认","",
         "目标是从无声动画中辨认数字人正在表达的情绪指令。每类 16 对，两个版本使用完全相同的语音。最后一列按人统计，两句合计命中数比发布版高才计入。","",
         "| 指令 | 发布版命中 | 回放组合命中 | 净增减 | 改善的说话人 |","|---|---:|---:|---:|---:|"]
    for e,zh in EMOTIONS.items():
        out.append(f"| {zh} | {tally['PP'][e]['hits']}/16 | {tally[mode][e]['hits']}/16 | {net[e]:+d} | {wins[e]}/8 |")
    a,b=(sum(tally[k][e]["hits"] for e in r.FOCAL) for k in ("PP",mode))
    lo,hi=ci["overall"]
    flo,fhi=ci["anger_sadness"]
    out+=["",f"愤怒与悲伤合计从 {a}/32 变为 {b}/32。七类总体变化为 {(total[mode]-total['PP'])*100/112:+.1f} 个百分点，按八名说话人配对重采样 20,000 次，95% 区间为 {lo:+.1f} 至 {hi:+.1f} 个百分点。愤怒与悲伤合计变化为 {(b-a)*100/32:+.1f} 个百分点，区间为 {flo:+.1f} 至 {fhi:+.1f}。{ballotlink} · {pairlink}",""]
    for e in r.FOCAL:
        def conf(version):
            pred=tally[version][e]["predictions"]
            return "、".join(k+" "+str(v)+" 次" for k,v in sorted(pred.items(),key=lambda x:(-x[1],x[0])))
        out.append(f"{EMOTIONS[e]}指令下，发布版评分为{conf('PP')}。组合评分为{conf(mode)}。")
        change=result["transitions"][e]
        out.append(f"逐句比较，{change['rescued']} 句由错变对，{change['lost']} 句由对变错。发布版出现误判、在这一类仍有改善空间的说话人共 {change['speakers_with_published_miss']}/8 名。")
        out.append("")
    out+=["## 六句旧录音的同句诊断","",
          "第一个字母指中性眉眼的来源，第二个字母指相对同句中性的情绪动作来源。P 为发布版，C 为第六轮。口角采用发布版中性口角作为起点。RR 为未经局部替换的原生第六轮。","",
          "| 组合 | 愤怒命中 / 6 | 悲伤命中 / 6 |","|---|---:|---:|"]
    for m in ("PP","PC","CP","CC","RR"):
        d=selection["tallies"][m]
        out.append(f"| {m} | {d['anger']['hits']} | {d['sadness']['hits']} |")
    out+=["","诊断阶段只选一个组合进入独立确认。先比较愤怒与悲伤中提升较小的一类，再比较两类命中合计、误读为中性的次数，仍相同则选 PC。"
          +link("v10-round7-selection.json","解盲后封存的入选记录"),"",
          "| 同一因素的配对变化 | 愤怒净命中 / 6 | 悲伤净命中 / 6 |","|---|---:|---:|"]
    for key,caption in (("CP-PP","换成第六轮中性眉眼，搭配发布版动作"),("CC-PC","换成第六轮中性眉眼，搭配第六轮动作"),
                        ("PC-PP","换成第六轮动作，搭配发布版中性眉眼"),("CC-CP","换成第六轮动作，搭配第六轮中性眉眼"),
                        ("interaction","两因素交互的命中差值")):
        out.append(f"| {caption} | {selection['effects']['anger'][key]:+d} | {selection['effects']['sadness'][key]:+d} |")
    if mode=="PC":
        neutral_p=photos(geometry,"PP","neutral","inner_brow_height","absolute")
        neutral_c=photos(geometry,"CP","neutral","inner_brow_height","absolute")
        sad_p=photos(geometry,"PP","sadness","inner_brow_height")
        sad_c=photos(geometry,"PC","sadness","inner_brow_height")
        out+=["",f"六句旧录音中，第六轮中性姿态的内眉比发布版高出双眼间距的 {neutral_c-neutral_p:.2f}%。两套情绪动作配上这个起点，愤怒各少认出 {abs(selection['effects']['anger']['CP-PP'])} 句。固定发布版的起点后，发布版悲伤动作使内眉抬高 {sad_p:.2f}%，第六轮悲伤动作使内眉降低 {abs(sad_c):.2f}%。这解释了为什么只恢复中性眉眼，还需要单独检验悲伤动作。"]
    out+=["","## 实际画面、语音与口型","",
          f"测量冻结正面相机画面中同一时点的脸部关键点。诊断阶段共有 {geometry['matched_unique_images']} 帧进入成对测量，独立确认阶段为 {fresh['matched_unique_images']} 帧。数值按双眼间距归一，正值分别表示内眉更高或嘴角更低。","",
          "| 阶段与组合 | 悲伤相对中性的内眉高度 | 悲伤相对中性的嘴角下拉 | 愤怒相对中性的内眉高度 |","|---|---:|---:|---:|"]
    for tag,g,modes in (("诊断",geometry,("PP","PC","CP","CC","RR")),("独立确认",fresh,("PP",mode))):
        for m in modes:
            out.append(f"| {tag} {m} | {photos(g,m,'sadness','inner_brow_height'):+.2f}% | {photos(g,m,'sadness','mouth_corner_drop'):+.2f}% | {photos(g,m,'anger','inner_brow_height'):+.2f}% |")
    probe=result["phonetics"]
    phon=probe["conditions"]
    paired=[x["delta_ms"] for x in phon if x["delta_ms"] is not None]
    p=[x for x in phon if x["phone"]=="p"]
    paired_text=(f"{max(abs(x) for x in paired):.2f} 毫秒" if paired else "无可比较的成对时点")
    failed=[x["case"]+" "+EMOTIONS[x["emotion"]] for x in phon if not x["onset_pass"]]
    def clipping(group):
        n=sum(sum(row["clipped"].values()) for row in group["conditions"].values())
        largest=max((max(row["max_clip"].values(),default=0.) for row in group["conditions"].values()),default=0.)
        return f"{n:,} / {group['controlled_channel_samples']:,} 个通道采样越界，最大截断量 {largest:.4f}"
    out+=["",f"六句诊断与十六句独立确认均核验了同句所有版本解码后的 PCM 摘要。两个阶段核验了 {result['diagnosis_controls']['verified_frames']:,} 和 {result['controls']['verified_frames']:,} 帧原生视频。局部组合的 38 个面部保护通道、上下文、眼球朝向、头部、舌和音频时钟逐帧与对应发布版一致。重建发布版的最大绝对误差为 {max(result['controls']['max_pp_roundtrip_error'],result['diagnosis_controls']['max_pp_roundtrip_error']):.2g}，写入相机时保留发布版原值。","",
          f"还把两套原生权重的 {repeated['native_pairs']} 段诊断重放与第六轮存档逐时点对齐。{repeated['measured_frames']} 个时点的面部裁剪区平均像素绝对误差为 {repeated['mean_pixel_error']:.2f} / 255，单帧均值最大为 {repeated['worst_frame_error']:.2f} / 255。","",
          "13 个可替换通道按 0 到 1 限幅。诊断阶段"+clipping(result["diagnosis_controls"])+"。独立确认阶段"+clipping(result["controls"])+"。","",
          f"另用 3 段有音素标注的普通话录音、2 名说话人，在中性、愤怒、悲伤、恐惧、惊讶下各复查一次。实际相机核验了 {probe['images']} 帧，共 15 个配对条件。发布版可测开口 {probe['measurable_reference']}/15 个，组合丢失 {probe['lost_openings']} 个可测开口，配对开口最大时差为 {paired_text}。5 个双唇音条件中，新增可见漏口 {sum(not x['no_new_leak'] for x in p)} 个，新增闭唇规则错误的条件 {sum(not x['closure_rule_pass'] for x in p)} 个。"]
    if failed:
        out+=["","开口时间超过门槛或丢失的条件为"+"、".join(failed)+"。"]
    if any(x["published_open_ms"] is None for x in phon):
        out+=["","发布版未测到开口的条件为"+"、".join(x["case"]+" "+EMOTIONS[x["emotion"]] for x in phon if x["published_open_ms"] is None)+"。"]
    gate_names=dict(anger_hits_increase="愤怒净命中提高",sadness_hits_increase="悲伤净命中提高",anger_ge_two_speakers="愤怒至少两人改善",
        sadness_ge_two_speakers="悲伤至少两人改善",overall_at_least_published="七类总命中追平或超过发布版",phonetics="通过实际画面口型复查",protected="发音保护及其他固定通道一致")
    out+=["","## 训练决定与适用范围","",
          "达到的条件为"+"、".join(gate_names[k] for k,v in result["gates"].items() if v)+"。" if any(result["gates"].values()) else "各项均未达到。"]
    if not result["continue_full_training"]:
        out+=["","未达到的条件为"+"、".join(gate_names[k] for k,v in result["gates"].items() if not v)+"。"]
    shared="其中同句中性逐采样相同的 16 对各共用一次评分。" if mode=="PC" else "两种中性姿态分别渲染并独立评分。"
    out+=["",f"诊断共 102 段。新说话人有 112 个配对条件，实际评分 {result['physical_clips']} 段。{shared} 两批票据都在揭晓指令和模型组合前完成私有云端封存。一位 Codex 评分者根据静音画面评判，每段查看覆盖全程的 9 个时点，疑难片段加看 18 个时点。结论限于这张数字人的脸、这个固定镜头、这些普通话录音及该评分者。并排示例按录音编号选第一句，包含中性、愤怒和悲伤三段。本轮回放使用两套已有权重。"
          +planlink+" · "+link("v10-round7-results.json","完整指标"),""]
    target=EVIDENCE/"第七轮同句表情回放结果.md"
    r.freeze(target,"\n".join(out).encode())
    print(target,flush=True)


if __name__=="__main__":
    main()

