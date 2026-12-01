"""An isolated director trial for unambiguous, current first-person fear in Mandarin."""

from dataclasses import replace
import re

import numpy as np

from runtime.action_director import ActionDirector
from runtime.semantics import Semantics
from runtime.speaking_intent import primary_choices, resolve_speaking_plan
from training.v10_capture_affect.data import REPORT, write


_QUOTED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"')
_CURRENT = re.compile(
    r"^(?:其实|可是|但是|只是|现在|说实话|说真的)*我"
    r"(?:现在|这会儿|真的|真|还是|也|开始|感觉|觉得|心里|有点儿?|有些|特别|非常|好|很|太){0,4}"
    r"(?:害怕|害起怕来|怕得发抖|吓得发抖|吓得直哆嗦|吓坏了|心里发毛|很怕|好怕|怕极了)"
)
_QUALIFIED = re.compile(r"假[如设]|假如|如果|要是|比如|例如|举例|并非|并不是|你以为|过去|从前|以前|那时候")
_RETRACTED = re.compile(r"才怪|假的|装的|开玩笑|说着玩|已经不怕|现在不怕|现在不害怕|现在已经不")


class FirstPersonFearDirector(ActionDirector):
    def direct(self, text, history="", embedding=None):
        base = super().direct(text, history, embedding)
        spoken = _QUOTED.sub("", text)
        for sentence in re.split(r"[。！!；;\n]", spoken):
            if _QUALIFIED.search(sentence) or _RETRACTED.search(sentence):
                continue
            for clause in re.split(r"[，,]", sentence):
                clause = clause.strip()
                if not _CURRENT.match(clause) or any(c in clause for c in ("吗", "么", "？", "?")):
                    continue
                vector = list(primary_choices()["fear"]["affect"])
                vector[2] = 0.62 if any(s in clause for s in ("有点", "有些")) else 0.86
                return replace(
                    base,
                    archetype="self_reported_fear",
                    objective="表达自己的害怕并寻求安全感",
                    arousal=0.78,
                    valence=-0.65,
                    restraint=0.20,
                    affect=tuple(vector),
                )
        return base


def evaluate():
    encoder = Semantics()
    old, trial = ActionDirector(encoder), FirstPersonFearDirector(encoder)
    cases = [
        ("我好害怕，你先别挂电话。", "晚上一个人在家，门外有人反复试门把手。", True),
        ("我现在有点害怕。", "朋友还在通话。", True),
        ("其实我还是很害怕。", "她慢慢把灯打开。", True),
        ("我吓得发抖，你过来一下。", "楼道里忽然传来响声。", True),
        ("我心里发毛，现在能陪陪我吗？", "两人隔着门说话。", True),
        ("我一点也不害怕，你放心。", "门外传来响声。", False),
        ("你不要害怕，我会陪着你。", "两个人坐着说话。", False),
        ("孩子很害怕，我会陪着他。", "孩子听见了雷声。", False),
        ("她说：“我好害怕。”", "朋友在复述。", False),
        ("如果我很害怕，我就会给你打电话。", "两人讨论应急办法。", False),
        ("我以前害怕，现在好多了。", "朋友问起他小时候的事。", False),
        ("我怕你着凉，多穿一件。", "天气突然变冷。", False),
        ("我很害怕吗？我觉得挺刺激。", "朋友问她的看法。", False),
        ("我好害怕才怪。", "她笑着逗朋友。", False),
        ("钥匙就放在桌上。", "门外有人反复试门把手。", False),
    ]
    result = []
    for text, history, expected in cases:
        a, _ = resolve_speaking_plan(encoder, old, text, history)
        b, _ = resolve_speaking_plan(encoder, trial, text, history)
        ok = (
            (max(b.affect[:8]) == b.affect[2] and b.affect[2] > 0.5)
            if expected
            else tuple(a.affect) == tuple(b.affect)
        )
        result.append(
            dict(
                text=text,
                history=history,
                expect_fear=expected,
                old_fear=a.affect[2],
                new_fear=b.affect[2],
                pass_case=ok,
            )
        )
    explicit = primary_choices()["joy"]["affect"]
    manual, _ = resolve_speaking_plan(encoder, trial, *cases[0][:2], affect=explicit)
    override = np.allclose(manual.affect, explicit)
    write(
        REPORT / "director-check.json",
        dict(
            cases=result,
            manual_override_ok=bool(override),
            scope="Scripted functional examples of explicit present speaker fear. No population accuracy estimate.",
        ),
    )
    if not override or not all(r["pass_case"] for r in result):
        raise ValueError([r["text"] for r in result if not r["pass_case"]])
    print("Router examples", len(result), "and manual override passed")


if __name__ == "__main__":
    evaluate()
