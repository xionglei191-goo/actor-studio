"""Local conversational cues on the existing Mandarin syllable clock."""

import math
import re
from dataclasses import dataclass

import numpy as np

from runtime.performance_motion import ease
from runtime.phrase_intent import count_syllables

# These cues describe observable staging choices. They are not emotion labels from the presenter.
_LOOK = re.compile(
    r"看(?:一?下|一眼|看)(?:手机|消息|短信|时间|屏幕|表)|(?:等|稍等|等等|等一等|稍候)[一下会儿]*[^。！？]{0,18}(?:回|发|消息|来电|查|找|看看)|收到.{0,4}(?:消息|短信|回复)"
)
_SEARCH = re.compile(r"想不起来|想不起|记不清|记不住|忘记|忘了|让我想|我想想|我得想|想一想|回想|记错")
_RECALL = re.compile(
    r"(?:还|一直|我|仍然|依然)记得|印象很深|想当年|那时候|记忆里|小时候|那时我们|以前我们|怀念"
)
_TURN = re.compile(r"才发现|没想到|竟然|原来是|闹了.{0,3}笑话|说起来好笑|出乎意料")
_DARK = re.compile(
    r"害怕|恐惧|难过|痛苦|悲伤|失望|生气|担心|愤怒|讨厌|受伤|难受|伤心|哭|眼泪|去世|离世|死|事故|危险|再也|失去|倒霉|糟糕|不幸|分手|不开心|不高兴|严肃|病|着火|被骗|故障|损失"
)
_INVITE = re.compile(r"你(?:们)?(?:猜|觉得|说呢|想听|怎么看)|猜一猜|好不好|猜猜")


@dataclass(frozen=True)
class Cue:
    start: int
    stop: int
    action: str
    warmth: float


def local_cues(text):
    """Conservative soft overrides on a neutral line. Never assign laughter to a question alone."""
    offset = 0
    cues = []
    previous_dark = False
    for m in re.finditer(r"[^。！？!?；;\n]+[。！？!?；;\n]*", text):
        words = m.group()
        n = count_syllables(words)
        if not n:
            continue
        dark = bool(_DARK.search(words))
        invite = _INVITE.search(words)
        check = _LOOK.search(words)
        search = _SEARCH.search(words)
        recall = _RECALL.search(words)
        turn = _TURN.search(words)
        lead = 0
        kind = "plain"
        strength = 0.0
        if check:
            kind = "check"
            lead = check.start()
        elif search:
            kind = "search"
            lead = max(0, search.start() - 2)
            if re.search(r"(?:我|自己).{0,6}怎么.{0,6}忘", words) and ("？" in words or "?" in words):
                strength = 0.48
        elif invite or re.search(r"[？?]", words):
            kind = "invite"
            strength = 0.60 if invite else 0.0
            lead = invite.start() if invite else max(0, len(words) - 8)
        elif turn:
            lead = turn.start()
            kind = "notice"
            # A discovery can be entirely serious. The warm interpretation needs prior narrative context.
            if any(q.action == "recall" and offset - q.stop < 50 for q in cues) or "笑" in words:
                strength = 0.60
        elif recall and not re.search(r"不记得|别记得|记得(?:要|把|提醒|带|做|去|来|按|发|先|帮)", words):
            kind = "recall"
            lead = max(0, recall.start() - 4)
            strength = 0.42
        if dark or previous_dark:
            strength = 0.0
        if dark:
            kind = "plain"
        if kind != "plain":
            cues.append(
                Cue(offset + min(n - 1, count_syllables(words[:lead])), offset + n, kind, strength)
            )
        offset += n
        previous_dark = dark
    return tuple(cues)


class Intention:
    """Preserve a response while the cursor stops. Never restart it on an ASR revision."""

    def __init__(self, plan, text, scored=False):
        self.auto = plan.affect_source == "text" and not scored
        self.cues = local_cues(text) if self.auto else ()
        self.keys = plan.affect_keys or ((0, plan.affect),)
        self.cursor = -1.0
        self.age = 0.0
        self.departed = False
        self.current = -1
        self.index = 0
        self.side = 1 if plan.gaze_seed & 1 else -1
        self.comfort = float(
            self.auto and plan.discourse_cues.get("gaze_reassure", False) and not _DARK.search(text)
        )
        self.gaze = np.zeros(3)
        self.explicit = scored

    def step(self, syllable, phase, rest):
        if syllable >= 0:
            self.cursor = max(self.cursor, float(syllable + phase))
        while self.index + 1 < len(self.keys) and self.cursor >= self.keys[self.index + 1][0]:
            self.index += 1
        while self.current + 1 < len(self.cues) and self.cursor >= self.cues[self.current + 1].start:
            self.current += 1
            self.age = 0.0
            self.departed = False
        self.age += 1 / 30
        cue = self.cues[self.current] if self.current >= 0 else None
        a = self.keys[self.index][1]
        joy, trust, fear, surprise, sad, disgust, anger, anticipation = a[:8]
        restraint = a[11]
        negative = max(fear, sad, disgust, anger)
        warm = max(joy, 0.32 * trust, 0.29 * self.comfort)
        brow = 0.34 * max(surprise, anticipation)
        knit = 0.29 * max(fear, anger, disgust)
        look = tilt = nod = 0.0
        focus = x = y = 0.0
        t = self.age
        # Aligner can advance one syllable into the next sentence on a vowel tail.
        # Hold through that margin, including silence. Once released, never re-arm this cue.
        if cue and self.cursor >= cue.stop + 1.05:
            self.departed = True
        if cue and not self.departed and max(a[:8]) < 0.28:
            # End an unattended reaction even if alignment sticks on a final syllable.
            u = max(0.0, (self.cursor - cue.start) / (cue.stop - cue.start))
            held = math.exp(-max(0.0, t - max(3.1, (cue.stop - cue.start) * 0.33 + 1.0)) * 0.84)
            accent = ease(t / 0.24) * math.exp(-max(0.0, t - 0.35) * 2.2)
            warm = max(warm, cue.warmth * held * ease((t - 0.08) / 0.50) * (0.74 + 0.26 * ease(u)))
            if cue.action == "invite":
                brow += held * (0.40 + 0.50 * accent + 0.24 * ease(u))
                tilt = 0.85 * held
                focus = 0.86 * held * math.exp(-max(0.0, rest - 1.25))
            elif cue.action == "check":
                # Reading redirects a fixation first. The head follows with a slower response.
                dwell = (
                    ease((t - 0.35) / 0.36)
                    * (1.0 - ease((rest - 2.0) / 0.58))
                    * math.exp(-max(0.0, t - 5.4))
                )
                scan = ease((rest - 0.34) / 0.58) - ease((rest - 1.23) / 0.44)
                focus, x, y = 0.93 * dwell, (4.2 - 2.5 * scan) * self.side, -8.0 - 0.85 * scan
                look = dwell
                knit += (0.50 + 0.25 * scan) * dwell
                brow += 0.48 * accent + 0.54 * ease((rest - 1.66) / 0.42) * (
                    1.0 - ease((rest - 2.32) / 0.64)
                )
            elif cue.action == "search":
                dwell = ease(t / 0.24) * (1.0 - ease((t - 1.0) / 0.57))
                focus, x, y = 0.80 * dwell, 6.6 * self.side, -3.6
                knit += 0.62 * dwell
                brow += 0.44 * held * ease((t - 0.65) / 0.5)
                tilt = -0.63 * dwell
            elif cue.action == "notice":
                brow += 0.94 * accent
                nod = accent
                tilt = 0.66 * held * ease(t / 0.58)
                focus = 0.66 * held
            else:
                tilt = -0.5 * held
                brow += 0.42 * accent
        # The previous manner can continue briefly into a quiet response, then release.
        carry = math.exp(-max(0.0, rest - 0.55) / 1.45)
        warm = max(0.0, warm - 0.95 * negative) * (1.0 - 0.62 * restraint) * carry
        if self.explicit:
            warm = 0.0
        target = np.array([focus, focus * x, focus * y])
        self.gaze += 0.40 * (target - self.gaze)
        return np.array(
            [warm, brow * carry, knit, look, tilt * self.side * carry, nod, negative]
        ), self.gaze.copy()
