"""A private, short Chinese reply. Only a user-started conversation loads this model."""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time

import httpx

from runtime.dialogue_intent import listen_request, mixed_outcome, personal_strain
from runtime.rig import ROOT


DEFAULT_MODEL = ROOT / ".cache/dialogue/qwen2.5-1.5b-instruct-q4_k_m.gguf"
CUDA_FREE_MIB = 3072
STAGE_RESERVE_MIB = 1024
SYSTEM = (
    "你是个语气自然、细心的中文聊天伙伴。面对面接着对方刚说的话，只说一句简短的普通话。"
    "听清细节再回应，口语化，不要照抄对方的话，不必每次都提问。"
    "别编造你们的经历。听不清就问清楚。不要写人物名、动作、表情或解释。尽量在二十个字以内。"
)

# Only explicit recall, never a new request to calculate, estimate or make plans.
_RECALL = re.compile(r"记得|刚才.{0,9}说|说好|说过|来着")
_MEETING = re.compile(r"(?:咱们|咱俩|我们|你和我|我和你|你跟我|我跟你).{0,18}(?:见面|见过|见了面|碰过面|碰面)")
_VISION = re.compile(r"(?:^|[，,。]|你)(?:现在|这边|还|真|真的|能不能|能|可以|有没有){0,3}"
                     r"(?:看得见|看到|看见|看得到)我")
_NUMBER = r"[零〇一二两三四五六七八九十百千万半\d]+"
_CLOCK_ONLY = re.compile(
    r"(?P<day>今天|明天|后天|昨天|(?:周|星期|礼拜)[一二三四五六日天])?"
    r"(?P<period>凌晨|早上|早晨|上午|中午|下午|傍晚|晚上)?"
    r"(?:[01]?\d|2[0-3]|[一二两三四五六七八九十零〇]{1,3})"
    r"(?:点(?P<minute>半|整|[一三]刻|[零〇一二两三四五六七八九十\d]{1,3}分?)?|(?P<digital>[:：][0-5]\d))"
)
_DAY = rf"(?:上|下|这)?(?:周|星期|礼拜)[一二三四五六日天]|{_NUMBER}号"
_TIME = rf"(?:凌晨|早上|早晨|上午|中午|下午|傍晚|晚上)?{_NUMBER}(?:点(?:半|整|[一三]刻|{_NUMBER}分?)?|[:：]\d\d)"
_RECALL_TYPES = (
    (r"哪天|哪一天|周几|星期几|礼拜几|几号", _DAY),
    (r"几点|什么时[候间]|哪个时间", _TIME),
    (r"多久|多长时间|几(?:天|周|年|个月|小时|分钟)|多少(?:天|周|年|个月|小时|分钟)",
     rf"{_NUMBER}(?:个半?|半)?(?:秒钟?|分钟|小时|天|星期|周|个月|年)(?:半)?"),
    (r"多少钱|几块|几元|价格|费用", rf"{_NUMBER}(?:[.点]{_NUMBER})?(?:元|块钱?|美元|欧元)"),
)


_ADDRESS_QUESTION = re.compile(
    r"(?:那|那么)?(?:(?:以后|平时|现在|[下这][次回]|到时候)[^你我，。？！]{0,5})?"
    r"你(?:以后|平时|现在|下次)?(?:会|想|要|可以|打算|准备|应该|该)?"
    r"(?:(?:怎么|如何)(?:称呼|叫)我|叫我什么(?:名字)?)[呀啊呢吗吧]*[?？]?"
)
_NAME_QUESTION = re.compile(
    r"(?:你(?:还)?(?:知道|记得|记不记得|知不知道))?我(?:叫什么(?:名字)?|的名字(?:是|叫)什么)[呀啊呢吗]*[?？]?"
)
# Bare 叫 can also introduce an action. Only accept short, explicit introductions.
_SHORT_ADDRESS = r"(?:[小老阿][\u3400-\u9fff]|[\u3400-\u9fff](?:老师|师傅|医生|姐|哥|总))"
_INTRODUCTION = re.compile(
    r"我的名字(?:是|叫)([\u3400-\u9fff]{2,4})|"
    r"我叫(?!外卖|快递|出租车|了|过|你|他|她|什么)([\u3400-\u9fff]{2,3})(?<![了吗呢吧])"
)
_PREFERENCE = re.compile(
    r"(?:以后|平时)?请?你?(?:以后|可以|直接)?就?"
    rf"(?:称呼我为?([\u3400-\u9fff]{{1,4}}?)吧?|叫我({_SHORT_ADDRESS})吧?|"
    r"叫我([\u3400-\u9fff]{1,4})(?:就行了?|就好))"
)


def address_reply(heard, memory):
    """Keep the user's name and preferred form of address distinct, scoped to this exchange."""
    line = re.sub(r"\s+", "", heard).rstrip("。.")
    if re.search(r"[“”「」\"：:说问他她]|如果|比如|假如", line):
        return None
    *prefix, question = re.split(r"[，,。！!]", line)
    actual = _NAME_QUESTION.fullmatch(question)
    if not (actual or _ADDRESS_QUESTION.fullmatch(question)):
        return None
    name = preferred = None
    for text in [user for user, _ in list(memory)[-4:]] + prefix:
        text = re.sub(r"\s+", "", text).rstrip("。！!.")
        text = re.sub(r"^(?:你好|您好|嗨)[，,。！!]+", "", text)
        if re.search(r"(?:别|不要|不用|不许|不再|不是|不)(?:再)?(?:叫我?|称呼|我的名字)", text):
            name = preferred = None
            continue
        if match := _INTRODUCTION.fullmatch(text):
            name = match[1] or match[2]
            preferred = None
        elif match := _PREFERENCE.fullmatch(text):
            preferred = match[1] or match[2] or match[3]
    if actual:
        return f"你说你叫{name}，对吗？" if name else "我还不确定，你叫什么名字呀？"
    if preferred or name:
        return f"我叫你{preferred or name}，好吗？"
    return "你希望我怎么称呼你呀？"


_REVISION = re.compile(r"(?:改[到在成为至]|换[到成]|推迟到|提前到|更正为)\s*"
                       rf"(?P<day>{_DAY})?(?P<time>{_TIME})?[了啦。！! ]*$")
_TENTATIVE = re.compile(r"吧|吗|[？?]|如果|要是|可能|也许|或者|还是|不要|不想|没改|别改|不能|可以|打算|考虑|[说“「他她]")


def _confirmed_change(text):
    revision = _REVISION.search(text)
    if (revision and not _TENTATIVE.search(text)
            and not re.search(r"(?:不|没|别|没有|无需|拒绝)$", text[:revision.start()])):
        return revision
    return None


def recall(heard, memory):
    """Return a single verbatim user fact, or abstain when multiple values compete."""
    if not _RECALL.search(heard):
        return None
    for question, pattern in _RECALL_TYPES:
        if not re.search(question, heard):
            continue
        facts = set()
        unit = {_DAY: "day", _TIME: "time"}.get(pattern)
        for user, _ in list(memory)[-4:]:
            found = set(re.findall(pattern, user))
            # Only a definite correction to a day or time supersedes a prior
            # mention. A suggestion, alternative, or reported quote is ambiguous.
            if unit and (revision := _confirmed_change(user)) and revision[unit]:
                facts.clear()
                found = {revision[unit]}
            facts.update(found)
        if len(facts) == 1:
            return facts.pop()
        return ""
    return None


def spoken_line(raw: str) -> str:
    """Keep only complete, speakable text. No model output is treated as a stage direction."""
    text = re.sub(r"^(?:助手|助理|我|回答|回复|assistant)\s*[：:]\s*", "", raw.strip(), flags=re.I)
    text = re.sub(r"（[^（）]*）|\([^()]*\)|【[^【】]*】|\*[^*]*\*", "", text)
    # Pictographs, variation selectors and joined emoji carry no speech
    # timing. Keep numbers, currencies and punctuation for the synthesizer.
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0E\uFE0F\u200D\u20E3]", "", text)
    text = text.strip(" \t\r\n“”\"「」")
    text = re.split(r"[\r\n]|(?:用户|对方|助手)[：:]", text, 1)[0].strip()
    if (not text or re.search(r"[<>{}\[\]#*]|https?://", text)
            or not re.search(r"[\u3400-\u9fff]", text)):
        raise ValueError("回答缺少可朗读的内容")
    if len(text) > 42:
        parts = re.split(r"(?<=[。？！?!])", text)
        text = parts[0].strip()
        if len(text) > 42:
            raise ValueError("回答过长")
    return text


_VOCATIVE = re.compile(r"(?:^|[，,。！ ])(爸(?:爸)?|妈(?:妈)?|哥(?:哥)?|姐(?:姐)?|老师|师傅)[，, ]+[您你]")
_FICTION = re.compile(r"如果|假如|假设|比如|举例|演一|演戏|扮演|台词|写一|小说|故事|翻译|转述|[“「：]")
_SHARED = re.compile(r"(?:咱们|咱俩|我们|你和我|我和你|你跟我|我跟你).{0,14}一起.{0,8}(?:去|吃|喝|逛|散步|旅行|看电影)")
_PERSONAL = re.compile(r"^(?:那)?你(?:自己|本人|以前|最近|之前|曾经|小时候|今天|昨天|还|真的|有|有没有){0,3}"
                       r"(?:去过|出过门|出去玩|见过真正的|吃过|喝过|玩过|看过(?:什么|哪些|哪部)?电影)")
_ONSITE = re.compile(
    r"^(?:那|那么|请)?你(?:能不能|能|可以|可不可以|方便|能否|帮我|替我)"
    r"(?:过来|到|来|去|帮我|替我|现在|一下|一趟|给我|顺便|在){0,4}"
    r"(?:[\u3400-\u9fff]{0,6}(?:接我(?!的|说|下)|送我回|帮我搬)|[\u3400-\u9fff]{1,6}(?:站|口|场|楼下|家)等我|"
    r"(?:买|搬)(?:来|走|过来|个|一|杯|点|份|两|些|下|给我)|取(?:走|来|回|[个件一两下]{0,2}(?:快递|包裹|行李|外卖|票)))"
)
_ASK = re.compile(r"[?？吗]|怎么|如何|教我|建议一下|给我(?:点|个|一些|个好)?建议|帮我(?:想|分析|找)|"
                  r"你(?:觉得|认为|说说)|该不该|有没有办法|能不能|可不可以|换个话题|说点别的")
_ADVICE = re.compile(r"(?:你|我们)(?:可能|也|还|或许|还是|真的|不妨|都|可以再)*(?:应该|需要|可以|最好|得|要|必须|不妨)|"
                     r"(?:^|[，。！； ])(?:不如|别再|试试|试着|建议|多(?:去|看|留意|关注|尝试|参加|问|找|学|跟|练习)|"
                     r"(?:可以|不妨)试?|记得|要多|需要|先去|加油|耐心等|保持|调整一下|换个角度|请稍后)")


def _listen_only(heard, memory):
    """An explicit speaking preference can survive the next breath, never a new request."""
    for line in [heard, *(user for user, _ in reversed(list(memory)[-4:]))]:
        if request := listen_request(line):
            return not _ASK.search(line[request.end():].strip("好行吗?？。 "))
        if _ASK.search(line):
            return False
    return False


def _support(heard, line, memory, listening):
    """Keep a useful acknowledgement before an unrequested instruction."""
    if not (listening or personal_strain(heard)) or _ASK.search(heard):
        return line
    match = _ADVICE.search(line)
    unanswered = re.search(r"没(?:有)?(?:收到|等到)?(?:回复|回音|回应|答复)", heard)
    if not match and not (unanswered and re.search(r"可能是|也许|大概|我也|我这边", line)):
        return line
    prefix = line[:match.start()].rstrip("，,。； ") if match else ""
    if (len(prefix) >= 4 and not re.search(r"可能|也许|大概|可是|但是|所以|因为|如果|[？?]", prefix)
            and re.search(r"辛苦|难|累|不容易|真|理解|遗憾|失落|心疼|委屈|不甘心", prefix)):
        return prefix + "。"
    previous = memory[-1][1] if memory else ""
    if unanswered and "等不到回音" not in previous:
        return "等不到回音，确实挺难熬的。"
    if ("迷茫" in heard or "没底" in heard) and "心里没个底" not in previous:
        return "心里没个底，确实不好受。"
    return "嗯，我在听。" if previous != "嗯，我在听。" else "你说，我听着呢。"


_PROMISE = re.compile(r"我(?:会|一定|可以|马上|这就|去){0,2}(?:(?:准时|按时)(?:到|出发)|过去接你|过去找你|去接你)|"
                      r"(?:我们|咱们|我和你)[^，。？]{0,12}(?:碰面|见面|点半?见|一起出发|一起去)")
_BIOGRAPHY = re.compile(r"(?:^|[，,。！! ])我(?:也|以前|曾经|原来){0,2}(?:小时候|从小|上学时|老家在|"
                        r"出生在|出生于|去过|(?:是|在)(?!说|问|听|想)[^，。！？我你他她]{1,8}长大(?:的|了|[，。！]|$))")


def _grounded(heard, line):
    """A suggested reply must not turn the actor into a relative or a physical participant."""
    if _FICTION.search(heard) or re.search(r"[“「『]|如果|假如|比如", line):
        return line
    # Keep independent observations without borrowing a life story from
    # the speaker. Explicit role play is handled before this point.
    if _BIOGRAPHY.search(line):
        line = "".join(part for part in re.split(r"(?<=[。！？!?])", line)
                       if not _BIOGRAPHY.search(part)).strip()
        if not re.search(r"[\u3400-\u9fff]", line):
            return "我没有这样的亲身经历。"
    if re.search(r"我(?:就是|是)[你您]的?(?:儿子|女儿|爸爸|妈妈|哥哥|姐姐|弟弟|妹妹)", line):
        return "我在这儿陪你聊天呢。"
    if _ASK.search(heard) or re.search(r"提醒|约个|定个|算算|推荐|安排一下", heard):
        return line
    # Finishing a process does not establish its result.
    if (re.search(r"做完|考完|结束了?", heard) and re.search(r"通过了|很成功|成功了|被录取|康复了", line)
            and not re.search(r"通过|成功|录取|康复|顺利|赢|好消息", heard)
            and not re.search(r"希望|祝你|[？?]|不|没", line)):
        return "现在情况怎么样？"
    if re.search(r"或者|还是|要么", heard) and re.search(r"约|安排|见面|碰面|出发", heard):
        if re.search(_DAY + "|" + _TIME, line) and not re.search(r"还是|或者|要么|[？?]", line):
            return "时间还没定下来，对吧？"
    times = list(_CLOCK_ONLY.finditer(heard))
    if len(times) == 1 and _confirmed_change(heard) and _CLOCK_ONLY.search(line) and times[0][0] not in line:
        return f"嗯，改到{times[0][0]}了。"
    # A bare time answers a question. It does not make an appointment
    # with the actor, even if the reply omits the first-person pronoun.
    if len(times) == 1 and times[0][0] == heard.strip(" 。.!！"):
        if re.search(_TIME + r"见[吧啦呀啊。！!]*$|我(?:会|一定)?(?:按时|准时)的?[。！!]*$", line):
            return f"嗯，{times[0][0]}。"
    if _PROMISE.search(line) and not re.search(r"不|没|无法|[？?]", line):
        if len(times) == 1:
            return f"嗯，{times[0][0]}。"
        return "嗯，我听到了。"
    return line


def spoken_turn(heard: str, raw: str) -> str:
    """Keep one spontaneous exclamation, preferring the phrase grounded in the user's words."""
    line = spoken_line(raw)
    # A title used to address the actor is not the partner's name. Drop
    # only a mirrored standalone vocative, preserving a real family reference.
    if (title := _VOCATIVE.search(heard)) and not re.search(r"[“”「」\"：:说问他她]", heard[:title.start()]):
        word = title[1]
        names = (word[0], word[0] * 2) if word[0] in "爸妈哥姐" else (word,)
        if word[0] in "爸妈":
            names += ("儿子", "女儿", "闺女")
        parts = re.split(r"[，,]", line)
        if len(parts) > 1:
            rest = None
            if parts[0].strip() in names:
                rest = "，".join(parts[1:]).lstrip()
            elif parts[-1].strip(" 。！!") in names:
                rest = "，".join(parts[:-1]).rstrip() + "。"
            if rest and re.search(r"[\u3400-\u9fff]", rest):
                line = rest
    # A standalone time can be distorted even in a one-line acknowledgement.
    # Keep natural reactions that mention no time. Never rewrite calculations,
    # open questions, alternative times, or statements with additional context.
    stamp = re.sub(r"\s+", "", heard).rstrip("。.")
    clock = _CLOCK_ONLY.fullmatch(stamp)
    if clock and any(clock.groups()):
        times = {m.group() for m in _CLOCK_ONLY.finditer(re.sub(r"\s+", "", line))}
        if times and stamp not in times:
            return f"嗯，{stamp}。"
    if re.search(r"[？?]|吗|么|如何|能否|应该|能不能|可不可以|要不要|帮|请|建议|推荐|"
                 r"给我|你觉得|你看|想听|鼓励|安慰|祝福|提醒|教我|用英语|翻译|[a-zA-Z]", heard):
        return line
    pair = re.fullmatch(r"([^。？！!?]{3,14}[！!])\s*([^。？！!?]{2,18}[！!。])", line)
    if not pair:
        return line
    first, rest = pair.groups()
    # Mixed language is valid in requests, names and quotes. Only remove
    # a repeated social reaction, never an arbitrary second sentence.
    if not re.search(r"好|棒|恭喜|祝贺|开心|高兴|厉害|精彩|漂亮|真行|了不起|不错|太赞", first):
        return line
    if re.fullmatch(r"(?:congrat(?:s|ulations)|great(?: job)?|bravo|well done|awesome|amazing)[！!。]", rest, re.I):
        return first
    if not re.fullmatch(r"[\u3400-\u9fff]{2,14}[！!。]", rest):
        return line

    def shared(phrase):
        return any(phrase[i:i+2] in heard for i in range(len(phrase) - 2))

    if shared(rest) and not shared(first) and rest.startswith(("恭喜", "祝贺")):
        return rest
    if re.fullmatch(r"(?:继续|保持|加油|再接再厉|好好|不要放弃|别放弃)"
                    r"(?:保持|坚持|加油|努力|奋斗|下去|哦|吧|呀|啊|哟|呢)*[。！!]", rest):
        return first
    return line


def _acting(heard, memory):
    """Only an explicit request to act can extend make-believe into a later turn."""
    for text in [heard, *(u for u, _ in reversed(list(memory)[-4:]))]:
        if re.search(r"不演|别演|结束|出戏|说真的|换个话题|不玩了|现实中", text):
            return False
        if re.search(r"^(?:好[啊呀]?[，,]|那|我们|咱们|现在|来|请你|你来|一起)*(?:演一段|扮演|角色扮演|演场戏)", text):
            return True
    return False


def messages(heard: str, memory: list[tuple[str, str]]) -> list[dict]:
    rows = [{"role": "system", "content": SYSTEM}]
    # A barge-in may change topics. Keep prior user facts for explicit recall,
    # but never concatenate an abandoned turn with a fresh question.
    for user, answer in memory[-4:]:
        if answer:  # No assistant transcript if playback was interrupted.
            if _ASK.search(heard) and listen_request(user):
                # A new question releases an earlier request to only listen.
                # Preserve facts and keep the original exchange in memory.
                user = "，".join(part for part in re.split(r"[，,。！!]", user)
                                  if part.strip() and not listen_request(part))
                if not user:
                    continue
            rows.append({"role": "user", "content": user[-160:]})
            rows.append({"role": "assistant", "content": answer})
    rows.append({"role": "user", "content": heard[-240:]})
    return rows


def _available_devices(model):
    """Use spare VRAM only after TTS has warmed its own CUDA allocation."""
    torch = sys.modules.get("torch")
    mode = os.environ.get("ACTOR_REPLY_DEVICE", "auto").lower()
    if (mode not in ("auto", "stage")
            or Path(model) != DEFAULT_MODEL or torch is None or not torch.cuda.is_initialized()):
        return ("cpu",)
    try:
        free, _ = torch.cuda.mem_get_info(0)
    except (RuntimeError, OSError):
        return ("cpu",)
    # A 4-token warmup passed twice with <2 GiB free, then timed out on
    # the first live turn. Keep the full budget even on the integrated stage.
    return ("cuda", "cpu") if free >= CUDA_FREE_MIB * 1024**2 else ("cpu",)


def _driver_free_mib():
    """Cross-check a single Windows stage GPU without importing a second CUDA runtime."""
    if sys.platform != "win32" or "SystemRoot" not in os.environ:
        return None
    utility = Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
    try:
        result = subprocess.run([str(utility), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, timeout=1.5, check=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        # Do not assume that CUDA:0 is the first board on a multi-GPU host.
        value = result.stdout.strip()
        return int(value) if value.isdigit() else None
    except (subprocess.SubprocessError, OSError):
        return None


async def _stage_free_mib():
    import torch
    driver = await asyncio.to_thread(_driver_free_mib)
    free = torch.cuda.mem_get_info(0)[0] // 1024**2
    # With the engine on screen we have seen an apparent change from
    # 1.5 to 7 GiB across a single load. Don't trust that as spare capacity.
    if driver is None and sys.platform == "win32":
        raise RuntimeError("无法复核实景显存余量，改用 CPU 回答")
    if driver is not None and free > driver + 1024:
        raise RuntimeError("实景显存读数不一致，改用 CPU 回答")
    return free if driver is None else min(free, driver)


async def _check_stage_memory(initial_mib):
    """A single transient rise during residency changes is not usable headroom."""
    import torch
    for i in range(3):
        if i:
            await asyncio.sleep(.08)
        free = await _stage_free_mib() if i == 2 else torch.cuda.mem_get_info(0)[0] // 1024**2
        if free < STAGE_RESERVE_MIB or free > initial_mib + 256:
            raise RuntimeError("实景显存余量不足或波动过大，改用 CPU 回答")


class LocalReply:
    """One owned llama.cpp child, tied to one local microphone session."""

    def __init__(self):
        self.process = self.client = None
        self.device = None

    @staticmethod
    def paths():
        binary = os.environ.get("ACTOR_LLAMA_SERVER") or shutil.which("llama-server") or (
            "F:/LLM/llama.cpp-cuda/llama-server.exe")
        model = Path(os.environ.get("ACTOR_REPLY_MODEL", DEFAULT_MODEL))
        if not Path(binary).is_file():
            raise FileNotFoundError("请设置 ACTOR_LLAMA_SERVER 指向本机 llama-server")
        if not model.is_file():
            raise FileNotFoundError("缺少本地回答模型，请运行 python -m training.fetch_models --dialogue-only")
        return str(binary), str(model)

    @asynccontextmanager
    async def session(self):
        binary, model = self.paths()
        for device in _available_devices(model):
            async with AsyncExitStack() as scope:
                # Retry startup only. Once the microphone opens, an exception
                # belongs to that session and must never replay a conversation.
                try:
                    await scope.enter_async_context(self._start(binary, model, device))
                except (OSError, RuntimeError, ValueError, httpx.HTTPError):
                    if device == "cpu":
                        raise
                    continue
                self.device = device
                yield self
                return

    @asynccontextmanager
    async def _start(self, binary, model, device):
        stage_cuda = device == "cuda" and os.environ.get("ACTOR_REPLY_DEVICE", "").lower() == "stage"
        if stage_cuda:
            initial_mib = await _stage_free_mib()
            if initial_mib < CUDA_FREE_MIB:
                raise RuntimeError("实景可用显存不足，改用 CPU 回答")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        key = secrets.token_hex(24)
        cmd = [binary, "--model", model, "--alias", "actor", "--host", "127.0.0.1",
               "--port", str(port), "--api-key", key, "--offline", "--no-webui", "--no-slots",
               "--parallel", "1", "--ctx-size", "2048", "--threads", "4", "--threads-batch", "5",
               "--threads-http", "2", "--ubatch-size", "128", "--no-warmup", "--poll", "0", "--poll-batch", "0",
               "--device", "CUDA0" if device == "cuda" else "none",
               "--n-gpu-layers", "99" if device == "cuda" else "0", "--cache-ram", "0", "--log-disable"]
        # Inherited server arguments must not turn this private child into a public endpoint.
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("LLAMA_", "SPEECH_KEY"))}
        self.process = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",
                                         headers={"Authorization": "Bearer " + key},
                                         timeout=httpx.Timeout(12, connect=1), trust_env=False) as client:
                self.client = client
                deadline = time.monotonic() + 60
                while self.process.poll() is None and time.monotonic() < deadline:
                    try:
                        if (await client.get("/health")).status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(.08)
                else:
                    raise RuntimeError("本地回答模型没有启动")
                # Prime the instruction cache before the microphone starts.
                if stage_cuda:
                    # Exercise decoding as well as prefill before accepting
                    # the microphone. A slow shared GPU also needs a fallback.
                    async with asyncio.timeout(2.5):
                        await self._complete(messages("你好。", []), 4)
                    await _check_stage_memory(initial_mib)
                else:
                    await self._complete(messages("你好。", []), 1)
                yield self
        finally:
            self.client = None
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    await asyncio.to_thread(self.process.wait, timeout=4)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    await asyncio.to_thread(self.process.wait)
            self.process = self.client = self.device = None

    async def _complete(self, prompt, limit):
        r = await self.client.post("/v1/chat/completions", json={
            "model": "actor", "messages": prompt, "max_tokens": limit,
            "temperature": .35, "top_p": .85, "repeat_penalty": 1.08, "seed": 41,
            "stop": ["\n"], "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
        })
        r.raise_for_status()
        choice = r.json()["choices"][0]
        if limit > 1 and choice["finish_reason"] == "length":
            raise ValueError("回答没有完整结束")
        return choice["message"]["content"]

    async def answer(self, heard, memory):
        if _acting(heard, memory):
            return spoken_line(await self._complete(messages(heard, memory), 56))
        # The session receives audio only. Do not claim visual access or shared
        # physical experiences, even if a generated continuation sounds plausible.
        if re.search(r"吗|么|能不能|有没有|记得|是不是|[？?]", heard):
            if _VISION.search(heard) and not re.search(r"他|她|别人|如果|假如", heard):
                return "我只能听到你的声音，看不到画面。"
            if ((_MEETING.search(heard) or _SHARED.search(heard))
                    and re.search(r"以前|上[次回]|那天|昨天|前天|去年|见过|见了面|碰过面|碰面了|见面了", heard)
                    and not _FICTION.search(heard) and not re.search(r"明天|下次|以后|打算", heard)):
                return "我没法确认，你指的是哪一次？"
            if (_PERSONAL.search(heard) and not _FICTION.search(heard)
                    and not re.search(r"推荐|介绍|你觉得|怎么|如何|建议", heard)):
                if "电影" in heard:
                    return "我没亲自看过，不过可以帮你挑一部。"
                if re.search(r"去过|出去|出过门", heard):
                    return "我没法出门，只能在这儿陪你聊。"
                return "没有亲身体验过。你呢？"
        if mixed_outcome(heard):
            return "我没听准，后来怎么样了？"
        if _ONSITE.match(heard) and not _FICTION.search(heard) and not re.search(r"介绍|建议|怎么|如何|推荐|帮我想|发消息", heard):
            if memory and "我没法过去" in memory[-1][1]:
                return "这件事我也没法替你去做。"
            return "我没法过去，不过可以陪你一起想办法。"
        address = address_reply(heard, memory)
        if address is not None:
            return address
        fact = recall(heard, memory)
        if fact is not None:
            # Preserve units and fractional times exactly. Ask for confirmation
            # instead of turning a unique mention into a new assertion.
            return f"你说的是{fact}，对吗？" if fact else "我没记准，你能再说一遍吗？"
        listening = _listen_only(heard, memory)
        if listening and listen_request(heard):
            return "嗯，我听着呢。" if not memory or memory[-1][1] != "嗯，我听着呢。" else "好，你慢慢说。"
        answer = spoken_turn(heard, await self._complete(messages(heard, memory), 56))
        return _support(heard, _grounded(heard, answer), memory, listening)
