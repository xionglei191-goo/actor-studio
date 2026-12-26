"""Optional Azure Neural TTS. Speech text is sent only on explicit provider selection."""
import os
import re
from xml.sax.saxutils import escape

import httpx
import numpy as np


RATE = 24000
DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"


def manner(instruction):
    """Map one approved direction to a supported Xiaoxiao style, never copy a prompt."""
    if not instruction or re.search("随后|依次|不要|别笑|不笑|转折|克制笑意", instruction):
        return None
    for pattern, style in (("轻声关切|担心|温和|轻柔|低声", "gentle"),
                           ("喜悦|笑意|带笑|笑着", "cheerful"),
                           ("悲伤|难过|失落", "sad"),
                           ("坚定|严肃|认真", "serious"),
                           ("平静|放松", "calm")):
        if re.search(pattern, instruction):
            return style
    return None


def ssml(text, voice, instruction):
    if not re.fullmatch(r"zh-CN-[A-Za-z0-9]+Neural", voice):
        raise ValueError("请使用普通话神经语音名称")
    if not text.strip() or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", text):
        raise ValueError("合成文本包含无效字符")
    payload = escape(text)
    # Style inventories differ by voice. Fall back to plain SSML for other speakers.
    style = manner(instruction) if voice == DEFAULT_VOICE else None
    if style:
        payload = f'<mstts:express-as style="{style}" styledegree="0.65">{payload}</mstts:express-as>'
    return ('<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
            'xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="zh-CN">'
            f'<voice name="{voice}">{payload}</voice></speak>').encode("utf-8")


class AzureVoice:
    def __init__(self):
        region = os.getenv("SPEECH_REGION", "").strip().lower()
        self._key = os.getenv("SPEECH_KEY", "").strip()
        if not re.fullmatch(r"[a-z][a-z0-9]{1,31}", region) or not re.fullmatch(r"[!-~]+", self._key):
            raise ValueError("Azure 神经语音需要有效的 SPEECH_REGION 和 SPEECH_KEY")
        self.speaker = os.environ.get("ACTOR_AZURE_VOICE", DEFAULT_VOICE)
        ssml("检查", self.speaker, None)
        self._url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"

    def stream(self, text, context="", seed=17, instruct_override=None, *, cancelled=None):
        # Send only the current line. No microphone signal, prior turns or model prompt.
        if cancelled is not None and cancelled.is_set():
            return
        headers = {"Ocp-Apim-Subscription-Key": self._key,
                   "Content-Type": "application/ssml+xml",
                   "X-Microsoft-OutputFormat": "raw-24khz-16bit-mono-pcm",
                   "User-Agent": "ActorStudio"}
        tail, count = b"", 0
        try:
            with httpx.stream("POST", self._url, headers=headers, content=ssml(text, self.speaker, instruct_override),
                              follow_redirects=False, trust_env=False, timeout=httpx.Timeout(10., connect=4.)) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"微软语音合成失败，HTTP {r.status_code}")
                for block in r.iter_bytes(4096):
                    if cancelled is not None and cancelled.is_set():
                        return
                    buf = tail + block
                    end = len(buf) // 2 * 2
                    tail = buf[end:]
                    if end:
                        count += end // 2
                        if count > RATE * 120:
                            raise RuntimeError("返回的语音超过时长限制")
                        yield np.frombuffer(buf[:end], "<i2").astype("f") / 32768, RATE
        except httpx.HTTPError:
            raise RuntimeError("微软语音连接中断") from None
        if tail or not count:
            raise RuntimeError("微软语音返回的采样不完整")
