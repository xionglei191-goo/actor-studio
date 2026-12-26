"""Offline provider contracts. These tests cannot submit speech to a cloud service."""
from contextlib import contextmanager
import os
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree

import httpx
import numpy as np

from runtime.azure_voice import AzureVoice, DEFAULT_VOICE, ssml
from runtime.speech_alignment import analysis_packets
from runtime.voice import configured_voice, speech_stream


@contextmanager
def response(status=200, parts=()):
    class Fake:
        status_code = status
        def iter_bytes(self, size):
            yield from parts
    yield Fake()


class AzureContract(TestCase):
    def setUp(self):
        settings = patch.dict(os.environ, {"SPEECH_KEY": "not-a-real-key", "SPEECH_REGION": "eastasia",
                                           "ACTOR_TTS_PROVIDER": "azure-neural", "ACTOR_AZURE_VOICE": DEFAULT_VOICE})
        settings.start()
        self.addCleanup(settings.stop)
        client = patch("runtime.azure_voice.httpx.stream")
        self.http = client.start()
        self.addCleanup(client.stop)

    def test_key_alone_does_not_select_cloud(self):
        with patch("runtime.voice.Voice") as local:
            del os.environ["ACTOR_TTS_PROVIDER"]
            self.assertIs(configured_voice(), local.return_value)
        self.http.assert_not_called()

    def test_config_does_not_make_requests_or_accept_host_injection(self):
        self.assertIsInstance(configured_voice(), AzureVoice)
        for invalid in ("", "https://example.org", "region.test", "a@b", "a/b", "b:9"):
            with patch.dict(os.environ, SPEECH_REGION=invalid), self.assertRaises(ValueError):
                configured_voice()
        with patch.dict(os.environ, ACTOR_AZURE_VOICE='abc"/>'), self.assertRaises(ValueError):
            configured_voice()
        self.http.assert_not_called()

    def test_fragmentation_and_ssml_only_speak_current_line(self):
        samples = np.arange(-9256, 8519, dtype="<i2")
        data = samples.tobytes()
        self.http.return_value = response(parts=(data[:1], data[1:9], data[9:5001], data[5001:]))
        cancel = Event()
        line = "甲 & 乙 <break/> 的回答"
        source = speech_stream(configured_voice(), line, "这个前文不发送", 3, cancel,
                               instruct_override="略带笑意，不能发送原始指令")
        packets = list(analysis_packets(source, cancel))
        self.assertEqual([(len(x), r, f) for x,r,f in packets],[(7680,24000,False),(7680,24000,False),(2415,24000,True)])
        np.testing.assert_array_equal(np.concatenate([p[0] for p in packets]), samples.astype("f") / 32768)
        args = self.http.call_args
        self.assertEqual(args.args[1],"https://eastasia.tts.speech.microsoft.com/cognitiveservices/v1")
        self.assertFalse(args.kwargs["follow_redirects"])
        self.assertFalse(args.kwargs["trust_env"])
        self.assertEqual(args.kwargs["headers"]["X-Microsoft-OutputFormat"],"raw-24khz-16bit-mono-pcm")
        body = ElementTree.fromstring(args.kwargs["content"])
        self.assertEqual("".join(body.itertext()),line)
        self.assertEqual(body[0][0].get("style"), "cheerful")
        self.assertEqual(len(body[0][0]),0)

    def test_cancel_error_and_missing_or_incomplete_pcm(self):
        cancel = Event()
        cancel.set()
        self.assertEqual(list(speech_stream(configured_voice(), "停下", "", 0, cancel)), [])
        self.http.assert_not_called()
        self.http.return_value = response(parts=(b"\x10\x00",b"\x11\x00"))
        cancel.clear()
        source = speech_stream(configured_voice(), "早上好。", "nothing", 0, cancel)
        next(source)
        cancel.set()
        self.assertEqual(list(source),[])
        for fake in (response(401), response(302), response(200), response(parts=(b"\x00",))):
            self.http.return_value = fake
            with self.assertRaises(RuntimeError) as exc:
                list(configured_voice().stream("你好。"))
            self.assertNotIn("not-a-real-key", str(exc.exception))
        self.http.side_effect = httpx.ConnectTimeout("not-a-real-key")
        with self.assertRaisesRegex(RuntimeError, "^微软语音连接中断$"):
            list(configured_voice().stream("你好。"))

    def test_other_voice_does_not_inherit_xiaoxiao_styles(self):
        plain = ssml("好呀。", "zh-CN-YunxiNeural", "略带笑意")
        self.assertNotIn(b"express-as",plain)
        self.assertNotIn(b"express-as",ssml("好呀。",DEFAULT_VOICE,"不要带笑意"))
