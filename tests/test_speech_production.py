import ctypes as ct
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from runtime.voice import place_prompt_weights_on_cpu, prefetch_speech
from runtime.native_voice import NativeVoice


class SpeechProductionTests(unittest.TestCase):
    def test_native_stream_owns_its_audio_and_releases_an_interrupted_line(self):
        ended = threading.Event()
        release = threading.Event()
        stop = threading.Event()
        inputs = []

        def speak(handle, text, instruction, seed, limit, cancel, output):
            inputs.append((text.decode(), instruction.decode(), seed, limit))
            buffer = (ct.c_float * 2)(.2, .4)
            output(buffer, 2, None)
            buffer[0] = 0  # The native codec is free to reuse its memory immediately.
            if seed == 23:
                release.wait(2)
                if cancel(None):
                    ended.set()
                    return -5
            return 0

        voice = NativeVoice.__new__(NativeVoice)
        voice._handle, voice._lock = 1, threading.Lock()
        voice._lib = SimpleNamespace(studio_voice_speak=speak)
        stream = voice.stream("等等。", "小声地说", 23, 48, stop)
        block, rate = next(stream)
        stop.set()
        release.set()
        self.assertEqual(list(stream), [])
        self.assertTrue(ended.is_set())
        self.assertEqual(rate, 24000)
        np.testing.assert_array_equal(block, np.array([.2, .4], dtype=np.float32))
        self.assertEqual(len(list(voice.stream("来了。", "轻快地说", 24, 64))), 1)
        self.assertEqual(inputs, [("等等。", "小声地说", 23, 48), ("来了。", "轻快地说", 24, 64)])

    def test_warm_worker_survives_a_closed_utterance(self):
        calls = []

        def source():
            try:
                for block in (1, 2):
                    calls.append(threading.current_thread())
                    yield np.array([block]), 24000
            finally:
                calls.append(threading.current_thread())

        with ThreadPoolExecutor(max_workers=1) as worker:
            first = prefetch_speech(source(), threading.Event(), worker)
            next(first)
            first.close()
            replay = list(prefetch_speech(source(), threading.Event(), worker))
        self.assertEqual([int(block[0]) for block, _ in replay], [1, 2])
        self.assertEqual(len(set(calls)), 1)
        self.assertIsNot(calls[0], threading.current_thread())

    def test_host_prompt_lookup_returns_the_exact_rows_on_the_decode_device(self):
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        table = torch.nn.Embedding(31, 8, padding_idx=0, device=device, dtype=torch.bfloat16)
        talker = SimpleNamespace(text_embedding=table, get_text_embeddings=lambda: table)
        codec = SimpleNamespace(encoder=torch.nn.Linear(4, 4, device=device),
                                decoder=torch.nn.Linear(4, 4, device=device))
        backend = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(talker=SimpleNamespace(model=talker))),
                                  speech_tokenizer=SimpleNamespace(model=codec))
        ids = torch.tensor([[0, 8, 30], [2, 8, 0]], device=device)
        expected = table(ids).detach()
        place_prompt_weights_on_cpu(backend)
        actual = talker.text_embedding(ids)
        self.assertEqual(talker.text_embedding.weight.device.type, "cpu")
        self.assertEqual(codec.encoder.weight.device.type, "cpu")
        self.assertEqual(codec.decoder.weight.device, ids.device)
        self.assertEqual(actual.device, ids.device)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual, expected))

    def test_one_block_lookahead_preserves_order_and_shared_pcm(self):
        ready = [threading.Event() for _ in range(3)]
        closed = []
        worker_threads = []

        def source():
            reusable = np.zeros(2, dtype=np.float32)
            try:
                for index, event in enumerate(ready):
                    worker_threads.append(threading.get_ident())
                    reusable.fill(index)
                    event.set()
                    yield reusable[:1] if index == 2 else reusable, 24000
            finally:
                closed.append(threading.get_ident())

        stream = prefetch_speech(source(), threading.Event())
        first, rate = next(stream)
        self.assertTrue(ready[1].wait(2))
        self.assertFalse(ready[2].is_set())
        np.testing.assert_array_equal(first, [0, 0])
        self.assertEqual(rate, 24000)
        tail = list(stream)
        self.assertEqual([(pcm.tolist(), rate) for pcm, rate in tail], [([1, 1], 24000), ([2], 24000)])
        self.assertEqual(set(worker_threads), set(closed))
        self.assertNotIn(threading.get_ident(), worker_threads)

    def test_disconnect_joins_inflight_provider_before_next_utterance(self):
        stop = threading.Event()
        inside_next = threading.Event()
        closed = threading.Event()

        def source():
            try:
                yield np.zeros(1), 24000
                inside_next.set()
                self.assertTrue(stop.wait(2))
                yield np.ones(1), 24000
                self.fail("read past cancellation")
            finally:
                closed.set()

        stream = prefetch_speech(source(), stop)
        next(stream)
        self.assertTrue(inside_next.wait(2))
        stop.set()
        stream.close()
        self.assertTrue(closed.is_set())

    def test_provider_error_follows_preceding_audio(self):
        def source():
            yield np.zeros(1), 24000
            raise ValueError("provider failed")

        stream = prefetch_speech(source(), threading.Event())
        self.assertEqual(next(stream)[1], 24000)
        with self.assertRaisesRegex(ValueError, "provider failed"):
            next(stream)
