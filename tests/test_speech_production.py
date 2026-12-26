import ctypes as ct
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from runtime.voice import Voice, place_prompt_weights_on_cpu, prefetch_speech, prepare_voice_decoder, speech_stream
from runtime.native_voice import NativeVoice


class SpeechProductionTests(unittest.TestCase):
    def test_preset_text_rows_match_resident_embeddings_and_do_not_alias_the_file(self):
        import tempfile
        from pathlib import Path
        import torch
        from safetensors.torch import save_file
        from runtime.voice_step import MappedPrompt, _host_prompt

        table = torch.nn.Embedding(1031, 7, padding_idx=0, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.safetensors'
            save_file({'earlier': torch.ones(9), 'talker.model.text_embedding.weight': table.weight}, path)
            mapped = _host_prompt(path.parent, table)
            self.assertIsInstance(mapped, MappedPrompt)
            self.assertFalse(mapped.rows.flags.writeable)
            self.assertEqual(mapped.padding_idx, table.padding_idx)
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            for sample in ([[0, 7, 1030], [7, 9, 7]], [[], []], 2):
                ids = torch.tensor(sample, dtype=torch.int32, device=device)
                actual = mapped(ids)
                expected = table(ids.cpu()).to(device)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.device, ids.device)
                self.assertTrue(torch.equal(actual, expected))
                actual.zero_()
                self.assertTrue(torch.equal(mapped(ids), expected))
            for invalid in (-1, 1031):
                with self.assertRaises(IndexError):
                    mapped(torch.tensor([invalid]))
            with self.assertRaises(TypeError):
                mapped(torch.tensor([1.4]))
            del mapped

    def test_changed_or_absent_prompt_table_falls_back_to_detached_resident_rows(self):
        import tempfile
        from pathlib import Path
        import torch
        from safetensors.torch import save_file
        from runtime.voice_step import _host_prompt

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'model.safetensors'
            table = torch.nn.Embedding(1025, 8, dtype=torch.bfloat16)
            source = table.weight.detach().clone()
            other = source.clone()
            other[-1, -1] = 99
            for candidate in (None, other[:-1], other):
                if candidate is not None:
                    save_file({'talker.model.text_embedding.weight': candidate}, path)
                original = table.weight
                host = _host_prompt(root, table)
                self.assertIs(host, table)
                self.assertNotEqual(host.weight.data_ptr(), original.data_ptr())
                self.assertTrue(torch.equal(host.weight, source))
                self.assertFalse(host.weight.requires_grad)

    def test_incompatible_or_changed_speech_cannot_enable_step_graph(self):
        from contextlib import nullcontext
        voice = Voice.__new__(Voice)
        voice.model = Mock()
        voice.compact, voice.step, voice.seconds_per_token = True, None, .08
        blocks = [(np.array([value], dtype='f'), 24000) for value in (1., 2.)]
        voice.stream = Mock(return_value=blocks)
        with patch('torch.cuda.mem_get_info') as memory, patch('torch.cuda.empty_cache'), \
                patch('torch.random.fork_rng', return_value=nullcontext()), patch('torch.manual_seed'), \
                patch('runtime.voice_step.VoiceStep') as step:
            memory.return_value = (256 * 1024**2, 12 * 1024**3)
            self.assertFalse(voice.prepare_stream())
            voice.stream.assert_not_called()
            memory.return_value = (1024**3, 12 * 1024**3)
            step.return_value.generate.return_value = [blocks[0], blocks[0]]
            with self.assertLogs("runtime.voice", level="WARNING"):
                self.assertFalse(voice.prepare_stream())
            self.assertIsNone(voice.step)
            step.return_value.generate.return_value = blocks
            self.assertTrue(voice.prepare_stream())
            self.assertIs(voice.step, step.return_value)
            voice.stream.assert_called_with("你好。", "", 23)

    def test_voice_capture_is_optional_and_never_partially_installed(self):
        import torch

        direct = lambda x, *args: x
        decoder = SimpleNamespace(config=SimpleNamespace(num_quantizers=16), total_upsample=1920,
                                  training=False, chunked_decode=direct,
                                  parameters=lambda: iter([SimpleNamespace(device=torch.device("cuda"))]))
        backend = SimpleNamespace(speech_tokenizer=SimpleNamespace(model=SimpleNamespace(decoder=decoder)))
        with patch("torch.cuda.mem_get_info", return_value=(128 * 1024**2, 12 * 1024**3)), \
                patch("runtime.voice._capture_voice_blocks") as capture:
            self.assertFalse(prepare_voice_decoder(backend))
            capture.assert_not_called()
        with patch("torch.cuda.mem_get_info", return_value=(1024**3, 12 * 1024**3)), \
                patch("runtime.voice._capture_voice_blocks", side_effect=RuntimeError("capture failed")), \
                self.assertLogs("runtime.voice", level="WARNING"):
            self.assertFalse(prepare_voice_decoder(backend))
        self.assertIs(decoder.chunked_decode, direct)

    def test_voice_replay_owns_results_and_uses_the_direct_path_for_partial_chunks(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 512 * 1024**2:
            self.skipTest("A CUDA device with free memory is required for graph replay")

        class Codec(torch.nn.Module):
            config = SimpleNamespace(num_quantizers=16)
            total_upsample = 1920
            calls = 0

            def forward(self, codes):
                return codes[:, :1].float() * self.gain

            def chunked_decode(self, codes, chunk_size=300, left_context_size=25):
                self.calls += 1
                return self(codes)

        decoder = Codec().eval()
        decoder.gain = torch.nn.Parameter(torch.tensor(2., device="cuda"))
        backend = SimpleNamespace(speech_tokenizer=SimpleNamespace(model=SimpleNamespace(decoder=decoder)))
        self.assertTrue(prepare_voice_decoder(backend))
        saved = []
        with torch.inference_mode():
            for length in (4, 8, 28, 29, 29, 4, 1, 7):
                data = torch.full((1, 16, length), len(saved), device="cuda", dtype=torch.long)
                saved.append(decoder.chunked_decode(data))
            self.assertEqual(decoder.calls, 2)
            for i, value in enumerate(saved):
                self.assertTrue((value == i * 2).all())
            decoder.chunked_decode(data[..., :4], chunk_size=2)
            with torch.cuda.stream(torch.cuda.Stream()):
                decoder.chunked_decode(torch.zeros(1, 16, 4, device="cuda", dtype=torch.long))
            self.assertEqual(decoder.calls, 4)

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

    def test_pair_prefetch_is_bounded_and_copies_reused_audio_before_reading_again(self):
        ready = threading.Event()
        reads = []
        def source():
            block = np.zeros(1, 'f')
            for n in range(6):
                reads.append(n)
                block.fill(n)
                if n == 2:
                    ready.set()
                yield block, 24000
            raise ValueError("final packet")

        stream = prefetch_speech(source(), threading.Event(), pair=True)
        first = next(stream)[0]
        self.assertTrue(ready.wait(3))
        self.assertEqual(reads, [0, 1, 2])
        self.assertEqual(first.item(), 0)
        self.assertEqual([next(stream)[0].item() for _ in range(5)], list(range(1, 6)))
        with self.assertRaisesRegex(ValueError, "final packet"):
            next(stream)

    def test_synthesis_activity_tracks_the_producer_through_prefetch_and_close(self):
        active = threading.Event()
        def audio(*args, **kwargs):
            for n in range(5):
                self.assertTrue(active.is_set())
                yield np.zeros(320, 'f'), 24000
        with ThreadPoolExecutor(max_workers=1) as worker:
            v = Voice.__new__(Voice)
            v.worker, v.stream, v.native = worker, audio, None
            def run():
                return speech_stream(v, "好", "", 23, threading.Event(), pair=True, activity=active)
            stream = run()
            next(stream)
            self.assertTrue(active.is_set())
            stream.close()
            self.assertFalse(active.is_set())
            stream = run()
            for _ in range(4):
                next(stream)
            # PCM is still available to the consumer after the producer ends.
            worker.submit(lambda: None).result(timeout=4)
            self.assertFalse(active.is_set())
            self.assertEqual(len(list(stream)), 1)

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
