import json
import logging
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from runtime.azure_voice import AzureVoice


def configured_voice():
    """An installed SDK or a key from another project must not enable cloud speech."""
    provider = os.environ.get("ACTOR_TTS_PROVIDER", "local")
    if provider == "azure-neural":
        return AzureVoice()
    if provider != "local":
        raise ValueError("未知的 ACTOR_TTS_PROVIDER")
    return Voice()


def place_prompt_weights_on_cpu(backend):
    """Leave the CUDA decoder resident alongside the live Unreal scene."""
    import torch
    from runtime.voice_step import MappedPrompt

    class PromptEmbedding(torch.nn.Embedding):
        def forward(self, ids):
            # Generating a line needs these rows only while preparing its prompt.
            rows = super().forward(ids.to(self.weight.device))
            return rows.to(ids.device)

    talker = backend.model.model.talker.model
    table = talker.get_text_embeddings()
    if not isinstance(table, MappedPrompt):
        talker.text_embedding = PromptEmbedding.from_pretrained(
            table.weight.detach().cpu(), padding_idx=table.padding_idx,
        )
    del table
    # CustomVoice uses a preset speaker. Only the audio decoder runs for this API.
    encoder = getattr(backend.speech_tokenizer.model, "encoder", None)
    if encoder is not None:
        encoder.cpu()
    torch.cuda.empty_cache()


def _capture_voice_blocks(decoder, device):
    """Only the serialized voice worker uses this pool. Inputs and results stay outside it."""
    import torch

    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    scratch = torch.cuda.graph_pool_handle()
    blocks = {}
    with torch.inference_mode(), torch.cuda.stream(stream):
        # Qwen delivers four codec tokens at a time, first accumulating
        # the prompt, then keeping 25 tokens of left context. Never pad a tail.
        for length in (4, 8, 12, 16, 20, 24, 28, 29):
            codes = torch.zeros(1, length, 16, dtype=torch.long, device=device).transpose(1, 2)
            result = torch.empty_like(decoder(codes))
            graph = torch.cuda.CUDAGraph()
            # Share only temporaries. No output or state of one graph feeds another.
            with torch.cuda.graph(graph, stream=stream, pool=scratch):
                result.copy_(decoder(codes))
            codes.fill_(1)
            graph.replay()
            if not torch.equal(result, decoder(codes)):
                raise ValueError("voice decoder replay differs from direct inference")
            blocks[length] = (graph, codes, result)
    current.wait_stream(stream)
    return blocks


def prepare_voice_decoder(backend):
    """Use the installed codec unchanged for unsupported or memory-constrained workloads."""
    import torch

    decoder = getattr(backend.speech_tokenizer.model, "decoder", None)
    if (getattr(decoder, "total_upsample", None) != 1920
            or getattr(getattr(decoder, "config", None), "num_quantizers", None) != 16
            or not callable(getattr(decoder, "chunked_decode", None)) or decoder.training):
        return False
    device = next(decoder.parameters()).device
    if device.type != "cuda":
        return False
    try:
        if torch.cuda.mem_get_info(device)[0] < 512 * 1024**2:
            return False
        blocks = _capture_voice_blocks(decoder, device)
    except (RuntimeError, ValueError, TypeError, AttributeError) as error:
        logging.getLogger(__name__).warning("Using direct voice decoding (%s)", error)
        return False

    original = decoder.chunked_decode
    owner = threading.current_thread()
    stream = torch.cuda.current_stream(device)

    def decode(codes, chunk_size=300, left_context_size=25):
        block = blocks.get(codes.shape[-1])
        if (block is not None and codes.shape == block[1].shape and codes.device == device
                and codes.dtype == torch.long and chunk_size >= codes.shape[-1]
                and not decoder.training and torch.is_inference_mode_enabled()
                and threading.current_thread() is owner and torch.cuda.current_stream(device) == stream):
            graph, source, result = block
            source.copy_(codes)
            graph.replay()
            return result.clone()
        return original(codes, chunk_size, left_context_size)

    # Install on this voice only, after checking every supported size.
    decoder.chunked_decode = decode
    return True


def prefetch_speech(source, cancelled, worker=None, *, pair=False):
    """Keep a bounded lead, including the pair covered by one local alignment pass."""
    end = object()

    def read():
        block = end if cancelled.is_set() else next(source, end)
        if block is end:
            return end
        pcm, rate = block
        # Providers may reuse their buffer on the very next read.
        return np.asarray(pcm).copy(), rate

    pool = nullcontext(worker) if worker is not None else ThreadPoolExecutor(max_workers=1, thread_name_prefix="actor-voice")
    with pool as producer:
        pending = deque([producer.submit(read)])
        try:
            while (block := pending.popleft().result()) is not end and not cancelled.is_set():
                while len(pending) < (2 if pair else 1):
                    pending.append(producer.submit(read))
                yield block
        finally:
            for future in pending:
                future.cancel()
            # Keep next/close on the same worker, even during a disconnect.
            producer.submit(source.close).result()


class Voice:
    def __init__(self, model_path=None):
        self.native = None
        self.worker = None
        self.step = None
        self.compact = False
        directory = Path(os.environ.get("ACTOR_NATIVE_VOICE_DIR", Path(__file__).resolve().parents[1] / "assets/voice"))
        if os.name == "nt" and model_path is None and not os.environ.get("ACTOR_TTS") and directory.is_dir():
            from runtime.native_voice import NativeVoice
            self.native = NativeVoice(directory, os.environ.get("ACTOR_VOICE_DEVICE"))
            self.seconds_per_token = self.native.seconds_per_token
            return
        from faster_qwen3_tts import FasterQwen3TTS
        model_path = Path(model_path or os.environ.get(
            "ACTOR_TTS","F:/LLM/Qwen3-TTS/models/Qwen3-TTS-12Hz-1.7B-CustomVoice"))
        config_path = model_path / "config.json"
        spec = json.loads(config_path.read_bytes()) if config_path.is_file() else {}
        if (spec.get("tts_model_type") == "custom_voice" and spec.get("tts_model_size") == "1b7"
                and spec.get("tokenizer_type") == "qwen3_tts_tokenizer_12hz"):
            try:
                from runtime.voice_step import load_custom_voice
                self.model = load_custom_voice(model_path)
                self.compact = True
            except (ImportError, TypeError, ValueError, AttributeError):
                logging.getLogger(__name__).warning("Using the standard CustomVoice loader", exc_info=True)
        if not self.compact:
            self.model=FasterQwen3TTS.from_pretrained(str(model_path),
                device="cuda",dtype="bfloat16",max_seq_len=1024,local_files_only=True)
        place_prompt_weights_on_cpu(self.model)
        codec = model_path/'speech_tokenizer'/'config.json'
        config = json.loads(codec.read_text(encoding='utf8')) if codec.is_file() else {}
        sample_rate = config.get('output_sample_rate') or 0
        self.seconds_per_token = (config.get('decode_upsample_rate') or 0) / sample_rate if sample_rate > 0 else 0.
        # Keep CUDA library handles and their workspaces on the warmed inference thread.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="actor-voice")

    def prepare_stream(self):
        if not self.compact or self.seconds_per_token != .08 or self.step is not None:
            return self.step is not None
        import torch
        try:
            from runtime.voice_step import prepare_step
            self.step = prepare_step(self)
        except (RuntimeError, ImportError, ValueError, TypeError, AttributeError) as error:
            logging.getLogger(__name__).warning("Using standard speech generation (%s)", error)
        torch.cuda.empty_cache()
        return self.step is not None

    @staticmethod
    def token_limit(text):
        return min(900, max(48, 8*len(text)+24))

    def max_audio_seconds(self, text):
        return self.token_limit(text) * self.seconds_per_token

    def stream(self, text, context="", seed=17, instruct_override=None, *, cancelled=None):
        if instruct_override is not None and str(instruct_override).strip():
            instruct = str(instruct_override).strip()
        elif context and str(context).strip():
            from runtime.action_director import ActionDirector
            instruct = ActionDirector.build_tts_instruct(text, context)
        else:
            instruct = "请自然地说话。"
        if self.native is not None:
            yield from self.native.stream(text, instruct, seed, self.token_limit(text), cancelled)
            return
        import torch
        torch.manual_seed(seed)
        if self.step is not None and self.step.available():
            for pcm, rate in self.step.generate(text, instruct, self.token_limit(text)):
                yield np.asarray(pcm, dtype=np.float32).reshape(-1), int(rate)
            return
        for pcm,rate,_ in self.model.generate_custom_voice_streaming(
                text=text,language="Chinese",speaker="Vivian",instruct=instruct,chunk_size=4,
                max_new_tokens=self.token_limit(text)):
            yield np.asarray(pcm,dtype=np.float32).reshape(-1),int(rate)


def _active_voice(source, activity):
    """Report actual GPU work on the producing thread, including early cancellation."""
    activity.set()
    try:
        yield from source
    finally:
        activity.clear()


def speech_stream(voice, text, context, seed, cancelled, *, instruct_override=None, pair=False, activity=None):
    if isinstance(voice, AzureVoice):
        # Network reads are interruptible between blocks and bounded by the
        # transport timeout. Do not queue another request on a prefetch thread.
        return voice.stream(text, instruct_override=instruct_override, cancelled=cancelled)
    if isinstance(voice, Voice) and voice.native is not None:
        return voice.stream(text, context, seed, instruct_override=instruct_override, cancelled=cancelled)
    source = voice.stream(text, context, seed, instruct_override=instruct_override)
    if activity is not None and isinstance(voice, Voice) and voice.worker is not None:
        source = _active_voice(source, activity)
    return prefetch_speech(source, cancelled, getattr(voice, "worker", None), pair=pair)
