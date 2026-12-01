import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np


def place_prompt_weights_on_cpu(backend):
    """Leave the CUDA decoder resident alongside the live Unreal scene."""
    import torch

    class PromptEmbedding(torch.nn.Embedding):
        def forward(self, ids):
            # Generating a line needs these rows only while preparing its prompt.
            rows = super().forward(ids.to(self.weight.device))
            return rows.to(ids.device)

    talker = backend.model.model.talker.model
    table = talker.get_text_embeddings()
    talker.text_embedding = PromptEmbedding.from_pretrained(
        table.weight.detach().cpu(), padding_idx=table.padding_idx,
    )
    del table
    # CustomVoice uses a preset speaker. Only the audio decoder runs for this API.
    encoder = getattr(backend.speech_tokenizer.model, "encoder", None)
    if encoder is not None:
        encoder.cpu()
    torch.cuda.empty_cache()


def prefetch_speech(source, cancelled, worker=None):
    """Compute one PCM block while the caller animates the preceding block."""
    end = object()

    def read():
        return end if cancelled.is_set() else next(source, end)

    pool = nullcontext(worker) if worker is not None else ThreadPoolExecutor(max_workers=1, thread_name_prefix="actor-voice")
    with pool as producer:
        pending = producer.submit(read)
        try:
            while (block := pending.result()) is not end and not cancelled.is_set():
                pcm, rate = block
                # A provider may refill the same buffer on its next call.
                owned = np.asarray(pcm).copy()
                pending = producer.submit(read)
                yield owned, rate
        finally:
            pending.cancel()
            # Keep next/close on the same worker, even during a disconnect.
            producer.submit(source.close).result()


class Voice:
    def __init__(self, model_path=None):
        self.native = None
        self.worker = None
        directory = Path(os.environ.get("ACTOR_NATIVE_VOICE_DIR", Path(__file__).resolve().parents[1] / "assets/voice"))
        if os.name == "nt" and model_path is None and not os.environ.get("ACTOR_TTS") and directory.is_dir():
            from runtime.native_voice import NativeVoice
            self.native = NativeVoice(directory, os.environ.get("ACTOR_VOICE_DEVICE"))
            self.seconds_per_token = self.native.seconds_per_token
            return
        from faster_qwen3_tts import FasterQwen3TTS
        model_path = Path(model_path or os.environ.get(
            "ACTOR_TTS","F:/LLM/Qwen3-TTS/models/Qwen3-TTS-12Hz-1.7B-CustomVoice"))
        self.model=FasterQwen3TTS.from_pretrained(str(model_path),
            device="cuda",dtype="bfloat16",max_seq_len=1024,local_files_only=True)
        place_prompt_weights_on_cpu(self.model)
        codec = model_path/'speech_tokenizer'/'config.json'
        config = json.loads(codec.read_text(encoding='utf8')) if codec.is_file() else {}
        sample_rate = config.get('output_sample_rate') or 0
        self.seconds_per_token = (config.get('decode_upsample_rate') or 0) / sample_rate if sample_rate > 0 else 0.
        # Keep CUDA library handles and their workspaces on the warmed inference thread.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="actor-voice")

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
        for pcm,rate,_ in self.model.generate_custom_voice_streaming(
                text=text,language="Chinese",speaker="Vivian",instruct=instruct,chunk_size=4,
                max_new_tokens=self.token_limit(text)):
            yield np.asarray(pcm,dtype=np.float32).reshape(-1),int(rate)


def speech_stream(voice, text, context, seed, cancelled, *, instruct_override=None):
    if isinstance(voice, Voice) and voice.native is not None:
        return voice.stream(text, context, seed, instruct_override=instruct_override, cancelled=cancelled)
    source = voice.stream(text, context, seed, instruct_override=instruct_override)
    return prefetch_speech(source, cancelled, getattr(voice, "worker", None))


if __name__=="__main__":
    import json
    import soundfile as sf
    root=Path(__file__).resolve().parents[1]
    start=time.perf_counter(); voice=Voice(); loaded=time.perf_counter()-start
    rows=[]
    for i in range(2):
        chunks=[];times=[];start=time.perf_counter()
        for c,sr in voice.stream("你回来了。我刚才还在想，你今天过得怎么样？"):
            times.append(time.perf_counter()-start);chunks.append(c)
        audio=np.concatenate(chunks)
        rows.append(dict(first_pcm_s=times[0],last_pcm_s=times[-1],blocks=len(chunks),audio_s=len(audio)/sr))
        sf.write(root/"evidence/voice-stream.wav",audio,sr)
    (root/"evidence/voice-stream.json").write_text(json.dumps({"load_s":loaded,"trials":rows},indent=2))
    print(rows)
