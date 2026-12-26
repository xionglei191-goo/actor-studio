"""Local 12 Hz CustomVoice inference on the studio's single, serialized CUDA worker.

Keep the installed Qwen decoder, attention, codec and sampling math. A step
replays the predictor and talker together, with tensor state between replays.
This path is opt-in by model layout and verified at startup against normal PCM.
"""
import json
import logging
import threading

import numpy as np
import torch


class MappedPrompt(torch.nn.Module):
    """A verified, read-only view of just the preset voice's BF16 text rows."""
    def __init__(self, path, table):
        super().__init__()
        weight = table.weight.detach()
        if weight.dtype != torch.bfloat16 or weight.device.type != "cpu" or weight.ndim != 2 or not weight.numel():
            raise ValueError("Unsupported text embedding")
        self.num_embeddings, self.embedding_dim = weight.shape
        self.padding_idx = table.padding_idx
        with path.open("rb") as model:
            size = int.from_bytes(model.read(8), "little")
            if not 0 < size <= 16 * 1024**2:
                raise ValueError("Unexpected safetensors header size")
            spec = json.loads(model.read(size))["talker.model.text_embedding.weight"]
            start, end = spec["data_offsets"]
            if (spec["dtype"] != "BF16" or spec["shape"] != list(weight.shape)
                    or start < 0 or end - start != weight.nbytes):
                raise ValueError("Incompatible text rows")
            # Check every bit against the loaded model before releasing its storage.
            # A copy-on-write view of the checkpoint commits several GiB on Windows.
            offset = 8 + size + start
            model.seek(offset)
            bits = weight.view(torch.int16).numpy()
            block = np.empty_like(bits[:1024], order="C")
            for i in range(0, len(bits), len(block)):
                expected = bits[i:i + len(block)]
                buf = block[:len(expected)]
                if model.readinto(buf) != buf.nbytes or not np.array_equal(buf, expected):
                    raise ValueError("Text rows differ from loaded weights")
            self.rows = np.memmap(model, np.int16, mode="r", offset=offset, shape=bits.shape)

    def forward(self, ids):
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Expected integer text tokens")
        indices = ids.cpu().reshape(-1).numpy()
        if indices.size and indices.min() < 0:
            raise IndexError("Negative text token")
        # Advanced indexing copies only the requested rows. Never expose the
        # read-only checkpoint as writable tensor storage.
        rows = torch.from_numpy(self.rows[indices]).view(torch.bfloat16)
        return rows.reshape(*ids.shape, self.embedding_dim).to(ids.device)


def _host_prompt(path, table):
    try:
        return MappedPrompt(path / "model.safetensors", table)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        logging.getLogger(__name__).info("Using resident text embeddings (%s)", error)
        table.weight = torch.nn.Parameter(table.weight.detach().clone(), requires_grad=False)
        return table


def load_custom_voice(path):
    """Transfer just the required submodules so an unused table cannot pin a CUDA slab."""
    from faster_qwen3_tts import FasterQwen3TTS
    from faster_qwen3_tts.predictor_graph import PredictorGraph
    from faster_qwen3_tts.talker_graph import TalkerGraph
    from qwen_tts import Qwen3TTSModel
    from qwen_tts._transformers_compat import restore_rope_buffers

    dtype = torch.bfloat16
    base = Qwen3TTSModel.from_pretrained(
        str(path), device_map="cpu", dtype=dtype, attn_implementation="sdpa", local_files_only=True)
    talker = base.model.talker
    table = _host_prompt(path, talker.model.text_embedding)
    talker.model.text_embedding = None
    talker.to("cuda")
    talker.model.text_embedding = table
    restore_rope_buffers(talker)
    tokenizer = base.model.speech_tokenizer
    tokenizer.model.encoder = None  # The preset voice never encodes reference audio.
    tokenizer.model.decoder.to("cuda")
    restore_rope_buffers(tokenizer.model.decoder)
    base.device = tokenizer.device = torch.device("cuda")
    config = base.model.config.talker_config
    predictor = talker.code_predictor
    predict = PredictorGraph(predictor, predictor.model.config, config.hidden_size,
                             device="cuda", dtype=dtype, do_sample=True, top_k=50, temperature=.9)
    decode = TalkerGraph(talker.model, config, device="cuda", dtype=dtype, max_seq_len=1024)
    return FasterQwen3TTS(base, predict, decode, device="cuda", dtype=dtype, max_seq_len=1024)


class VoiceStep:
    def __init__(self, backend):
        from faster_qwen3_tts.sampling import sample_logits

        self.sample_logits = sample_logits
        self.backend = backend
        self.talker = backend.model.model.talker
        self.predictor = backend.predictor_graph
        self.decoder = g = backend.talker_graph
        self.owner = threading.current_thread()
        self.device = g.input_buf.device
        self.stream = torch.cuda.current_stream(self.device)
        cfg = self.talker.config
        if (cfg.num_code_groups != 16 or g.model.config.sliding_window is not None
                or self.talker.training or not g.captured or not self.predictor.captured):
            raise ValueError("Unexpected CustomVoice layout")
        self.stop = cfg.codec_eos_token_id
        self.suppressed = torch.arange(cfg.vocab_size, device=self.device) >= cfg.vocab_size - 1024
        self.suppressed[self.stop] = False
        self.mask = self.suppressed.clone()
        self.seen = torch.zeros_like(self.mask)
        self.count = torch.zeros(1, dtype=torch.long, device=self.device)
        self.hidden = torch.zeros_like(g.input_buf)
        self.pad = torch.zeros_like(g.input_buf)
        self.code = torch.zeros_like(self.count)
        self.output = torch.zeros(16, dtype=torch.long, device=self.device)
        self.positions = torch.arange(g.max_seq_len, device=self.device)
        self.graph = torch.cuda.CUDAGraph()
        aux = torch.cuda.Stream(device=self.device)
        aux.wait_stream(self.stream)
        with torch.cuda.stream(aux):
            g.cache_position.fill_(1)
            self._step()
            self._step()
            with torch.cuda.graph(self.graph, stream=aux):
                self._step()
        self.stream.wait_stream(aux)

    def available(self):
        return (self.owner is threading.current_thread()
                and torch.cuda.current_stream(self.device) == self.stream)

    def _sample(self, logits):
        return self.sample_logits(logits, temperature=.9, top_k=50, top_p=1., do_sample=True)

    def _step(self):
        t, p, g = self.talker, self.predictor, self.decoder
        first = t.get_input_embeddings()(self.code.reshape(1, 1))
        p.input_buf.copy_(torch.cat([self.hidden, first], dim=1))
        p.static_cache.reset()
        p._full_loop()
        self.output[:1].copy_(self.code)
        self.output[1:].copy_(p.output_tokens)
        self.seen.scatter_(0, self.code, True)
        self.count.add_(1)

        parts = [first] + [emb(p.output_tokens[i].reshape(1, 1)) for i, emb in enumerate(p.codec_embeds)]
        g.input_buf.copy_(torch.cat(parts, dim=1).sum(1, keepdim=True) + self.pad)
        # Single unpadded prompt, causal attention. All of these addresses
        # remain fixed while the position and the key/value cache advance.
        g.attn_mask.zero_()
        g.attn_mask.masked_fill_(self.positions > g.cache_position, torch.finfo(g.dtype).min)
        delta = g.rope_deltas + g.cache_position[0].to(g.rope_deltas.dtype)
        g.position_ids.copy_(delta.unsqueeze(0).expand_as(g.position_ids))
        g._decode_step()
        g.cache_position.add_(1)
        self.hidden.copy_(g.output_buf)

        logits = t.codec_head(self.hidden)[:, 0, :]
        # The backend's 1.05 penalty applies once per distinct first code.
        adjusted = torch.where(logits > 0, logits / 1.05, logits * 1.05)
        logits = torch.where(self.seen, adjusted, logits)
        self.mask[self.stop:self.stop+1].copy_(self.count < 2)
        self.code.copy_(self._sample(logits.masked_fill_(self.mask, float("-inf"))))

    def _begin(self, text, instruct):
        _, talker, _, prompt, mask, tail, pad = self.backend._prepare_generation_custom(
            text, "Chinese", "Vivian", instruct, non_streaming_mode=True)
        if tail.shape != pad.shape or not torch.equal(tail, pad) or not bool(mask.all()):
            raise ValueError("CustomVoice needs a complete unpadded prompt")
        if prompt.shape[1] >= self.decoder.max_seq_len:
            raise ValueError("CustomVoice prompt exceeds decoder capacity")
        out = talker(inputs_embeds=prompt, attention_mask=mask, use_cache=True, output_hidden_states=True,
                     return_dict=True, trailing_text_hidden=tail, tts_pad_embed=pad, generation_step=None,
                     past_hidden=None, past_key_values=None)
        logits = out.logits[:, -1, :].masked_fill(self.suppressed, float("-inf"))
        logits[:, self.stop] = float("-inf")
        self.code.copy_(self._sample(logits))
        pos = self.decoder.prefill_kv(out.past_key_values)
        self.decoder.set_generation_state(mask, talker.rope_deltas)
        self.decoder.cache_position.fill_(pos)
        self.hidden.copy_(out.past_hidden)
        self.pad.copy_(pad)
        self.count.zero_()
        self.seen.zero_()
        self.mask.copy_(self.suppressed)
        return self.decoder.max_seq_len - pos

    @torch.inference_mode()
    def generate(self, text, instruct, limit):
        remaining = min(limit, self._begin(text, instruct))
        context = None
        while remaining > 0:
            # Synchronize for EOS once per audio block. Discard everything
            # from EOS onward. Each request gets a fresh seed and prefill.
            pack = []
            for _ in range(min(4, remaining)):
                self.graph.replay()
                pack.append(self.output.clone())
            remaining -= len(pack)
            codes = torch.stack(pack)
            first = codes[:, 0].tolist()
            if self.stop in first:
                codes = codes[:first.index(self.stop)]
                remaining = 0
            if not len(codes):
                break
            window = codes if context is None else torch.cat([context, codes])
            waves, rate = self.backend.speech_tokenizer.decode({"audio_codes": window.unsqueeze(0)})
            context = window[-25:]
            yield waves[0][-len(codes)*1920:], rate


@torch.inference_mode()
def prepare_step(voice):
    """Publish the optional graph only after checking both timing and actual samples."""
    backend = voice.model
    device = backend.talker_graph.input_buf.device
    if torch.cuda.mem_get_info(device)[0] < 512 * 1024**2:
        return None
    with torch.random.fork_rng(devices=[device]):
        # The very first call captures the vendor graphs and consumes RNG.
        # Compare normal seeded requests only, on this same warmed worker.
        reference = [(pcm.tobytes(), rate) for pcm, rate in voice.stream("你好。", "", 23)]
        if len(reference) < 2:
            return None
        step = VoiceStep(backend)
        torch.manual_seed(23)
        actual = [(pcm.tobytes(), rate) for pcm, rate in step.generate("你好。", "请自然地说话。", 48)]
        if actual != reference:
            raise ValueError("CustomVoice step changed the warm-up audio")
    return step
