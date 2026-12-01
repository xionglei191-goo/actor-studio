"""Train stage-conditioned Mandarin dialogue, listening, turn-taking & lip-tongue student (F11)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.features import AUDIO_DIM
from runtime.rig import FACE, OUTPUT_DIM
from runtime.semantics import DIM, Semantics
from runtime.student import STYLE, HierarchicalStudent
from training.datasets_dialogue import (
    STAGE_TO_ID,
    VALID_STAGES,
    Beat2DialogueAdapter,
    MultiIntentContextAugmentor,
    SuSuInterActsAdapter,
)
from training.train import objective, skeletal_jerk_loss

_JAW_OPEN_IDX = FACE.index("jawOpen")
_MOUTH_CLOSE_IDX = FACE.index("mouthClose")
_QUIET_ORAL_REL = [
    FACE.index(name) - 22
    for name in (
        "jawOpen",
        "mouthFunnel",
        "mouthPucker",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
        "mouthUpperUpLeft",
        "mouthUpperUpRight",
    )
]
_LIP_CORE_COLS = [22, 23, 24, 25, 26, 32, 34, 35, 38, 40, 41, 48, 49]
_MIN_FREE_CUDA_BYTES = int(2.0 * (1024**3))
_MAX_VRAM_MB = 1536.0


def infer_stage_weights(audio: torch.Tensor) -> torch.Tensor:
    """Causally infer soft 4-stage weights [B, T, 4] from log-RMS channel audio[:, :, 64].

    Order matches VALID_STAGES = ("listening", "pre_speech", "speaking", "post_speech").
    Uses only causal single-frame difference so ONNX dynamic-T (including T=1) is exact.
    """
    rms = audio[:, :, 64]
    speech_p = torch.sigmoid((rms + 0.90) * 10.0)
    rms_prev = torch.cat([rms[:, :1], rms[:, :-1]], dim=1)
    d_rms = rms - rms_prev
    trans_zone = 4.0 * speech_p * (1.0 - speech_p)
    pre_w = trans_zone * torch.sigmoid(d_rms * 6.0)
    post_w = trans_zone * torch.sigmoid(-d_rms * 6.0)
    listen_w = (1.0 - speech_p) * (1.0 - 0.5 * trans_zone)
    speak_w = speech_p * (1.0 - 0.5 * trans_zone)
    weights = torch.stack([listen_w, pre_w, speak_w, post_w], dim=-1)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)


class DialogueHierarchicalStudent(HierarchicalStudent):
    """Stage-conditioned Nested Multi-Rate Bio-Mechanical Decoder (`H_dialogue`).

    Warm-starts from `H-w128-s23.pt` (`strict=False`) and preserves the exact 4-input / 2-output
    ONNX contract for `runtime/serve.py` by inferring causal soft stage weights in `forward()`,
    while supporting explicit discrete `stage_ids` via `forward_with_stage()`.
    """

    def __init__(self, width: int = 128) -> None:
        super().__init__(width=width)
        self.stage_embedding = nn.Embedding(len(VALID_STAGES), 16)
        self.stage_to_l1 = nn.Linear(16, 48)
        self.stage_to_l2 = nn.Linear(16, 48)
        self.stage_oral_suppress = nn.Sequential(
            nn.Linear(16, 32),
            nn.SiLU(),
            nn.Linear(32, 29),
        )
        self._init_stage_modules()

    def _init_stage_modules(self) -> None:
        nn.init.normal_(self.stage_embedding.weight, std=0.05)
        nn.init.zeros_(self.stage_to_l1.weight)
        nn.init.zeros_(self.stage_to_l1.bias)
        nn.init.zeros_(self.stage_to_l2.weight)
        nn.init.zeros_(self.stage_to_l2.bias)
        nn.init.zeros_(self.stage_oral_suppress[-1].weight)
        nn.init.zeros_(self.stage_oral_suppress[-1].bias)

    def decode_with_stage(
        self,
        audio: torch.Tensor,
        text: torch.Tensor,
        distribution: torch.Tensor,
        noise: torch.Tensor,
        state: torch.Tensor,
        stage_weights: torch.Tensor,
        detach_l1_to_l2: bool = False,
        enable_coupling: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logstd = distribution.chunk(2, dim=-1)
        style = mean + logstd.clamp(-3, 1).exp() * noise
        l0_cond = torch.cat([text, style], dim=-1)

        stage_emb = torch.matmul(stage_weights, self.stage_embedding.weight)  # [B, T, 16]

        state_l1 = state[:, :, : self.w_l1].contiguous()
        state_l2 = state[:, :, self.w_l1 :].contiguous()

        # --- L1 Slow Skeletal & Respiratory Branch (15 Hz stride-2) ---
        a_l1 = self.audio_l1(audio)
        a_15hz = F.avg_pool1d(a_l1.transpose(1, 2), kernel_size=2, stride=2, ceil_mode=True).transpose(1, 2)
        s_15hz = F.avg_pool1d(stage_emb.transpose(1, 2), kernel_size=2, stride=2, ceil_mode=True).transpose(1, 2)
        c_l1_base = self.l0_to_l1(l0_cond).unsqueeze(1).expand(-1, a_15hz.size(1), -1)
        c_l1_15hz = c_l1_base + self.stage_to_l1(s_15hz)
        h_15hz, next_state_l1 = self.gru_l1(torch.cat([a_15hz, c_l1_15hz], dim=-1), state_l1)

        gate = 0.15 + 0.30 * torch.sigmoid(self.l1_inertia_logit)
        h_prev = torch.cat([state_l1[-1:].transpose(0, 1), h_15hz[:, :-1, :]], dim=1)
        h_even = 0.5 * (h_prev + h_15hz)
        h_odd = h_15hz
        h_l1_30hz = (2.0 * gate) * torch.stack([h_even, h_odd], dim=2).flatten(1, 2)[:, : audio.size(1), :]

        head6d = self.head_net(h_l1_30hz)
        body6d = self.body_net(h_l1_30hz)

        # --- Cross-Layer Proprioception ---
        if enable_coupling:
            l1_signal = torch.cat([h_l1_30hz, head6d], dim=-1)
            if detach_l1_to_l2:
                l1_signal = l1_signal.detach()
            proprio = torch.tanh(self.coupling_gate) * self.l1_to_l2(l1_signal)
        else:
            proprio = h_l1_30hz.new_zeros((audio.size(0), audio.size(1), 24))

        # --- L2 30 Hz Facial Muscle Tension & Coarticulated Oral Branch ---
        a_l2 = self.audio_l2(audio)
        c_l2_base = self.l0_to_l2(l0_cond).unsqueeze(1).expand(-1, audio.size(1), -1)
        c_l2_30hz = c_l2_base + self.stage_to_l2(stage_emb)
        h_l2, next_state_l2 = self.gru_l2(torch.cat([a_l2, c_l2_30hz, proprio], dim=-1), state_l2)

        tonic_upper = self.l0_face_tonic(l0_cond).unsqueeze(1)
        face_upper = torch.sigmoid(
            self.face_upper(torch.cat([h_l2, c_l2_30hz, proprio], dim=-1)) + tonic_upper
        )
        oral_supp = (1.0 - stage_weights[:, :, 2:3]) * self.stage_oral_suppress(stage_emb)
        oral_logits = self.face_oral(torch.cat([h_l2, a_l2, c_l2_30hz], dim=-1)) + oral_supp
        face_oral = torch.sigmoid(oral_logits)

        motion = torch.cat([face_upper, face_oral, head6d, body6d], dim=-1)
        next_state = torch.cat([next_state_l1, next_state_l2], dim=-1)
        white = self.whitebox(torch.cat([h_l1_30hz, h_l2], dim=-1))
        return motion, next_state, white

    def decode(
        self,
        audio: torch.Tensor,
        text: torch.Tensor,
        distribution: torch.Tensor,
        noise: torch.Tensor,
        state: torch.Tensor,
        detach_l1_to_l2: bool = False,
        enable_coupling: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        stage_weights = infer_stage_weights(audio)
        return self.decode_with_stage(
            audio,
            text,
            distribution,
            noise,
            state,
            stage_weights,
            detach_l1_to_l2=detach_l1_to_l2,
            enable_coupling=enable_coupling,
        )

    def forward_with_stage(
        self,
        audio: torch.Tensor,
        embedding: torch.Tensor,
        noise: torch.Tensor,
        state: torch.Tensor,
        stage_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        text, prior, _ = self.parameters_for_style(embedding)
        stage_weights = F.one_hot(stage_ids.long().clamp(0, len(VALID_STAGES) - 1), num_classes=4).to(
            audio.dtype
        )
        motion, next_state, _ = self.decode_with_stage(
            audio, text, prior, noise, state, stage_weights
        )
        return motion, next_state

    def forward(
        self,
        audio: torch.Tensor,
        embedding: torch.Tensor,
        noise: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        text, prior, _ = self.parameters_for_style(embedding)
        stage_weights = infer_stage_weights(audio)
        motion, next_state, _ = self.decode_with_stage(
            audio, text, prior, noise, state, stage_weights
        )
        return motion, next_state


def load_dialogue_checkpoint(path: Path | str, device: str | torch.device = "cpu") -> DialogueHierarchicalStudent:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = DialogueHierarchicalStudent(width=int(ckpt.get("width", 128))).to(device)
    model.load_state_dict(ckpt["state"], strict=False)
    return model


def select_device(requested: str = "auto") -> tuple[torch.device, dict[str, Any]]:
    """Select CUDA only when free VRAM >= 2.0 GiB; otherwise fall back safely to CPU."""
    info: dict[str, Any] = {
        "requested": requested,
        "cuda_available": bool(torch.cuda.is_available()),
        "free_vram_mb": 0.0,
        "selected": "cpu",
    }
    if requested == "cpu":
        return torch.device("cpu"), info
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            info["free_vram_mb"] = round(free_b / (1024**2), 2)
            info["total_vram_mb"] = round(total_b / (1024**2), 2)
            if free_b >= _MIN_FREE_CUDA_BYTES:
                info["selected"] = "cuda"
                return torch.device("cuda"), info
        except RuntimeError as exc:
            info["cuda_probe_error"] = str(exc)
    return torch.device("cpu"), info


class TextVectorLookup:
    """Thread/disk-safe cached BGE-small-zh lookup compatible with training/train.py."""

    def __init__(self, vec_dir: Path, lazy_model: bool = True) -> None:
        self.vec_dir = Path(vec_dir)
        self.vec_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple[str, str], np.ndarray] = {}
        self._encoder: Semantics | None = None
        self.lazy_model = lazy_model

    @staticmethod
    def _key(text: str, history: str) -> str:
        return hashlib.sha256(
            json.dumps([text, history], ensure_ascii=False).encode("utf8")
        ).hexdigest()

    def get(self, text: str, history: str = "") -> np.ndarray:
        pair = (text or "", history or "")
        if pair in self._cache:
            return self._cache[pair]
        if not pair[0].strip() and not pair[1].strip():
            vec = np.zeros(DIM, dtype=np.float32)
            self._cache[pair] = vec
            return vec
        k = self._key(pair[0], pair[1])
        path = self.vec_dir / f"{k}.npy"
        if path.is_file():
            vec = np.load(path).astype(np.float32)
        else:
            if self._encoder is None:
                self._encoder = Semantics()
            vec = self._encoder.encode(pair[0], pair[1]).astype(np.float32)
            np.save(path, vec)
        self._cache[pair] = vec
        return vec


def _sample_beat_batch(
    buckets: dict[str, list[dict[str, Any]]],
    vec_lookup: TextVectorLookup,
    rng: np.random.Generator,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    stage_probs = np.array([0.32, 0.22, 0.28, 0.18], dtype=np.float64)
    avail = [st for st in VALID_STAGES if buckets.get(st)]
    if not avail:
        raise RuntimeError("No BEAT2 zh dialogue windows available for training")
    probs = np.array([stage_probs[STAGE_TO_ID[st]] for st in avail], dtype=np.float64)
    probs /= probs.sum()

    audios, embs, targets, masks, stage_ids = [], [], [], [], []
    for _ in range(batch_size):
        st = avail[int(rng.choice(len(avail), p=probs))]
        pool = buckets[st]
        w = pool[int(rng.integers(len(pool)))]
        audios.append(w["audio"])
        embs.append(vec_lookup.get(w.get("text", ""), w.get("history", "")))
        targets.append(w["y"])
        masks.append(w["mask"].astype(np.float32))
        stage_ids.append(w["stage_ids"])

    return (
        torch.from_numpy(np.stack(audios)).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.stack(embs)).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.stack(targets)).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.stack(masks)).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.stack(stage_ids)).to(device=device, dtype=torch.long),
    )


def _sample_cavfa_batch(
    cavfa_rows: list[dict[str, Any]],
    augmentor: MultiIntentContextAugmentor,
    vec_lookup: TextVectorLookup,
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    clip_cache: dict[str, dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    audios, embs, targets, masks = [], [], [], []
    for _ in range(batch_size):
        row = cavfa_rows[int(rng.integers(len(cavfa_rows)))]
        key = str(row["npz_path"])
        if key not in clip_cache:
            if len(clip_cache) > 512:
                clip_cache.clear()
            clip_cache[key] = augmentor.load_cavfa_clip(row)
        clip = clip_cache[key]
        n = len(clip["audio"])
        start = int(rng.integers(max(1, n - seq_len + 1)))
        idx = np.minimum(np.arange(start, start + seq_len), n - 1)
        m = clip["mask"][idx].astype(np.float32)
        m[np.arange(seq_len) + start >= n] = 0.0
        audios.append(clip["audio"][idx])
        embs.append(vec_lookup.get(clip["text"], clip["history"]))
        targets.append(clip["y"][idx])
        masks.append(m)
    return (
        torch.from_numpy(np.stack(audios)).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.stack(embs)).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.stack(targets)).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.stack(masks)).to(device=device, dtype=torch.float32),
    )


def _bilabial_closure_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    t_jaw = target[:, :, _JAW_OPEN_IDX]
    t_mc = target[:, :, _MOUTH_CLOSE_IDX]
    p_jaw = pred[:, :, _JAW_OPEN_IDX]
    p_mc = pred[:, :, _MOUTH_CLOSE_IDX]
    bi_mask = ((t_jaw > 0.08) & (t_mc >= t_jaw * 0.85)).float() * mask[:, :, _MOUTH_CLOSE_IDX]
    gap_violation = F.relu(p_jaw.detach() * 0.90 - p_mc) + 0.85 * F.relu(t_mc - p_mc)
    bi_loss = (gap_violation * bi_mask).sum() / bi_mask.sum().clamp_min(1.0)
    open_mask = ((t_jaw > 0.22) & (t_mc < t_jaw * 0.40)).float() * mask[:, :, _MOUTH_CLOSE_IDX]
    open_guard = (F.relu(p_mc - p_jaw.detach() * 0.48) * open_mask).sum() / open_mask.sum().clamp_min(1.0)
    return bi_loss + 0.35 * open_guard


def _listening_silence_loss(pred: torch.Tensor, stage_ids: torch.Tensor) -> torch.Tensor:
    listen_mask = (stage_ids == STAGE_TO_ID["listening"]).float()
    denom = listen_mask.sum().clamp_min(1.0)
    jaw = pred[:, :, _JAW_OPEN_IDX]
    jaw_pen = ((F.relu(jaw - 0.005) + 0.35 * jaw.square()) * listen_mask).sum() / denom
    oral = pred[:, :, 22:51][:, :, _QUIET_ORAL_REL]
    oral_pen = (F.relu(oral - 0.012) * listen_mask.unsqueeze(-1)).sum() / (denom * len(_QUIET_ORAL_REL))
    return jaw_pen + 0.40 * oral_pen


def _h3_visible_contrast_loss(
    model: DialogueHierarchicalStudent,
    audio: torch.Tensor,
    embedding: torch.Tensor,
    h3_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    vec_lookup: TextVectorLookup,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    batch = audio.size(0)
    if batch < 2:
        return audio.new_zeros(())
    emb_perm = embedding.roll(shifts=1, dims=0)
    sem_dist = (embedding - emb_perm).norm(dim=-1).clamp(0.0, 1.4)
    active = (sem_dist > 0.25).float()

    zero_noise = torch.zeros(batch, STYLE, device=device)
    zero_state = torch.zeros(2, batch, model.width, device=device)

    text_a, prior_a, _ = model.parameters_for_style(embedding)
    text_b, prior_b, _ = model.parameters_for_style(emb_perm)
    mu_a, _ = prior_a.chunk(2, dim=-1)
    mu_b, _ = prior_b.chunk(2, dim=-1)

    prior_sep = (mu_a - mu_b).norm(dim=-1) / (STYLE**0.5)
    loss_prior = (active * F.relu(0.55 * sem_dist - prior_sep)).mean()

    a_slice = audio[:, :32]
    sw = infer_stage_weights(a_slice)
    pred_a, _, _ = model.decode_with_stage(a_slice, text_a, prior_a, zero_noise, zero_state, sw)
    pred_b, _, _ = model.decode_with_stage(a_slice, text_b, prior_b, zero_noise, zero_state, sw)
    nonlip_diff = (pred_a[:, :, :22] - pred_b[:, :, :22]).abs().mean(dim=(1, 2))
    target_low = (0.082 * sem_dist).clamp(max=0.052)
    loss_margin = (active * (F.relu(target_low - nonlip_diff) + 0.7 * F.relu(nonlip_diff - 0.082))).mean()
    lip_drift = (pred_a[:, :, _LIP_CORE_COLS] - pred_b[:, :, _LIP_CORE_COLS]).abs().mean()
    loss = 0.08 * loss_prior + 0.55 * loss_margin + 0.14 * lip_drift

    if h3_pairs:
        r0, r1 = h3_pairs[int(rng.integers(len(h3_pairs)))]
        n_f = min(48, len(r0["audio"]), len(r1["audio"]))
        ta = torch.from_numpy(r0["audio"][None, :n_f]).to(device=device, dtype=torch.float32)
        te0 = torch.from_numpy(vec_lookup.get(r0["text"], r0["history"])[None]).to(device=device, dtype=torch.float32)
        te1 = torch.from_numpy(vec_lookup.get(r1["text"], r1["history"])[None]).to(device=device, dtype=torch.float32)
        ty0 = torch.from_numpy(r0["y"][None, :n_f]).to(device=device, dtype=torch.float32)
        ty1 = torch.from_numpy(r1["y"][None, :n_f]).to(device=device, dtype=torch.float32)
        zn = torch.zeros(1, STYLE, device=device)
        zs = torch.zeros(2, 1, model.width, device=device)
        p0, _ = model(ta, te0, zn, zs)
        p1, _ = model(ta, te1, zn, zs)
        pred_delta = p0[:, :, :22].mean(dim=1) - p1[:, :, :22].mean(dim=1)
        gt_delta = ty0[:, :, :22].mean(dim=1) - ty1[:, :, :22].mean(dim=1)
        loss = loss + 0.35 * F.smooth_l1_loss(pred_delta, gt_delta, beta=0.02)

    return loss


def export_dialogue_onnx(model: DialogueHierarchicalStudent, out_dir: Path, name: str) -> Path:
    import onnxruntime as ort

    cpu_model = DialogueHierarchicalStudent(width=model.width).cpu()
    cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    cpu_model.eval()
    args = (
        torch.zeros(1, 4, AUDIO_DIM),
        torch.zeros(1, DIM),
        torch.zeros(1, STYLE),
        torch.zeros(2, 1, model.width),
    )
    target = out_dir / f"{name}.onnx"
    torch.onnx.export(
        cpu_model,
        args,
        str(target),
        dynamo=False,
        opset_version=17,
        input_names=["audio", "embedding", "style_noise", "state"],
        output_names=["motion", "next_state"],
        dynamic_axes={"audio": {1: "time"}, "motion": {1: "time"}},
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(target), opts, providers=["CPUExecutionProvider"])
    for test_t in (1, 3, 4, 48, 120):
        test_args = (
            torch.randn(1, test_t, AUDIO_DIM),
            torch.randn(1, DIM),
            torch.randn(1, STYLE),
            torch.zeros(2, 1, model.width),
        )
        outputs = session.run(
            None, {inp.name: val.numpy() for inp, val in zip(session.get_inputs(), test_args)}
        )
        with torch.inference_mode():
            py_motion, py_state = cpu_model(*test_args)
            np.testing.assert_allclose(outputs[0], py_motion.numpy(), atol=3e-5)
            np.testing.assert_allclose(outputs[1], py_state.numpy(), atol=3e-5)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Train stage-conditioned Mandarin dialogue student (F11).")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--out-dir", type=Path, default=ROOT / ".cache/dialogue-training")
    parser.add_argument("--warm-start", type=Path, default=ROOT / "assets/models/H-dialogue-w128-s23.pt")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke training mode for CI/E2E verification.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device, dev_info = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        torch.set_num_threads(4)

    beat_adapter = Beat2DialogueAdapter(args.cache, window_len=64)
    train_windows = beat_adapter.load_windows(split="train")
    buckets: dict[str, list[dict[str, Any]]] = {st: [] for st in VALID_STAGES}
    for w in train_windows:
        buckets[w["stage"]].append(w)

    augmentor = MultiIntentContextAugmentor(args.cache)
    cavfa_train = augmentor.load_cavfa_rows(split="train")
    h3_train_pairs = augmentor.load_h3_visible_pairs(split="train", require_context_matched=True)
    susu = SuSuInterActsAdapter(args.cache)
    susu_windows = susu.load_windows(split="train") if susu.available else []

    vec_lookup = TextVectorLookup(args.cache / "text-vectors")
    model = DialogueHierarchicalStudent(width=128).to(device)
    warm_started = False
    if args.warm_start.is_file():
        ckpt = torch.load(args.warm_start, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state"], strict=False)
        warm_started = True

    stage_params = (
        list(model.stage_embedding.parameters())
        + list(model.stage_to_l1.parameters())
        + list(model.stage_to_l2.parameters())
        + list(model.stage_oral_suppress.parameters())
    )
    stage_ids_set = {id(p) for p in stage_params}
    fast_base = (
        list(model.face_oral.parameters())
        + list(model.l0_face_tonic.parameters())
        + list(model.prior.parameters())
    )
    fast_ids_set = {id(p) for p in fast_base}
    core_params = [
        p for p in model.parameters() if id(p) not in stage_ids_set and id(p) not in fast_ids_set
    ]

    opt = torch.optim.AdamW(
        [
            {"params": stage_params, "lr": 3.5e-3, "weight_decay": 1e-4},
            {"params": fast_base, "lr": 6.0e-4, "weight_decay": 1e-4},
            {"params": core_params, "lr": 2.5e-4, "weight_decay": 1.5e-4},
        ]
    )
    steps = max(1, int(args.steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    batch_size = 4 if args.smoke else int(args.batch)
    clip_cache: dict[str, dict[str, Any]] = {}
    loss_history: list[float] = []

    model.train()
    for step in range(steps):
        # 1. BEAT2 zh 4-stage batch (listening, pre_speech, speaking, post_speech)
        b_aud, b_emb, b_tgt, b_msk, b_stg = _sample_beat_batch(
            buckets, vec_lookup, rng, batch_size, device
        )
        text, prior, posterior = model.parameters_for_style(b_emb, b_tgt, b_msk)
        use_prior = step % 2 == 0
        noise = (
            torch.zeros(batch_size, STYLE, device=device)
            if use_prior
            else 0.5 * torch.randn(batch_size, STYLE, device=device)
        )
        state = torch.zeros(2, batch_size, model.width, device=device)
        dist = prior if use_prior else posterior

        # Discrete stage training + causal inferred-stage consistency (40% of steps)
        sw_discrete = F.one_hot(b_stg, num_classes=4).to(b_aud.dtype)
        pred_b, _, _ = model.decode_with_stage(b_aud, text, dist, noise, state, sw_discrete)

        loss_beat = (
            objective(
                pred_b,
                b_tgt,
                b_msk,
                ranges=[(0, 22), (22, 51), (51, 57), (57, 123), (123, OUTPUT_DIM)],
                range_weights={(0, 22): 0.8, (22, 51): 1.6, (51, 57): 1.3, (57, 123): 1.0, (123, OUTPUT_DIM): 1.0},
            )
            + 0.45 * skeletal_jerk_loss(pred_b, b_tgt, b_msk)
            + 1.60 * _listening_silence_loss(pred_b, b_stg)
        )

        if step % 2 == 0:
            sw_causal = infer_stage_weights(b_aud)
            pred_causal, _, _ = model.decode_with_stage(b_aud, text, prior, torch.zeros_like(noise), state, sw_causal)
            loss_beat = loss_beat + 1.10 * _listening_silence_loss(pred_causal, b_stg)

        loss = loss_beat

        # 2. 3D-CAVFA zh oral & bilabial batch (including pre_speech -> speaking boundary transitions)
        if cavfa_train:
            c_aud, c_emb, c_tgt, c_msk = _sample_cavfa_batch(
                cavfa_train, augmentor, vec_lookup, rng, batch_size, 64, device, clip_cache
            )
            c_stg = torch.full((batch_size, c_aud.size(1)), STAGE_TO_ID["speaking"], device=device, dtype=torch.long)
            if step % 3 == 0 and buckets.get("listening"):
                # Prepend 10-frame real quiet BEAT2 prefix onto CAVFA speaking clip to train crisp onset transition
                pre_n = 10
                l_aud, _, l_tgt, l_msk, _ = _sample_beat_batch(
                    {"listening": buckets["listening"]}, vec_lookup, rng, batch_size, device
                )
                c_aud = torch.cat([l_aud[:, :pre_n], c_aud[:, pre_n:]], dim=1)
                c_tgt = torch.cat([l_tgt[:, :pre_n], c_tgt[:, pre_n:]], dim=1)
                c_msk = torch.cat([l_msk[:, :pre_n], c_msk[:, pre_n:]], dim=1)
                c_stg[:, :pre_n - 2] = STAGE_TO_ID["listening"]
                c_stg[:, pre_n - 2 : pre_n] = STAGE_TO_ID["pre_speech"]
            c_txt, c_prior, _ = model.parameters_for_style(c_emb)
            c_state = torch.zeros(2, batch_size, model.width, device=device)
            c_noise = torch.zeros(batch_size, STYLE, device=device)
            c_sw = F.one_hot(c_stg, num_classes=4).to(c_aud.dtype)
            pred_c, _, _ = model.decode_with_stage(c_aud, c_txt, c_prior, c_noise, c_state, c_sw)
            loss_cavfa = objective(
                pred_c, c_tgt, c_msk, ranges=[(0, 22), (22, 51)], range_weights={(0, 22): 1.0, (22, 51): 1.6}
            ) + 0.35 * _bilabial_closure_loss(pred_c, c_tgt, c_msk)
            loss = loss + 0.90 * loss_cavfa

        # 3. H3 visible-only context contrast (no internal latents)
        if not args.smoke and step % 2 == 0:
            loss = loss + 0.55 * _h3_visible_contrast_loss(
                model, b_aud, b_emb, h3_train_pairs, vec_lookup, rng, device
            )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        loss_history.append(float(loss.detach().cpu().item()))

        if step == 0 or (step + 1) % 50 == 0 or step == steps - 1:
            print(f"[F11] step={step + 1}/{steps} loss={loss_history[-1]:.5f}", flush=True)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )
    if device.type == "cuda" and peak_vram_mb >= _MAX_VRAM_MB:
        raise RuntimeError(f"Peak VRAM {peak_vram_mb} MB exceeded 1.5 GB guard ({_MAX_VRAM_MB} MB)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = f"H-dialogue-w128-s{args.seed}"
    pt_path = args.out_dir / f"{name}.pt"
    torch.save(
        {
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "width": 128,
            "variant": "H_dialogue",
            "stages": list(VALID_STAGES),
        },
        pt_path,
    )
    onnx_path = export_dialogue_onnx(model, args.out_dir, name)

    summary = {
        "name": name,
        "revision": 4,
        "variant": "H_dialogue",
        "width": 128,
        "seed": args.seed,
        "steps": steps,
        "smoke": bool(args.smoke),
        "warm_started_from": str(args.warm_start.name) if warm_started else None,
        "stages": list(VALID_STAGES),
        "training_device": str(device),
        "device_guard": dev_info,
        "peak_vram_mb": peak_vram_mb,
        "parameters": sum(p.numel() for p in model.parameters()),
        "final_loss": round(loss_history[-1], 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dataset_counts": {
            "beat2_zh_train_windows": len(train_windows),
            "cavfa_train_clips": len(cavfa_train),
            "h3_train_visible_pairs": len(h3_train_pairs),
            "susu_available": bool(susu.available),
            "susu_train_windows": len(susu_windows),
        },
        "onnx": onnx_path.name,
    }
    json_path = args.out_dir / f"{name}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
