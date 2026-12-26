"""L0 Psychological & Stanislavski Action-Objective Director and Full-Cycle Performance Envelope.

Bridges preceding dialogue circumstances (`history`) and spoken Mandarin lines (`text`) into:
1. Interpretable Stanislavski action objectives (`objective`) and continuous autonomic/affective axes:
   - `arousal` in [0.08, 0.95] (sympathetic activation)
   - `valence` in [-1.0, 1.0]  (emotional warmth vs tension/sorrow)
   - `restraint` in [0.0, 1.0] (emotional masking / unspoken subtext / hesitation)
2. Cohesive Qwen3-TTS `instruct` directives unifying prosodic pace, breathiness, and acting intent.
3. Biomechanical full-cycle performance envelopes:
   - `generate_pre_speech_frames`: 300 ms (9 frames @ 30 Hz) pre-phonatory inhalation & gaze/brow anticipation
   - `generate_post_speech_frames`: 600 ms (18 frames @ 30 Hz) turn-yielding facial hold & gentle exhalation decay
   - `inject_breathing`: 0.22-0.32 Hz respiratory motion modulated by arousal & pause-locked inspiratory refill
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from runtime.rig import FACE, JOINTS, OUTPUT_DIM, REST6, rotations6
from runtime.turn_face import ORAL_DYNAMIC_CHANNELS, SLOTS as TURN_FACE_SLOTS, mouth_rest_posture, release_after_voice, release_mouth
from runtime.semantics import DIM, Semantics

FACE_INDEX = {name: idx for idx, name in enumerate(FACE)}
ALL_JOINTS = ["Head", *JOINTS]
JOINT_INDEX = {name: idx for idx, name in enumerate(ALL_JOINTS)}

# Curated Mandarin Stanislavski prototypes in BGE-small-zh space:
# (key, prototype_text, prototype_history, objective, base_arousal, base_valence, base_restraint, pace_desc, tone_desc)
STANISLAVSKI_PROTOTYPES = [
    (
        "reassure_relief",
        "你平安回来就好，慢点说，不用担心。",
        "等候很久的亲人终于平安到家，悬着的心终于放下，温柔安抚对方。",
        "安抚对方并确认平安",
        0.34,
        0.68,
        0.14,
        "语速舒缓温和",
        "带着如释重负的暖意与轻柔气息",
    ),
    (
        "restrained_conflict",
        "你回来了。我知道了。",
        "刚发生了争执还没有和解，两个人又在门口见面，表面克制平静但内心紧绷犹豫。",
        "克制情绪、试探对方态度",
        0.62,
        -0.52,
        0.84,
        "语速偏慢且略带停顿",
        "声线克制低沉、压住情绪不外露，尾音留有试探余地",
    ),
    (
        "concealed_hurt",
        "没事，你先忙吧，不用管我。",
        "期待落空或被爽约冷落，心里委屈难过失落，却故意装作没事不想起冲突。",
        "掩饰失落、体贴退让并保留体面",
        0.48,
        -0.64,
        0.90,
        "语速轻缓略显无力",
        "表面平静温和却暗含轻微鼻息与克制的委屈感",
    ),
    (
        "disappointed_accept",
        "我知道了，好吧，那就按你说的办。",
        "刚刚听见一个令她失望无奈的决定，虽然心里难受但只能克制接纳。",
        "克制失望、平静接纳决定",
        0.42,
        -0.56,
        0.78,
        "语速平缓略沉",
        "克制住失落感，声音轻而收敛",
    ),
    (
        "calm_routine",
        "好的，没问题，没事你先忙你的工作吧。",
        "日常轻松融洽的工作生活交流，心情平和坦然，真诚配合对方安排。",
        "坦然应允、支持对方先忙正事",
        0.24,
        0.42,
        0.10,
        "语速自然轻快",
        "语气松弛坦然、真诚温和",
    ),
    (
        "joyful_surprise",
        "真的啊！太好了，我一直盼着这件事！",
        "老朋友或对方突然带来期待已久的好消息与旅行惊喜，发自内心高兴。",
        "欣喜分享并确认惊喜",
        0.76,
        0.86,
        0.08,
        "语速明快上扬",
        "声音明亮温暖、充满惊喜笑意与呼吸活力",
    ),
    (
        "skeptical_probe",
        "真的啊？你确定事情是这样吗？",
        "听到一个不太可信、前后矛盾或敷衍的解释，内心存疑但保持冷静审视。",
        "审慎追问、核实话语真伪",
        0.58,
        -0.34,
        0.62,
        "语速适中、重音清晰",
        "带着审慎怀疑与轻微反问上扬的试探感",
    ),
    (
        "empathetic_listen",
        "你慢慢说，我在听，别着急。",
        "面对焦虑难过或受挫的朋友坐在面前倾诉，温和陪伴给予安全感。",
        "温和倾听并引导接话",
        0.28,
        0.46,
        0.18,
        "语速柔和放慢",
        "声音温暖包容、沉稳轻柔，给对方留出倾诉空间",
    ),
    (
        "puzzled_inquiry",
        "你慢慢说，这到底是怎么回事？",
        "正在听一个令人费解、出乎意料的离奇故事，全神贯注试图理清来龙去脉。",
        "专注倾听、探究费解细节",
        0.52,
        -0.08,
        0.36,
        "语速稳健略带顿挫",
        "专注认真、带着好奇与思索求证的语气",
    ),
    (
        "firm_clarify",
        "这件事不是这样的，请你先听我把事实说清楚！",
        "面对误解、指责或紧急事态，态度果断坚定地澄清事实并表明底线。",
        "坚定澄清事实并表明立场",
        0.84,
        -0.46,
        0.26,
        "语速果断紧凑、吐字有力",
        "气息扎实沉稳、态度明确坚定",
    ),
]

SUBTEXT_CONFLICT_ANCHORS = [
    "刚发生了争执，两个人还没有和解，气氛紧张尴尬。",
    "刚刚听见令她失望难过的消息，被爽约忽略，心里受了委屈却不能发作。",
    "听到一个不太可信、敷衍隐瞒的解释，心里产生怀疑与戒备。",
]

SUBTEXT_WARM_ANCHORS = [
    "等候很久的亲人终于平安回家，安心温暖，彼此信任关爱。",
    "收到期待已久的好消息和惊喜，心情愉快轻松，日常融洽顺畅。",
    "温和安慰面前的朋友，耐心陪伴倾听。",
]

SURFACE_CALM_RE = re.compile(r"(没事|没关系|先忙|不用管|我知道了|好吧|算了|你回来了|行吧|都行)")
QUESTION_RE = re.compile(r"[?？]|(真的啊|吗|呢|怎么|为什么|难道|确定)")
EXCLAMATION_RE = re.compile(r"[!！]|(太好了|真的吗|立刻|马上|必须|绝对|千万)")
HESITATION_RE = re.compile(r"(\.\.\.|……|——|唔|嗯……|其实|只是|还是(?=[，。…]|算了|先别|让我想))")
ADVERSATIVE_RE = re.compile(r"(但是|不过|可是|明明|偏偏|却|不是这样|搞清楚)")
WARM_LEX_RE = re.compile(r"(平安|安心|高兴|好消息|惊喜|旅行|融洽|安慰|期待已久|放心|温暖|重逢|久别|终于见到|欢迎|开心|团聚|想念)")
TENSE_LEX_RE = re.compile(r"(争执|吵架|失望|委屈|爽约|难过|不可信|不太可信|怀疑|冤枉|冲突|冷落|隐瞒)")
PUZZLED_LEX_RE = re.compile(r"(费解|奇怪|离奇|意外|搞不懂|困惑|复杂)")

_SHARED_SEMANTICS: Semantics | None = None
_DEFAULT_DIRECTOR: ActionDirector | None = None


def _shared_semantics() -> Semantics:
    global _SHARED_SEMANTICS
    if _SHARED_SEMANTICS is None:
        _SHARED_SEMANTICS = Semantics()
    return _SHARED_SEMANTICS


def _softmax(scores: np.ndarray, temperature: float = 0.065) -> np.ndarray:
    scaled = (scores - np.max(scores)) / max(temperature, 1e-4)
    exp = np.exp(scaled)
    return exp / np.maximum(exp.sum(), 1e-8)


@dataclass
class ActionPlan:
    objective: str
    arousal: float
    valence: float
    restraint: float
    tts_instruct: str
    archetype: str = "calm_routine"
    confidence: float = 0.5
    breathing_hz: float = 0.25
    discourse_cues: dict[str, bool] = field(default_factory=dict)
    affect: tuple[float, ...] | None = None
    affect_source: str = "text"
    gaze_seed: int = 23
    speech_blink_scale: float = 1.0
    affect_keys: tuple = ()
    expressivity: str = "balanced"

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return asdict(self).keys()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ActionDirector:
    """Deterministic L0 Stanislavski Action-Objective and Performance Envelope Director."""

    def __init__(self, semantics: Semantics | None = None):
        self.semantics = semantics or _shared_semantics()
        self._proto_joint = np.stack(
            [self.semantics.encode(t, h) for _, t, h, *_ in STANISLAVSKI_PROTOTYPES],
            axis=0,
        ).astype(np.float32)
        self._proto_hist = np.stack(
            [self.semantics.encode("", h) for _, _, h, *_ in STANISLAVSKI_PROTOTYPES],
            axis=0,
        ).astype(np.float32)
        self._conflict_vecs = np.stack(
            [self.semantics.encode("", h) for h in SUBTEXT_CONFLICT_ANCHORS],
            axis=0,
        ).astype(np.float32)
        self._warm_vecs = np.stack(
            [self.semantics.encode("", h) for h in SUBTEXT_WARM_ANCHORS],
            axis=0,
        ).astype(np.float32)

    @classmethod
    def default(cls) -> ActionDirector:
        global _DEFAULT_DIRECTOR
        if _DEFAULT_DIRECTOR is None:
            _DEFAULT_DIRECTOR = cls()
        return _DEFAULT_DIRECTOR

    @classmethod
    def build_tts_instruct(cls, text: str, history: str = "", embedding: np.ndarray | None = None) -> str:
        return cls.default().direct(text, history, embedding=embedding).tts_instruct

    def direct(self, text: str, history: str = "", embedding: np.ndarray | None = None) -> ActionPlan:
        clean_text = (text or "").strip()
        clean_hist = (history or "").strip()

        if embedding is not None:
            joint_vec = np.asarray(embedding, dtype=np.float32).reshape(DIM)
            norm = float(np.linalg.norm(joint_vec))
            if norm > 1e-6:
                joint_vec = joint_vec / norm
        else:
            joint_vec = self.semantics.encode(clean_text, clean_hist)

        joint_sims = self._proto_joint @ joint_vec

        if clean_hist:
            hist_vec = self.semantics.encode("", clean_hist)
            hist_sims = self._proto_hist @ hist_vec
            blended_sims = 0.62 * joint_sims + 0.38 * hist_sims
            conflict_score = float(np.max(self._conflict_vecs @ hist_vec))
            warm_score = float(np.max(self._warm_vecs @ hist_vec))
        else:
            blended_sims = joint_sims.copy()
            conflict_score = 0.0
            warm_score = 0.0

        # Deterministic discourse & lexical cues refine subtext disambiguation
        is_surface_calm = bool(SURFACE_CALM_RE.search(clean_text))
        is_question = bool(QUESTION_RE.search(clean_text))
        is_exclamation = bool(EXCLAMATION_RE.search(clean_text))
        is_hesitation = bool(HESITATION_RE.search(clean_text))
        is_adversative = bool(ADVERSATIVE_RE.search(clean_text + " " + clean_hist))
        has_warm_hist = bool(WARM_LEX_RE.search(clean_hist))
        has_tense_hist = bool(TENSE_LEX_RE.search(clean_hist))
        has_puzzled_hist = bool(PUZZLED_LEX_RE.search(clean_hist))

        proto_keys = [row[0] for row in STANISLAVSKI_PROTOTYPES]
        idx_map = {k: i for i, k in enumerate(proto_keys)}

        if has_tense_hist and is_surface_calm:
            if "先忙" in clean_text or "没事" in clean_text or "不用管" in clean_text:
                blended_sims[idx_map["concealed_hurt"]] += 0.09
            elif "知道" in clean_text or "好吧" in clean_text:
                blended_sims[idx_map["disappointed_accept"]] += 0.08
            else:
                blended_sims[idx_map["restrained_conflict"]] += 0.09
        if has_warm_hist and not has_tense_hist:
            if "回来" in clean_text or "平安" in clean_hist or "重逢" in clean_hist or "终于见到" in clean_text:
                blended_sims[idx_map["reassure_relief"]] += 0.09
                blended_sims[idx_map["joyful_surprise"]] += 0.06
            elif is_question or is_exclamation or "好消息" in clean_hist or "好事" in clean_hist:
                blended_sims[idx_map["joyful_surprise"]] += 0.08
            elif "先忙" in clean_text or "没事" in clean_text:
                blended_sims[idx_map["calm_routine"]] += 0.08
        if has_puzzled_hist:
            blended_sims[idx_map["puzzled_inquiry"]] += 0.11
        if is_question and has_tense_hist:
            blended_sims[idx_map["skeptical_probe"]] += 0.08
        if is_exclamation and is_adversative and not is_surface_calm:
            blended_sims[idx_map["firm_clarify"]] += 0.09

        weights = _softmax(blended_sims, temperature=0.055)
        top_idx = int(np.argmax(weights))
        archetype, _, _, objective, _, _, _, pace_desc, tone_desc = STANISLAVSKI_PROTOTYPES[top_idx]

        arousal = float(sum(w * row[4] for w, row in zip(weights, STANISLAVSKI_PROTOTYPES)))
        valence = float(sum(w * row[5] for w, row in zip(weights, STANISLAVSKI_PROTOTYPES)))
        restraint = float(sum(w * row[6] for w, row in zip(weights, STANISLAVSKI_PROTOTYPES)))

        # Discourse & subtext modulations
        subtext_gap = max(0.0, conflict_score - warm_score)
        if is_surface_calm and (subtext_gap > 0.04 or has_tense_hist):
            restraint += 0.18 + 0.35 * subtext_gap
            arousal += 0.06
            valence -= 0.12
        if is_exclamation:
            arousal += 0.10
            restraint -= 0.08
        if is_question:
            arousal += 0.04
        if is_hesitation:
            restraint += 0.10
            arousal -= 0.03
        if is_adversative and not is_surface_calm:
            arousal += 0.08

        arousal = float(np.clip(arousal, 0.08, 0.95))
        valence = float(np.clip(valence, -1.0, 1.0))
        restraint = float(np.clip(restraint, 0.0, 1.0))
        breathing_hz = round(0.22 + 0.10 * arousal, 4)

        cues = {
            "surface_calm": is_surface_calm,
            "question": is_question,
            "exclamation": is_exclamation,
            "hesitation": is_hesitation,
            "adversative": is_adversative,
            "subtext_conflict": bool(has_tense_hist or subtext_gap > 0.05),
        }

        tts_instruct = self._format_tts_instruct(
            objective=objective,
            arousal=arousal,
            valence=valence,
            restraint=restraint,
            pace_desc=pace_desc,
            tone_desc=tone_desc,
            history=clean_hist,
        )
        return ActionPlan(
            objective=objective,
            arousal=round(arousal, 4),
            valence=round(valence, 4),
            restraint=round(restraint, 4),
            tts_instruct=tts_instruct,
            archetype=archetype,
            confidence=round(float(weights[top_idx]), 4),
            breathing_hz=breathing_hz,
            discourse_cues=cues,
        )

    __call__ = direct

    @staticmethod
    def _format_tts_instruct(
        objective: str,
        arousal: float,
        valence: float,
        restraint: float,
        pace_desc: str,
        tone_desc: str,
        history: str,
    ) -> str:
        if restraint >= 0.68:
            breath_note = "气息内敛克制，句首微吸气轻起，字句间留有欲言又止的分寸感"
        elif arousal >= 0.70:
            breath_note = "呼吸积极饱满，重音清晰有张力"
        else:
            breath_note = "呼吸平稳自然，咬字松弛清晰"

        emotion_note = (
            "底色温暖真诚" if valence >= 0.25 else ("底色含蓄紧绷" if valence <= -0.25 else "情绪沉稳专注")
        )
        parts = [
            f"表演行动目标：{objective}。",
            f"{pace_desc}，{tone_desc}，{emotion_note}，{breath_note}。",
        ]
        if history:
            parts.append(f"前情语境：{history[-260:]}")
        return "".join(parts)

    def generate_pre_speech_frames(
        self,
        first_motion_frame: np.ndarray,
        plan: ActionPlan | dict[str, Any],
        fps: int = 30,
        duration_s: float = 0.30,
        neutral_frame: np.ndarray | None = None,
    ) -> np.ndarray:
        return generate_pre_speech_frames(
            first_motion_frame=first_motion_frame,
            plan=plan,
            fps=fps,
            duration_s=duration_s,
            neutral_frame=neutral_frame,
        )

    def generate_post_speech_frames(
        self,
        last_motion_frame: np.ndarray,
        neutral_frame: np.ndarray | None = None,
        plan: ActionPlan | dict[str, Any] | None = None,
        fps: int = 30,
        duration_s: float = 0.60,
    ) -> np.ndarray:
        return generate_post_speech_frames(
            last_motion_frame=last_motion_frame,
            neutral_frame=neutral_frame,
            plan=plan,
            fps=fps,
            duration_s=duration_s,
        )

    def inject_breathing(
        self,
        track: np.ndarray,
        audio_frames: np.ndarray | None,
        plan: ActionPlan | dict[str, Any] | None = None,
        fps: int = 30,
    ) -> np.ndarray:
        return inject_breathing(track=track, audio_frames=audio_frames, plan=plan, fps=fps)


def _extract_plan_values(plan: ActionPlan | dict[str, Any] | None) -> tuple[float, float, float]:
    if plan is None:
        return 0.30, 0.15, 0.20
    arousal = float(plan["arousal"])
    valence = float(plan["valence"])
    restraint = float(plan["restraint"])
    return arousal, valence, restraint


def _default_neutral_like(reference: np.ndarray) -> np.ndarray:
    dim = reference.shape[-1]
    out = np.zeros(dim, dtype=np.float32)
    # Soft relaxed eyelid/brow baseline (~0.02)
    out[FACE_INDEX["browInnerUp"]] = 0.015
    if dim == 51 + len(ALL_JOINTS) * 4:
        # Gently anchor body joints at 70% of reference posture towards identity quaternion [0,0,0,1]
        ident = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(ALL_JOINTS), 1))
        ref_q = reference[51:].reshape(len(ALL_JOINTS), 4)
        out_q = _slerp_batch(ident, ref_q, 0.65)
        out[51:] = out_q.reshape(-1)
    elif dim == OUTPUT_DIM:
        out[51:] = 0.65 * reference[51:]
    else:
        raise ValueError(f"Unsupported motion frame dimension {dim}")
    return out


def _slerp_batch(q0: np.ndarray, q1: np.ndarray, weights: float | np.ndarray) -> np.ndarray:
    """Interpolate unit quaternions [J, 4] from q0 to q1 across scalar or [N] weights."""
    r0 = Rotation.from_quat(q0)
    r1 = Rotation.from_quat(q1)
    w = np.atleast_1d(np.asarray(weights, dtype=np.float64))
    n_joints = len(q0)
    result = np.empty((len(w), n_joints, 4), dtype=np.float32)
    for j in range(n_joints):
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([r0[j], r1[j]]))
        result[:, j, :] = slerp(np.clip(w, 0.0, 1.0)).as_quat().astype(np.float32)
    return result[0] if np.ndim(weights) == 0 else result


def _apply_joint_rotvec_offsets(
    pose_part: np.ndarray,
    joint_rotvecs: dict[str, np.ndarray],
) -> np.ndarray:
    """Compose small local axis-angle offsets [N, 3] onto either quaternion (168D) or 6D (252D) pose tracks."""
    n_frames, pose_dim = pose_part.shape
    n_joints = len(ALL_JOINTS)
    updated = pose_part.copy()
    if pose_dim == n_joints * 4:
        quats = updated.reshape(n_frames, n_joints, 4)
        for name, rv in joint_rotvecs.items():
            j = JOINT_INDEX[name]
            base_rot = Rotation.from_quat(quats[:, j, :])
            delta_rot = Rotation.from_rotvec(rv)
            quats[:, j, :] = (base_rot * delta_rot).as_quat().astype(np.float32)
        return quats.reshape(n_frames, pose_dim)
    if pose_dim == n_joints * 6:
        blocks = updated.reshape(n_frames, n_joints, 6)
        for name, rv in joint_rotvecs.items():
            j = JOINT_INDEX[name]
            # Decode 6D -> matrix, compose delta, re-encode 6D delta from REST6
            enc = blocks[:, j, :] + REST6
            x = enc[:, 0:3] / np.maximum(1e-8, np.linalg.norm(enc[:, 0:3], axis=-1, keepdims=True))
            y = enc[:, 3:6] - (x * enc[:, 3:6]).sum(axis=-1, keepdims=True) * x
            y = y / np.maximum(1e-8, np.linalg.norm(y, axis=-1, keepdims=True))
            z = np.cross(x, y)
            mat = np.stack([x, y, z], axis=-1)
            composed = Rotation.from_matrix(mat) * Rotation.from_rotvec(rv)
            cols = composed.as_matrix()[:, :, :2].transpose(0, 2, 1).reshape(n_frames, 6)
            blocks[:, j, :] = (cols - REST6).astype(np.float32)
        return blocks.reshape(n_frames, pose_dim)
    raise ValueError(f"Unsupported pose slice width {pose_dim}")


def generate_pre_speech_frames(
    first_motion_frame: np.ndarray,
    plan: ActionPlan | dict[str, Any],
    fps: int = 30,
    duration_s: float = 0.30,
    neutral_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Generate 300 ms (9 frames @ 30 Hz) pre-speech anticipation smoothly C1-blending into frame 0."""
    target = np.asarray(first_motion_frame, dtype=np.float32).reshape(-1)
    start = _default_neutral_like(target) if neutral_frame is None else np.asarray(neutral_frame, dtype=np.float32).reshape(-1)
    arousal, valence, restraint = _extract_plan_values(plan)

    n = max(1, int(round(fps * duration_s)))
    # Normalized progress s in (0, 1) so frame n-1 sits immediately before speech frame 0 (s=1)
    s = np.arange(1, n + 1, dtype=np.float32) / float(n + 1)
    # Hermite C1 smoothstep h(0)=0, h(1)=1, h'(0)=h'(1)=0
    h = s * s * (3.0 - 2.0 * s)
    # C1 bell envelope b(0)=b(1)=0, b'(0)=b'(1)=0, peak=1.0 at s=0.5 (-150 ms pre-phonatory peak)
    bell = 16.0 * (s * (1.0 - s)) ** 2
    late_bell = 27.0 * (s ** 2) * (1.0 - s) / 4.0  # peaks at s=2/3 (-100 ms oral release)

    face = start[:51][None, :] * (1.0 - h[:, None]) + target[:51][None, :] * h[:, None]

    # Preparatory oral opening (~0.04 jawOpen) vs restrained brief lip press before release
    jaw_prep = (0.032 + 0.022 * arousal) * (1.0 - 0.30 * restraint)
    face[:, FACE_INDEX["jawOpen"]] += jaw_prep * late_bell
    if restraint > 0.35:
        early_bell = 27.0 * s * ((1.0 - s) ** 2) / 4.0
        press = 0.055 * restraint * early_bell
        face[:, FACE_INDEX["mouthPressLeft"]] += press
        face[:, FACE_INDEX["mouthPressRight"]] += press

    # Subtle brow/eye attentional focus prior to phonation
    face[:, FACE_INDEX["browInnerUp"]] += (0.025 + 0.045 * max(restraint, 0.4 * arousal)) * bell
    if valence >= 0.2:
        warmth = 0.035 * valence * bell
        face[:, FACE_INDEX["cheekSquintLeft"]] += warmth
        face[:, FACE_INDEX["cheekSquintRight"]] += warmth
    if arousal > 0.55 and restraint < 0.55:
        wide = 0.040 * (arousal - 0.35) * bell
        face[:, FACE_INDEX["eyeWideLeft"]] += wide
        face[:, FACE_INDEX["eyeWideRight"]] += wide
    elif restraint >= 0.55:
        squint = 0.035 * restraint * bell
        face[:, FACE_INDEX["eyeSquintLeft"]] += squint
        face[:, FACE_INDEX["eyeSquintRight"]] += squint

    face = np.clip(face, 0.0, 1.0)

    # Planned posture and head focus. The respiratory state drives the trunk at playback.
    if target.shape[0] == 51 + len(ALL_JOINTS) * 4:
        pose = _slerp_batch(
            start[51:].reshape(len(ALL_JOINTS), 4),
            target[51:].reshape(len(ALL_JOINTS), 4),
            h,
        ).reshape(n, -1)
    else:
        pose = start[51:][None, :] * (1.0 - h[:, None]) + target[51:][None, :] * h[:, None]

    head_pitch = (-0.012 * arousal + 0.014 * restraint) * bell
    offsets = {
        "Head": np.column_stack([head_pitch, np.zeros(n), np.zeros(n)]).astype(np.float32),
    }
    pose = _apply_joint_rotvec_offsets(pose, offsets)
    return np.column_stack([face, pose]).astype(np.float32)


def generate_post_speech_frames(
    last_motion_frame: np.ndarray,
    neutral_frame: np.ndarray | None = None,
    plan: ActionPlan | dict[str, Any] | None = None,
    fps: int = 30,
    duration_s: float = 0.60,
    trailing_silence_s: float = 0.,
) -> np.ndarray:
    """Generate 600 ms (18 frames @ 30 Hz) post-speech turn-yielding hold & gentle exhalation decay."""
    last = np.asarray(last_motion_frame, dtype=np.float32).reshape(-1)
    neutral = _default_neutral_like(last) if neutral_frame is None else np.asarray(neutral_frame, dtype=np.float32).reshape(-1)
    arousal, valence, restraint = _extract_plan_values(plan)

    m = max(1, int(round(fps * duration_s)))
    t_sec = np.arange(1, m + 1, dtype=np.float32) / float(fps)
    s = np.arange(1, m + 1, dtype=np.float32) / float(m)
    h = s * s * (3.0 - 2.0 * s)

    # Emotional turn-yielding baseline retained at end of hold (avoids snapping dead to zero)
    hold_target_face = neutral[:51].copy()
    # Retain ~38% of non-oral upper/emotional expression from speech end + Stanislavski subtext residue
    hold_target_face[:22] = 0.62 * neutral[:22] + 0.38 * last[:22]
    if restraint > 0.45:
        press_hold = float(np.clip(0.055 * restraint, 0.0, 0.10))
        hold_target_face[FACE_INDEX["mouthPressLeft"]] = max(hold_target_face[FACE_INDEX["mouthPressLeft"]], press_hold)
        hold_target_face[FACE_INDEX["mouthPressRight"]] = max(hold_target_face[FACE_INDEX["mouthPressRight"]], press_hold)
        hold_target_face[FACE_INDEX["browInnerUp"]] = max(hold_target_face[FACE_INDEX["browInnerUp"]], 0.04 * restraint)

    # Oral articulation closes quickly (~130 ms time constant), while emotional upper/mouth hold decays slowly after 300 ms plateau
    oral_blend = 1.0 - np.exp(-t_sec / 0.12)
    plateau_s = np.clip((t_sec - 0.22) / max(duration_s - 0.22, 1e-3), 0.0, 1.0)
    affect_blend = plateau_s * plateau_s * (3.0 - 2.0 * plateau_s)

    face = last[:51][None, :] * (1.0 - affect_blend[:, None]) + hold_target_face[None, :] * affect_blend[:, None]
    for col in ORAL_DYNAMIC_CHANNELS:
        face[:, col] = last[col] * (1.0 - oral_blend) + hold_target_face[col] * oral_blend
    # Continue from the actual final pose. Speech can finish midway through a
    # smile or with the face at rest. The cheek releases slightly after the corner.
    for region, lag in (('mouthSmile', 0.), ('cheekSquint', .075), ('eyeSquint', .045), ('mouthDimple', .025)):
        phase = np.clip((t_sec-lag)/max(duration_s-lag, 1./fps), 0., 1.)
        release = phase * phase * (3.-2.*phase)
        for side in ('Left', 'Right'):
            col = FACE_INDEX[region+side]
            face[:, col] = last[col] + release*(neutral[col]-last[col])
    affect = plan.get('affect') if isinstance(plan, dict) else getattr(plan, 'affect', None)
    if affect is not None:
        keep = release_after_voice(trailing_silence_s, t_sec)
        face[:, TURN_FACE_SLOTS] = neutral[TURN_FACE_SLOTS] + keep*(last[TURN_FACE_SLOTS]-neutral[TURN_FACE_SLOTS])
        age = max(0., trailing_silence_s)
        release_mouth(face, last-neutral, mouth_rest_posture(affect), t_sec+age, carried_age=age)
    face = np.clip(face, 0.0, 1.0)

    # Gentle skeletal turn-yielding hold (retaining 55% of final head/body orientation so character stays engaged)
    pose_blend = 0.45 * h
    if last.shape[0] == 51 + len(ALL_JOINTS) * 4:
        pose = _slerp_batch(
            last[51:].reshape(len(ALL_JOINTS), 4),
            neutral[51:].reshape(len(ALL_JOINTS), 4),
            pose_blend,
        ).reshape(m, -1)
    else:
        pose = last[51:][None, :] * (1.0 - pose_blend[:, None]) + neutral[51:][None, :] * pose_blend[:, None]

    # Release the conversational head gesture as breathing continues independently.
    cues = plan.get("discourse_cues", {}) if plan is not None else {}
    yielding = cues.get("yield_nod", False) and not cues.get("question", False)
    turn_yield_nod = (-0.008 if yielding else 0.) * np.sin(np.pi * h) * (1.0 - 0.4 * restraint)
    offsets = {
        "Head": np.column_stack([turn_yield_nod, np.zeros(m), np.zeros(m)]).astype(np.float32),
    }
    pose = _apply_joint_rotvec_offsets(pose, offsets)
    return np.column_stack([face, pose]).astype(np.float32)


def inject_breathing(
    track: np.ndarray,
    audio_frames: np.ndarray | None,
    plan: ActionPlan | dict[str, Any] | None = None,
    fps: int = 30,
) -> np.ndarray:
    """Apply the same causal respiratory drive as the streaming performer."""
    from runtime.respiration import Respiration
    return Respiration().apply(track, audio_frames, plan or {}, fps)[0]
