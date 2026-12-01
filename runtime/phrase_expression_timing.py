"""Word-level lexical-semantic & acoustic-prosodic intra-phrase expression timing at 30 Hz.

Predicts continuous phrase-internal onset, peak, inter-phrase valley release, and final-rheme
re-recruitment for:
  1. Bilateral mouth-corner & cheek lift (`corner_contour` in `[-0.35, +0.85]`)
  2. Medial/lateral brow prominence (`brow_contour` in `[-0.45, +0.65]`)

Combines two strictly streaming-compatible signals:
  - Script-side prosodic-foot semantic appraisal & information-structure rheme salience computed
    once at utterance start over `PhoneticCoarticulator.syllables` using `BGE-small-zh` (`< 2 ms`).
  - Audio-side vocal-tract shortening (high-vs-low mel formant shift during lip-corner retraction),
    F0 excursion/slope, intensity attack, and inter-word acoustic valley dips on `11 x 67` windows.

Bit-for-bit identical between 1-frame streaming chunks and full-utterance batch calls.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np

from runtime.features import AUDIO_DIM, FPS
from runtime.phonetics import CENTER_POS, OFFSETS
from runtime.rig import ROOT

TIMING_ASSET = ROOT / "assets/phrase-expression-timing.json"

FUNCTION_PARTICLES = frozenset(
    {
        "的",
        "地",
        "得",
        "是",
        "与",
        "和",
        "及",
        "而",
        "在",
        "从",
        "对",
        "向",
        "把",
        "将",
        "让",
        "为",
        "了",
        "着",
        "过",
        "于",
        "并",
        "或",
        "被",
        "给",
        "所",
        "之",
    }
)

POSITIVE_MORPH_CHARS = frozenset(
    "成好美喜乐欢笑暖爱新优强高升进赢胜棒赞亮甜顺畅福康益助推引桥光希望活精妙善真亲友"
)
CONTRAST_OR_EMPH_CHARS = frozenset(
    "更最真尤特非必定绝全核关隐内外深重巨极非常却但实"
)

FEATURE_NAMES: tuple[str, ...] = (
    "formant_shortening",
    "upper_brilliance",
    "f0_fast",
    "f0_foot",
    "f0_slope",
    "energy_fast",
    "energy_attack",
    "energy_valley",
    "voicing_gate",
    "lex_warmth_cur",
    "lex_warmth_ahead",
    "lex_valley",
    "rheme_focus",
    "lex_prosody_interaction",
)

DEFAULT_MODEL: dict[str, Any] = {
    "version": "1.0",
    "fps": 30,
    "feature_names": list(FEATURE_NAMES),
    # Default physics-and-linguistics prior weights before/fallback if JSON absent;
    # overwritten by speaker-held-out ridge fit in `training/fit_phrase_expression_timing.py`.
    "corner_weights": [
        0.165,   # formant_shortening (vocal-tract shortening raises F2/F3!)
        0.085,   # upper_brilliance
        0.115,   # f0_fast
        0.075,   # f0_foot
        0.055,   # f0_slope
        0.080,   # energy_fast
        0.050,   # energy_attack
        -0.195,  # energy_valley (active release in acoustic dips!)
        0.045,   # voicing_gate
        0.260,   # lex_warmth_cur
        0.140,   # lex_warmth_ahead
        -0.240,  # lex_valley (active release across function words & commas!)
        0.185,   # rheme_focus (clause-final head noun re-rise!)
        0.155,   # lex_prosody_interaction
    ],
    "corner_bias": -0.025,
    "brow_weights": [
        0.035,   # formant_shortening
        0.040,   # upper_brilliance
        0.165,   # f0_fast
        0.095,   # f0_foot
        0.090,   # f0_slope
        0.135,   # energy_fast
        0.115,   # energy_attack
        -0.145,  # energy_valley
        0.040,   # voicing_gate
        0.055,   # lex_warmth_cur
        0.045,   # lex_warmth_ahead
        -0.150,  # lex_valley
        0.195,   # rheme_focus
        0.090,   # lex_prosody_interaction
    ],
    "brow_bias": -0.020,
    "corner_tau_rise_s": 0.11,
    "corner_tau_fall_s": 0.14,
    "brow_tau_rise_s": 0.10,
    "brow_tau_fall_s": 0.16,
    "monologue_gain": 0.48,
}


@lru_cache(maxsize=1)
def load_phrase_timing_model() -> dict[str, Any]:
    if TIMING_ASSET.is_file():
        data = json.loads(TIMING_ASSET.read_text(encoding="utf-8"))
        if data.get("fps") == FPS and len(data.get("corner_weights", ())) == len(FEATURE_NAMES):
            return data
    return DEFAULT_MODEL


@lru_cache(maxsize=1)
def _semantic_anchors() -> tuple[Any, np.ndarray, np.ndarray] | None:
    """Lazily reuse shared BGE-small-zh encoder to score prosodic feet in < 2 ms."""
    try:
        from runtime.action_director import _shared_semantics

        enc = _shared_semantics()
        pos_texts = (
            "个人成长、突破创新、积极向上、温暖喜悦、美好收获",
            "核心引擎、关键动力、健康益处、愉快分享、欣慰期待",
        )
        neu_texts = (
            "一般过渡连接词、客观背景说明、普通日常陈述",
            "平淡例行步骤、中性语法结构、停顿转折",
        )
        pos_vec = np.mean([enc.encode(t, "") for t in pos_texts], axis=0)
        neu_vec = np.mean([enc.encode(t, "") for t in neu_texts], axis=0)
        direction = pos_vec - neu_vec
        direction /= max(1e-8, float(np.linalg.norm(direction)))

        focus_vec = enc.encode("核心重点、关键结论、最重要的一点、隐形引擎与桥梁", "")
        focus_dir = focus_vec - neu_vec
        focus_dir /= max(1e-8, float(np.linalg.norm(focus_dir)))
        return enc, direction.astype(np.float32), focus_dir.astype(np.float32)
    except Exception:
        return None


def _is_real_semantics_warm() -> bool:
    """Return True if a real `Semantics` encoder is already loaded in memory (avoiding cold loads in mocked tests)."""
    import sys

    ad = sys.modules.get("runtime.action_director")
    if ad is not None and getattr(ad, "_SHARED_SEMANTICS", None) is not None:
        return True
    sv = sys.modules.get("runtime.serve")
    enc = getattr(sv, "encoder", None) if sv is not None else None
    return enc is not None and type(enc).__name__ == "Semantics"


def build_lexical_contour(
    syllables: list[dict],
    pause_after: dict[int, int],
    clause_by_syllable: list[int],
    *,
    use_bge: bool = True,
) -> dict[str, np.ndarray]:
    """Build per-syllable `[lex_warmth, lex_valley, rheme_focus]` contours for a Mandarin script."""
    m = len(syllables)
    if m == 0:
        empty = np.empty(0, dtype=np.float32)
        return {"warmth": empty, "valley": empty, "rheme": empty}

    warmth = np.zeros(m, dtype=np.float32)
    valley = np.zeros(m, dtype=np.float32)
    rheme = np.zeros(m, dtype=np.float32)

    # Segment syllables into prosodic feet bounded by punctuation pauses or grammatical particles
    feet: list[tuple[int, int, str]] = []
    start = 0
    for idx, syl in enumerate(syllables):
        ch = syl.get("char", "")
        is_func = ch in FUNCTION_PARTICLES
        has_pause = idx in pause_after
        if is_func:
            if idx > start:
                feet.append((start, idx, "".join(syllables[k]["char"] for k in range(start, idx))))
            valley[idx] = 0.85
            warmth[idx] = -0.18
            start = idx + 1
        elif has_pause:
            feet.append((start, idx + 1, "".join(syllables[k]["char"] for k in range(start, idx + 1))))
            start = idx + 1
    if start < m:
        feet.append((start, m, "".join(syllables[k]["char"] for k in range(start, m))))

    sem = _semantic_anchors() if use_bge else None
    foot_scores = []
    for s_i, e_i, word in feet:
        if not word:
            foot_scores.append((s_i, e_i, 0.0, 0.0))
            continue
        pos_morph = sum(c in POSITIVE_MORPH_CHARS for c in word) / max(1, len(word))
        emph_morph = sum(c in CONTRAST_OR_EMPH_CHARS for c in word) / max(1, len(word))
        w_score = 0.55 * pos_morph
        f_score = 0.45 * emph_morph + (0.15 if len(word) >= 4 else 0.05 if len(word) >= 2 else -0.08)
        if sem is not None and len(word) >= 2:
            enc, pos_dir, foc_dir = sem
            vec = enc.encode(word, "")
            w_bge = float(np.clip((vec @ pos_dir - 0.02) * 2.8, -0.35, 0.75))
            f_bge = float(np.clip((vec @ foc_dir - 0.02) * 2.4, -0.20, 0.65))
            w_score = 0.62 * w_bge + 0.38 * w_score
            f_score = 0.55 * f_bge + 0.45 * f_score
        foot_scores.append((s_i, e_i, w_score, f_score))

    # Relative contrast within the sentence so the top focal words stand out against setup words!
    if len(foot_scores) >= 2:
        w_vals = np.array([x[2] for x in foot_scores], dtype=np.float32)
        w_med = float(np.median(w_vals))
        w_span = max(0.12, float(np.percentile(w_vals, 85) - np.percentile(w_vals, 20)))
    else:
        w_med, w_span = 0.0, 0.25

    # Clause lengths and clause-final rheme identification
    clause_ends: dict[int, int] = {}
    for k, c_id in enumerate(clause_by_syllable):
        clause_ends[c_id] = k
    last_clause_id = max(clause_ends) if clause_ends else 0

    for idx_f, (s_i, e_i, w_raw, f_raw) in enumerate(foot_scores):
        rel_w = float(np.clip((w_raw - w_med) / w_span * 0.45 + 0.38 * w_raw, -0.35, 0.88))
        pos_morph = sum(syllables[k].get("char", "") in POSITIVE_MORPH_CHARS for k in range(s_i, e_i)) / max(1, e_i - s_i)
        c_id = clause_by_syllable[e_i - 1]
        is_clause_end = (e_i - 1) == clause_ends.get(c_id, -1)
        is_utterance_rheme = is_clause_end and (c_id == last_clause_id)
        prev_pause = pause_after.get(s_i - 1, 0) if s_i > 0 else 0
        next_pause = pause_after.get(e_i - 1, 0)
        follows_de = e_i < m and syllables[e_i].get("char") == "的"
        after_copula = (
            s_i > 0
            and syllables[s_i - 1].get("char") in {"是", "在", "有", "把", "将", "让"}
            and not is_clause_end
        )

        rheme_boost = 0.48 if is_utterance_rheme else (0.28 if is_clause_end and e_i > 3 else 0.0)

        if idx_f == 0 and e_i <= 3 and next_pause >= 4 and not is_utterance_rheme:
            # Clause-initial short topic announcement: brow marks focus, mouth corners stay released
            rel_w = min(rel_w, -0.18)
            valley[s_i:e_i] = np.maximum(valley[s_i:e_i], 0.65)
            rheme_boost += 0.16
        elif follows_de and not is_clause_end and pos_morph == 0.0:
            # Neutral pre-nominal modifier `[Mod] + 的 + [Head]` (never suppress overtly warm modifiers like `幸福的`!)
            rel_w = min(rel_w * 0.20, -0.22)
            valley[s_i:e_i] = np.maximum(valley[s_i:e_i], 0.75)
        elif prev_pause == 3 and not is_utterance_rheme:
            # Coordinate list item after `、`
            rel_w = min(rel_w * 0.30, -0.08)
            valley[s_i:e_i] = np.maximum(valley[s_i:e_i], 0.55)
        elif after_copula:
            # Predicate verb leading into focal object (`是推动...`, `是连接...`)
            rel_w = min(rel_w * 0.35, -0.06)
            valley[s_i:e_i] = np.maximum(valley[s_i:e_i], 0.38)
        elif is_clause_end and e_i > 3:
            # Clause-final nuclear head noun / focal phrase
            floor_w = 0.44 if pos_morph > 0 else 0.24
            rel_w = max(rel_w + (0.34 if is_utterance_rheme else 0.24), floor_w)

        length = max(1, e_i - s_i)
        for offset in range(length):
            k = s_i + offset
            arch = 0.82 + 0.26 * np.sin(np.pi * (offset + 0.6) / max(1.2, length))
            tone = syllables[k].get("tone", 1)
            tone_boost = 0.10 if tone == 4 else (0.06 if tone == 2 else (-0.12 if tone == 5 else 0.0))
            warmth[k] = float(np.clip(rel_w * arch + (0.20 if is_utterance_rheme else 0.0), -0.45, 0.92))
            rheme[k] = float(np.clip((f_raw + rheme_boost + tone_boost) * arch, -0.20, 0.95))

    return {"warmth": warmth, "valley": valley, "rheme": rheme}


class PhraseExpressionTiming:
    """Streaming-exact 30 Hz lexical-prosodic timing generator for mouth corners & brows."""

    def __init__(
        self,
        syllables: list[dict] | None = None,
        pause_after: dict[int, int] | None = None,
        clause_by_syllable: list[int] | None = None,
        *,
        use_bge: bool = True,
    ) -> None:
        self.syllables = syllables or []
        self.pause_after = pause_after or {}
        self.clause_by_syllable = clause_by_syllable or [0] * len(self.syllables)
        self.lexical = build_lexical_contour(
            self.syllables, self.pause_after, self.clause_by_syllable, use_bge=use_bge
        )
        # Causal streaming EMA states (guaranteed chunk-size invariant)
        self._initialized = False
        self._timbre_ema = 0.0
        self._brilliance_ema = 0.0
        self._pitch_ema = 0.0
        self._energy_ema = -0.35
        self._f0_fast = 0.0
        self._f0_foot = 0.0
        self._en_fast = 0.0
        self._voice_ema = 0.0
        self._corner_state = 0.0
        self._brow_state = 0.0
        self.last_features = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
        self.last_corner_contour = np.empty(0, dtype=np.float32)
        self.last_brow_contour = np.empty(0, dtype=np.float32)

    def _sample_lexical(self, syl_pos: float) -> tuple[float, float, float, float]:
        m = len(self.syllables)
        if m == 0 or syl_pos < 0:
            return 0.0, 0.0, 0.0, 0.0
        x = float(np.clip(syl_pos, 0.0, m - 1.0))
        x_ahead = float(np.clip(syl_pos + 1.15, 0.0, m - 1.0))
        grid = np.arange(m, dtype=np.float32)
        w_cur = float(np.interp(x, grid, self.lexical["warmth"]))
        w_nxt = float(np.interp(x_ahead, grid, self.lexical["warmth"]))
        val = float(np.interp(x, grid, self.lexical["valley"]))
        rhm = float(np.interp(x, grid, self.lexical["rheme"]))
        return w_cur, w_nxt, val, rhm

    def extract_features(
        self,
        windows: np.ndarray,
        syl_indices: np.ndarray | None = None,
        syl_phases: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract `(N, 14)` causal streaming acoustic + lexical features."""
        w = np.asarray(windows, dtype=np.float32).reshape(-1, len(OFFSETS), AUDIO_DIM)
        n = len(w)
        if n == 0:
            self.last_features = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
            return self.last_features

        feats = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
        a_base = 1.0 - np.exp(-1.0 / (FPS * 1.45))
        a_fast = 1.0 - np.exp(-1.0 / (FPS * 0.11))
        a_foot = 1.0 - np.exp(-1.0 / (FPS * 0.38))
        a_vox = 1.0 - np.exp(-1.0 / (FPS * 0.09))

        for i in range(n):
            win = w[i]
            cur = win[CENTER_POS]
            mel = cur[:64]
            energy = float(cur[64])
            pitch = float(cur[65])
            voicing = float(cur[66])
            voiced = voicing > 0.30 and energy > -0.78

            timbre_raw = float(mel[20:46].mean() - mel[2:15].mean())
            brill_raw = float(mel[36:56].mean() - mel[10:24].mean())

            if not self._initialized and voiced:
                self._timbre_ema = timbre_raw
                self._brilliance_ema = brill_raw
                self._pitch_ema = pitch
                self._energy_ema = energy
                self._initialized = True

            self._voice_ema += a_vox * ((1.0 if voiced else 0.0) - self._voice_ema)

            if voiced:
                d_timbre = float(np.clip(timbre_raw - self._timbre_ema, -1.8, 1.8))
                d_brill = float(np.clip(brill_raw - self._brilliance_ema, -1.8, 1.8))
                d_pitch = float(np.clip(pitch - self._pitch_ema, -1.6, 1.6))
                d_energy = float(np.clip(energy - self._energy_ema, -1.5, 1.5))

                self._timbre_ema += a_base * (timbre_raw - self._timbre_ema)
                self._brilliance_ema += a_base * (brill_raw - self._brilliance_ema)
                self._pitch_ema += a_base * (pitch - self._pitch_ema)
                self._energy_ema += a_base * (energy - self._energy_ema)
            else:
                d_timbre = 0.0
                d_brill = 0.0
                d_pitch = 0.0
                d_energy = -0.35

            self._f0_fast += a_fast * (d_pitch - self._f0_fast)
            self._f0_foot += a_foot * (d_pitch - self._f0_foot)
            self._en_fast += a_fast * (max(0.0, d_energy) - self._en_fast)

            # Lookahead slope & attack within the [-6..+4] window
            fut_vox = win[CENTER_POS : CENTER_POS + 4, 66] > 0.28
            past_vox = win[CENTER_POS - 3 : CENTER_POS, 66] > 0.28
            f0_fut = float(win[CENTER_POS : CENTER_POS + 4, 65][fut_vox].mean()) if fut_vox.any() else pitch
            f0_past = float(win[CENTER_POS - 3 : CENTER_POS, 65][past_vox].mean()) if past_vox.any() else pitch
            f0_slope = float(np.clip(f0_fut - f0_past, -1.2, 1.2)) * self._voice_ema

            en_attack = float(
                np.clip(
                    win[CENTER_POS : CENTER_POS + 4, 64].max() - win[CENTER_POS - 3 : CENTER_POS, 64].mean(),
                    0.0,
                    1.4,
                )
            )
            en_valley = float(np.clip(self._energy_ema - energy, 0.0, 1.4)) if self._initialized else 0.4

            if syl_indices is not None and i < len(syl_indices) and syl_indices[i] >= 0:
                ph = float(syl_phases[i]) if syl_phases is not None and i < len(syl_phases) else 0.0
                w_cur, w_nxt, lex_val, rhm = self._sample_lexical(float(syl_indices[i]) + ph)
            else:
                w_cur, w_nxt, lex_val, rhm = 0.0, 0.0, 0.0, 0.0
            # Unvoiced pause also acts as an inter-phrase valley release
            eff_valley = max(lex_val, 0.75 * (1.0 - self._voice_ema))
            open_gate = max(0.0, 1.0 - 0.88 * lex_val)
            prosody_salience = (0.55 * max(0.0, self._f0_fast) + 0.45 * max(0.0, d_timbre)) * open_gate
            interaction = max(0.0, w_cur + 0.20) * prosody_salience

            feats[i] = (
                d_timbre * self._voice_ema * (0.25 + 0.75 * open_gate),
                d_brill * self._voice_ema * open_gate,
                self._f0_fast * open_gate,
                self._f0_foot * open_gate,
                f0_slope * open_gate,
                self._en_fast * open_gate,
                en_attack * open_gate,
                en_valley,
                self._voice_ema,
                w_cur,
                w_nxt,
                eff_valley,
                rhm,
                interaction,
            )

        self.last_features = feats
        return feats

    def step(
        self,
        windows: np.ndarray,
        syl_indices: np.ndarray | None = None,
        syl_phases: np.ndarray | None = None,
        *,
        model: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute smoothed `(corner_contour [N], brow_contour [N])` at 30 Hz."""
        feats = self.extract_features(windows, syl_indices, syl_phases)
        n = len(feats)
        if n == 0:
            self.last_corner_contour = np.empty(0, dtype=np.float32)
            self.last_brow_contour = np.empty(0, dtype=np.float32)
            return self.last_corner_contour, self.last_brow_contour

        cfg = load_phrase_timing_model() if model is None else model
        cw = np.asarray(cfg["corner_weights"], dtype=np.float64)
        cb = float(cfg["corner_bias"])
        bw = np.asarray(cfg["brow_weights"], dtype=np.float64)
        bb = float(cfg["brow_bias"])

        c_rise = 1.0 - np.exp(-1.0 / (FPS * max(0.03, float(cfg.get("corner_tau_rise_s", 0.11)))))
        c_fall = 1.0 - np.exp(-1.0 / (FPS * max(0.03, float(cfg.get("corner_tau_fall_s", 0.14)))))
        b_rise = 1.0 - np.exp(-1.0 / (FPS * max(0.03, float(cfg.get("brow_tau_rise_s", 0.10)))))
        b_fall = 1.0 - np.exp(-1.0 / (FPS * max(0.03, float(cfg.get("brow_tau_fall_s", 0.16)))))

        corners = np.empty(n, dtype=np.float32)
        brows = np.empty(n, dtype=np.float32)
        for i in range(n):
            f_row = feats[i].astype(np.float64)
            rc = float(np.clip(float(np.dot(f_row, cw)) + cb, -0.68, 0.95))
            self._corner_state += (c_rise if rc > self._corner_state else c_fall) * (rc - self._corner_state)
            corners[i] = self._corner_state

            rb = float(np.clip(float(np.dot(f_row, bw)) + bb, -0.55, 0.80))
            self._brow_state += (b_rise if rb > self._brow_state else b_fall) * (rb - self._brow_state)
            brows[i] = self._brow_state

        self.last_corner_contour = corners
        self.last_brow_contour = brows
        return corners, brows
