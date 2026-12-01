"""Mandarin dialogue, listening, turn-taking, and visible-motion dataset adapters (F11)."""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from runtime.features import AUDIO_DIM, FPS
from runtime.rig import BODY_IDS, FACE, JOINTS, OUTPUT_DIM

VALID_STAGES: tuple[str, ...] = ("listening", "pre_speech", "speaking", "post_speech")
STAGE_TO_ID: dict[str, int] = {stage: idx for idx, stage in enumerate(VALID_STAGES)}
ID_TO_STAGE: dict[int, str] = {idx: stage for idx, stage in enumerate(VALID_STAGES)}

_JAW_OPEN_IDX = FACE.index("jawOpen")
_QUIET_ORAL_INDICES = (
    FACE.index("jawOpen"),
    FACE.index("mouthFunnel"),
    FACE.index("mouthPucker"),
    FACE.index("mouthLowerDownLeft"),
    FACE.index("mouthLowerDownRight"),
    FACE.index("mouthUpperUpLeft"),
    FACE.index("mouthUpperUpRight"),
)
_SILENCE_TOKENS = frozenset({"", "sp", "sil", "spn", "<unk>", "pau"})
_SMPLX_42_INDICES = np.asarray([15, *BODY_IDS], dtype=np.int64)
_MAX_SUSU_RESAMPLED_FRAMES = 1_000_000
_INTERVAL_RE = re.compile(
    r'xmin\s*=\s*([0-9.eE+-]+)\s+xmax\s*=\s*([0-9.eE+-]+)\s+text\s*=\s*"([^"]*)"'
)


def _normalize_quaternions(quats: np.ndarray) -> np.ndarray:
    q = np.asarray(quats, dtype=np.float32)
    q = np.where(np.isfinite(q), q, 0.0)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = norms > 1e-8
    out = np.where(safe, q / np.maximum(norms, 1e-8), 0.0)
    identity_mask = ~safe[..., 0]
    if np.any(identity_mask):
        out[identity_mask] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return out.astype(np.float32)


def _resample_linear(arr: np.ndarray, n_out: int) -> np.ndarray:
    if n_out <= 0:
        return np.zeros((0, *arr.shape[1:]), dtype=np.float32)
    n_in = len(arr)
    if n_in == 0:
        return np.zeros((n_out, *arr.shape[1:]), dtype=np.float32)
    if n_in == 1 or n_out == 1:
        return np.repeat(arr[:1], n_out, axis=0).astype(np.float32)
    pos = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float64)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    alpha = (pos - lo).astype(np.float32)
    while alpha.ndim < arr.ndim:
        alpha = alpha[..., None]
    return ((1.0 - alpha) * arr[lo] + alpha * arr[hi]).astype(np.float32)


def _resample_quats_nlerp(quats: np.ndarray, n_out: int) -> np.ndarray:
    q = _normalize_quaternions(quats)
    if n_out <= 0:
        return np.zeros((0, *q.shape[1:]), dtype=np.float32)
    n_in = len(quats)
    if n_in == 0:
        base = np.zeros((n_out, *q.shape[1:]), dtype=np.float32)
        base[..., 3] = 1.0
        return base
    if n_in == 1 or n_out == 1:
        return np.repeat(q[:1], n_out, axis=0).astype(np.float32)
    pos = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float64)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    alpha = (pos - lo).astype(np.float32)[..., None, None]
    q0 = q[lo]
    q1 = q[hi]
    dots = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dots < 0.0, -q1, q1)
    blended = (1.0 - alpha) * q0 + alpha * q1
    return _normalize_quaternions(blended)


def parse_textgrid_words(path: Path) -> list[tuple[float, float, str]]:
    """Parse Praat TextGrid 'words' IntervalTier into (xmin, xmax, text) tuples."""
    content = path.read_text(encoding="utf8", errors="replace")
    tier_match = re.search(r'name\s*=\s*"words"([\s\S]*?)(?:item\s*\[\d+\]:|\Z)', content)
    block = tier_match.group(1) if tier_match else content
    intervals: list[tuple[float, float, str]] = []
    for xmin_s, xmax_s, text in _INTERVAL_RE.findall(block):
        try:
            xmin = float(xmin_s)
            xmax = float(xmax_s)
        except ValueError:
            continue
        if math.isfinite(xmin) and math.isfinite(xmax) and xmax > xmin:
            intervals.append((xmin, xmax, text.strip()))
    return intervals


def _smooth_binary_vad(audio: np.ndarray, rms_threshold: float = -0.85) -> np.ndarray:
    """Compute speech activity mask [T] from audio[:, 64] log-RMS energy."""
    rms = np.asarray(audio[:, 64], dtype=np.float32)
    n = len(rms)
    if n == 0:
        return np.zeros(0, dtype=bool)
    pad = np.pad(rms, (2, 2), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(pad, 5)
    smoothed = np.median(windows, axis=1)
    active = smoothed >= rms_threshold
    # Fill tiny 1-2 frame silence dips inside active speech
    for i in range(1, n - 1):
        if not active[i] and active[i - 1] and active[i + 1]:
            active[i] = True
    return active


def _speech_mask_from_textgrid(
    intervals: list[tuple[float, float, str]], n_frames: int, fps: int | float = FPS
) -> np.ndarray:
    if isinstance(n_frames, (bool, np.bool_)):
        n_frames_int = 0
    else:
        try:
            n_frames_int = int(n_frames)
        except (TypeError, ValueError, OverflowError):
            return np.zeros(0, dtype=bool)
    if n_frames_int <= 0:
        return np.zeros(0, dtype=bool)
    if isinstance(fps, (bool, np.bool_)):
        return np.zeros(n_frames_int, dtype=bool)
    try:
        fps_f = float(fps)
    except (TypeError, ValueError, OverflowError):
        return np.zeros(n_frames_int, dtype=bool)
    if not math.isfinite(fps_f) or fps_f <= 0.0:
        return np.zeros(n_frames_int, dtype=bool)

    active = np.zeros(n_frames_int, dtype=bool)
    max_time_s = n_frames_int / fps_f
    for xmin, xmax, token in intervals:
        if token in _SILENCE_TOKENS:
            continue
        if not (math.isfinite(xmin) and math.isfinite(xmax) and xmax > xmin):
            continue
        clamped_min = max(0.0, min(max_time_s, xmin))
        clamped_max = max(0.0, min(max_time_s, xmax))
        t0 = clamped_min * fps_f
        t1 = clamped_max * fps_f
        s0 = max(0, min(n_frames_int, round(t0))) if math.isfinite(t0) else n_frames_int
        s1 = min(n_frames_int, max(0, round(t1))) if math.isfinite(t1) else n_frames_int
        if s1 > s0:
            active[s0:s1] = True
    return active


def _extract_contiguous_runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    """Return contiguous (start, end, is_active) segments covering [0, len(mask))."""
    n = len(mask)
    if n == 0:
        return []
    runs: list[tuple[int, int, bool]] = []
    cur = bool(mask[0])
    start = 0
    for idx in range(1, n):
        val = bool(mask[idx])
        if val != cur:
            runs.append((start, idx, cur))
            start = idx
            cur = val
    runs.append((start, n, cur))
    return runs


class SuSuInterActsAdapter:
    """Schema-compatible adapter for SuSuInterActs (20 fps, 63 joints, 51 ARKit face)."""

    LICENSE = "CC BY-NC 4.0"

    def __init__(self, root_dir: Path | str | None = None, target_fps: int = 30) -> None:
        t_fps = self._validate_fps(target_fps, name="target_fps")
        t_fps_int = int(t_fps)
        if t_fps_int <= 0:
            raise ValueError(f"target_fps must be >= 1 when converted to int, got {target_fps!r}")
        self.target_fps = t_fps_int
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.data_dir = self._discover_root(self.root_dir)
        self.available = self.data_dir is not None

    @staticmethod
    def _validate_fps(raw_fps: Any, name: str = "fps") -> float:
        if isinstance(raw_fps, (bool, np.bool_)) or (
            isinstance(raw_fps, np.ndarray) and raw_fps.dtype == np.bool_
        ):
            raise ValueError(f"{name} must be a positive finite number, not bool: {raw_fps!r}")
        try:
            fps = float(raw_fps)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a positive finite number, got {raw_fps!r}") from exc
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"{name} must be a positive finite number, got {raw_fps!r}")
        return fps

    @staticmethod
    def _has_dataset_files(candidate: Path, allow_direct: bool = True) -> bool:
        if not candidate.is_dir():
            return False
        manifest = candidate / "manifest.json"
        if manifest.is_file():
            try:
                meta = json.loads(manifest.read_text(encoding="utf8"))
                rows = meta.get("recordings", [])
                if meta.get("dataset", "").lower().startswith("susu") or any(
                    str(r.get("source", "")).lower().startswith("susu") for r in rows[:5]
                ):
                    return True
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                return False
        if not allow_direct:
            return False
        for npz_path in list(candidate.glob("*.npz"))[:3]:
            try:
                with np.load(npz_path, allow_pickle=False) as arc:
                    if "joints" in arc.files and "face" in arc.files:
                        return True
            except (OSError, ValueError):
                return False
        return False

    def _discover_root(self, root_dir: Path | str | None) -> Path | None:
        env_path = os.environ.get("ACTOR_SUSU_DIR")
        if env_path:
            cand = Path(env_path)
            if self._has_dataset_files(cand, allow_direct=True):
                return cand
        if root_dir is not None:
            base = Path(root_dir)
            for sub in (base / "susu_interacts", base / "SuSuInterActs"):
                if self._has_dataset_files(sub, allow_direct=True):
                    return sub
            is_named_susu = "susu" in base.name.lower()
            if self._has_dataset_files(base, allow_direct=is_named_susu):
                return base
        return None

    def resample_and_map(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Convert 20 fps, 63-joint, 51-face SuSuInterActs sample to 30 fps 42-joint contract."""
        src_fps = self._validate_fps(raw.get("fps", 20.0), name="fps")
        target_fps = self._validate_fps(self.target_fps, name="target_fps")

        face = np.asarray(raw["face"], dtype=np.float32)
        if face.ndim != 2 or face.shape[1] != len(FACE):
            raise ValueError(f"Expected face shape (N, {len(FACE)}), got {face.shape}")
        if face.shape[0] <= 0:
            raise ValueError(f"Expected non-empty face sequence (N >= 1), got {face.shape}")

        joints_raw = np.asarray(raw["joints"], dtype=np.float32)
        if joints_raw.ndim != 3 or joints_raw.shape[2] != 4:
            raise ValueError(f"Expected joints shape (N, J, 4), got {joints_raw.shape}")
        if joints_raw.shape[0] <= 0:
            raise ValueError(f"Expected non-empty joints sequence (N >= 1), got {joints_raw.shape}")
        if joints_raw.shape[0] != face.shape[0]:
            raise ValueError(
                f"Mismatched frame count: face={face.shape[0]} joints={joints_raw.shape[0]}"
            )

        n_joints_in = joints_raw.shape[1]
        expected_42 = len(JOINTS) + 1
        if n_joints_in == expected_42:
            joints_42 = joints_raw
        elif n_joints_in > expected_42:
            safe_idx = np.clip(_SMPLX_42_INDICES, 0, n_joints_in - 1)
            joints_42 = joints_raw[:, safe_idx, :]
        else:
            raise ValueError(f"Expected >= {expected_42} joints, got {n_joints_in}")

        n_in = int(face.shape[0])
        n_out_est = float(n_in) * target_fps / src_fps
        if not math.isfinite(n_out_est) or n_out_est > _MAX_SUSU_RESAMPLED_FRAMES:
            raise ValueError(
                f"Resampled frame count {n_out_est!r} exceeds maximum allowed "
                f"({_MAX_SUSU_RESAMPLED_FRAMES}) for n_in={n_in}, fps={src_fps}, "
                f"target_fps={target_fps}"
            )
        n_out = max(1, round(n_out_est))

        face = np.where(np.isfinite(face), face, 0.0)
        face_out = np.clip(_resample_linear(face, n_out), 0.0, 1.0).astype(np.float32)
        joints_out = _resample_quats_nlerp(joints_42, n_out)

        stage = str(raw.get("stage", "listening"))
        if stage not in STAGE_TO_ID:
            stage = "listening"

        return {
            "face": face_out,
            "joints": joints_out,
            "stage": stage,
            "stage_id": STAGE_TO_ID[stage],
            "stage_ids": np.full(n_out, STAGE_TO_ID[stage], dtype=np.int64),
            "fps": self.target_fps,
            "license": self.LICENSE,
            "text": str(raw.get("text", "")),
            "history": str(raw.get("history", "")),
            "source": "SuSuInterActs",
        }

    convert_sample = resample_and_map

    def load_windows(self, split: str | None = None) -> list[dict[str, Any]]:
        if not self.available or self.data_dir is None:
            return []
        windows: list[dict[str, Any]] = []
        manifest_path = self.data_dir / "manifest.json"
        if manifest_path.is_file():
            rows = json.loads(manifest_path.read_text(encoding="utf8")).get("recordings", [])
            for row in rows:
                if split is not None and row.get("split") != split:
                    continue
                npz_path = self.data_dir / row["file"]
                if not npz_path.is_file():
                    continue
                with np.load(npz_path, allow_pickle=False) as arc:
                    raw_fps = (
                        row["fps"]
                        if "fps" in row
                        else (arc["fps"].item() if "fps" in arc else 20.0)
                    )
                    raw = {
                        "fps": raw_fps,
                        "joints": arc["joints"],
                        "face": arc["face"],
                        "stage": row.get("stage", "listening"),
                        "text": row.get("text", ""),
                        "history": row.get("history", ""),
                    }
                converted = self.resample_and_map(raw)
                converted["split"] = row.get("split", "train")
                windows.append(converted)
            return windows

        for npz_path in sorted(self.data_dir.glob("*.npz")):
            with np.load(npz_path, allow_pickle=False) as arc:
                if "joints" not in arc or "face" not in arc:
                    continue
                raw_fps = arc["fps"].item() if "fps" in arc else 20.0
                raw = {
                    "fps": raw_fps,
                    "joints": arc["joints"],
                    "face": arc["face"],
                    "stage": str(arc["stage"].item()) if "stage" in arc else "listening",
                }
            converted = self.resample_and_map(raw)
            converted["split"] = "train"
            windows.append(converted)
        return windows


class Beat2DialogueAdapter:
    """Extracts 4-stage Mandarin dialogue windows from BEAT2 zh prepared + TextGrid/VAD."""

    parse_textgrid = staticmethod(parse_textgrid_words)

    def __init__(self, cache_dir: Path | str, window_len: int = 64) -> None:
        self.cache_dir = Path(cache_dir)
        self.window_len = int(window_len)
        self.prepared_dir = self.cache_dir / "prepared"
        self.captures_dir = self.cache_dir / "captures"
        self._recordings = self._index_beat_zh()
        self._windows_cache: dict[str | None, list[dict[str, Any]]] = {}

    def _index_beat_zh(self) -> list[dict[str, Any]]:
        prep_manifest = self.prepared_dir / "manifest.json"
        if not prep_manifest.is_file():
            return []
        prep_rows = json.loads(prep_manifest.read_text(encoding="utf8")).get("recordings", [])
        cap_manifest = self.captures_dir / "manifest.json"
        cap_by_id: dict[str, dict[str, Any]] = {}
        if cap_manifest.is_file():
            for row in json.loads(cap_manifest.read_text(encoding="utf8")).get("recordings", []):
                if row.get("language") == "zh":
                    cap_by_id[str(row["id"])] = row

        indexed: list[dict[str, Any]] = []
        for row in prep_rows:
            if row.get("source") != "BEAT" or row.get("language") != "zh":
                continue
            npz_path = self.prepared_dir / row["file"]
            if not npz_path.is_file():
                continue
            stem = row["file"].removeprefix("beat_").removesuffix(".npz")
            cap = cap_by_id.get(stem, {})
            tg_rel = cap.get("alignment")
            tg_path = (self.captures_dir / tg_rel) if tg_rel else None
            if tg_path is not None and not tg_path.is_file():
                tg_path = None
            indexed.append(
                {
                    **row,
                    "npz_path": npz_path,
                    "textgrid_path": tg_path,
                    "recording_id": stem,
                }
            )
        return indexed

    def _slice_padded_window(
        self,
        audio: np.ndarray,
        y: np.ndarray,
        mask: np.ndarray,
        stage_ids: np.ndarray,
        start: int,
        end: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        span = end - start
        target_len = self.window_len
        if span >= target_len:
            sl = slice(start, start + target_len)
            return (
                audio[sl].copy(),
                y[sl].copy(),
                mask[sl].copy(),
                stage_ids[sl].copy(),
            )
        pad_right = target_len - span
        idx = np.minimum(np.arange(start, start + target_len), end - 1)
        a_w = audio[idx].copy()
        y_w = y[idx].copy()
        m_w = mask[idx].copy()
        s_w = stage_ids[idx].copy()
        if pad_right > 0:
            m_w[span:] = False
        return a_w, y_w, m_w, s_w

    def _extract_recording_windows(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        with np.load(row["npz_path"], allow_pickle=False) as arc:
            audio = np.asarray(arc["audio"], dtype=np.float32)
            y = np.asarray(arc["y"], dtype=np.float32)
            base_mask = np.broadcast_to(np.asarray(arc["mask"], dtype=bool), y.shape).copy()

        n_frames = len(audio)
        if n_frames == 0:
            return []

        rms_vad = _smooth_binary_vad(audio, rms_threshold=-0.85)
        tg_path: Path | None = row["textgrid_path"]
        if tg_path is not None:
            intervals = parse_textgrid_words(tg_path)
            if intervals:
                active = _speech_mask_from_textgrid(intervals, n_frames, fps=FPS)
                vad_method = "textgrid"
            else:
                active = rms_vad
                vad_method = "rms_vad"
        else:
            active = rms_vad
            vad_method = "rms_vad"

        # Verified silence frames (keep quiet frames where acoustic energy is actually quiet)
        verified_silence = (~active) & (audio[:, 64] < -0.55)
        if not np.any(verified_silence) and np.any(~active):
            verified_silence = ~active

        # Build frame-level causal stage ids across the full recording
        runs = _extract_contiguous_runs(active)
        frame_stage = np.full(n_frames, STAGE_TO_ID["listening"], dtype=np.int64)
        for seg_s, seg_e, is_act in runs:
            if is_act:
                frame_stage[seg_s:seg_e] = STAGE_TO_ID["speaking"]

        pre_len = 9   # 300 ms pre-speech anticipation
        post_len = 18  # 600 ms post-speech turn-yielding decay
        for i, (seg_s, seg_e, is_act) in enumerate(runs):
            if not is_act:
                continue
            # Check preceding pause >= 7 frames (~0.23s)
            if i > 0:
                prev_s, prev_e, prev_act = runs[i - 1]
                if not prev_act and (prev_e - prev_s) >= 7:
                    p0 = max(prev_s, seg_s - pre_len)
                    frame_stage[p0:seg_s] = STAGE_TO_ID["pre_speech"]
            # Check following pause >= 12 frames (~0.40s)
            if i + 1 < len(runs):
                next_s, next_e, next_act = runs[i + 1]
                if not next_act and (next_e - next_s) >= 12:
                    q1 = min(next_e, seg_e + post_len)
                    frame_stage[seg_e:q1] = STAGE_TO_ID["post_speech"]

        # Inject verified silence ground-truth oral closure on quiet listening frames
        y_aug = y.copy()
        m_aug = base_mask.copy()
        quiet_listen = verified_silence & (frame_stage == STAGE_TO_ID["listening"])
        if np.any(quiet_listen):
            for ch in _QUIET_ORAL_INDICES:
                y_aug[quiet_listen, ch] = 0.0
                m_aug[quiet_listen, ch] = True

        meta = {
            "split": str(row["split"]),
            "source": "BEAT2_zh",
            "recording_id": str(row["recording_id"]),
            "speaker": str(row.get("speaker", "")),
            "text": str(row.get("text", "")),
            "history": str(row.get("history", "")),
            "vad_method": vad_method,
        }

        stage_buckets: dict[str, list[dict[str, Any]]] = {st: [] for st in VALID_STAGES}

        # 1. Listening windows from silence runs >= 9 frames
        for seg_s, seg_e, is_act in runs:
            if is_act or (seg_e - seg_s) < 9:
                continue
            # Prefer interior silence where acoustic energy is quiet
            sil_slice = verified_silence[seg_s:seg_e]
            if not np.any(sil_slice):
                continue
            pos = seg_s
            while pos < seg_e:
                win_end = min(seg_e, pos + self.window_len)
                if win_end - pos < 9:
                    break
                if np.mean(audio[pos:win_end, 64] < -0.55) >= 0.4 or vad_method == "textgrid":
                    a_w, y_w, m_w, s_w = self._slice_padded_window(
                        audio, y_aug, m_aug, frame_stage, pos, win_end
                    )
                    # Force explicit listening stage inside the listening window
                    valid_len = min(self.window_len, win_end - pos)
                    s_w[:valid_len] = STAGE_TO_ID["listening"]
                    for ch in _QUIET_ORAL_INDICES:
                        y_w[:valid_len, ch] = 0.0
                        m_w[:valid_len, ch] = True
                    stage_buckets["listening"].append(
                        {
                            **meta,
                            "stage": "listening",
                            "audio": a_w,
                            "y": y_w,
                            "mask": m_w,
                            "stage_ids": s_w,
                            "onset_frame": None,
                            "offset_frame": None,
                            "valid_len": valid_len,
                        }
                    )
                pos += self.window_len

        # 2. Pre-speech & Post-speech transition windows around speech segments
        for i, (seg_s, seg_e, is_act) in enumerate(runs):
            if not is_act:
                continue
            # Pre-speech: 9 frames pre-onset + up to 23 frames of speech onset (or window_len)
            if i > 0:
                prev_s, prev_e, prev_act = runs[i - 1]
                if not prev_act and (prev_e - prev_s) >= 7:
                    w_start = max(prev_s, seg_s - pre_len)
                    w_end = min(n_frames, max(seg_e, seg_s + 16), w_start + self.window_len)
                    if w_end > seg_s and (seg_s - w_start) >= 6:
                        a_w, y_w, m_w, s_w = self._slice_padded_window(
                            audio, y_aug, m_aug, frame_stage, w_start, w_end
                        )
                        onset_rel = seg_s - w_start
                        valid_len = min(self.window_len, w_end - w_start)
                        s_w[:onset_rel] = STAGE_TO_ID["pre_speech"]
                        s_w[onset_rel:valid_len] = STAGE_TO_ID["speaking"]
                        # During pre_speech frames, jawOpen stays gently closed/preparatory
                        y_w[:max(0, onset_rel - 2), _JAW_OPEN_IDX] = 0.0
                        m_w[:max(0, onset_rel - 2), _JAW_OPEN_IDX] = True
                        stage_buckets["pre_speech"].append(
                            {
                                **meta,
                                "stage": "pre_speech",
                                "audio": a_w,
                                "y": y_w,
                                "mask": m_w,
                                "stage_ids": s_w,
                                "onset_frame": int(onset_rel),
                                "offset_frame": None,
                                "valid_len": valid_len,
                            }
                        )

            # Post-speech: up to 12 frames tail of speech + 18 frames post-speech decay
            if i + 1 < len(runs):
                next_s, next_e, next_act = runs[i + 1]
                if not next_act and (next_e - next_s) >= 12:
                    pre_tail = min(12, seg_e - seg_s)
                    w_start = seg_e - pre_tail
                    w_end = min(next_e, seg_e + post_len, w_start + self.window_len)
                    if w_end > seg_e and (w_end - seg_e) >= 10:
                        a_w, y_w, m_w, s_w = self._slice_padded_window(
                            audio, y_aug, m_aug, frame_stage, w_start, w_end
                        )
                        offset_rel = seg_e - w_start
                        valid_len = min(self.window_len, w_end - w_start)
                        s_w[:offset_rel] = STAGE_TO_ID["speaking"]
                        s_w[offset_rel:valid_len] = STAGE_TO_ID["post_speech"]
                        # After 4 frames (~130 ms) of post-speech decay, jawOpen settles to 0
                        settle_start = min(valid_len, offset_rel + 4)
                        if settle_start < valid_len:
                            y_w[settle_start:valid_len, _JAW_OPEN_IDX] = 0.0
                            m_w[settle_start:valid_len, _JAW_OPEN_IDX] = True
                        stage_buckets["post_speech"].append(
                            {
                                **meta,
                                "stage": "post_speech",
                                "audio": a_w,
                                "y": y_w,
                                "mask": m_w,
                                "stage_ids": s_w,
                                "onset_frame": None,
                                "offset_frame": int(offset_rel),
                                "valid_len": valid_len,
                            }
                        )

            # 3. Speaking windows from active speech segment
            pos = seg_s
            while pos < seg_e:
                win_end = min(seg_e, pos + self.window_len)
                if win_end - pos < 12:
                    break
                a_w, y_w, m_w, s_w = self._slice_padded_window(
                    audio, y_aug, m_aug, frame_stage, pos, win_end
                )
                valid_len = min(self.window_len, win_end - pos)
                s_w[:valid_len] = STAGE_TO_ID["speaking"]
                stage_buckets["speaking"].append(
                    {
                        **meta,
                        "stage": "speaking",
                        "audio": a_w,
                        "y": y_w,
                        "mask": m_w,
                        "stage_ids": s_w,
                        "onset_frame": None,
                        "offset_frame": None,
                        "valid_len": valid_len,
                    }
                )
                pos += self.window_len

        # Round-robin interleave across the 4 stages so early slices cover all stages
        interleaved: list[dict[str, Any]] = []
        max_len = max((len(v) for v in stage_buckets.values()), default=0)
        for idx in range(max_len):
            for st in VALID_STAGES:
                bucket = stage_buckets[st]
                if idx < len(bucket):
                    interleaved.append(bucket[idx])
        return interleaved

    def load_windows(self, split: str | None = None) -> list[dict[str, Any]]:
        if split in self._windows_cache:
            return self._windows_cache[split]
        all_windows: list[dict[str, Any]] = []
        for row in self._recordings:
            if split is not None and row.get("split") != split:
                continue
            all_windows.extend(self._extract_recording_windows(row))
        self._windows_cache[split] = all_windows
        return all_windows

    def __len__(self) -> int:
        return len(self.load_windows())

    def __iter__(self):
        return iter(self.load_windows())


class MultiIntentContextAugmentor:
    """Loads 3D-CAVFA, H3 visible-motion pairs ONLY, and cached contrasting-context pairs."""

    _H3_VISIBLE_FIELDS = ("audio", "y", "mask", "pose2d", "pts")

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        self.prepared_dir = self.cache_dir / "prepared"
        self.h3_dir = self.cache_dir / "h3-prepared"
        self.context_pair_dir = self.cache_dir / "context-pair"

    def load_cavfa_rows(self, split: str | None = None) -> list[dict[str, Any]]:
        manifest_path = self.prepared_dir / "manifest.json"
        if not manifest_path.is_file():
            return []
        rows = json.loads(manifest_path.read_text(encoding="utf8")).get("recordings", [])
        out: list[dict[str, Any]] = []
        for row in rows:
            if row.get("source") != "CAVFA":
                continue
            if split is not None and row.get("split") != split:
                continue
            npz_path = self.prepared_dir / row["file"]
            if npz_path.is_file():
                out.append({**row, "npz_path": npz_path})
        return out

    def load_cavfa_clip(self, row: dict[str, Any]) -> dict[str, Any]:
        with np.load(row["npz_path"], allow_pickle=False) as arc:
            audio = np.asarray(arc["audio"], dtype=np.float32)
            y = np.asarray(arc["y"], dtype=np.float32)
            mask = np.broadcast_to(np.asarray(arc["mask"], dtype=bool), y.shape).copy()
        return {
            "audio": audio,
            "y": y,
            "mask": mask,
            "split": str(row.get("split", "train")),
            "source": "CAVFA",
            "speaker": str(row.get("speaker", "")),
            "text": str(row.get("text", "")),
            "history": str(row.get("history", "")),
            "stage": "speaking",
            "stage_ids": np.full(len(audio), STAGE_TO_ID["speaking"], dtype=np.int64),
        }

    def load_cavfa_windows(
        self, split: str | None = None, max_clips: int | None = None
    ) -> list[dict[str, Any]]:
        rows = self.load_cavfa_rows(split=split)
        if max_clips is not None:
            rows = rows[:max_clips]
        return [self.load_cavfa_clip(r) for r in rows]

    def _load_h3_visible_sample(self, row: dict[str, Any]) -> dict[str, Any]:
        """Read ONLY visible-motion H3 fields (`audio`, `y`, `mask`, optional `pose2d`, `pts`)."""
        npz_path = self.h3_dir / row["file"]
        sample: dict[str, Any] = {
            "id": str(row["id"]),
            "split": str(row["split"]),
            "source": "H3_visible",
            "speaker": str(row["speaker"]),
            "script": str(row["script"]),
            "seed": int(row["seed"]),
            "condition": int(row["condition"]),
            "context_matched": bool(row.get("context_matched", True)),
            "cer": float(row.get("cer", 0.0)),
            "text": str(row.get("text", "")),
            "history": str(row.get("history", "")),
        }
        with np.load(npz_path, allow_pickle=False) as arc:
            for key in self._H3_VISIBLE_FIELDS:
                if key in arc.files:
                    dtype = bool if key == "mask" else (np.float64 if key == "pts" else np.float32)
                    sample[key] = np.asarray(arc[key], dtype=dtype)
        # Enforce exact shapes and mask out monocular static pose when needed
        if "mask" in sample and "y" in sample:
            sample["mask"] = np.broadcast_to(sample["mask"], sample["y"].shape).copy()
        sample["stage"] = "speaking"
        sample["stage_ids"] = np.full(len(sample["audio"]), STAGE_TO_ID["speaking"], dtype=np.int64)
        return sample

    def load_h3_visible_rows(
        self, split: str | None = None, require_context_matched: bool = False
    ) -> list[dict[str, Any]]:
        manifest_path = self.h3_dir / "manifest.json"
        if not manifest_path.is_file():
            return []
        rows = json.loads(manifest_path.read_text(encoding="utf8")).get("recordings", [])
        out: list[dict[str, Any]] = []
        for row in rows:
            if split is not None and row.get("split") != split:
                continue
            if require_context_matched and not bool(row.get("context_matched", False)):
                continue
            if (self.h3_dir / row["file"]).is_file():
                out.append(self._load_h3_visible_sample(row))
        return out

    def load_h3_visible_pairs(
        self, split: str | None = None, require_context_matched: bool = True
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        samples = self.load_h3_visible_rows(
            split=split, require_context_matched=require_context_matched
        )
        by_key: dict[tuple[str, str, int], dict[int, dict[str, Any]]] = {}
        for s in samples:
            key = (s["speaker"], s["script"], s["seed"])
            by_key.setdefault(key, {})[s["condition"]] = s
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for key in sorted(by_key):
            conds = by_key[key]
            if 0 in conds and 1 in conds:
                pairs.append((conds[0], conds[1]))
        return pairs

    def load_context_pair_cache(self) -> dict[str, Any] | None:
        left_p = self.context_pair_dir / "left.json"
        right_p = self.context_pair_dir / "right.json"
        wav_p = self.context_pair_dir / "voice.wav"
        if not (left_p.is_file() and right_p.is_file()):
            return None
        left = json.loads(left_p.read_text(encoding="utf8"))
        right = json.loads(right_p.read_text(encoding="utf8"))
        return {
            "text": left.get("text", ""),
            "left_history": left.get("history", ""),
            "right_history": right.get("history", ""),
            "seed": int(left.get("seed", 23)),
            "voice_wav": str(wav_p) if wav_p.is_file() else None,
        }

    def build_corpus_summary(self) -> dict[str, Any]:
        cavfa_counts = {
            sp: len(self.load_cavfa_rows(split=sp)) for sp in ("train", "val", "test")
        }
        h3_counts = {
            sp: len(self.load_h3_visible_rows(split=sp)) for sp in ("train", "val", "test")
        }
        h3_pairs = {
            sp: len(self.load_h3_visible_pairs(split=sp, require_context_matched=True))
            for sp in ("train", "val", "test")
        }
        ctx = self.load_context_pair_cache()
        return {
            "cavfa": cavfa_counts,
            "h3_visible": h3_counts,
            "h3_matched_pairs": h3_pairs,
            "context_pair_cached": ctx is not None,
            "output_dim": OUTPUT_DIM,
            "audio_dim": AUDIO_DIM,
        }
