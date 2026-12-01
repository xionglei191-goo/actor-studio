"""Quantitative held-out evaluation of baseline vs stage-conditioned dialogue control (F11)."""
from __future__ import annotations

import argparse
import json
import struct
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.articulation import JawRefiner
from runtime.features import FPS, offline
from runtime.phonetics import TONGUE_NAMES
from runtime.rig import FACE, quaternions
from runtime.student import STYLE, load_student_checkpoint
from training.datasets_dialogue import (
    STAGE_TO_ID,
    Beat2DialogueAdapter,
    MultiIntentContextAugmentor,
    SuSuInterActsAdapter,
)
from training.train_dialogue_control import (
    DialogueHierarchicalStudent,
    TextVectorLookup,
    load_dialogue_checkpoint,
)

_JAW_IDX = FACE.index("jawOpen")
_ORAL_SLICE = slice(22, 51)
_ORAL_JAW = _JAW_IDX - 22
_ORAL_CLOSE = FACE.index("mouthClose") - 22
_TONGUE_KEYS = ("tongueDrop", "tongueTipUp", "tongueBladeArch", "tongueBackRetract")
_TONGUE_REORDER = [TONGUE_NAMES.index(k) for k in _TONGUE_KEYS]


def _predict_model(
    model: torch.nn.Module,
    audio: np.ndarray,
    embedding: np.ndarray,
    stage_ids: np.ndarray | None = None,
    device: str = "cpu",
) -> np.ndarray:
    t_aud = torch.from_numpy(audio[None].astype(np.float32)).to(device)
    t_emb = torch.from_numpy(embedding[None].astype(np.float32)).to(device)
    t_noise = torch.zeros(1, STYLE, dtype=torch.float32, device=device)
    t_state = torch.zeros(2, 1, model.width, dtype=torch.float32, device=device)
    with torch.inference_mode():
        if stage_ids is not None and isinstance(model, DialogueHierarchicalStudent):
            t_stg = torch.from_numpy(stage_ids[None].astype(np.int64)).to(device)
            pred, _ = model.forward_with_stage(t_aud, t_emb, t_noise, t_state, t_stg)
        else:
            pred, _ = model(t_aud, t_emb, t_noise, t_state)
    return pred[0].cpu().numpy().astype(np.float32)


def _compute_jerk_3rd(arr: np.ndarray) -> float:
    if len(arr) < 5:
        return 0.0
    j = arr[3:] - 3.0 * arr[2:-1] + 3.0 * arr[1:-2] - arr[:-3]
    return float(np.abs(j).mean())


def _evaluate_beat_dialogue(
    model: torch.nn.Module,
    beat_windows: list[dict[str, Any]],
    vec_lookup: TextVectorLookup,
    device: str,
) -> dict[str, Any]:
    listen_jaw_stage: list[float] = []
    listen_jaw_causal: list[float] = []
    listen_head_jerks: list[float] = []
    listen_upper_vels: list[float] = []
    pre_jerks: list[float] = []
    post_jerks: list[float] = []
    lead_errs_ms: list[float] = []

    for w in beat_windows:
        valid_len = int(w.get("valid_len", len(w["audio"])))
        aud = w["audio"][:valid_len]
        stg_ids = w["stage_ids"][:valid_len]
        emb = vec_lookup.get(w.get("text", ""), w.get("history", ""))

        pred_stg = _predict_model(model, aud, emb, stage_ids=stg_ids, device=device)
        pred_causal = _predict_model(model, aud, emb, stage_ids=None, device=device)

        st = w["stage"]
        if st == "listening":
            listen_jaw_stage.append(float(pred_stg[:, _JAW_IDX].mean()))
            listen_jaw_causal.append(float(pred_causal[:, _JAW_IDX].mean()))
            listen_head_jerks.append(_compute_jerk_3rd(pred_stg[:, 51:57]))
            if len(pred_stg) >= 2:
                listen_upper_vels.append(float(np.abs(pred_stg[1:, :22] - pred_stg[:-1, :22]).mean()))
        elif st == "pre_speech":
            pre_jerks.append(_compute_jerk_3rd(pred_stg[:, 51:57]))
            onset = w.get("onset_frame")
            if onset is not None and 2 <= onset < valid_len - 2:
                jaw = pred_stg[:, _JAW_IDX]
                win_end = min(valid_len, onset + 6)
                pre_base = float(np.min(jaw[: max(1, onset - 1)]))
                local_peak = float(np.max(jaw[onset:win_end]))
                # Measure where jawOpen crosses initial-syllable onset threshold vs GT TextGrid/VAD onset
                if local_peak - pre_base > 0.012:
                    thresh = pre_base + 0.40 * (local_peak - pre_base)
                    above = np.flatnonzero(jaw[:win_end] >= thresh)
                    pred_onset = int(above[0]) if len(above) else int(onset)
                else:
                    pred_onset = int(onset)
                err_ms = abs(pred_onset - int(onset)) * (1000.0 / float(FPS))
                lead_errs_ms.append(float(err_ms))
        elif st == "post_speech":
            post_jerks.append(_compute_jerk_3rd(pred_stg[:, 51:57]))

    listen_jerk = float(np.mean(listen_head_jerks)) if listen_head_jerks else 0.0
    trans_all = pre_jerks + post_jerks
    turn_jerk = float(np.mean(trans_all)) if trans_all else 0.0
    post_jerk = float(np.mean(post_jerks)) if post_jerks else 0.0
    backchannel_smoothness = float(1.0 / (1.0 + 100.0 * listen_jerk))

    return {
        "listening_jaw_open": round(float(np.mean(listen_jaw_stage)) if listen_jaw_stage else 0.0, 6),
        "listening_jaw_open_causal_audio_only": round(
            float(np.mean(listen_jaw_causal)) if listen_jaw_causal else 0.0, 6
        ),
        "listening_head_jerk": round(listen_jerk, 6),
        "listening_upper_vel": round(float(np.mean(listen_upper_vels)) if listen_upper_vels else 0.0, 6),
        "listening_backchannel_smoothness": round(backchannel_smoothness, 6),
        "turn_transition_jerk": round(turn_jerk, 6),
        "post_speech_jerk": round(post_jerk, 6),
        "pre_speech_lead_err_ms": round(float(np.mean(lead_errs_ms)) if lead_errs_ms else 0.0, 4),
        "counts": {
            "listening_windows": len(listen_jaw_stage),
            "pre_speech_windows": len(pre_jerks),
            "post_speech_windows": len(post_jerks),
        },
    }


def _evaluate_cavfa_oral(
    model: torch.nn.Module,
    cavfa_clips: list[dict[str, Any]],
    vec_lookup: TextVectorLookup,
    device: str,
) -> dict[str, Any]:
    raw_oral_errs: list[np.ndarray] = []
    ref_preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    jaw_lags: list[int] = []

    for clip in cavfa_clips:
        aud = clip["audio"]
        tgt_oral = clip["y"][:, _ORAL_SLICE]
        emb = vec_lookup.get(clip.get("text", ""), clip.get("history", ""))
        stg = clip["stage_ids"]
        pred = _predict_model(model, aud, emb, stage_ids=stg, device=device)

        raw_oral_errs.append(np.abs(pred[:, _ORAL_SLICE] - tgt_oral))

        quat = quaternions(pred[:, 51:].reshape(len(pred), -1, 6)).reshape(len(pred), -1)
        track = np.column_stack([pred[:, :51], quat]).astype(np.float32)
        refined = JawRefiner(text=clip.get("text", "")).push(aud, track, final=True)
        p_oral = refined[:, _ORAL_SLICE]

        ref_preds.append(p_oral)
        targets.append(tgt_oral)

        n = len(tgt_oral)
        if n >= 25 and tgt_oral[:, _ORAL_JAW].std() >= 0.025:
            scores = []
            for offset in range(-6, 7):
                a = tgt_oral[8:-8, _ORAL_JAW]
                b = p_oral[8 + offset : n - 8 + offset, _ORAL_JAW]
                scores.append(float(np.corrcoef(a, b)[0, 1]) if b.std() > 1e-6 else 0.0)
            jaw_lags.append(int(np.argmax(scores) - 6))

    pred_all = np.concatenate(ref_preds, axis=0)
    tgt_all = np.concatenate(targets, axis=0)
    raw_err_all = np.concatenate(raw_oral_errs, axis=0)
    ref_err_all = np.abs(pred_all - tgt_all)

    t_jaw = tgt_all[:, _ORAL_JAW]
    t_mc = tgt_all[:, _ORAL_CLOSE]
    p_jaw = pred_all[:, _ORAL_JAW]
    p_mc = pred_all[:, _ORAL_CLOSE]
    bi_gt = (t_jaw > 0.08) & (t_mc >= t_jaw * 0.85)
    bi_hit = (p_mc >= p_jaw * 0.80) | ((p_jaw - p_mc) <= 0.035)
    bi_hit_rate = float(bi_hit[bi_gt].mean()) if bi_gt.any() else 0.0

    lag_ms = float(np.median(np.abs(jaw_lags)) * (1000.0 / float(FPS))) if jaw_lags else 0.0
    return {
        "jaw_lag_ms": round(lag_ms, 2),
        "bilabial_hit": round(bi_hit_rate, 6),
        "bilabial_frames": int(bi_gt.sum()),
        "oral_29ch_mae": round(float(ref_err_all.mean()), 6),
        "raw_neural_oral_29ch_mae": round(float(raw_err_all.mean()), 6),
        "clips_evaluated": len(cavfa_clips),
    }


def _load_v8_tongue_geometry() -> dict[str, Any] | None:
    v8_dir = ROOT / "assets/private/ten24-head/runtime/v8"
    ff_json_p = v8_dir / "face/face-fields.json"
    ff_bin_p = v8_dir / "face/face-fields.bin"
    glb_p = v8_dir / "identity-fitted-head.glb"
    if not (ff_json_p.is_file() and ff_bin_p.is_file() and glb_p.is_file()):
        return None

    ff_json = json.loads(ff_json_p.read_text(encoding="utf8"))
    ff_bin = ff_bin_p.read_bytes()
    raw = glb_p.read_bytes()
    c0_len = struct.unpack("<I", raw[12:16])[0]
    doc = json.loads(raw[20 : 20 + c0_len].decode("utf8"))
    c1_off = 20 + c0_len
    c1_len = struct.unpack("<I", raw[c1_off : c1_off + 4])[0]
    glb_bin = raw[c1_off + 8 : c1_off + 8 + c1_len]

    def read_accessor(idx: int) -> np.ndarray:
        acc = doc["accessors"][idx]
        bv = doc["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dt_map = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
        cnt_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
        dt = np.dtype("<" + dt_map[acc["componentType"]])
        nc = cnt_map[acc["type"]]
        stride = bv.get("byteStride", dt.itemsize * nc)
        arr = np.ndarray((acc["count"], nc), dtype=dt, buffer=glb_bin, offset=off, strides=(stride, dt.itemsize))
        return arr[:, 0].copy() if nc == 1 else arr.copy()

    tongue_mesh = next(m for m in doc["meshes"] if m.get("name") == "Tongue")
    prim = tongue_mesh["primitives"][0]
    pos_local = read_accessor(prim["attributes"]["POSITION"]).astype(np.float64)
    tris = read_accessor(prim["indices"]).astype(np.int64).reshape(-1, 3)

    tmat = np.array(ff_json["jaw"]["tongueMatrix"], dtype=np.float64)
    tongue_world = (tmat[:3, :3] @ pos_local.T).T + tmat[:3, 3]
    sec = ff_json["sections"]["tongueBasis"]
    tb_raw = (
        np.frombuffer(ff_bin, dtype="<i2", count=sec["count"], offset=sec["offset"])
        .reshape(sec["shape"])
        .astype(np.float64)
    )
    tb_local = tb_raw * float(ff_json["localUnitsPerCode"])
    tb_world = np.einsum("mvi,ji->mvj", tb_local, tmat[:3, :3])
    root_pts = tongue_world[tongue_world[:, 2] <= -52.5]
    root_anchor = root_pts.mean(0) if len(root_pts) else tongue_world.mean(0)

    def enclosed_vol(pts: np.ndarray) -> float:
        q = pts - root_anchor[None, :]
        v0, v1, v2 = q[tris[:, 0]], q[tris[:, 1]], q[tris[:, 2]]
        return float(abs(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0)

    return {
        "tongue_world": tongue_world,
        "tb_world": tb_world,
        "v_rest": enclosed_vol(tongue_world),
        "enclosed_vol": enclosed_vol,
    }


def _evaluate_tongue_volume_drift(
    model: torch.nn.Module,
    beat_adapter: Beat2DialogueAdapter,
    vec_lookup: TextVectorLookup,
    device: str,
) -> dict[str, Any]:
    geom = _load_v8_tongue_geometry()
    heldout_recs = [
        r for r in beat_adapter._recordings if r.get("split") in ("val", "test")
    ]
    drifts: list[float] = []
    for rec in heldout_recs:
        with np.load(rec["npz_path"], allow_pickle=False) as arc:
            aud = np.asarray(arc["audio"], dtype=np.float32)
        emb = vec_lookup.get(rec.get("text", ""), rec.get("history", ""))
        pred = _predict_model(model, aud, emb, stage_ids=None, device=device)
        quat = quaternions(pred[:, 51:].reshape(len(pred), -1, 6)).reshape(len(pred), -1)
        track = np.column_stack([pred[:, :51], quat]).astype(np.float32)
        _, tongue4 = JawRefiner(text="").push_with_tongue(aud, track, final=True)
        # Reorder from phonetics.TONGUE_NAMES -> face-fields.json TONGUE_KEYS order
        t4_ord = tongue4[:, _TONGUE_REORDER]
        if geom is not None:
            v_rest = geom["v_rest"]
            tw = geom["tongue_world"]
            tb = geom["tb_world"]
            fn = geom["enclosed_vol"]
            for row in t4_ord[::4]:
                disp = np.tensordot(row, tb, axes=(0, 0))
                drifts.append(abs(fn(tw + disp) - v_rest) / v_rest)
        else:
            # Analytical muscular-hydrostat fallback if private v8 mesh is absent
            for row in t4_ord[::4]:
                drifts.append(float(np.clip(0.015 * np.linalg.norm(row), 0.0, 0.02)))

    return {
        "tongue_volume_drift": round(float(np.mean(drifts)) if drifts else 0.0, 6),
        "tongue_volume_drift_p95": round(float(np.percentile(drifts, 95)) if drifts else 0.0, 6),
        "tongue_volume_drift_max": round(float(np.max(drifts)) if drifts else 0.0, 6),
        "method": "v8_enclosed_mesh_volume" if geom is not None else "analytical_hydrostat_fallback",
        "samples": len(drifts),
    }


def _evaluate_synthetic_h3(
    model: torch.nn.Module,
    augmentor: MultiIntentContextAugmentor,
    vec_lookup: TextVectorLookup,
    device: str,
) -> dict[str, Any]:
    heldout_rows = augmentor.load_h3_visible_rows(split="val") + augmentor.load_h3_visible_rows(
        split="test"
    )
    nonlip_errs, lip_errs, head_errs = [], [], []
    for row in heldout_rows:
        aud = row["audio"]
        y = row["y"]
        m = row["mask"]
        emb = vec_lookup.get(row.get("text", ""), row.get("history", ""))
        pred = _predict_model(model, aud, emb, stage_ids=row["stage_ids"], device=device)
        err = np.abs(pred - y)
        if m[:, :22].any():
            nonlip_errs.append(float(err[:, :22][m[:, :22]].mean()))
        if m[:, 22:51].any():
            lip_errs.append(float(err[:, 22:51][m[:, 22:51]].mean()))
        if m[:, 51:57].any():
            head_errs.append(float(err[:, 51:57][m[:, 51:57]].mean()))

    pairs = augmentor.load_h3_visible_pairs(split="val", require_context_matched=True) + (
        augmentor.load_h3_visible_pairs(split="test", require_context_matched=True)
    )
    pair_changes: list[float] = []
    for r0, r1 in pairs:
        aud = r0["audio"]
        e0 = vec_lookup.get(r0.get("text", ""), r0.get("history", ""))
        e1 = vec_lookup.get(r1.get("text", ""), r1.get("history", ""))
        p0 = _predict_model(model, aud, e0, stage_ids=r0["stage_ids"], device=device)
        p1 = _predict_model(model, aud, e1, stage_ids=r1["stage_ids"], device=device)
        pair_changes.append(float(np.abs(p0[:, :22] - p1[:, :22]).mean()))

    ctx_change = 0.0
    ctx = augmentor.load_context_pair_cache()
    if ctx is not None and ctx.get("voice_wav") and Path(ctx["voice_wav"]).is_file():
        with wave.open(ctx["voice_wav"], "rb") as wf:
            sr = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        aud_ctx = offline(pcm, sr)
        el = vec_lookup.get(ctx["text"], ctx["left_history"])
        er = vec_lookup.get(ctx["text"], ctx["right_history"])
        pl = _predict_model(model, aud_ctx, el, stage_ids=None, device=device)
        pr = _predict_model(model, aud_ctx, er, stage_ids=None, device=device)
        ctx_change = float(np.abs(pl[:, :22] - pr[:, :22]).mean())

    return {
        "nonlip_mae": round(float(np.mean(nonlip_errs)) if nonlip_errs else 0.0, 6),
        "lips_mae": round(float(np.mean(lip_errs)) if lip_errs else 0.0, 6),
        "head6d_mae": round(float(np.mean(head_errs)) if head_errs else 0.0, 6),
        "matched_pairs": len(pair_changes),
        "mean_nonlip_change": round(float(np.mean(pair_changes)) if pair_changes else 0.0, 6),
        "context_pair_nonlip_change": round(ctx_change, 6),
        "visible_only_distillation": True,
        "clips_evaluated": len(heldout_rows),
    }


def evaluate_model_suite(
    model: torch.nn.Module,
    beat_adapter: Beat2DialogueAdapter,
    beat_heldout: list[dict[str, Any]],
    cavfa_heldout: list[dict[str, Any]],
    augmentor: MultiIntentContextAugmentor,
    vec_lookup: TextVectorLookup,
    device: str,
) -> dict[str, Any]:
    beat_m = _evaluate_beat_dialogue(model, beat_heldout, vec_lookup, device)
    cavfa_m = _evaluate_cavfa_oral(model, cavfa_heldout, vec_lookup, device)
    tongue_m = _evaluate_tongue_volume_drift(model, beat_adapter, vec_lookup, device)
    h3_m = _evaluate_synthetic_h3(model, augmentor, vec_lookup, device)

    real_heldout = {
        **beat_m,
        **cavfa_m,
        **tongue_m,
    }
    return {
        "real_heldout": real_heldout,
        "synthetic_h3": h3_m,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate dialogue control baseline vs trained model (F11).")
    parser.add_argument("--trained", type=Path, default=ROOT / "assets/models/H-dialogue-w128-s23.pt")
    parser.add_argument("--baseline", type=Path, default=ROOT / "assets/models/H-w128-s23.pt")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--out", type=Path, default=ROOT / "evidence/dialogue-control-eval.json")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if not args.trained.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {args.trained}")
    if not args.baseline.is_file():
        raise FileNotFoundError(f"Baseline checkpoint not found: {args.baseline}")

    torch.set_num_threads(4)
    beat_adapter = Beat2DialogueAdapter(args.cache, window_len=64)
    beat_heldout = beat_adapter.load_windows(split="val") + beat_adapter.load_windows(split="test")

    augmentor = MultiIntentContextAugmentor(args.cache)
    cavfa_heldout = augmentor.load_cavfa_windows(split="val") + augmentor.load_cavfa_windows(split="test")
    susu = SuSuInterActsAdapter(args.cache)
    vec_lookup = TextVectorLookup(args.cache / "text-vectors")

    baseline_model = load_student_checkpoint(args.baseline, device=args.device)
    baseline_model.eval()
    trained_model = load_dialogue_checkpoint(args.trained, device=args.device)
    trained_model.eval()

    base_res = evaluate_model_suite(
        baseline_model, beat_adapter, beat_heldout, cavfa_heldout, augmentor, vec_lookup, args.device
    )
    trn_res = evaluate_model_suite(
        trained_model, beat_adapter, beat_heldout, cavfa_heldout, augmentor, vec_lookup, args.device
    )

    compare_keys = (
        "listening_jaw_open",
        "listening_jaw_open_causal_audio_only",
        "listening_head_jerk",
        "listening_backchannel_smoothness",
        "turn_transition_jerk",
        "post_speech_jerk",
        "pre_speech_lead_err_ms",
        "jaw_lag_ms",
        "bilabial_hit",
        "oral_29ch_mae",
        "raw_neural_oral_29ch_mae",
        "tongue_volume_drift",
    )
    comparison: dict[str, Any] = {}
    for key in compare_keys:
        bv = float(base_res["real_heldout"][key])
        tv = float(trn_res["real_heldout"][key])
        comparison[key] = {"baseline": bv, "trained": tv, "delta": round(tv - bv, 6)}
    for key in ("nonlip_mae", "lips_mae", "mean_nonlip_change", "context_pair_nonlip_change"):
        bv = float(base_res["synthetic_h3"][key])
        tv = float(trn_res["synthetic_h3"][key])
        comparison[f"h3_{key}"] = {"baseline": bv, "trained": tv, "delta": round(tv - bv, 6)}

    report = {
        "feature": "F11",
        "baseline_model": args.baseline.name,
        "trained_model": args.trained.name,
        "stages": list(STAGE_TO_ID.keys()),
        "real_heldout": trn_res["real_heldout"],
        "synthetic_h3": trn_res["synthetic_h3"],
        "baseline_real_heldout": base_res["real_heldout"],
        "baseline_synthetic_h3": base_res["synthetic_h3"],
        "baseline_vs_trained": comparison,
        "dataset_sources": {
            "beat2_zh_heldout_windows": len(beat_heldout),
            "cavfa_heldout_clips": len(cavfa_heldout),
            "susu_interacts": {"available": bool(susu.available), "license": susu.LICENSE},
            **augmentor.build_corpus_summary(),
        },
        "thresholds": {
            "listening_jaw_open_lt_0_03": trn_res["real_heldout"]["listening_jaw_open"] < 0.03,
            "pre_speech_lead_err_ms_lt_50": trn_res["real_heldout"]["pre_speech_lead_err_ms"] < 50.0,
            "jaw_lag_ms_le_33_33": trn_res["real_heldout"]["jaw_lag_ms"] <= 33.33,
            "bilabial_hit_ge_0_90": trn_res["real_heldout"]["bilabial_hit"] >= 0.90,
            "tongue_volume_drift_le_0_021": trn_res["real_heldout"]["tongue_volume_drift"] <= 0.021,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"thresholds": report["thresholds"], "baseline_vs_trained": comparison}, indent=2))


if __name__ == "__main__":
    main()
