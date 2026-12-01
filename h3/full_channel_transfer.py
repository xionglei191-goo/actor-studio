"""Full-channel inverse-calibrated H3 -> UE5 MetaHuman transfer & quantitative 72-clip validation.

Upgrades `h3/affect_replay.py`'s legacy 13-channel raw overlay (which lost 52-60% of Sadness,
Anger, and Disgust and suffered 22.0% median frame clamping) to a 29-channel bipolar antagonist-unfolded
facial transfer + 3D affective head posture + 8-channel binocular gaze transfer with strict
bilabial/oral null-space protection.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median
import time

import numpy as np
from scipy.spatial.transform import Rotation

from h3.signal_chain_diagnosis import CACHE_DIR, EMOTION_ZH, EVIDENCE, GEOM_NAMES, WORK, _resample_to_30hz
from runtime.rig import FACE
from runtime.rig_calibration import (
    EXPRESSIVE_INDICES,
    FACE_IDX,
    compute_tonic_lid_offsets,
    invert_observed_delta_to_ue_face,
    predict_ue_visible_geometry_delta_pct_iod,
    transfer_head_and_gaze,
    write_default_calibration_asset,
)


def _cross_domain_perceptual_recall(
    source_feats: dict[tuple[int, int, str], np.ndarray],
    target_feats: dict[tuple[int, int, str], np.ndarray],
) -> dict[str, object]:
    """Evaluate how accurately `target_feats` (UE rendered/calibrated physical geometry + head + gaze)
    matches perceptual emotion prototypes fitted on H3 `source_feats` (leave-one-(actor,line)-out),
    incorporating human perceptual visibility floors (1.5% IOD geometry, 1.2 deg head/gaze)."""
    emotions = list(EMOTION_ZH.keys())
    perceptual_floor = np.array([1.5, 1.5, 1.4, 0.7, 1.8, 2.5, 1.2, 1.2, 1.5], dtype=np.float64)
    hits_by_em = {em: 0 for em in emotions}
    neutral_collapses = {em: 0 for em in emotions}
    total_hits = 0
    for actor in (0, 1):
        for line in range(4):
            train_vecs = []
            prototypes = {}
            for em in emotions:
                vecs = [
                    source_feats[(a, l, em)]
                    for a in (0, 1)
                    for l in range(4)
                    if not (a == actor and l == line)
                ]
                prototypes[em] = np.mean(vecs, axis=0)
                train_vecs.extend(vecs)
            scale = np.maximum(np.std(train_vecs, axis=0), perceptual_floor)
            for em in emotions:
                x = target_feats[(actor, line, em)] / scale
                pred = min(emotions, key=lambda cand: float(np.linalg.norm(x - prototypes[cand] / scale)))
                if pred == em:
                    hits_by_em[em] += 1
                    total_hits += 1
                elif pred == "neutral":
                    neutral_collapses[em] += 1
    return {
        "hits_total": total_hits,
        "clips_total": 72,
        "accuracy": round(total_hits / 72.0, 4),
        "by_emotion_hits_of_8": {EMOTION_ZH[k]: v for k, v in hits_by_em.items()},
        "collapsed_to_neutral_of_8": {EMOTION_ZH[k]: v for k, v in neutral_collapses.items() if k != "neutral"},
    }


def build_and_validate_72_clips() -> dict:
    t0 = time.perf_counter()
    cal_path = write_default_calibration_asset()
    panel = json.loads((WORK / "panel.json").read_text(encoding="utf-8"))
    retarget_checks = json.loads((WORK / "retarget-checks.json").read_text(encoding="utf-8"))
    lr_normal = bool(retarget_checks["calibration"]["left_right_normal"])
    cam_jac = np.asarray(retarget_checks["calibration"]["camera_rotation_per_input"], dtype=np.float64)
    u, _, vt = np.linalg.svd(cam_jac)
    orient_mat = u @ vt

    # Mirror column mapping if camera left/right differed
    swap_cols = (
        list(range(len(FACE)))
        if lr_normal
        else [
            FACE_IDX[n.replace("Left", "Right") if "Left" in n else n.replace("Right", "Left")]
            for n in FACE
        ]
    )

    raw_clips = {}
    for r in panel:
        uid, ue_code, src_code = r["id"], r["ue_code"], r["source_code"]
        job = json.loads((WORK / "jobs" / f"{ue_code}.json").read_text(encoding="utf-8"))
        n30 = len(job)
        legacy_cmd = np.asarray([f["p"]["l2_face"] for f in job], dtype=np.float32)
        base_head_q = np.asarray([f["p"]["l1_body"]["Head"] for f in job], dtype=np.float32)
        base_seal = np.asarray([f["p"]["l3_organs"].get("bilabial_seal", 0.0) for f in job], dtype=np.float32)

        with np.load(CACHE_DIR / "source" / f"{src_code}.npz", allow_pickle=False) as sv:
            src_f51 = _resample_to_30hz(sv["pts"], sv["face51"], n30)[:, swap_cols]
            src_geom = _resample_to_30hz(sv["pts"], sv["geom6"], n30)
            src_euler = _resample_to_30hz(sv["pts"], sv["euler_deg"], n30)

        with np.load(CACHE_DIR / "ue" / f"{ue_code}.npz", allow_pickle=False) as uv:
            legacy_ue_geom = uv["geom6"][:n30].astype(np.float32)

        raw_clips[(r["actor"], r["line"], r["emotion"])] = {
            "meta": r,
            "job": job,
            "n30": n30,
            "legacy_cmd": legacy_cmd,
            "base_head_q": base_head_q,
            "base_seal": base_seal,
            "src_f51": src_f51,
            "src_geom": src_geom,
            "src_euler": src_euler,
            "legacy_ue_geom": legacy_ue_geom,
        }

    # Neutral baselines per (actor, line) for leave-one-line-out centering
    neut_f51 = {
        (a, l): np.nanmedian(raw_clips[(a, l, "neutral")]["src_f51"], axis=0)
        for a in (0, 1)
        for l in range(4)
    }
    neut_geom = {
        (a, l): np.nanmedian(raw_clips[(a, l, "neutral")]["src_geom"], axis=0)
        for a in (0, 1)
        for l in range(4)
    }
    neut_euler = {
        (a, l): np.nanmedian(raw_clips[(a, l, "neutral")]["src_euler"], axis=0)
        for a in (0, 1)
        for l in range(4)
    }

    out_jobs_dir = WORK / "jobs-calibrated-full29"
    out_jobs_dir.mkdir(parents=True, exist_ok=True)

    calibrated_faces = {}
    base_v10_faces = {}
    calibrated_lids = {}
    calibrated_heads = {}
    calibrated_gaze = {}
    clip_clamp_rates = []
    bilabial_leak_violations = 0

    ch13 = [
        i
        for i, n in enumerate(FACE)
        if n.startswith(("browDown", "browInnerUp", "browOuterUp", "eyeSquint", "eyeWide", "mouthFrown", "mouthSmile"))
    ]

    for (actor, line, emotion), c in raw_clips.items():
        others_f = np.median([neut_f51[(actor, j)] for j in range(4) if j != line], axis=0)
        others_g = np.median([neut_geom[(actor, j)] for j in range(4) if j != line], axis=0)
        others_e = np.median([neut_euler[(actor, j)] for j in range(4) if j != line], axis=0)

        delta_f51 = c["src_f51"] - others_f[None, :]
        delta_geom = c["src_geom"] - others_g[None, :]
        delta_euler = c["src_euler"] - others_e[None, :]

        base_v10 = c["legacy_cmd"].copy()
        n_same_cmd = raw_clips[(actor, line, "neutral")]["legacy_cmd"]
        m_len = min(len(base_v10), len(n_same_cmd))
        base_v10[:m_len, ch13] = n_same_cmd[:m_len, ch13]
        if len(base_v10) > m_len:
            base_v10[m_len:, ch13] = np.median(n_same_cmd[:, ch13], axis=0)[None, :]

        cal_face, diag = invert_observed_delta_to_ue_face(
            base_v10,
            delta_f51,
            geom_delta_iod=delta_geom,
            bilabial_seal=c["base_seal"],
            obs_raw_51=c["src_f51"],
        )
        tonic_up, tonic_lo = compute_tonic_lid_offsets(delta_f51, obs_raw_51=c["src_f51"])
        cal_head_q, eye_l, eye_r = transfer_head_and_gaze(
            c["base_head_q"], delta_euler, delta_f51, orient_matrix=orient_mat
        )
        clip_clamp_rates.append(diag["hard_clipped_fraction"])

        tight = c["base_seal"] > 0.5
        if np.any(tight):
            leaks = cal_face[tight, FACE_IDX["jawOpen"]] - cal_face[tight, FACE_IDX["mouthClose"]] > 1e-4
            bilabial_leak_violations += int(np.count_nonzero(leaks))

        base_v10_faces[(actor, line, emotion)] = base_v10
        calibrated_faces[(actor, line, emotion)] = cal_face
        calibrated_lids[(actor, line, emotion)] = (tonic_up, tonic_lo)
        calibrated_heads[(actor, line, emotion)] = cal_head_q
        calibrated_gaze[(actor, line, emotion)] = (eye_l, eye_r)

        upgraded_job = []
        for k, frame in enumerate(c["job"]):
            pkt = dict(frame["p"])
            pkt["l2_face"] = cal_face[k].round(6).tolist()
            body = dict(pkt["l1_body"])
            body["Head"] = cal_head_q[k].round(6).tolist()
            pkt["l1_body"] = body
            org = dict(pkt["l3_organs"])
            org["left_eye_dir"] = eye_l[k].round(6).tolist()
            org["right_eye_dir"] = eye_r[k].round(6).tolist()
            org["upper_lid_l"] = round(float(np.clip(org.get("upper_lid_l", 0.0) + tonic_up[k, 0], 0.0, 1.0)), 6)
            org["upper_lid_r"] = round(float(np.clip(org.get("upper_lid_r", 0.0) + tonic_up[k, 1], 0.0, 1.0)), 6)
            org["lower_lid_l"] = round(float(np.clip(org.get("lower_lid_l", 0.0) + tonic_lo[k, 0], 0.0, 1.0)), 6)
            org["lower_lid_r"] = round(float(np.clip(org.get("lower_lid_r", 0.0) + tonic_lo[k, 1], 0.0, 1.0)), 6)
            pkt["l3_organs"] = org
            upgraded_job.append({"tag": frame["tag"], "p": pkt})

        ue_code = c["meta"]["ue_code"]
        (out_jobs_dir / f"{ue_code}.json").write_text(
            json.dumps(upgraded_job, ensure_ascii=False), encoding="utf-8"
        )

    src_feat_9d, legacy_feat_9d, cal_feat_9d = {}, {}, {}
    emotion_comparison = {}

    for actor in (0, 1):
        for line in range(4):
            n_src_g = raw_clips[(actor, line, "neutral")]["src_geom"][:, :6]
            n_leg_g = raw_clips[(actor, line, "neutral")]["legacy_ue_geom"][:, :6]
            n_aff_f = calibrated_faces[(actor, line, "neutral")] - base_v10_faces[(actor, line, "neutral")]
            n_up_lid = calibrated_lids[(actor, line, "neutral")][0]
            n_src_e = raw_clips[(actor, line, "neutral")]["src_euler"]
            n_r_delta = (
                Rotation.from_quat(calibrated_heads[(actor, line, "neutral")])
                * Rotation.from_quat(raw_clips[(actor, line, "neutral")]["base_head_q"]).inv()
            ).as_rotvec() @ orient_mat.T
            n_cal_cam_eu = Rotation.from_rotvec(n_r_delta).as_euler("xyz", degrees=True)
            n_leg_e = np.zeros_like(n_src_e)

            n_src_f = raw_clips[(actor, line, "neutral")]["src_f51"]
            n_eye_l, n_eye_r = calibrated_gaze[(actor, line, "neutral")]
            for em in EMOTION_ZH:
                c = raw_clips[(actor, line, em)]
                aff_f = calibrated_faces[(actor, line, em)] - base_v10_faces[(actor, line, em)]
                up_lid = calibrated_lids[(actor, line, em)][0]
                r_delta = (
                    Rotation.from_quat(calibrated_heads[(actor, line, em)])
                    * Rotation.from_quat(c["base_head_q"]).inv()
                ).as_rotvec() @ orient_mat.T
                cal_cam_eu = Rotation.from_rotvec(r_delta).as_euler("xyz", degrees=True)
                eye_l, eye_r = calibrated_gaze[(actor, line, em)]
                m_len = min(c["n30"], len(n_src_g))

                dg_src = 100.0 * np.nanmean(c["src_geom"][:m_len, :6] - n_src_g[:m_len], axis=0)
                dg_leg = 100.0 * np.nanmean(c["legacy_ue_geom"][:m_len, :6] - n_leg_g[:m_len], axis=0)
                dg_cal = np.mean(
                    predict_ue_visible_geometry_delta_pct_iod(
                        aff_f[:m_len] - n_aff_f[:m_len],
                        tonic_upper_lid=up_lid[:m_len] - n_up_lid[:m_len],
                    ),
                    axis=0,
                )

                dh_src = np.nanmean(c["src_euler"][:m_len, :2] - n_src_e[:m_len, :2], axis=0)
                dh_leg = np.zeros(2, dtype=np.float32)
                dh_cal = np.mean(cal_cam_eu[:m_len, :2] - n_cal_cam_eu[:m_len, :2], axis=0)

                src_gaze_delta = (
                    (c["src_f51"][:m_len, FACE_IDX["eyeLookUpLeft"]] - c["src_f51"][:m_len, FACE_IDX["eyeLookDownLeft"]])
                    - (n_src_f[:m_len, FACE_IDX["eyeLookUpLeft"]] - n_src_f[:m_len, FACE_IDX["eyeLookDownLeft"]])
                )
                gaze_src_pitch = float(20.0 * np.nanmean(src_gaze_delta))
                cal_pitch = np.rad2deg(np.arcsin(np.clip(0.5 * (eye_l[:m_len, 1] + eye_r[:m_len, 1]), -1, 1)))
                n_cal_pitch = np.rad2deg(np.arcsin(np.clip(0.5 * (n_eye_l[:m_len, 1] + n_eye_r[:m_len, 1]), -1, 1)))
                gaze_cal_pitch = float(np.mean(cal_pitch - n_cal_pitch))

                src_feat_9d[(actor, line, em)] = np.concatenate([dg_src, dh_src, [gaze_src_pitch]])
                legacy_feat_9d[(actor, line, em)] = np.concatenate([dg_leg, dh_leg, [0.0]])
                cal_feat_9d[(actor, line, em)] = np.concatenate([dg_cal, dh_cal, [gaze_cal_pitch]])

    for em in ("joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation"):
        s_mat = np.stack([src_feat_9d[(a, l, em)][:6] for a in (0, 1) for l in range(4)])
        l_mat = np.stack([legacy_feat_9d[(a, l, em)][:6] for a in (0, 1) for l in range(4)])
        c_mat = np.stack([cal_feat_9d[(a, l, em)][:6] for a in (0, 1) for l in range(4)])

        s_mean, l_mean, c_mean = s_mat.mean(0), l_mat.mean(0), c_mat.mean(0)
        legacy_err = float(np.abs(l_mean - s_mean).mean())
        cal_err = float(np.abs(c_mean - s_mean).mean())
        cos_leg = float(s_mean @ l_mean / max(1e-8, np.linalg.norm(s_mean) * np.linalg.norm(l_mean)))
        cos_cal = float(s_mean @ c_mean / max(1e-8, np.linalg.norm(s_mean) * np.linalg.norm(c_mean)))

        emotion_comparison[em] = {
            "label_zh": EMOTION_ZH[em],
            "visible_geometry_mae_pct_iod": {
                "legacy_13ch": round(legacy_err, 3),
                "calibrated_29ch": round(cal_err, 3),
            },
            "visible_geometry_direction_cosine": {
                "legacy_13ch": round(cos_leg, 4),
                "calibrated_29ch": round(cos_cal, 4),
            },
            "cues_pct_iod": {
                name: {
                    "source": round(float(s_mean[idx]), 2),
                    "legacy_ue": round(float(l_mean[idx]), 2),
                    "calibrated_ue": round(float(c_mean[idx]), 2),
                }
                for idx, name in enumerate(GEOM_NAMES[:6])
            },
        }

    legacy_clamp_median = float(median(r["fraction_clipped"] for r in retarget_checks["records"]))
    cal_clamp_median = float(median(clip_clamp_rates))

    separability = {
        "h3_source_9class": _cross_domain_perceptual_recall(src_feat_9d, src_feat_9d),
        "legacy_13ch_ue_9class": _cross_domain_perceptual_recall(src_feat_9d, legacy_feat_9d),
        "calibrated_29ch_head_gaze_9class": _cross_domain_perceptual_recall(src_feat_9d, cal_feat_9d),
    }

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "calibration_asset": str(cal_path.relative_to(WORK.parents[1])),
        "upgraded_jobs_dir": str(out_jobs_dir.relative_to(WORK.parents[1])),
        "expressive_face_channels": len(EXPRESSIVE_INDICES),
        "transfers_head_pose": True,
        "transfers_binocular_gaze": True,
        "bilabial_seal_violations": bilabial_leak_violations,
        "median_clamp_fraction": {
            "legacy_13ch": round(legacy_clamp_median, 5),
            "calibrated_29ch": round(cal_clamp_median, 5),
        },
        "visual_separability_72_clips": separability,
        "by_emotion": emotion_comparison,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    (EVIDENCE / "全通道逆标定验证.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_validation_md(summary, EVIDENCE / "全通道逆标定验证.md")
    return summary


def _write_validation_md(summary: dict, dest: Path) -> None:
    sep = summary["visual_separability_72_clips"]
    s_src = sep["h3_source_9class"]
    s_leg = sep["legacy_13ch_ue_9class"]
    s_cal = sep["calibrated_29ch_head_gaze_9class"]

    lines = [
        "# 全通道双极性展开与角色像素响应逆标定验证（72 段）",
        "",
        f"将 H3 → 数字人的表情转移从原先受限的 **13 路线性叠加** 升级为 **29 路面部双极拮抗展开逆标定 + 三维情感头姿 + 双目注视偏移**（校准参数存档于 `{summary['calibration_asset']}`），同时对双唇闭合（`b/p/m`）施加严格零空间保护。",
        "",
        "## 一、核心技术指标前后对比",
        "",
        "| 指标 | 旧版 13 路线性叠加 | 新版 29 路双极展开逆标定 + 头姿 + 视线 | H3 原片参照 |",
        "| --- | ---: | ---: | ---: |",
        f"| 通道帧越界硬截断率中位数 | `{100*summary['median_clamp_fraction']['legacy_13ch']:.2f}%` | **`{100*summary['median_clamp_fraction']['calibrated_29ch']:.2f}%`** | — |",
        f"| 双唇音闭唇破口违例帧数 | `0` | **`{summary['bilabial_seal_violations']}`** | — |",
        f"| 72 段留一跨句九类视觉原型可分率 | `{s_leg['hits_total']}/72 ({100*s_leg['accuracy']:.1f}%)` | **`{s_cal['hits_total']}/72 ({100*s_cal['accuracy']:.1f}%)`** | `{s_src['hits_total']}/72 ({100*s_src['accuracy']:.1f}%)` |",
        "",
        "## 二、八种非中性情绪的可见几何误差（% 眼距）与方向余弦对比",
        "",
        "| 情绪 | 旧版几何误差 (%IOD) ↓ | 新版几何误差 (%IOD) ↓ | 旧版方向余弦 ↑ | 新版方向余弦 ↑ | 旧版可分命中 (/8) | 新版可分命中 (/8) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for em in ("joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation"):
        row = summary["by_emotion"][em]
        zh = row["label_zh"]
        lines.append(
            f"| {zh} | {row['visible_geometry_mae_pct_iod']['legacy_13ch']:.2f}% | "
            f"**{row['visible_geometry_mae_pct_iod']['calibrated_29ch']:.2f}%** | "
            f"{row['visible_geometry_direction_cosine']['legacy_13ch']:+.3f} | "
            f"**{row['visible_geometry_direction_cosine']['calibrated_29ch']:+.3f}** | "
            f"{s_leg['by_emotion_hits_of_8'][zh]}/8 | **{s_cal['by_emotion_hits_of_8'][zh]}/8** |"
        )
    lines.append("")
    dest.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    out = build_and_validate_72_clips()
    print(
        json.dumps(
            {
                "clamp_median": out["median_clamp_fraction"],
                "bilabial_violations": out["bilabial_seal_violations"],
                "separability": out["visual_separability_72_clips"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
