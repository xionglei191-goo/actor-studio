"""Export visually verified H3 Wheel72 8-emotion + neutral calibrated tracks for V10 hybrid training.

Selects only the 59/72 H3 takes verified by the sealed blind human-visual ballot (`source-votes.csv`
where blind `label == EMOTION_ZH[emotion]`), aligns 24 kHz audio -> 30 Hz `AudioFrames` (`[T, 67]`)
with Step 1's inverse-rig-calibrated 51-channel UE5 facial trajectories (`jobs-calibrated-full29`),
and splits cleanly by script line:
  - `train_h3`: lines 0, 1, 2 (both actors, all 9 classes including `anticipation` & `trust`)
  - `test_h3` : line 3 (held-out unseen Mandarin script across both actors & all classes)
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from h3.signal_chain_diagnosis import EMOTION_ZH, WORK
from runtime.features import offline
from runtime.rig import FACE, ROOT
from runtime.rig_calibration import load_rig_calibration
from runtime.speaking_intent import primary_choices

BUNDLE_NPZ = WORK / "h3-hybrid-v10-bundle.npz"
BUNDLE_META = WORK / "h3-hybrid-v10-bundle.json"


def build_h3_hybrid_bundle() -> dict:
    panel = json.loads((WORK / "panel.json").read_text(encoding="utf-8"))
    with (WORK / "sealed" / "source-votes.csv").open(encoding="utf-8-sig", newline="") as f:
        votes = {r["code"]: r for r in csv.DictReader(f)}

    vecs = {k: np.asarray(v["affect"], dtype=np.float32) for k, v in primary_choices().items()}
    arrays: dict[str, np.ndarray] = {}
    records: list[dict] = []

    for row in panel:
        uid = row["id"]
        src_code = row["source_code"]
        ue_code = row["ue_code"]
        emotion = row["emotion"]
        vote = votes[src_code]
        verified = vote["label"] == EMOTION_ZH[emotion]
        if not verified:
            continue

        wav_path = WORK / "input" / "records" / uid / "audio.wav"
        cal_job_path = WORK / "jobs-calibrated-full29" / f"{ue_code}.json"
        if not wav_path.is_file() or not cal_job_path.is_file():
            raise FileNotFoundError(f"Missing H3 audio or calibrated job for {uid}")

        sr, raw_pcm = wavfile.read(wav_path)
        pcm_f = raw_pcm.astype(np.float32) / 32768.0
        if pcm_f.ndim == 2:
            pcm_f = pcm_f.mean(axis=1)
        if sr != 24000:
            g = np.gcd(sr, 24000)
            pcm_f = resample_poly(pcm_f, 24000 // g, sr // g).astype(np.float32)
        audio30 = offline(pcm_f, 24000)

        job = json.loads(cal_job_path.read_text(encoding="utf-8"))
        face_cal = np.asarray([fr["p"]["l2_face"] for fr in job], dtype=np.float32)

        n = min(len(audio30), len(face_cal))
        audio30 = audio30[:n].astype(np.float32)
        face_cal = face_cal[:n].astype(np.float32)
        speech = (audio30[:, 64] > -0.85) | (np.arange(n) >= 34)
        valid_pos = np.flatnonzero(speech & (np.arange(n) >= 32))
        if len(valid_pos) < 12:
            valid_pos = np.arange(32, n, dtype=np.int64)
            speech[valid_pos] = True

        split = "test_h3" if int(row["line"]) == 3 else "train_h3"
        arrays[f"{uid}__audio"] = audio30
        arrays[f"{uid}__face"] = face_cal
        arrays[f"{uid}__speech"] = speech

        records.append(
            {
                "id": uid,
                "actor": f"H3_{row['actor']}",
                "line": int(row["line"]),
                "emotion": emotion,
                "split": split,
                "frames": int(n),
                "affect": vecs[emotion].tolist(),
            }
        )

    BUNDLE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BUNDLE_NPZ, **arrays)
    npz_sha = hashlib.file_digest(BUNDLE_NPZ.open("rb"), "sha256").hexdigest()

    by_split_em: dict[str, dict[str, int]] = {"train_h3": {}, "test_h3": {}}
    for r in records:
        by_split_em[r["split"]][r["emotion"]] = by_split_em[r["split"]].get(r["emotion"], 0) + 1

    meta = {
        "version": "1.0",
        "npz_file": BUNDLE_NPZ.name,
        "npz_sha256": npz_sha,
        "npz_bytes": BUNDLE_NPZ.stat().st_size,
        "verified_clips": len(records),
        "total_panel_clips": len(panel),
        "face_channels": list(FACE),
        "counts_by_split_emotion": by_split_em,
        "rig_calibration": load_rig_calibration(),
        "records": records,
    }
    BUNDLE_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    summary = build_h3_hybrid_bundle()
    print(
        json.dumps(
            {
                "verified_clips": summary["verified_clips"],
                "npz_mb": round(summary["npz_bytes"] / 1024**2, 2),
                "npz_sha256": summary["npz_sha256"],
                "counts": summary["counts_by_split_emotion"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
