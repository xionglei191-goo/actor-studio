"""Build per-session audio, tracking quality and aligned motion targets for a fixed-camera presenter."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    gaussian_filter1d,
    median_filter,
)
from scipy.signal import resample_poly

from runtime.features import offline
from runtime.performance_motion import Dynamics
from runtime.personal_motion import context_rows
from training.fit_personal_motion import save, scale


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def make_audio(folder, key):
    import webrtcvad

    y, s = sf.read(folder / f"{key}.wav", dtype="float32")
    if s != 24000 or y.ndim != 1:
        raise ValueError("Expected mono 24 kHz audio")
    y = y[: len(y) // 800 * 800]
    x = offline(y, s)
    z = context_rows(x, Dynamics().predict(x))
    rms = 10 * np.log10(1e-10 + np.mean(y.reshape(-1, 800) ** 2, axis=1))
    lo, hi = np.percentile(rms, [10, 90])
    # Room noise differs across sessions. Use the more conservative of VAD and local energy.
    limit = min(float(lo + 7), float(hi - 16))
    floor = min(-28.0, max(-48.0, limit))
    vad = webrtcvad.Vad(2)
    speech = []
    for start in range(0, len(y), 24000 * 60):
        part = resample_poly(y[start : start + 24000 * 60], 2, 3)
        frames = np.rint(part.clip(-1, 0.99996) * 32768).astype("<i2")
        speech.extend(
            vad.is_speech(row.tobytes(), 16000)
            for row in frames[: len(frames) // 320 * 320].reshape(-1, 320)
        )
    ids = np.minimum((np.arange(len(rms)) + 0.5) * 50 // 30, len(speech) - 1).astype(int)
    active = np.asarray(speech)[ids] | (rms > floor)
    quiet = ~binary_closing(active, structure=np.ones(5), border_value=1)
    rests = intervals(quiet)
    spans = (rests[:, 1] - rests[:, 0]) / 30.0
    print(
        key,
        "audio",
        len(x),
        round(floor, 2),
        len(spans[spans >= 2]),
        np.round(np.max(spans, initial=0), 3),
        flush=True,
    )
    np.savez(folder / f"{key}-acoustic.npz", x=x, z=z, db=rms, quiet=quiet, floor=floor)


def hand_overlap(track, palms):
    t, boxes, points = track["t"], track["box"], track["points"]
    excluded = np.zeros(len(t), bool)
    if not len(palms):
        return excluded
    a = palms
    ix = np.searchsorted(t, a[:, 0]).clip(0, len(t) - 1)
    b = boxes[ix]
    width = b[:, 2] - b[:, 0]
    nose = points[ix, 0]
    tips = a[:, 5:].reshape(-1, 6, 2)
    mouths = points[ix, 5:7].mean(1)
    center = a[:, 1:3]
    radius = a[:, 3]
    near = np.linalg.norm(center - mouths, axis=1) < (0.88 * radius + 0.16 * width)
    close = np.linalg.norm(center - nose, axis=1) < (0.78 * radius + 0.17 * width)
    finger = (np.linalg.norm(tips - mouths[:, None, :], axis=2) < width[:, None] * 0.26).any(1)
    # Lower-confidence palm proposals on a cheek or jaw are common in these portrait crops.
    strong = (a[:, 4] >= 0.78) | ((a[:, 4] > 0.53) & (radius > 0.57 * width))
    excluded[ix[strong & (near | close | finger)]] = True
    return binary_dilation(excluded, iterations=6)


def offset_map(entries, times):
    # Require local agreement between two halves, then median-filter isolated clock excursions.
    clean = [
        v
        for v in entries
        if v["confidence"] >= 2
        and abs(v["audio_minus_video_frames"]) <= 5
        and max(v["half_offsets"]) - min(v["half_offsets"]) <= 2
    ]
    if len(clean) < 3:
        raise ValueError("Too few reliable timing windows")
    anchors = np.array([v["start"] + v["seconds"] / 2.0 for v in clean])
    shifts = np.array([v["audio_minus_video_frames"] for v in clean], float)
    applied = median_filter(shifts, 3, mode="reflect")
    return np.interp(times, anchors, applied) / 25.0, list(zip(anchors, applied))


def mask_timing(tt, db, openness, valid):
    # When a soundtrack continues over a closed mouth it must not supervise a talking face.
    loss = np.zeros(len(tt), bool)
    energy = gaussian_filter1d(np.clip(db, *np.percentile(db, [12, 90])), 1.4)
    pitch = energy - gaussian_filter1d(energy, 12)
    lips = openness - gaussian_filter1d(openness, 12)
    q70 = np.percentile(db, 70)
    for start in range(0, len(tt), 30 * 12):
        take = slice(start, start + 30 * 12)
        keep = valid[take]
        if keep.sum() < 80:
            continue
        x = pitch[take][keep]
        y = lips[take][keep]
        if np.mean(db[take][keep] > q70) < 0.12:
            continue
        if np.std(y) < 0.012 or np.std(x) < 0.1:
            loss[take] = True
            continue
        if np.corrcoef(x, y)[0, 1] < -0.04:
            loss[take] = True
    return loss


def assemble(folder, key, record):
    with np.load(folder / "tracks" / f"{key}.npz") as f:
        q = dict(f)
    with np.load(folder / f"{key}-acoustic.npz") as f:
        a = dict(f)
    palms = np.load(folder / f"{key}-palm-gpu.npz")["palms"]
    offsets = json.loads((folder / f"{key}-offsets.json").read_bytes())
    pts = q["t"]
    shift, anchors = offset_map(offsets, pts)
    tt = np.arange(len(a["x"])) / 30
    rv = np.rad2deg(q["rv"])
    geom = q["geom"]
    face = q["face"]
    w = q["box"][:, 2] - q["box"][:, 0]
    hand = hand_overlap(q, palms)
    speed = np.linalg.norm(np.diff(rv, axis=0, prepend=rv[:1]), axis=1)
    pose = (np.max(abs(rv) / np.array([27, 30, 24]), axis=1) > 1) | (speed > 9.0)
    bad = (
        (~q["valid"])
        | (~np.isfinite(geom).all(1))
        | (geom[:, 4] < 0.53)
        | (geom[:, 4] > 1.18)
        | (geom[:, 5] > 0.61)
        | (w < record["dimensions"][0] * 0.24)
        | (q["delta"] > 24)
    )
    detect = ~(bad | pose | hand)
    if not detect.any():
        raise ValueError("No usable face tracks")
    t = pts + shift

    def interp(values):
        return np.column_stack([np.interp(tt, t[detect], col[detect]) for col in values.T])

    def to_audio(mask):
        return np.interp(tt, t, mask.astype(float)) > 0.1

    raw = interp(np.c_[face[:, 43:45].mean(1), face[:, [6, 7, 18, 19]].mean(1), face[:, 2:5].mean(1), rv])
    g = interp(geom)
    # Use local high-pass labels and weighted smoothing. Excluded frames never enter targets.
    extreme = to_audio(~detect)
    offscreen = mask_timing(tt, a["db"], g[:, 5], ~extreme)
    rejected = np.zeros(len(tt), bool)
    for left, right in record.get("excluded_seconds", []):
        rejected |= (tt >= left) & (tt < right)
    bad_visual = extreme | offscreen | rejected | (tt < 6) | (tt > tt[-1] - 6)

    def smooth(band):
        weight = (~bad_visual).astype(float)
        return gaussian_filter1d(raw * weight[:, None], band, axis=0) / np.maximum(
            gaussian_filter1d(weight, band)[:, None], 1e-7
        )

    valid = ~binary_dilation(bad_visual, iterations=7)
    eye = g[:, 3] < 0.13
    m = np.repeat(valid[:, None], 6, axis=1)
    m[:, 1] &= ~binary_dilation(eye, iterations=1)
    target = np.clip((smooth(1.35) - smooth(22)) / scale, -2.5, 2.5)
    target[~m] = 0
    if not np.isfinite(target).all():
        raise ValueError("Invalid label")
    quiet = a["quiet"]
    rests = intervals(quiet & valid)
    dur = (rests[:, 1] - rests[:, 0]) / 30
    measure = {
        "recorded_s": record["video_seconds"],
        "sampled_ticks": len(pts),
        "face_found": int(q["valid"].sum()),
        "rejected_bad_or_missing_s": float(to_audio(bad).sum() / 30),
        "pose_s": float(to_audio(pose).sum() / 30),
        "hand_s": float(to_audio(hand).sum() / 30),
        "low_sync_s": float(offscreen.sum() / 30),
        "manual_s": float(rejected.sum() / 30),
        "valid_s": float(valid.sum() / 30),
        "eye_valid_s": float(m[:, 1].sum() / 30),
        "noise_gate_db": float(a["floor"]),
        "quiet_s": float(np.sum(quiet & valid) / 30),
        "quiet_2s": int((dur >= 2).sum()),
        "longest_quiet_s": float(dur.max(initial=0)),
        "timing_anchors_s_and_ticks_25hz": anchors,
        "longest_spans_seconds": rests[dur.argsort()[::-1][:10]] / 30,
    }
    print(key, "aligned", measure["valid_s"], measure["quiet_2s"], measure["longest_quiet_s"], flush=True)
    save(folder / f"{key}-quality.json", measure)
    np.savez(
        folder / f"{key}-ready.npz",
        **a,
        m=m,
        target=target.astype("f"),
        raw=raw.astype("f"),
        time=tt,
        openness=g[:, 5],
        bad_visual=bad_visual,
    )
    return measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--sessions", type=Path, required=True)
    p.add_argument("--audio-only", action="store_true")
    args = p.parse_args()
    folder = args.folder
    for key, rec in json.loads(args.sessions.read_bytes()).items():
        if not (folder / f"{key}-acoustic.npz").exists():
            make_audio(folder, key)
        if not args.audio_only:
            assemble(folder, key, rec)


if __name__ == "__main__":
    main()
