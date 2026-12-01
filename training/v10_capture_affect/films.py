"""Encode and decode-check native films and assemble the anonymous, offline human review."""

import json
from pathlib import Path
import random
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from training.v10_capture_affect.data import CACHE, REPORT, digest, read, write


def pack():
    native = Path((CACHE / "review/last-render.txt").read_text(encoding="utf8"))
    result = read(native / "result.json")
    if result["error"]:
        raise RuntimeError(result["error"])
    replay = read(REPORT / "replay.json")
    clips = replay["clips"]
    if result["images"] != sum(clip["frames"] for clip in clips):
        raise ValueError("Incomplete native frames")
    rows = {r["label"]: r for r in result["rows"]}
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    blind = REPORT / "盲评片段"
    known = REPORT / "真人轨迹与发音"
    blind.mkdir(exist_ok=True)
    known.mkdir(exist_ok=True)
    ids = []
    files = []
    bones = {}
    for clip in clips:
        key, n = clip["key"], clip["frames"]
        out = (blind if clip["kind"] == "blind" else known) / (key + ".mp4")
        prefix = "front-" + key + "-"
        if clip["kind"] == "blind":
            ids.append(key)
        frames = [native / (prefix + f"{i:04d}.png") for i in range(n)]
        if not all(p.is_file() for p in frames):
            raise ValueError("Missing rendered frame for " + key)
        subprocess.run(
            [
                ff,
                "-v",
                "error",
                "-y",
                "-framerate",
                "30",
                "-i",
                str(native / (prefix + "%04d.png")),
                "-frames:v",
                str(n),
                "-an",
                "-threads",
                "2",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ],
            check=True,
        )
        capture = cv2.VideoCapture(str(out))
        count = 0
        differences = []
        previous = None
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (560, 800, 3):
                raise ValueError((key, frame.shape))
            thumb = cv2.resize(frame, (160, 112)).astype("f")
            if previous is not None:
                differences.append(float(np.abs(thumb - previous).mean()))
            previous = thumb
            count += 1
        capture.release()
        if count != n or max(differences, default=0.0) < 0.02:
            raise ValueError(f"Short or frozen exported film {key}: {count}/{n}")
        files.append(
            dict(
                key=key,
                file=out.relative_to(REPORT).as_posix(),
                sha256=digest(out),
                frames=count,
                decoded_fps=30,
                mean_pixel_motion=float(np.mean(differences)),
            )
        )
        if clip["kind"] == "speech":
            aperture = []
            for i in range(n):
                r = rows[prefix + f"{i:04d}"]
                aperture.append(10 * np.linalg.norm(np.subtract(r["upper"], r["lower"])))
            bones[clip["source"], clip["edition"]] = (clip["start"] + np.arange(n) / 30, np.asarray(aperture))
    native_lips = []
    for source in sorted({s for s, m in bones}):
        ts, old = bones[source, "original"]
        ts2, candidate = bones[source, "candidate"]
        assert np.array_equal(ts, ts2)
        s = next(r for r in replay["phone_sources"] if r["id"] == source)
        a, b = s["window"]
        ix = (ts >= a) & (ts < b)
        native_lips.append(
            dict(
                id=source,
                native_frames=int(ix.sum()),
                original_mm=float(old[ix].mean()),
                candidate_mm=float(candidate[ix].mean()),
                max_abs_change_mm=float(np.abs(old[ix] - candidate[ix]).max()),
                surrounding_max_abs_change_mm=float(np.abs(old - candidate).max()),
            )
        )
    random.Random(128513).shuffle(ids)
    template = Path(__file__).with_name("blind.html").read_text(encoding="utf8")
    (REPORT / "表情盲评.html").write_text(template.replace("__CLIPS__", json.dumps(ids)), encoding="utf8")
    editions = {"original": "原版", "candidate": "候选"}
    labels = {"neutral": "中性", "fear": "恐惧", "surprise": "惊讶"}
    scorekey = {c["key"]: [editions[c["edition"]], labels[c["emotion"]]] for c in clips if c["kind"] == "blind"}
    (blind / "评分索引.js").write_text(
        "window.reviewKey=" + json.dumps(scorekey, ensure_ascii=False) + ";", encoding="utf8"
    )
    write(
        REPORT / "film-receipt.json",
        dict(
            native_images=result["images"],
            camera=result["camera"],
            films=files,
            visible_lip_bone_distance=native_lips,
            blind_clips=len(ids),
            human_ratings=0,
        ),
    )
    print(len(files), "decoded films and", result["images"], "camera frames", flush=True)


if __name__ == "__main__":
    pack()
