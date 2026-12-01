"""Assemble synchronized UE renders and their original two-person audio into a comparison."""
import argparse
import json
import os
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from runtime.rig import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default=os.environ.get("ACTOR_FFMPEG") or shutil.which("ffmpeg"),
                        help="Path to an FFmpeg executable with libx264")
    parser.add_argument("--font", default="C:/Windows/Fonts/msyh.ttc", help="Font for the Chinese labels")
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("Specify --ffmpeg or set ACTOR_FFMPEG")
    work = ROOT / ".cache/reaction-review"
    renders = work / "renders"
    evidence = ROOT / "evidence/reactions"
    modes = ("legacy", "small", "large")
    count = json.loads((work / "render-done.json").read_bytes())["counts"][0]
    playback = json.loads((evidence / "playback.json").read_bytes())
    expected = round(playback["duration_s"] * 30)
    if count != expected:
        raise ValueError(f"UE rendered {count} frames, expected {expected}")
    with Image.open(renders / "0-legacy-000.png") as view:
        source_size = view.size
    edge = min(source_size) // 2 * 2
    labels = ("H + V10", "小模型 · 82 万参数", "大模型 · 2534 万参数")
    header = Image.new("RGB", (edge * 3, 48), "#192228")
    draw = ImageDraw.Draw(header)
    font = ImageFont.truetype(args.font, 21)
    for i, label in enumerate(labels):
        draw.text((edge * (i + .5), 24), label, fill="white", font=font, anchor="mm")
    header.save(work / "comparison-labels.png")

    command = [args.ffmpeg, "-hide_banner", "-loglevel", "warning", "-y"]
    curves = {}
    for mode in modes:
        values = np.asarray(json.loads((renders / f"0-{mode}-curves.json").read_bytes()))
        if values.shape != (count, 4) or not np.isfinite(values).all():
            raise ValueError(f"Incomplete UE curve readback for {mode}")
        curves[mode] = values
        if not all((renders / f"0-{mode}-{i:03d}.png").is_file() for i in range(count)):
            raise ValueError(f"Incomplete UE images for {mode}")
        command.extend(["-framerate", "30", "-i", str(renders / f"0-{mode}-%03d.png")])
    command.extend(["-i", str(work / "comparison-audio.wav"), "-loop", "1", "-framerate", "30",
                    "-i", str(work / "comparison-labels.png")])
    filters = [f"[{i}:v]crop={edge}:{edge},setsar=1[p{i}]" for i in range(3)]
    filters.extend(["[p0][p1][p2]hstack=inputs=3[panes]", "[4:v][panes]vstack=shortest=1[v]"])
    video = evidence / "ue-comparison.mp4"
    temp_video = work / "comparison-encoded.mp4"
    command.extend(["-filter_complex", ";".join(filters), "-map", "[v]", "-map", "3:a:0",
                    "-t", str(count / 30), "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "80k",
                    "-movflags", "+faststart", str(temp_video)])
    subprocess.run(command, check=True)
    temp_video.replace(video)
    summary = {
        "recording": playback["recording"], "seed": playback["seed"], "fps": 30,
        "frames_per_condition": count, "duration_s": count / 30, "source_size": source_size,
        "video_size": [header.width, header.height + edge],
        "renderer": "UE BioFrame studio map, fixed camera and 30 Hz samples of the 60 Hz packets",
        "curve_columns": ["mouthCornerPullL", "mouthCornerPullR", "eyeCheekRaiseL", "eyeCheekRaiseR"],
        "mean_abs_curve_difference_from_legacy": {
            key: np.abs(curves[key] - curves["legacy"]).mean(axis=0).tolist() for key in modes[1:]},
    }
    (evidence / "ue-comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(video)


if __name__ == "__main__":
    main()
