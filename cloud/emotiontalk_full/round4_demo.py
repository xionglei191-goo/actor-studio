"""Show neutral, anger and sadness on the alphabetically first reserved voice recording."""

import argparse
from pathlib import Path
import subprocess
import tempfile
import wave

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import round2_movie_review as review


def demo(root, destination, candidate_label="第四轮"):
    review.locked(root, "silent")
    scores = review.read(root / "ballots/decoded.json")
    paired = review.read(root / "ballots/camera-controls.json")
    if not paired["paired_pcm"] or paired["matched_recordings"] != 12:
        raise ValueError("The paired speech tracks must match")
    recording = min(r["recording"] for r in scores)
    ids = {(r["edition"], r["target"]): r["id"] for r in scores if r["recording"] == recording}
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 27)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        work = Path(temp)
        segments = []
        speech = bytearray()
        for i, label in enumerate(("中性", "愤怒", "悲伤")):
            title = Image.new("RGB", (1280, 52), (20, 28, 30))
            painter = ImageDraw.Draw(title)
            painter.text((20, 5), f"发布版　·　{label}", font=font, fill="white")
            painter.text((660, 5), f"{candidate_label}　·　{label}", font=font, fill="white")
            header = work / f"header{i}.png"
            title.save(header)
            inputs = [root / "blind-movies" / (ids[e, label] + ".mp4") for e in ("published", "candidate")]
            cap = cv2.VideoCapture(str(inputs[0]))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if frames < 1:
                raise ValueError("Cannot decode selected native animation")
            pcm = subprocess.check_output([ff, "-v", "error", "-i", str(inputs[0]), "-map", "0:a:0",
                                           "-vn", "-ar", "16000", "-ac", "1", "-f", "s16le", "-"])
            samples = round((sum(n for _, n in segments) + frames) * 16000 / 30) - len(speech) // 2
            if abs(len(pcm) // 2 - samples) > 16000 / 30:
                raise ValueError("Source speech differs from the native frame clock")
            speech.extend(pcm[:2 * samples].ljust(2 * samples, b"\0"))
            part = work / f"part{i}.mp4"
            cmd = [ff, "-v", "error", "-y", "-i", str(inputs[0]), "-i", str(inputs[1]), "-loop", "1", "-framerate", "30", "-i", str(header),
                   "-filter_complex", "[0:v]scale=640:448[a];[1:v]scale=640:448[b];[a][b]hstack[c];[2:v][c]vstack=shortest=1[v]",
                   "-map", "[v]", "-an", "-frames:v", str(frames), "-c:v", "libx264",
                   "-threads", "2", "-crf", "18", "-pix_fmt", "yuv420p", str(part)]
            subprocess.run(cmd, check=True)
            segments.append((part, frames))
        listing = work / "segments.txt"
        listing.write_text("\n".join("file '" + p.name + "'" for p, _ in segments), encoding="ascii")
        wav = work / "speech.wav"
        with wave.open(str(wav), "wb") as track:
            track.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            track.writeframes(speech)
        out = destination.with_suffix(".partial.mp4")
        subprocess.run([ff, "-v", "error", "-y", "-f", "concat", "-safe", "1", "-i", str(listing),
                        "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "80k", "-movflags", "+faststart", str(out)], check=True)
        cap = cv2.VideoCapture(str(out))
        rendered = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if image.shape[:2] != (500, 1280):
                raise ValueError("Unexpected comparison framing")
            rendered += 1
        cap.release()
        if rendered != sum(n for _, n in segments):
            raise IOError("Comparison is missing native frames")
        raw = subprocess.check_output([ff, "-v", "error", "-i", str(out), "-vn", "-map", "0:a:0",
                                       "-ar", "16000", "-ac", "1", "-f", "s16le", "-"])
        observed = np.frombuffer(raw, dtype="<i2")
        expected = np.frombuffer(speech, dtype="<i2")
        if abs(len(observed) - len(expected)) > 16000 / 30:
            raise IOError("Comparison speech and video durations differ by more than one frame")
        at = 0
        for first, count in segments:
            stop = min(len(expected), len(observed), round((at + count) * 16000 / 30))
            start = round(at * 16000 / 30)
            agreement = np.corrcoef(expected[start:stop], observed[start:stop])[0, 1]
            if not agreement >= .98:
                raise IOError("Comparison speech lost alignment in " + first.name)
            at += count
        out.replace(destination)
        print(recording, rendered, "frames", review.checksum(destination), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    demo(args.review.resolve(), args.destination.resolve())
