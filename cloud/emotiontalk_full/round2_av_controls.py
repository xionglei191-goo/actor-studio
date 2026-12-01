"""Build four anonymous audiovisual timing checks from real, training-only talking faces on Colab."""

import csv
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys

import cv2
import numpy as np

import bootstrap
import prepare
from round2_blind_frames import ReviewFace


ROOT = Path("/content/emotiontalk-av-review")


def crop(file, detector):
    cap = cv2.VideoCapture(str(file))
    count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    width, height = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    poses, still = [], None
    for frame in np.rint(np.linspace(.1*(count-1), .9*(count-1), 7)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, image = cap.read()
        face = detector.locate(image) if ok else None
        if face is not None:
            poses.append(face)
            still = image
    cap.release()
    if len(poses) < 5 or fps <= 0:
        return None
    x, y, dim = np.median(poses, axis=0)
    if dim < 100:
        return None
    side = 2 * int(min(width, height, dim*1.45)//2)
    a = 2 * int(np.clip(x-side/2, 0, width-side)//2)
    b = 2 * int(np.clip(y-side/2, 0, height-side)//2)
    return a, b, side, still[b:b+side, a:a+side], count/fps


def main():
    selected_file = ROOT / "controls-key.json"
    if selected_file.is_file():
        return
    dest = ROOT / "calibration"
    dest.mkdir(parents=True, exist_ok=True)
    labels = json.loads((bootstrap.RUN / "prepared.json").read_bytes())
    eligible = [r for r in labels["records"] if r["role"] == "train_full" and not r.get("reason")
                and 108 <= r["frames"] <= 180 and r["voiced"] >= .72 * r["frames"] and r["single_face_fraction"] >= .95]
    with (bootstrap.RUN / "round2-contrast/label-audit/organizer-key.csv").open(encoding="utf-8-sig") as f:
        excluded = {r["source_id"] for r in csv.DictReader(f)}
    eligible.sort(key=lambda r: hashlib.sha256(("v10-av-calibration-1/" + r["id"]).encode()).digest())
    media = prepare.indexed_media()
    detector = ReviewFace()
    ids = [f"C{i:03d}" for i in range(1, 13)]
    secrets.SystemRandom().shuffle(ids)
    speakers, keys = set(), []
    with (bootstrap.LOCAL / "Multimodal.tar").open("rb") as archive:
        for row in eligible:
            uid = row["id"]
            speaker = uid.split("_")[2]
            if speaker in speakers or uid in excluded:
                continue
            _, offset, size, suffix = media[uid]
            archive.seek(offset)
            raw = archive.read(size)
            if hashlib.sha256(raw).hexdigest() != row["media_sha256"]:
                raise IOError("Original material changed")
            src = ROOT / ("control-source" + suffix)
            src.write_bytes(raw)
            cut = crop(src, detector)
            if cut is None:
                continue
            x, y, side, still, duration = cut
            if not 3.4 <= duration <= 6.3:
                continue
            speakers.add(speaker)
            stillfile = ROOT / "calibration-still.png"
            if not cv2.imwrite(str(stillfile), still):
                raise IOError("Failed to prepare frozen-picture control")
            for mode in ("aligned", "offset", "frozen"):
                name = ids.pop()
                base = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-threads", "1"]
                shift = 0
                if mode == "frozen":
                    params = ["-loop", "1", "-framerate", "30", "-i", str(stillfile), "-i", str(src),
                              "-map", "0:v:0", "-map", "1:a:0", "-vf", "scale=448:448"]
                else:
                    params = ["-i", str(src), "-map", "0:v:0", "-map", "0:a:0",
                              "-vf", f"crop={side}:{side}:{x}:{y},scale=448:448,fps=30"]
                    if mode == "offset":
                        shift = .64 if len(speakers) % 2 else -.64
                        af = "adelay=640:all=1" if shift > 0 else "atrim=start=0.64,asetpts=PTS-STARTPTS,apad"
                        params.extend(["-af", af])
                outfile = dest / (name + ".mp4")
                subprocess.run(base + params + ["-t", f"{duration:.6f}", "-c:v", "libx264", "-threads", "1",
                               "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac", "-ac", "1", "-ar", "16000",
                               "-map_metadata", "-1", str(outfile)], check=True)
                keys.append(dict(id=name, original=uid, mode=mode, offset_seconds=shift, sha256=bootstrap.digest(outfile)))
            if len(speakers) == 4:
                break
    detector.model.close()
    if len(keys) != 12:
        raise ValueError("Four verified moving, speaking faces are required for this calibration")
    selected_file.write_text(json.dumps(keys, indent=2), encoding="utf8")
    print("Prepared twelve audiovisual controls; labels kept out of the model input", flush=True)


if __name__ == "__main__":
    main()
