"""Prepare chronological, unlabeled viewing strips from the checksum-verified silent review package."""

import csv
import io
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import bootstrap


AUDIT = bootstrap.RUN / "round2-contrast/label-audit"
LOCAL = bootstrap.LOCAL / "round2/blind-view"
TILE = 164
COUNT = 9
ROWS = 4


def put_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


class ReviewFace:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        task = bootstrap.ROOT / "assets/face_landmarker.task"
        options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(task)), num_faces=2)
        self.model = vision.FaceLandmarker.create_from_options(options)
        self.mp = mp

    def locate(self, frame):
        h, w = frame.shape[:2]
        scale = min(1, 576/max(h,w))
        resized = cv2.resize(frame, None, fx=scale, fy=scale)
        pixels = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        faces = self.model.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=pixels)).face_landmarks
        if len(faces) != 1:
            return None
        pts = np.array([[pt.x*w, pt.y*h] for pt in faces[0]])
        left, top = pts.min(axis=0)
        right, bottom = pts.max(axis=0)
        return [(left+right)*.5, (top+bottom)*.5, max(right-left,bottom-top)]


def strip(path, code, detector, count, width=TILE):
    cap = cv2.VideoCapture(str(path))
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not length or not fps:
        raise ValueError("Invalid silent video " + code)
    indices = np.rint(np.linspace(.03 * (length - 1), .97 * (length - 1), count)).astype(int)
    frames = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            raise IOError("Missing sampled frame " + code)
        frames.append(frame)
    cap.release()
    h, w = frames[0].shape[:2]
    positions = []
    for frame in frames[::2]:
        if isinstance(detector, ReviewFace):
            result = detector.locate(frame)
            if result is not None:
                positions.append(result)
            continue
        scale = min(1, 480 / max(h, w))
        small = cv2.resize(frame, None, fx=scale, fy=scale)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(grey, 1.12, 4, minSize=(20, 20))
        if len(faces):
            xx, yy, fw, fh = max(faces, key=lambda f: int(f[2])*int(f[3]))
            positions.append([(xx + fw * .5)/scale, (yy + fh * .54)/scale, max(fw,fh)/scale])
    if positions:
        cx, cy, size = np.median(positions, axis=0)
        side = min(max(size * 1.65, width * .62), h, w)
        x, y = round(np.clip(cx - side/2, 0, w-side)), round(np.clip(cy-side/2, 0, h-side))
        box = (x, y, x + round(side), y + round(side))
    elif count > COUNT and h > w:
        side = min(w*.72, h*.42)
        x = round(np.clip(w*.5-side/2,0,w-side))
        y = round(np.clip(h*.38-side/2,0,h-side))
        box = (x,y,x+round(side),y+round(side))
    else:
        box = (0, 0, w, h)
    output = Image.new("RGB", (width*count, width+24), (248,248,247))
    pen = ImageDraw.Draw(output)
    font = ImageFont.load_default(size=16)
    pen.text((4,2), f"{code}   |   {length / fps:.2f}s", font=font, fill="#14191e")
    for j, frame in enumerate(frames):
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).crop(box)
        rgb = ImageOps.pad(rgb, (width-2, width), color=(26,26,26))
        output.paste(rgb, (width*j,24))
    return output, {"id": code, "duration_s": length/fps, "fps": fps, "frames": length,
                    "sample_indices": indices.tolist(), "source_shape": [w,h], "crop": box}


def main():
    cv2.setNumThreads(1)
    LOCAL.mkdir(exist_ok=True, parents=True)
    out = AUDIT / "ai-view"
    out.mkdir(exist_ok=True)
    ready = json.loads((AUDIT / "ready.json").read_text())
    local = bootstrap.LOCAL / "round2/audit/silent-review.zip"
    if not local.exists() or bootstrap.digest(local) != ready["archive_sha256"]:
        local = bootstrap.stage_file(AUDIT/ready["package"], LOCAL/"silent-review.zip", ready["archive_sha256"])
    detail = sys.argv[1:]
    cropper = ReviewFace() if detail else cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if not detail and cropper.empty():
        raise RuntimeError("Face crop detector unavailable")
    with zipfile.ZipFile(local) as z:
        order = list(csv.reader(io.StringIO(z.read("评分表-A.csv").decode("utf-8-sig"))))[1:]
        order = [row[1] for row in order]
        if len(order) != 140 or len(set(order)) != 140:
            raise ValueError("Blind rating order is incomplete")
        if detail:
            targets = order if detail == ["--all-dense"] else [code for code in order if code in detail]
            if detail != ["--all-dense"] and len(targets) != len(set(detail)):
                raise ValueError("Unknown anonymous ID")
            compositions = [[c] for c in targets]
        else:
            compositions = [order[i:i + ROWS] for i in range(0, len(order), ROWS)]
        receipts = []
        for page, codes in enumerate(compositions, start=1):
            tile_rows, members = [], []
            for code in codes:
                path = LOCAL / (code + ".mp4")
                with z.open("videos/" + code + ".mp4") as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                img, meta = strip(path, code, cropper, 24 if detail else COUNT)
                if detail:
                    for i in range(3):
                        sub = img.crop((i*8*TILE, 24, (i+1)*8*TILE, 24+TILE))
                        annotated = Image.new("RGB",(8*TILE,TILE+24),"white")
                        ImageDraw.Draw(annotated).text((6,4),f"{code}   {i*8+1}-{i*8+8} / 24",fill="black")
                        annotated.paste(sub,(0,24))
                        tile_rows.append(annotated)
                else:
                    tile_rows.append(img)
                members.append(meta)
            sheet = Image.new("RGB", (tile_rows[0].width, sum(im.height for im in tile_rows)), "white")
            pos = 0
            for row in tile_rows:
                sheet.paste(row,(0,pos))
                pos += row.height
            name = ("detail-" + codes[0] if detail else f"page-{page:02d}") + ".jpg"
            receipt = LOCAL / name
            sheet.save(receipt, quality=88, optimize=True)
            sha = bootstrap.digest(receipt)
            bootstrap.stage_file(receipt, out/name, sha)
            receipts.append({"page": page, "name": name, "sha256": sha, "clips": members})
            if not detail:
                put_json(out/"progress.json", {"sheets": page, "clips": sum(len(z["clips"]) for z in receipts), "updated": time.time()})
    if not detail:
        put_json(out/"sheets.json", {"package_sha256": ready["archive_sha256"], "order": "reviewer A",
                 "frames_per_clip": COUNT, "sheets": receipts, "finished": time.time()})
    elif detail == ["--all-dense"]:
        put_json(out/"details.json", {"package_sha256": ready["archive_sha256"], "frames_per_clip": 24,
                                     "sheets": receipts, "finished": time.time()})


if __name__ == "__main__":
    main()
