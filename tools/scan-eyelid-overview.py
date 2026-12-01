"""Compose the actual WebGL greybox captures and a projected trust mask."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    candidates = (["C:/Windows/Fonts/msyhbd.ttc"] if bold else ["C:/Windows/Fonts/msyh.ttc"])
    candidates += ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


parser = argparse.ArgumentParser()
parser.add_argument("directory", nargs="?", type=Path, default=Path(".cache/eyelid-v4"))
dest = parser.parse_args().directory
names = ["target-v3", "source-unmodified-triangles", "retargeted-closed"]
titles = ["v3 闭眼几何", "原供体三角面 · 未启用位移", "仅转移可信的眶周组织"]
views = [("front", "正面"), ("oblique", "斜视"), ("raking", "掠射光")]
w, h, gutter, left = 370, 263, 13, 74
board = Image.new("RGB", (left + 3*(w+gutter)+8, 115 + 3*(h+gutter) + 60), "#f8f8f6")
draw = ImageDraw.Draw(board)
draw.text((22, 12), "同一眼裂宽度与光照下的眼周几何", font=font(24, True), fill="#202522")
draw.text((22, 50), "闭眼目标和供体表面均以毫米配准。中列的眼裂存在人工填片，不能验证真人闭眼形状。",
          font=font(15), fill="#424844")
for col, label in enumerate(titles):
    draw.text((left + col*(w+gutter), 83), label, font=font(17, True), fill="#202522")
for row, (view, label) in enumerate(views):
    y = 113 + row*(h+gutter)
    draw.text((12, y+h//2), label, font=font(15), fill="#343a36")
    for col, name in enumerate(names):
        im = Image.open(dest / f"{name}-{view}.png").convert("RGB")
        board.paste(im.resize((w, h), Image.Resampling.LANCZOS), (left + col*(w+gutter), y))
draw.text((22, board.height-51), "所有图均使用相同灰色材质。掠射光保留硬阴影以暴露不连续。右列中央闭眼睑板由 v3 提供。",
          font=font(15), fill="#383e3a")
draw.text((22, board.height-25), "Infinite, 3D Head Scan · Lee Perry-Smith / Infinite-Realities · CC BY 3.0 · 已裁切、配准与分区。",
          font=font(13), fill="#515953")
board.save(dest / "grey-comparison.png")

f = np.load(dest / "trusted-field.npz")
base = np.asarray(Image.open(dest / "target-v3-front.png").convert("RGB"), np.float32)
hh, ww = base.shape[:2]
y, x = np.mgrid[:hh, :ww]
x = ((x+.5)/ww*39.4-19.7).astype("f")
y = (1.+14.02-(y+.5)/hh*28.04).astype("f")
origin, step = f["origin_xy_mm"], f["spacing_xy_mm"]
alpha = cv2.remap(f["confidence"], ((x-origin[0])/step[0]).astype("f"), ((y-origin[1])/step[1]).astype("f"), cv2.INTER_LINEAR)
overlay = base*(1.-.72*alpha[:, :, None])+np.array([42., 196., 175.])*(.72*alpha[:, :, None])
mask_canvas = Image.new("RGB", (ww, hh+69), "#f8f8f6")
mask_canvas.paste(Image.fromarray(overlay.astype("u1")), (0, 69))
d = ImageDraw.Draw(mask_canvas)
d.text((12, 6), "青色为可信供体组织的转移权重", font=font(21, True), fill="#1a3730")
d.text((12, 39), "灰色区域保留目标几何。中央闭眼表面缺少实测依据。", font=font(15), fill="#424844")
mask_canvas.save(dest / "trusted-coverage.png")
