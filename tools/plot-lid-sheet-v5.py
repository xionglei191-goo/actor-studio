"""Make the matched-camera clay gallery and YZ section plot from captured output."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


def comparison(directory, views, name):
    width, height, gutter = 384, 250, 164
    canvas = Image.new("RGB", (gutter + 3 * width, 34 + len(views) * height), "#f5f3ef")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    for i, label in enumerate(["Open", "Half closed", "Closed"]):
        draw.text((gutter + width * i + 12, 8), label, fill="#263337", font=font)
    for row, (label, files) in enumerate(views):
        y = 34 + height * row
        draw.text((12, y + height // 2 - 8), label, fill="#263337", font=font)
        for column, file in enumerate(files):
            with Image.open(directory / file) as original:
                im = original.convert("RGB")
            im.thumbnail((width, height), Image.Resampling.LANCZOS)
            x = gutter + width * column + (width - im.width) // 2
            canvas.paste(im, (x, y + (height - im.height) // 2))
    canvas.save(directory / name)


def sections(directory):
    report = json.loads((directory / "geometry-check.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 5), constrained_layout=True)
    for state, ax, name in zip(report["sections"], axes, ["Open", "Half closed", "Closed"]):
        section = min(state["samples"], key=lambda sample: abs(sample["x"]))
        rows = [r for r in section["materialRows"] if r[0] < 6.2]
        ax.plot([r[2] for r in rows], [r[1] for r in rows], color="#817f79",
                lw=2.2, label="v4")
        ax.plot([r[4] for r in rows], [r[3] for r in rows], color="#176763",
                lw=2.1, label="v5")
        ax.scatter(rows[0][4], rows[0][3], s=25, color="#ab502d",
                   zorder=3, label="Shared margin")
        ax.set(title=name, xlabel="Anterior Z (mm)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=.18)
    axes[0].set_ylabel("Superior Y (mm)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.savefig(directory / "section-centre.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".cache/eyelid-v5")
    evidence = Path(__file__).resolve().parents[1] / "evidence"
    if dest.resolve().is_relative_to(evidence):
        parts = dest.resolve().relative_to(evidence).parts
        if parts and parts[0].lower() in {"eyelid-v1", "eyelid-v2", "eyelid-v3", "eyelid-v4"}:
            raise SystemExit(f"Frozen eyelid evidence is read-only: {parts[0]}")
    poses = ["open", "half", "closed"]
    comparison(dest, [(f"{model.upper()} / {angle} deg",
                       [f"{'base' if model=='v4' else model}-{angle}-{pose}.png" for pose in poses])
                      for angle in (0, 30) for model in ("v4", "v5")], "compare-grey.png")
    comparison(dest, [("Front", [f"material-{p}.png" for p in poses]),
                      ("Oblique light", [f"material-{p}.png" for p in ["openRaking", "halfRaking", "raking"]])],
               "compare-material.png")
    sections(dest)
