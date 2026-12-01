"""Score audio-only speaking motion against the tracked channels in the project's Mandarin test split."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--prepared", type=Path, default=ROOT/".cache/prepared")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--baseline", type=Path)
args = parser.parse_args()
if args.baseline:
    import runtime
    runtime.__path__ = [str(args.baseline.resolve()), *runtime.__path__]

from runtime.articulation import JawRefiner
from runtime.rig import FACE
from runtime.serve import models, session


def main():
    model = models()["H-w128-s23"]
    runner = session(model)
    rows = []
    recordings = json.loads((args.prepared/"manifest.json").read_text("utf8"))["recordings"]
    for rec in recordings:
        if rec["split"] != "test" or rec["language"] != "zh":
            continue
        with np.load(args.prepared/rec["file"]) as data:
            if not data["mask"][FACE.index("jawOpen")]:
                continue
            x, truth = data["audio"].astype("f"), data["y"][:, :51].astype("f")
        # There is no transcript on these tracked Mandarin clips. Both passes see the same audio only.
        noise = np.random.default_rng(23).standard_normal((1,12)).astype("f")
        raw, _ = runner.run(None, dict(audio=x[None], embedding=np.zeros((1,512),"f"), style_noise=noise,
                                       state=np.zeros((2,1,model["width"]),"f")))
        face = JawRefiner().push(x, raw[0], final=True)[:, :51]
        jaw = FACE.index("jawOpen")
        expected, prediction = truth[:,jaw], face[:,jaw]
        correlation = float(np.corrcoef(expected,prediction)[0,1]) if min(expected.std(),prediction.std()) > 1e-6 else None
        cols = [FACE.index(k) for k in ("mouthStretchLeft","mouthStretchRight")]
        rows.append(dict(file=rec["file"],speaker=rec["speaker"],frames=len(x),
                         jaw_mae=float(np.abs(expected-prediction).mean()),jaw_correlation=correlation,
                         lateral_mae=float(np.abs(truth[:,cols]-face[:,cols]).mean())))
    args.output.write_text(json.dumps(rows,indent=2),encoding="utf8")
    print(len(rows),sum(r["frames"] for r in rows),"tracked test frames")


if __name__ == "__main__":
    main()
