"""Measure longer training on the fixed pilot while full-corpus extraction is running."""

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

from bootstrap import HOME, ROOT, RUN

sys.path.insert(0, str(ROOT))
import torch


def main():
    out = RUN / "controls/steps-pilot-8173"
    out.mkdir(parents=True, exist_ok=True)
    done = out / "complete.json"
    if done.exists():
        return
    if not torch.cuda.is_available():
        raise RuntimeError("The step-length control requires a Colab GPU")
    source = HOME / "runs/pilot-20261129-024933Z-58ec52"
    for name in ("prepared.json", "mapping.json"):
        shutil.copyfile(source / name, out / name)
    old = json.loads((source / "fit.json").read_text())
    spec = importlib.util.spec_from_file_location("configurable_pilot", Path(__file__).with_name("fit.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    start = time.monotonic()
    module.train(torch.device("cuda"), cache=HOME / "cache/v1-f4404c6b36-64184e22",
                 report=out, output_dir=out / "candidate", compare_training_mean=True,
                 checkpoints=(8,16,32,64,96,160,320,640,1280))
    result = json.loads((out / "fit.json").read_text())
    exact = max(abs(a["selection_score"]-b["selection_score"]) for a,b in zip(old["trials"], result["trials"]))
    if exact > 1e-4:
        raise ValueError(f"Original checkpoint curve did not reproduce: {exact}")
    temp = done.with_suffix(".partial")
    temp.write_text(json.dumps({"seconds":time.monotonic()-start,"steps":1280,"selected":result["selected_step"],
                               "max_original_curve_delta":exact,"device":torch.cuda.get_device_name(0),
                               "dev":[[r["step"],r["selection_score"]] for r in result["trials"]]}))
    temp.replace(done)


if __name__ == "__main__":
    main()
