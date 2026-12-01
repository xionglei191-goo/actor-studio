"""Small, read-only status query for an existing Colab runtime or mounted Drive."""

import json
from pathlib import Path
import re
import time


BASE = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round8")


def readout():
    result = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for label, path in (("teacher", BASE/"status.json"), ("student", BASE/"student/real-8173/progress.json"),
                        ("student_failure", BASE/"student/real-8173/failure.json")):
        if path.is_file():
            result[label] = json.loads(path.read_bytes())
    for name in ("restore", "real", "teacher"):
        p = BASE/(name+"-process.json")
        if p.is_file():
            proc = Path("/proc")/str(json.loads(p.read_bytes())["pid"])/"stat"
            result[name+"_alive"] = proc.is_file() and proc.read_text().rsplit(")",1)[1].split()[0] not in ("Z","X")
        log = BASE/(name+".log")
        if log.is_file() and not result.get(name+"_alive", True):
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 1100))
                tail=f.read().decode(errors="replace")
            result[name+"_tail"] = re.sub(r"https?://\S+", "(source URL)", tail[-570:])
    corpus = Path("/content/h3-affect-corpus/tracks")
    result["corpus_tracks_restored"] = sum(1 for _ in corpus.glob("*.npz"))
    result["teacher_movies"] = sum(1 for _ in (BASE/"teacher").glob("r8_*/take.json"))
    result["teacher_tracks"] = sum(1 for _ in (BASE/"trajectories").glob("r8_*.npz"))
    probe = BASE/"anchor-probe"
    if (probe/"progress.json").is_file():
        result["anchored_teacher"] = json.loads((probe/"progress.json").read_bytes())
    result["completed_probe_arms"] = {
        name: (probe/("anchor-"+name+".zip")).is_file() for name in ("student", "control")
    }
    weights = Path("/content/h3-affect-runtime/weights")
    result["verified_weights"] = len(list(weights.rglob("*.safetensors")))
    result["partial_weight_gib"] = round(sum(p.stat().st_size for p in weights.rglob("*.partial")) / 2**30, 2)
    if result["teacher_movies"] == 0:
        for tag, loc in (("setup", BASE/"teacher.log"), ("engine",Path("/content/h3-affect-runtime/comfy.log"))):
            if loc.is_file():
                with loc.open("rb") as handle:
                    handle.seek(max(0,loc.stat().st_size-1000))
                    tail = handle.read().decode(errors="replace")[-410:]
                result[tag+"_last"] = re.sub(r"https?://\S+", "(source URL)", tail)
    return result


if __name__ == "__main__":
    print("ROUND8_STATUS=" + json.dumps(readout(), ensure_ascii=False))
