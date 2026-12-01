"""Build a small reproducible code bundle; training data and weights stay in Colab."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[2]
FILES = ("h3/affect_pilot.py", "h3/affect_colab.py", "h3/pilot.py", "h3/workflow.json", "h3/label.py",
         "h3/nodes/actor_features/__init__.py", "runtime/features.py", "runtime/rig.py", "assets/rig.json",
         "tools/landmarks.py", "cloud/emotiontalk_full/bootstrap.py", "cloud/emotiontalk_full/round8_restore.py",
         "cloud/emotiontalk_full/round8_launch.py", "licenses/MiniMax-H3.txt", "evidence/h3-affect-round8-20261130/实验方案.md")


def build(work, downloader):
    names = {name: (ROOT/name).read_bytes() for name in FILES}
    student = ROOT / "h3/affect_student.py"
    if student.is_file():
        names["h3/affect_student.py"] = student.read_bytes()
    manifest = json.loads((ROOT/"source-manifest.json").read_bytes())
    compact = {"software": {k: manifest["software"][k] for k in ("ComfyUI", "H3 Turbo node")},
               "source_files": [r for r in manifest["source_files"] if "minimax_h3" in r["name"].lower()
                                or r["name"] in ("face_landmarker.task", "pose_landmarker.task")]}
    names["source-manifest.json"] = json.dumps(compact, ensure_ascii=False).encode()
    names["colab_support/download.py"] = downloader.read_bytes()
    for k in ("registration.json", "organizer/panel.json"):
        names["registered/"+k] = (work/k).read_bytes()
    tmp = work / "code-assembly.part"
    with zipfile.ZipFile(tmp, "w") as output:
        for k, data in sorted(names.items()):
            output.writestr(zipfile.ZipInfo(k), data, compress_type=zipfile.ZIP_DEFLATED)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    dest = work / ("r8-" + digest[:16] + ".zip")
    tmp.replace(dest)
    print(digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("downloader", type=Path)
    args = parser.parse_args()
    build(args.work, args.downloader)
