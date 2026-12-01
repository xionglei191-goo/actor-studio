"""Pack the small synthetic review set after both movie and phase-aligned track exist for every take."""

import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile


def main():
    base = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round8")
    if sys.argv[1:] == ["--on-ready"]:
        seen = None
        until = time.monotonic() + 3600
        while time.monotonic() < until:
            state = json.loads((base/"status.json").read_bytes())
            count = state.get("checked", 0)
            if count != seen:
                print(f'H3 教师已生成并提取 {count} / 24 段', flush=True)
                seen = count
            if count == 24:
                break
            if state["stage"] == "工作进程中断":
                raise RuntimeError(state.get("detail", state["stage"]))
            time.sleep(10)
        else:
            raise TimeoutError("H3 review handover did not become ready within one hour")
    key = base/"organizer/panel.json"
    spec = json.loads((base/"registration.json").read_bytes())
    if hashlib.sha256(key.read_bytes()).hexdigest() != spec["panel_sha256"]:
        raise ValueError("The registered panel changed")
    rows = json.loads(key.read_bytes())
    if len(rows) != 24:
        raise ValueError("Expected the full teacher verification panel")
    dest = base/"teacher-review-24.zip"
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as out:
        out.write(key, "organizer/panel.json")
        out.write(base/"registration.json", "registration.json")
        for r in rows:
            uid=r["id"]
            take = base/"teacher"/uid
            info = json.loads((take/"take.json").read_bytes())
            movie = take/"performance.mp4"
            if hashlib.sha256(movie.read_bytes()).hexdigest() != info["movie_sha256"]:
                raise ValueError("Movie differs from generator receipt")
            out.write(movie, f"records/{uid}/movie.mp4")
            for suffix in (".npz", ".json"):
                trace = base/"trajectories"/(uid+suffix)
                if not trace.is_file():
                    raise FileNotFoundError("Trajectory not complete")
                out.write(trace,f"records/{uid}/track{suffix}")
    tmp.replace(dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    receipt = dest.with_suffix(".sha256")
    receipt_tmp = receipt.with_suffix(".writing")
    receipt_tmp.write_text(digest + "\n", encoding="ascii")
    receipt_tmp.replace(receipt)
    print("REVIEW_READY", dest.name, dest.stat().st_size, digest)


if __name__ == "__main__":
    main()
