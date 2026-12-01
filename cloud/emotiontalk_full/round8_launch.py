"""Execute inside an already-connected Colab notebook. Register a bundle and resume one worker."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def main():
    store = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round8")
    if not store.parent.is_dir():
        raise FileNotFoundError("Mount the existing training Drive before starting")
    stage = os.environ["R8_STAGE"]
    modules = {"restore": ["cloud.emotiontalk_full.round8_restore"], "teacher": ["h3.affect_colab"],
               "real": ["h3.affect_student", "real"], "visible": ["h3.affect_student", "visible"],
               "features": ["h3.affect_student", "features"]}
    module = modules[stage]
    expected = os.environ["R8_BUNDLE"]
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Invalid bundle checksum")
    def digest(path):
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    store.mkdir(exist_ok=True)
    name = "r8-" + expected[:16] + ".zip"
    uploaded = Path("/content") / name
    saved = store / name
    if saved.exists():
        if digest(saved) != expected:
            raise ValueError("Saved bundle differs from its checksum")
    else:
        if digest(uploaded) != expected:
            raise ValueError("Uploaded bundle differs from its checksum")
        tmp = saved.with_suffix(".part")
        shutil.copyfile(uploaded, tmp)
        if digest(tmp) != expected:
            raise OSError("Incomplete bundle copy to Drive")
        tmp.replace(saved)
    root = Path("/content") / ("actor-affect-" + expected[:16])
    root.mkdir(exist_ok=True)
    with zipfile.ZipFile(saved) as z:
        if any(n.startswith("/") or ".." in Path(n).parts for n in z.namelist()):
            raise ValueError("Invalid bundle path")
        z.extractall(root)
    for key in ("registration.json", "organizer/panel.json"):
        target = store / key
        target.parent.mkdir(exist_ok=True, parents=True)
        source = root / "registered" / key
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError("Panel on Drive differs from the previously registered panel")
        if not target.exists():
            target.write_bytes(source.read_bytes())
    pidfile = store / (stage + "-process.json")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if pidfile.is_file():
        record = json.loads(pidfile.read_bytes())
        cmd = Path("/proc") / str(record["pid"]) / "cmdline"
        if record["boot"] == boot and cmd.exists() and module[0].encode() in cmd.read_bytes().split(b"\0"):
            print(stage, "already running", record["pid"])
            return
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONUNBUFFERED="1")
    with (store / (stage + ".log")).open("a") as log:
        proc = subprocess.Popen([sys.executable, "-u", "-m", *module], cwd=root, env=env,
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    record = dict(pid=proc.pid, boot=boot, stage=stage, bundle=expected)
    pidfile.write_text(json.dumps(record), encoding="utf8")
    print("ROUND8_LAUNCHED", stage, proc.pid, flush=True)


if __name__ == "__main__":
    main()
