"""Package, upload, and download Round 8 Calibrated Hybrid V10 artifacts via private Google Drive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
ACTOR_ROOT = SCRIPT_DIR.parents[1]

def _load_drive():
    for candidate in ("/mnt/f/colab/drive-colab-move-20261119", r"F:\colab\drive-colab-move-20261119"):
        if Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.insert(0, candidate)
    import drive_access as drive
    return drive

RUN_FOLDER_ID = "1dfL6_U8m85nUTnSYDxshEbVU7rwPqnmO"  # ActorStudio-EmotionTalk/full-20261129
STAGE_NAME = "round8-calibrated-hybrid"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_local_staging(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_zip = out_dir / "round8-code-overlay.zip"
    overlay_files = (
        "runtime/rig_calibration.py",
        "assets/ue-rig-response-calibration.json",
        "training/train_v10_dual_pathway.py",
        "training/v10_capture_affect/fit.py",
        "cloud/guard.py",
        "cloud/emotiontalk_full/round8_hybrid_trainer.py",
    )
    with zipfile.ZipFile(overlay_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in overlay_files:
            src = ACTOR_ROOT / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing overlay file: {src}")
            zf.writestr(rel, src.read_bytes())

    overlay_sha = sha256_bytes(overlay_zip.read_bytes())
    h3_npz = ACTOR_ROOT / ".cache/h3-wheel72/h3-hybrid-v10-bundle.npz"
    h3_json = ACTOR_ROOT / ".cache/h3-wheel72/h3-hybrid-v10-bundle.json"
    if not h3_npz.is_file() or not h3_json.is_file():
        raise FileNotFoundError("Run `python -m h3.export_hybrid_training_bundle` first")

    # Build clean Colab notebook for `colab-mcp` execution
    cell_1 = f'''# Cell 1: Mount Drive, Verify Account & CCU Meter (`leige.tkr@gmail.com`), Stage Runtime + Round 8 Overlay
import hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
from google.colab import drive

if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")

HOME = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk")
RUN = HOME / "full-20261129"
STAGE = RUN / "{STAGE_NAME}"
LOCAL = Path("/content/emotiontalk-full")
ROOT = LOCAL / "project"

sys.path.insert(0, str(RUN))
import bootstrap
bootstrap.setup(prepare=False)

overlay = STAGE / "round8-code-overlay.zip"
actual_sha = hashlib.file_digest(overlay.open("rb"), "sha256").hexdigest()
assert actual_sha == "{overlay_sha}", f"Overlay SHA mismatch: {{actual_sha}}"
with zipfile.ZipFile(overlay) as zf:
    zf.extractall(ROOT)
shutil.copy2(ROOT / "cloud/emotiontalk_full/round8_hybrid_trainer.py", RUN / "round8_hybrid_trainer.py")

sys.path.insert(0, str(ROOT))
from cloud import guard
http, identity = guard.credentials()
balance, rate = guard.usage(http)
meter = guard.Meter(http, HOME)
meter.start()
import torch
print(json.dumps({{"identity": identity, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "ccu_balance": round(balance, 2), "ccu_rate_hr": round(rate, 2)}}))
'''

    cell_2 = f'''# Cell 2: Execute Full Round 8 Hybrid Training (11,640 EmotionTalk + 59 Verified H3 Plutchik Wheel)
import subprocess
from pathlib import Path

PYTHON = Path("/content/emotiontalk-full/env/bin/python")
TRAINER = Path("/content/emotiontalk-full/project/cloud/emotiontalk_full/round8_hybrid_trainer.py")
env = dict(os.environ, PYTHONPATH="/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129:/content/emotiontalk-full/project")
subprocess.run([str(PYTHON), str(TRAINER)], env=env, check=True)
meter.tick()
print("Round 8 artifacts persisted to Drive; awaiting host SHA-256 & regression verification before runtime release.")
'''

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"name": "Round8_Calibrated_Hybrid_V10.ipynb", "provenance": []},
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "cells": [
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell_1.splitlines(keepends=True)},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell_2.splitlines(keepends=True)},
        ],
    }
    nb_path = out_dir / "Round8_Calibrated_Hybrid_V10.ipynb"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return [overlay_zip, h3_npz, h3_json, nb_path]


def ensure_subfolder(client, parent_id: str, name: str, drive) -> str:
    matches = drive.children(client, parent_id, name=name)
    if matches:
        assert len(matches) == 1 and matches[0]["mimeType"] == drive.FOLDER
        folder_id = matches[0]["id"]
    else:
        resp = client.post(
            drive.API,
            params={"fields": "id"},
            json={"parents": [parent_id], "name": name, "mimeType": drive.FOLDER},
            timeout=45,
        )
        resp.raise_for_status()
        folder_id = resp.json()["id"]
    perms = drive.get(client, f"{drive.API}/{folder_id}/permissions", fields="permissions(type,role)").json()
    assert [(p["type"], p["role"]) for p in perms["permissions"]] == [("user", "owner")]
    return folder_id


def upload_file(client, folder_id: str, path: Path, drive) -> dict:
    body = path.read_bytes()
    expected = sha256_bytes(body)
    kind = {
        ".ipynb": drive.NOTEBOOK,
        ".json": "application/json",
        ".zip": "application/zip",
        ".py": "text/x-python",
    }.get(path.suffix, "application/octet-stream")
    fields = "id,name,parents,size,sha256Checksum,webViewLink"
    existing = drive.children(client, folder_id, name=path.name)
    if len(existing) > 1:
        raise ValueError("Duplicate Drive file: " + path.name)
    if existing:
        fid = existing[0]["id"]
        cur = drive.get(client, f"{drive.API}/{fid}", fields=fields).json()
        if cur.get("sha256Checksum") != expected:
            edit = client.patch(
                f"{drive.UPLOAD}/{fid}",
                params={"uploadType": "media"},
                headers={"Content-Type": kind},
                data=body,
                timeout=180,
            )
            edit.raise_for_status()
    else:
        start = client.post(
            drive.UPLOAD,
            params={"uploadType": "resumable", "fields": fields},
            json={"name": path.name, "mimeType": kind, "parents": [folder_id]},
            headers={"X-Upload-Content-Type": kind, "X-Upload-Content-Length": str(len(body))},
            timeout=60,
        )
        start.raise_for_status()
        end = client.put(start.headers["Location"], headers={"Content-Type": kind}, data=body, timeout=180)
        end.raise_for_status()
        fid = end.json()["id"]
    check = drive.get(client, f"{drive.API}/{fid}", fields=fields).json()
    if path.suffix != ".ipynb":
        assert check["sha256Checksum"] == expected
    return check


def cmd_upload(local_stage: Path) -> dict:
    drive = _load_drive()
    files = build_local_staging(local_stage)
    with drive.session() as client:
        drive.check_account(client)
        stage_id = ensure_subfolder(client, RUN_FOLDER_ID, STAGE_NAME, drive)
        receipts = {}
        for p in files:
            receipts[p.name] = upload_file(client, stage_id, p, drive)
    manifest = {"stage_folder_id": stage_id, "files": receipts}
    (local_stage / "drive-upload-receipt.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def fetch_verified(client, file_id: str, dest: Path, drive) -> str:
    meta = drive.get(client, f"{drive.API}/{file_id}", fields="sha256Checksum,size,name").json()
    raw = drive.get(client, f"{drive.API}/{file_id}", alt="media").content
    actual = sha256_bytes(raw)
    if meta.get("sha256Checksum") and actual != meta["sha256Checksum"]:
        raise IOError(f"Checksum mismatch downloading {meta['name']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    tmp.write_bytes(raw)
    tmp.replace(dest)
    return actual


def cmd_download(dest_dir: Path) -> dict:
    drive = _load_drive()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with drive.session() as client:
        drive.check_account(client)
        matches = drive.children(client, RUN_FOLDER_ID, name=STAGE_NAME)
        if not matches:
            raise FileNotFoundError("Stage folder not found on Drive")
        stage_id = matches[0]["id"]
        top = {x["name"]: x for x in drive.children(client, stage_id)}
        if "round8-complete.json" not in top:
            prog = None
            if "train-progress.json" in top:
                prog = json.loads(drive.get(client, f"{drive.API}/{top['train-progress.json']['id']}", alt="media").content)
            return {"status": "IN_PROGRESS", "progress": prog}

        downloaded = {}
        for fname in ("round8-complete.json", "history.json"):
            if fname in top:
                downloaded[fname] = fetch_verified(client, top[fname]["id"], dest_dir / fname, drive)

        cand_folders = drive.children(client, stage_id, name="candidate")
        if not cand_folders:
            raise FileNotFoundError("candidate subfolder missing on Drive")
        cand_items = {x["name"]: x for x in drive.children(client, cand_folders[0]["id"])}
        for mname in ("v10-dualpath-60hz.pt", "v10-dualpath-60hz.onnx"):
            if mname not in cand_items:
                raise FileNotFoundError(f"Missing {mname} in candidate/")
            downloaded[mname] = fetch_verified(client, cand_items[mname]["id"], dest_dir / "candidate" / mname, drive)

        comp = json.loads((dest_dir / "round8-complete.json").read_text(encoding="utf-8"))
        assert downloaded["v10-dualpath-60hz.pt"] == comp["export"]["pt_sha256"]
        assert downloaded["v10-dualpath-60hz.onnx"] == comp["export"]["onnx_sha256"]
        return {"status": "VERIFIED", "downloaded_sha256": downloaded}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "upload", "download"))
    parser.add_argument("--dir", type=Path, default=Path(r"F:\Digital human\actor-studio\.cache\round8-stage"))
    args = parser.parse_args()
    if args.action == "build":
        built = build_local_staging(args.dir)
        out = {"built": [str(p) for p in built]}
    elif args.action == "upload":
        out = cmd_upload(args.dir)
    else:
        out = cmd_download(args.dir)
    print(json.dumps(out, indent=2, ensure_ascii=False))
