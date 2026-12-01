"""Publish named experiment inputs to this project's owner-only Drive folder from the Colab host."""

import hashlib
from pathlib import Path
import sys

sys.path.insert(0, "/mnt/f/colab/drive-colab-move-20261119")
import drive_access as drive


def publish(paths, *, subfolder=None):
    parent = "1MGJbiOMGTlF6pQfH_1jutDHySYjx8pm5"
    with drive.session() as client:
        drive.check_account(client)
        folders = drive.children(client, parent, name="full-20261129")
        if not folders:
            response = client.post(drive.API, params={"fields": "id"}, json={
                "parents": [parent], "name": "full-20261129", "mimeType": drive.FOLDER}, timeout=45)
            response.raise_for_status()
            folder = response.json()["id"]
        else:
            assert len(folders) == 1 and folders[0]["mimeType"] == drive.FOLDER
            folder = folders[0]["id"]
        if subfolder is not None:
            matches = drive.children(client, folder, name=subfolder)
            if len(matches) != 1 or matches[0]["mimeType"] != drive.FOLDER:
                raise ValueError("Expected one existing experiment folder: " + subfolder)
            folder = matches[0]["id"]
        perms = drive.get(client, drive.API + "/" + folder + "/permissions", fields="permissions(type,role)").json()
        assert [(p["type"], p["role"]) for p in perms["permissions"]] == [("user", "owner")]
        print("Run folder https://drive.google.com/drive/folders/" + folder, flush=True)
        published = {}
        for path in paths:
            body = path.read_bytes()
            expected = hashlib.sha256(body).hexdigest()
            kind = {".ipynb": drive.NOTEBOOK, ".csv": "text/csv", ".py": "text/x-python",
                    ".md": "text/markdown", ".mp4": "video/mp4", ".zip": "application/zip",
                    ".json": "application/json", ".png": "image/png"}.get(path.suffix, "application/octet-stream")
            fields = "id,name,parents,size,sha256Checksum,webViewLink"
            existing = drive.children(client, folder, name=path.name)
            if len(existing) > 1:
                raise ValueError("Multiple matching Drive files: " + path.name)
            if existing:
                fid = existing[0]["id"]
                current = drive.get(client, drive.API + "/" + fid, fields=fields).json()
                if current.get("sha256Checksum") != expected:
                    if path.suffix == ".csv":
                        raise ValueError("Full manifest differs from the already published release")
                    edit = client.patch(drive.UPLOAD + "/" + fid, params={"uploadType": "media"},
                                        headers={"Content-Type": kind}, data=body, timeout=90)
                    edit.raise_for_status()
            else:
                start = client.post(drive.UPLOAD, params={"uploadType": "resumable", "fields": fields},
                    json={"name": path.name, "mimeType": kind, "parents": [folder]},
                    headers={"X-Upload-Content-Type": kind, "X-Upload-Content-Length": str(len(body))}, timeout=45)
                start.raise_for_status()
                end = client.put(start.headers["Location"], headers={"Content-Type": kind}, data=body, timeout=120)
                end.raise_for_status()
                fid = end.json()["id"]
            check = drive.get(client, drive.API + "/" + fid, fields=fields).json()
            assert check["sha256Checksum"] == expected and check["parents"] == [folder]
            published[path.name] = check
            print(path.name, fid, expected, flush=True)
        return published


if __name__ == "__main__":
    publish([Path(p) for p in sys.argv[1:]])
