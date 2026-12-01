"""Open the player only after the correct local service has responded."""
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import requests

ROOT=Path(__file__).resolve().parents[1]
BASE="http://127.0.0.1:8764"


def active():
    try:
        info=requests.get(BASE+"/api/meta",timeout=1).json()
        return info.get("application")=="actor-studio" or (len(info.get("face",[]))==51 and "models" in info)
    except (requests.RequestException,ValueError):return False


if __name__=="__main__":
    if active():
        webbrowser.open(BASE)
    else:
        with socket.socket() as probe:
            if not probe.connect_ex(("127.0.0.1",8764)):raise RuntimeError("8764 端口已有其他程序在使用。")
        proc=subprocess.Popen([sys.executable,"-m","uvicorn","runtime.serve:app","--host","127.0.0.1",
                               "--port","8764"],cwd=ROOT)
        try:
            for _ in range(200):
                if active():break
                if proc.poll() is not None:raise SystemExit(proc.returncode or 1)
                time.sleep(.25)
            else:raise TimeoutError("数字人服务未能就绪。")
            webbrowser.open(BASE);proc.wait()
        finally:
            if proc.poll() is None:proc.terminate();proc.wait()
