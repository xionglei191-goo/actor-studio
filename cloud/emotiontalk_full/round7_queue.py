"""Run the remaining private camera jobs once the diagnostic selection is locked off-machine."""
import msvcrt
from pathlib import Path
import subprocess
import sys
import time

from round7_results import ROOT,checksum,read


def start(script,args,log):
    with (ROOT/log).open("a",encoding="utf8") as out:
        return subprocess.Popen([sys.executable,"-u",str(Path(__file__).with_name(script)),*args],stdout=out,stderr=subprocess.STDOUT)


def verified_selection():
    local=ROOT/"selection.json"
    if not (ROOT/"diagnosis/capture-receipt.json").is_file() or not local.is_file():
        return False
    remote=read(ROOT/"handover/publication.json").get("v10-round7-selection.json",{})
    return checksum(local)==remote.get("sha256Checksum") and len(list((ROOT/"confirmation/organizer/inputs").glob("*/C.sha256")))==16


def main():
    with (ROOT/"queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        while not verified_selection():
            time.sleep(5)
        prep=None
        if not (ROOT/"phonetics/render.json").is_file():
            prep=start("round7_phone.py",["prepare"],"phone-preparation.log")
        if not (ROOT/"confirmation/capture-receipt.json").is_file():
            print("Starting native holdout camera",flush=True)
            render=start("round7_replay.py",["confirmation"],"confirmation-run.log")
            if render.wait()!=0:
                raise RuntimeError("Holdout camera exited unsuccessfully. See confirmation-run.log")
        if prep is not None and prep.wait()!=0:
            raise RuntimeError("Phonetic replay preparation failed. See phone-preparation.log")
        if not (ROOT/"phonetics/gate.json").is_file():
            time.sleep(9)
            print("Starting annotated speech camera",flush=True)
            if start("round7_phone.py",["camera"],"phone-camera.log").wait()!=0:
                raise RuntimeError("Phonetic camera exited unsuccessfully. See phone-camera.log")
        print("Both private cameras completed",flush=True)


if __name__=="__main__":
    main()

