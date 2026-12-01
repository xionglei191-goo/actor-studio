"""Mirror only completed synthetic teacher takes from an already allocated Colab instance."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import zipfile

from colab_cli.common import state
from colab_cli.contents import ContentsClient


REMOTE = "/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/wheel72"


def fetch(client, path, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp=dest.with_name(dest.name+".fetching")
    client.download(REMOTE+"/"+path,str(temp))
    temp.replace(dest)


def sync(session, work):
    client=ContentsClient(state.get_session(session))
    fetch(client,"progress.json",work/"current.json")
    progress=json.loads((work/"current.json").read_bytes())
    rows=json.loads((work/"panel.json").read_bytes())
    by_id={r["id"]:r for r in rows}
    try:
        entries=client.list_dir(REMOTE+"/trajectories")["content"]
    except FileNotFoundError:
        entries=[]
    ids={Path(e["name"]).stem for e in entries if e["name"].endswith(".json")}
    if not ids.issubset(by_id):
        raise ValueError("Unregistered trajectory appeared in the validation directory")
    for uid in sorted(ids):
        dest=work/"input/records"/uid
        if (dest/"verified.json").is_file():
            continue
        fetch(client,"teacher/"+uid+"/take.json",dest/"take.json")
        fetch(client,"teacher/"+uid+"/performance.mp4",dest/"movie.mp4")
        fetch(client,"trajectories/"+uid+".npz",dest/"track.npz")
        fetch(client,"trajectories/"+uid+".json",dest/"track.json")
        record=json.loads((dest/"take.json").read_bytes())
        track=json.loads((dest/"track.json").read_bytes())
        checksum=hashlib.sha256((dest/"movie.mp4").read_bytes()).hexdigest()
        if record["movie_sha256"]!=checksum or track["id"]!=uid or track["frames"]<1:
            raise ValueError("A synchronized teacher take failed content verification")
        (dest/"verified.json").write_text(json.dumps(dict(movie_sha256=checksum,frames=track["frames"])),encoding="utf8")
    batches=[]
    for position in range(0,len(rows),12):
        section=rows[position:position+12]
        number=position//12+1
        base=work/"batches"/f"batch-{number:02}"
        receipt=base.with_suffix(".json")
        if not receipt.is_file() and all((work/"input/records"/r["id"]/"verified.json").is_file() for r in section):
            base.parent.mkdir(exist_ok=True)
            temp=base.with_suffix(".part")
            with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED) as z:
                for r in section:
                    z.write(work/"input/records"/r["id"]/"movie.mp4",r["source_code"]+".mp4")
            archive=base.with_suffix(".zip")
            temp.replace(archive)
            temp.write_text(json.dumps(dict(batch=number,clips=12,bytes=archive.stat().st_size,
                                           sha256=hashlib.sha256(archive.read_bytes()).hexdigest())),encoding="utf8")
            temp.replace(receipt)
        if receipt.is_file():
            batches.append(number)
    count=sum((work/"input/records"/r["id"]/"verified.json").is_file() for r in rows)
    check=dict(checked_utc=datetime.now(timezone.utc).isoformat(),stage=progress["stage"],cloud=progress["completed"],
               verified=count,ready_batches=batches,terminal=progress.get("terminal",False))
    with (work/"mirror-health.jsonl").open("a",encoding="utf8") as log:
        log.write(json.dumps(check,ensure_ascii=False)+"\n")
    print(json.dumps(check,ensure_ascii=False),flush=True)
    if count==72 and check["terminal"]:
        fetch(client,"teacher-ready.json",work/"teacher-ready.json")
        fetch(client,"teacher-review.zip",work/"teacher-review.zip")
        expected=json.loads((work/"teacher-ready.json").read_bytes())["sha256"]
        if hashlib.sha256((work/"teacher-review.zip").read_bytes()).hexdigest()!=expected:
            raise IOError("Final archive did not match its Drive receipt")
    return check["terminal"] and (progress["completed"]<72 or count==72)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("work",type=Path)
    parser.add_argument("--watch",action="store_true")
    cmd=parser.parse_args()
    while True:
        try:
            if sync(cmd.session,cmd.work) or not cmd.watch:
                break
        except (OSError, TimeoutError) as error:
            print("Transfer not ready:",type(error).__name__,flush=True)
            if not cmd.watch:
                raise
        time.sleep(40)
