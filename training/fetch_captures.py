"""Fetch paired files from the authors' BEAT releases, using their immutable revisions."""
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import requests

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/".cache"/"captures"
HUB="https://huggingface.co"
BEAT="604f5eca9d8dc2e1b8c3ed21045f9e24a7b6d3ff"
BEAT2="8689ecb43513ba31964fd60e0ca69be02d3b0872"


def collect(repo, revision):
    response=requests.get(f"{HUB}/api/datasets/haiyangliu0/{repo}/revision/{revision}",params={"blobs":"true"},timeout=90)
    response.raise_for_status()
    return {row["rfilename"]:row for row in response.json()["siblings"]}


def fetch(item):
    repo, revision, remote, local, meta=item
    path=CACHE/local
    path.parent.mkdir(exist_ok=True,parents=True)
    digest=meta.get("lfs",{}).get("sha256")
    def valid(p):
        if not p.is_file() or p.stat().st_size!=meta["size"]:return False
        data=p.read_bytes()
        return (hashlib.sha256(data).hexdigest()==digest if digest else
                hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==meta["blobId"])
    if valid(path):return
    url=f"{HUB}/datasets/haiyangliu0/{repo}/resolve/{revision}/{remote}"
    tmp=path.with_suffix(path.suffix+".part")
    for attempt in range(4):
        try:
            with requests.get(url,stream=True,timeout=(15,90)) as r:
                r.raise_for_status()
                with tmp.open("wb") as file:
                    for chunk in r.iter_content(1024*1024):file.write(chunk)
            if not valid(tmp):raise ValueError(f"Content mismatch for {remote}")
            tmp.replace(path)
            return
        except (ValueError,requests.RequestException):
            if attempt==3:raise
            time.sleep(2**attempt)


def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    old=collect("BEAT",BEAT); new=collect("BEAT2",BEAT2)
    rows=[]; jobs=[]; buckets={}
    for f in sorted(new):
        name=PurePosixPath(f)
        if name.parent.name!="smplxflame_30" or name.suffix!=".npz":continue
        group=name.parts[0]; stem=name.stem; parts=stem.split("_")
        if len(parts)<5:continue
        speaker=parts[0]
        def find(sub,ext):return f"{group}/{sub}/{stem}{ext}"
        paths={"pose":f,"wav":find("wave16k",".wav")}
        if any(v not in new for v in paths.values()):continue
        zh="chinese" in group
        if zh:
            paths["text"]=find("text",".txt")
            if paths["text"] not in new:continue
        alignment=find("textgrid",".TextGrid")
        if alignment in new:paths["alignment"]=alignment
        face=f"beat_english_v0.2.1/beat_english_v0.2.1/{speaker}/{stem}.json"
        if not zh and face not in old:continue
        buckets.setdefault((zh,speaker),[]).append((stem,paths,None if zh else face))
    for (zh,speaker),options in sorted(buckets.items()):
        rng=random.Random(f"actor-v1-{zh}-{speaker}");rng.shuffle(options)
        # Cover all five Mandarin actors and different utterances from all English actors.
        count=16 if zh else 4
        for stem,paths,face in options[:count]:
            lang="zh" if zh else "en"
            row={"id":stem,"speaker":speaker,"language":lang}
            for kind,remote in paths.items():
                loc=f"{lang}/{stem}/{kind}{PurePosixPath(remote).suffix}"
                jobs.append(("BEAT2",BEAT2,remote,loc,new[remote]));row[kind]=loc
            if face:
                loc=f"{lang}/{stem}/face.json"
                jobs.append(("BEAT",BEAT,face,loc,old[face]));row["face"]=loc
            rows.append(row)
    if not any(r["language"]=="zh" for r in rows):raise RuntimeError("No complete Mandarin captures")
    # Only complete, hash-checked pairs enter the manifest.
    with ThreadPoolExecutor(max_workers=7) as workers:
        for i,_ in enumerate(workers.map(fetch,jobs)):
            if (i+1)%60==0:print(f"{i+1}/{len(jobs)} files",flush=True)
    report={"revisions":{"BEAT":BEAT,"BEAT2":BEAT2},"recordings":rows}
    tmp=CACHE/"manifest.json.part";tmp.write_text(json.dumps(report),encoding="utf8")
    tmp.replace(CACHE/"manifest.json")
    print(f"Verified {len(rows)} recordings",flush=True)


if __name__=="__main__":
    main()
