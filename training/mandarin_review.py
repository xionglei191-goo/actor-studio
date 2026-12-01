"""Build a Mandarin holdout from distinct real duplex recordings released by Magic Data."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import requests
import soundfile as sf

from runtime.rig import ROOT

REPO = "MagicDataTech/multi-stream-spontaneous-conversation-training-datasets_chinese"
REV = "156a68949f65c084ea04710825d21dbdb4ae6519"
CACHE = ROOT/".cache/reaction-mandarin"
DEST = ROOT/"assets/reactions/recordings"


def fetch(filename, entry):
    path = CACHE/filename
    digest = (entry.get("lfs") or {}).get("sha256")
    def verified(p):
        return p.is_file() and p.stat().st_size == entry["size"] and (not digest or
               hashlib.sha256(p.read_bytes()).hexdigest() == digest)
    if verified(path):
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".part")
    for attempt in range(5):
        try:
            with requests.get(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{filename}",
                              params={"download":1,"retry":attempt},stream=True,timeout=(15,70)) as response:
                response.raise_for_status()
                with tmp.open("wb") as fout:
                    for block in response.iter_content(1<<20):
                        fout.write(block)
            if not verified(tmp):
                raise IOError("Source checksum mismatch")
            tmp.replace(path)
            return path
        except (requests.RequestException,OSError):
            if attempt==4:
                raise
            time.sleep(attempt+1)


def turns(path, speaker=None):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("gb18030")
    pattern = r"^\[([\d.]+),\s*([\d.]+)\]\s+(\S+)\s+\S+\s+(.+)$"
    result = []
    for line in text.splitlines():
        m = re.match(pattern, line.strip())
        if not m:
            continue
        if speaker is not None and (m[3] != speaker or
                not re.sub(r"\[[^\]]+\]", "", m[4]).strip(" ，。！？、,.!?")):
            continue
        result.append((float(m[1]), float(m[2]), m[4].strip()))
    return result


def interval(dialogue, duration, kind):
    # Independent of model predictions. Vary which observed interaction is sampled.
    candidates = []
    for start in np.arange(1,max(2,min(duration-13,240)),1.0):
        clock = start + np.arange(120)/10
        masks = [np.any([(clock>=s)&(clock<e) for s,e,_ in side],axis=0)
                 if side else np.zeros(120,bool) for side in dialogue]
        a,b = masks
        turns_count = sum(start+0.5<s<start+10.5 for side in dialogue for s,_,_ in side)
        counts = np.mean([a & ~b,b & ~a,a & b,~a & ~b],axis=1)
        target = ((.52,.25,.05,.18),(.28,.45,.12,.15),(.35,.28,.22,.15),(.32,.24,.04,.40))[kind]
        score = -sum(abs(counts-np.asarray(target))) + .025*min(6,turns_count)
        candidates.append((score,-start))
    return int(-max(candidates)[1])


def main():
    resp = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}",params={"blobs":"true"},timeout=30)
    resp.raise_for_status()
    files = {s["rfilename"]:s for s in resp.json()["siblings"]}
    series = defaultdict(lambda: defaultdict(list))
    for name in sorted(files):
        if name.startswith("WAV/"):
            take,actor = Path(name).stem.rsplit("_",1)
            series[take.split("_")[0]][take].append(actor)
    groups = [sorted(s.items()) for s in series.values()]
    selected = [(k,actors) for i in range(max(map(len,groups))) for g in groups if i<len(g)
                for k,actors in [g[i]] if len(actors)==2][:24]
    if len(selected)!=24:
        raise ValueError("Need 24 distinct paired recordings")
    needed = [f"{group}/{k}_{actor}.{ext}" for k,actors in selected for actor in actors
              for group,ext in (("WAV","wav"),("TXT","txt"))]
    with ThreadPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(lambda f:fetch(f,files[f]),needed),1):
            if i%16==0:
                print("Mandarin source files",i,"/",len(needed),flush=True)
    DEST.mkdir(parents=True,exist_ok=True)
    rows = []
    for i,(key,actors) in enumerate(selected):
        if i%2:
            actors = list(reversed(actors))
        ids = [key+"_"+a for a in actors]
        texts = [turns(CACHE/"TXT"/(v+".txt")) for v in ids]
        sources = [CACHE/"WAV"/(v+".wav") for v in ids]
        if not all(texts):
            raise ValueError(f"Missing turn timing for {key}")
        start = interval(texts,min(sf.info(p).duration for p in sources),i%4)
        ident = "zh-"+str(i+1).zfill(2)
        snippets = []
        for role,path in zip(("partner","own"),sources):
            with sf.SoundFile(path) as original:
                if original.channels!=1:
                    raise ValueError(f"Non-mono source {path}")
                original.seek(start*original.samplerate)
                chunk = original.read(12*original.samplerate,dtype="int16")
                output = DEST/(ident+"-"+role+".wav")
                sf.write(output,chunk,original.samplerate,subtype="PCM_16")
            snippets.append({"role":role,"source_file":path.name,"source_sha256":files["WAV/"+path.name]["lfs"]["sha256"],
                             "file":output.name,"clip_sha256":hashlib.sha256(output.read_bytes()).hexdigest()})
        rows.append(dict(id=ident,label=f"普通话对话 {i+1:02d}",source_id=key,actors=actors,
                         start_s=start,duration_s=12,tracks=snippets))
    manifest = dict(source=REPO,revision=REV,usage="Internal academic research; see publisher terms",records=rows)
    (DEST/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
    print("Verified",len(rows),"distinct Mandarin conversations",flush=True)


if __name__=="__main__":
    main()
