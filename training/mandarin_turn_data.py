"""Build recording-disjoint Mandarin turn supervision from expert-annotated SmoothConv social chats."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import re

import numpy as np
from scipy.signal import resample_poly
from math import gcd
import soundfile as sf

from runtime.rig import ROOT
from training.natural_listener_data import digest, remote
from training.train_reactions import write_json


REPO = "qualialabsAI/SmoothConv"
REV = "cd74b4fca285a66d6ac8c16228d0953ff1e0cda2"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
CACHE = ROOT / ".cache/listener-mandarin-turns"
COUNTS = (("train", 48), ("dev", 12), ("test", 12))
LABELS = ("complete", "incomplete", "backchannel", "wait")


def verified(entry):
    name = entry["rfilename"]
    cached = CACHE/"annotations"/entry["blobId"]
    raw = cached.read_bytes() if name.endswith(".json") and cached.is_file() else remote(BASE+name)
    sha = (entry.get("lfs") or {}).get("sha256")
    actual = digest(raw) if sha else hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if len(raw) != entry["size"] or actual != (sha or entry["blobId"]):
        raise ValueError("Publisher checksum mismatch: "+entry["rfilename"])
    if name.endswith(".json") and not cached.exists():
        cached.parent.mkdir(exist_ok=True)
        cached.write_bytes(raw)
    return raw


def inspect_file(entry):
    data = verified(entry)
    labels, speakers = [], [set(), set()]
    for item in json.loads(data)["instances"]:
        attr = item.get("attributes") or {}
        turn = attr.get("turn")
        if turn not in LABELS:
            if item.get("text","").strip() and not attr:
                return None
            continue
        role, speaker = item["channelIndex"], attr.get("speaker")
        if role not in (0,1) or speaker in ("unknown", None) or attr.get("age") != "adult":
            return None
        speakers[role].add(speaker)
        labels.append([int(role), float(item["start"]), float(item["end"]), LABELS.index(turn)])
    if not labels or any(len(people) != 1 for people in speakers):
        return None
    name = entry["rfilename"]
    return dict(annotation=name, label_hash=digest(data), parent=Path(name).stem.split("_seg")[0],
                spans=sorted(labels, key=lambda v:v[1]))


def fetch():
    CACHE.mkdir(exist_ok=True,parents=True)
    files = {v["rfilename"]:v for v in json.loads(remote(
        f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"))["siblings"]}
    parent_files = {}
    for name in sorted(files):
        if re.match(r"none_edu_\w+_2ch/.*\.json$", name) and name[:-5]+".wav" in files:
            parent_files.setdefault(Path(name).stem.split("_seg")[0], []).append(name)
    rng = random.Random("adult social chat v1")
    ids = sorted(parent_files)
    rng.shuffle(ids)
    chosen = [rng.choice(parent_files[group]) for group in ids]
    records = []
    need = sum(n for _,n in COUNTS)
    with ThreadPoolExecutor(8) as pool:
        for start in range(0,len(chosen),24):
            records.extend(r for r in pool.map(inspect_file,[files[n] for n in chosen[start:start+24]]) if r)
            if len(records) >= need:
                break
    if len(records)<need:
        raise ValueError("Insufficient independent adult two-person recordings")
    records = records[:need]
    parts = [p for p,n in COUNTS for _ in range(n)]
    def process(pair):
        i, r = pair
        wav_name = r["annotation"].removesuffix(".json")+".wav"
        out = CACHE/(r["parent"]+".npz")
        raw = verified(files[wav_name])
        audio, fs = sf.read(io.BytesIO(raw), always_2d=True, dtype="float32")
        if audio.shape[1] != 2:
            raise ValueError("Expected one channel per participant")
        d = gcd(16000, fs)
        audio = resample_poly(audio, 16000//d, fs//d, axis=0).T
        duration = audio.shape[1]/16000
        if any(not 0 <= a < b <= duration+.20 for _,a,b,_ in r["spans"]):
            raise ValueError("Turn outside recording")
        with out.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, audio=audio, spans=np.asarray(r["spans"],dtype="d"))
        out.with_suffix(".part").replace(out)
        return dict(parent=r["parent"], part=parts[i], wav=wav_name, seconds=duration,
                    annotation=r["annotation"], annotation_sha256=r["label_hash"],
                    wav_sha256=digest(raw), sha256=digest(out.read_bytes()))
    with ThreadPoolExecutor(7) as pool:
        results=[]
        for r in pool.map(process,enumerate(records)):
            results.append(r)
            print(r["part"],r["parent"],round(r["seconds"],1),flush=True)
    write_json(CACHE/"manifest.json",dict(repo=REPO,revision=REV,labels=LABELS,
               split_unit="parent conversation; cross-recording personal identities unavailable",records=results))


if __name__ == "__main__":
    fetch()
