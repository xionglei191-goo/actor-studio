"""Fetch actor-disjoint excerpts of actual paired speech and facial movement from Seamless Interaction."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import random
import re
import struct
import time

import numpy as np
import requests
from scipy.signal import resample_poly

from runtime.rig import ROOT
from training.train_reactions import write_json


CACHE = ROOT / ".cache/listener-natural"
REV = "b61b0324461f05221659cc38a1130f854fdd2855"
INDEX = f"https://raw.githubusercontent.com/facebookresearch/seamless_interaction/{REV}/assets/filelist.csv"
BASE = "https://dl.fbaipublicfiles.com/seamless_interaction/naturalistic"
SPLITS = (("train", 24), ("dev", 8), ("test", 10))
OFFSET, SECONDS = 8, 60
# The publisher's left/right-independent FAUs in public movement_v4.
AU = (0, 1, 2, 3, 4, 5, 8, 11)
AU_NAMES = ("InnerBrowRaiser","OuterBrowRaiser","BrowLowerer","UpperLidRaiser","CheekRaiser",
            "LidTightener","LipCornerPuller","LipCornerDepressor")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def remote(url, byte_range=None):
    for attempt in range(4):
        try:
            headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
            params = {"range": f"{byte_range[0]}-{byte_range[1]}"} if byte_range else {}
            with requests.get(url, params=params, headers=headers, timeout=(12, 50), stream=True) as r:
                r.raise_for_status()
                if byte_range:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                    if r.status_code != 206 or not match or tuple(map(int, match.groups()[:2])) != byte_range:
                        raise ValueError("Source did not return the requested contiguous audio samples")
                raw = r.content
                if byte_range and len(raw) != byte_range[1]-byte_range[0]+1:
                    raise IOError("Incomplete range")
                return raw
        except (requests.RequestException, IOError) as error:
            if attempt == 3 or getattr(getattr(error, "response", None), "status_code", None) in (403, 404):
                raise
            time.sleep(1+attempt)


def pairs(index, splits=SPLITS, *, excluded=(), seed="listener floor v1 "):
    grouped = {}
    for row in csv.DictReader(io.StringIO(index.decode("utf8"))):
        if row["label"] == "naturalistic" and row["has_imitator_movement"] == "1":
            scene, actor = row["file_id"].rsplit("_", 1)
            grouped.setdefault((row["split"], scene), []).append(actor)
    selected = []
    used = {actor for r in excluded for actor in r["actors"]}
    sessions = {r["scene"].rsplit("_",1)[0] for r in excluded}
    for part, count in splits:
        options = sorted((scene, sorted(ids)) for (s,scene),ids in grouped.items() if len(set(ids)) == 2 and s == part)
        random.Random(seed+part).shuffle(options)
        added = 0
        for scene, ids in options:
            session = scene.rsplit("_", 1)[0]
            if used.intersection(ids) or session in sessions:
                continue
            selected.append(dict(part=part, scene=scene, actors=ids))
            used.update(ids)
            sessions.add(session)
            added += 1
            if added == count:
                break
        if added != count:
            raise ValueError("Not enough independent naturalistic dyads")
    return selected


def wav_info(header):
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError("Expected RIFF audio")
    i, fmt = 12, ()
    while i+8 <= len(header):
        tag, size = struct.unpack_from("<4sI", header, i)
        i += 8
        if tag == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", header, i)
        if tag == b"data" and fmt:
            code, channels, fs, _, align, bits = fmt
            dtype = {(3,32):"<f4", (1,16):"<i2"}.get((code,bits))
            if channels != 1 or fs != 48000 or not dtype or align != np.dtype(dtype).itemsize:
                raise ValueError(f"Unsupported microphone format {fmt}")
            return i, size//align, fs, np.dtype(dtype)
        i += size + size%2
    raise ValueError("WAV data block missing")


def fetch_pair(row):
    scene, part = row["scene"], row["part"]
    file = CACHE / (scene+".npz")
    info_path = CACHE / (scene+".json")
    if file.is_file() and info_path.is_file():
        old = json.loads(info_path.read_bytes())
        if old["actors"] == row["actors"] and old["sha256"] == digest(file.read_bytes()):
            return old
    waves, faus, masks, sources = [], [], [], []
    for actor in row["actors"]:
        fid = f"{scene}_{actor}"
        prefix = f"{BASE}/{part}"
        wav = f"{prefix}/audio/{fid}.wav"
        header = remote(wav, (0, 1023))
        data_start, samples, fs, dtype = wav_info(header)
        last = min(OFFSET+SECONDS, samples//fs)
        if last-OFFSET < 20:
            raise ValueError(f"Short recording {fid}")
        start = data_start + OFFSET*fs*dtype.itemsize
        stop = data_start + last*fs*dtype.itemsize - 1
        data = remote(wav, (start,stop))
        x = np.frombuffer(data, dtype=dtype).astype("f")
        if dtype.kind == "i":
            x /= 32768
        sources.append(dict(id=fid, wav=wav, wav_range=[start,stop], wav_sha256=digest(data)))
        waves.append(resample_poly(x,1,3).astype("f"))
        for feature, target in (("FAUValue", faus), ("is_valid", masks)):
            source_url = f"{prefix}/movement_v4/{feature}/{fid}.npy"
            raw = remote(source_url)
            values = np.load(io.BytesIO(raw), allow_pickle=False)[OFFSET*30:last*30]
            target.append(values[:,AU].astype("f") if feature=="FAUValue" else values.reshape(-1) > .5)
            sources[-1][feature] = dict(url=source_url, sha256=digest(raw))
    n = min(*[len(w)*30//16000 for w in waves], *map(len, faus), *map(len, masks))
    if n < 20*30:
        raise ValueError(f"Short paired capture {scene}")
    tmp = file.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, audio=np.stack([w[:n*16000//30] for w in waves]),
                            au=np.stack([v[:n] for v in faus]), valid=np.stack([v[:n] for v in masks]))
    tmp.replace(file)
    result = dict(**row, seconds=n/30, offset_s=OFFSET, sha256=digest(file.read_bytes()), sources=sources)
    write_json(info_path,result)
    return result


def fetch():
    CACHE.mkdir(exist_ok=True,parents=True)
    index = remote(INDEX)
    selection = pairs(index)
    with ThreadPoolExecutor(7) as pool:
        data = []
        for r in pool.map(fetch_pair, selection):
            data.append(r)
            print(r["part"],r["scene"],r["seconds"],flush=True)
    write_json(CACHE/"manifest.json", dict(repository_revision=REV, filelist_sha256=digest(index),
               source="Meta Seamless Interaction / naturalistic", rate=30, audio_rate=16000,
               selected_action_units=AU_NAMES, records=data))


if __name__ == "__main__":
    fetch()
