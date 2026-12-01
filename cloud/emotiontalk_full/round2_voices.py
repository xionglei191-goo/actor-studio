"""Select twelve recorded Mandarin test utterances for paired V10 animation review."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import time
import unicodedata
import wave

import requests


PROJECT = Path(__file__).resolve().parents[2]
TRANSCRIPTS = "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/transcript/aishell_transcript_v0.8.txt"
WAV_ROOT = "https://huggingface.co/datasets/shenyunhang/AISHELL-1/resolve/2724409d538167445e43ebf846990319f12a1cbf/data_aishell/wav/test"
TEST_TREE = "https://huggingface.co/api/datasets/shenyunhang/AISHELL-1/tree/2724409d538167445e43ebf846990319f12a1cbf/data_aishell/wav/test"
SPEAKERS = ("S0764", "S0767", "S0770", "S0903", "S0907", "S0916")


def get(session, url):
    for retry in range(4):
        try:
            response = session.get(url, timeout=(15, 45))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if retry == 3:
                raise
            time.sleep(2 ** retry)


def norm(text):
    return re.sub(r"[^\u3400-\u9fff\w]", "", unicodedata.normalize("NFKC", text)).lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--exclude-voices", type=Path, help="Select a fresh holdout with no prior speakers or scripts")
    args = ap.parse_args()
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = PROJECT / "evidence/emotiontalk-v10-20261129/emotiontalk-full-manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        scripts = {r["script_sha256"] for r in csv.DictReader(handle)}
    session = requests.Session()
    transcript = get(session, TRANSCRIPTS)
    speakers = SPEAKERS
    excluded_text = set()
    if args.exclude_voices:
        previous = json.loads(args.exclude_voices.read_bytes())["voices"]
        excluded = {v["speaker"] for v in previous}
        excluded_text = {norm(v["text"]) for v in previous}
        tree = json.loads(get(session, TEST_TREE))
        available = {Path(d["path"]).name for d in tree if d["type"] == "directory"}
        pool = sorted(available - excluded, key=lambda s: hashlib.sha256(("v10-round3-holdout/" + s).encode()).digest())
        if len(pool) < 6 or any(not re.fullmatch("S[0-9]{4}", s) for s in pool):
            raise ValueError("Unexpected pinned AISHELL-1 test speaker list")
        speakers = pool[:6]
    candidates = {speaker: [] for speaker in speakers}
    for line in transcript.decode("utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        ident, text = parts[0], "".join(parts[1:])
        speaker = ident[6:11]
        if speaker not in candidates or not 10 <= len(text) <= 16:
            continue
        if hashlib.sha256(norm(text).encode()).hexdigest() in scripts:
            continue
        candidates[speaker].append((ident, text))
    rows, scripts_chosen = [], set(excluded_text)
    for speaker, utterances in candidates.items():
        utterances.sort(key=lambda row: hashlib.sha256(("v10-external-8173/" + row[0]).encode()).digest())
        used = 0
        for ident, text in utterances:
            if norm(text) in scripts_chosen:
                continue
            url = f"{WAV_ROOT}/{speaker}/{ident}.wav"
            try:
                raw = get(session, url)
            except requests.HTTPError as exc:
                if exc.response.status_code == 404:
                    continue
                raise
            with wave.open(io.BytesIO(raw)) as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                    raise ValueError("Unexpected recording format: " + ident)
                seconds = wav.getnframes() / wav.getframerate()
            if not 2.2 <= seconds <= 5.2:
                continue
            filename = ident + ".wav"
            (root / filename).write_bytes(raw)
            rows.append(dict(source_id=ident, speaker=speaker, text=text, file=filename, seconds=seconds,
                             url=url, sha256=hashlib.sha256(raw).hexdigest()))
            scripts_chosen.add(norm(text))
            used += 1
            if used == 2:
                break
        if used != 2:
            raise ValueError("Two eligible recordings unavailable for " + speaker)
        print(speaker, "2 recordings verified", flush=True)
    published = dict(corpus="AISHELL-1, test", source="https://www.openslr.org/33/", license="Apache-2.0",
                     transcript_url=TRANSCRIPTS, transcript_sha256=hashlib.sha256(transcript).hexdigest(),
                     manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), voices=rows)
    if args.exclude_voices:
        published.update(excluded_release_sha256=hashlib.sha256(args.exclude_voices.read_bytes()).hexdigest(),
                         speaker_pool_url=TEST_TREE, speaker_selection_seed="v10-round3-holdout")
    dest = root / "voices.json"
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(published, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(dest)


if __name__ == "__main__":
    main()
