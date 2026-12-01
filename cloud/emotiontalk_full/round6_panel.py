"""Reserve a fresh, pretraining-independent six-speaker AISHELL-1 panel."""

import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import wave

import requests

import round2_voices as corpus


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main(root):
    previous = json.loads((root / "excluded-voices.json").read_bytes())["voices"]
    folder = root / "external/voices"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = corpus.PROJECT / "evidence/emotiontalk-v10-20261129/emotiontalk-full-manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        used_text = {r["script_sha256"] for r in csv.DictReader(source)}
    used_text.update(digest(corpus.norm(r["text"]).encode()) for r in previous)
    used_speakers = {r["speaker"] for r in previous}
    with requests.Session() as session:
        dev_tree = corpus.TEST_TREE.removesuffix("/test") + "/dev"
        wave_root = corpus.WAV_ROOT.removesuffix("/test") + "/dev"
        tree = json.loads(corpus.get(session, dev_tree))
        speakers = {Path(row["path"]).name for row in tree if row["type"] == "directory"} - used_speakers
        speakers = sorted(speakers, key=lambda s: digest(("r6-speaker/" + s).encode()))[:6]
        if len(speakers) != 6 or any(not re.fullmatch(r"S[0-9]{4}", s) for s in speakers):
            raise ValueError("Insufficient fresh AISHELL dev speakers")
        transcript = corpus.get(session, corpus.TRANSCRIPTS)
        lines = [x.split() for x in transcript.decode("utf-8-sig").splitlines()]
        rows = []
        for speaker in speakers:
            pool = [x for x in lines if x and x[0][6:11] == speaker]
            count = 0
            for fields in sorted(pool, key=lambda x: digest(("r6-utterance/" + x[0]).encode())):
                uid, text = fields[0], "".join(fields[1:])
                signature = digest(corpus.norm(text).encode())
                if not 10 <= len(text) <= 16 or signature in used_text:
                    continue
                name = uid + ".wav"
                url = f"{wave_root}/{speaker}/{name}"
                try:
                    raw = corpus.get(session, url)
                except requests.HTTPError as exc:
                    if exc.response.status_code == 404:
                        continue
                    raise
                with wave.open(io.BytesIO(raw)) as audio:
                    if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                        raise ValueError("Unexpected format for " + uid)
                    duration = audio.getnframes() / audio.getframerate()
                if not 2.2 <= duration <= 5.2:
                    continue
                dest = folder / name
                if dest.exists() and dest.read_bytes() != raw:
                    raise ValueError("Reserved audio changed")
                dest.write_bytes(raw)
                rows.append(dict(source_id=uid, speaker=speaker, text=text, file=name, seconds=duration,
                                 url=url, sha256=digest(raw)))
                used_text.add(signature)
                count += 1
                if count == 2:
                    break
            if count != 2:
                raise ValueError("Insufficient recordings for " + speaker)
            print(speaker, "verified", flush=True)
    for key in ("source_id", "speaker", "sha256", "text"):
        if {r[key] for r in rows} & {r[key] for r in previous}:
            raise ValueError("Prior-panel overlap in " + key)
    doc = dict(corpus="AISHELL-1 dev, held out from EmotionTalk fitting and historical panels",
               source="https://www.openslr.org/33/", license="Apache-2.0", transcript_sha256=digest(transcript),
               exclusions_sha256=digest((root/"excluded-voices.json").read_bytes()), voices=rows)
    dest = folder/"voices.json"
    payload = json.dumps(doc, ensure_ascii=False, indent=2).encode()
    if dest.exists() and dest.read_bytes() != payload:
        raise ValueError("External panel was already locked differently")
    tmp = dest.with_suffix(".partial")
    tmp.write_bytes(payload)
    tmp.replace(dest)
    print("PANEL_SHA", digest(payload), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
