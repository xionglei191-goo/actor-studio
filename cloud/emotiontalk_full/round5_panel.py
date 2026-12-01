"""Reserve disjoint AISHELL speakers for driver calibration and the fifth-round visual holdout."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import wave

import requests

import round2_voices as previous


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def select(root):
    prior = [root.parent / "round2/animated/voices/voices.json", root.parent / "round4/external/voices/voices.json"]
    old = [v for p in prior for v in json.loads(p.read_bytes())["voices"]]
    reserved = root / "calibration/voices"
    panel_sha = "a2e4a46501fa7cf832eec4c11499220447b3b2cfec057521c541a6f5cf1c0da0"
    if sha((reserved / "voices.json").read_bytes()) != panel_sha:
        raise IOError("Unrecognized reserved test speaker release")
    panel = json.loads((reserved / "voices.json").read_bytes())["voices"]
    if len(panel) != 12 or len(set(v["speaker"] for v in panel)) != 6:
        raise ValueError("Wrong test panel")
    dest = root / "external/voices"
    dest.mkdir(parents=True, exist_ok=True)
    for name, sig in [("voices.json", panel_sha)] + [(r["file"], r["sha256"]) for r in panel]:
        if sha((reserved / name).read_bytes()) != sig:
            raise IOError("Test recording changed")
        if not (dest / name).is_file():
            shutil.copyfile(reserved / name, dest / name)
        if sha((dest / name).read_bytes()) != sig:
            raise IOError("Conflicting fifth-round panel")
    for key in ("speaker", "source_id", "text", "sha256"):
        if {r[key] for r in panel} & {r[key] for r in old}:
            raise ValueError("Test set overlap in " + key)
    calibration = root / "driver-calibration/voices"
    calibration.mkdir(parents=True, exist_ok=True)
    outcome = calibration / "voices.json"
    if not outcome.is_file():
        manifest = previous.PROJECT / "evidence/emotiontalk-v10-20261129/emotiontalk-full-manifest.csv"
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            excluded = {r["script_sha256"] for r in csv.DictReader(f)}
        excluded.update(sha(previous.norm(r["text"]).encode()) for r in panel + old)
        url = previous.TEST_TREE.removesuffix("/test") + "/dev"
        audio_root = previous.WAV_ROOT.removesuffix("/test") + "/dev"
        session = requests.Session()
        listing = json.loads(previous.get(session, url))
        transcripts = previous.get(session, previous.TRANSCRIPTS)
        unavailable = {r["speaker"] for r in old + panel}
        eligible = {Path(r["path"]).name for r in listing if r["type"] == "directory"} - unavailable
        speakers = sorted(eligible, key=lambda s: sha(("round5-calibration/" + s).encode()))[:6]
        if len(speakers) != 6 or any(not re.fullmatch("S[0-9]{4}", s) for s in speakers):
            raise ValueError("Six distinct calibration speakers are required")
        rows = []
        for i, speaker in enumerate(speakers):
            pool = [line.split() for line in transcripts.decode("utf-8-sig").splitlines() if line.startswith("BAC009" + speaker)]
            for parts in sorted(pool, key=lambda p: sha(("round5-utterance/" + p[0]).encode())):
                uid, text = parts[0], "".join(parts[1:])
                text_sha = sha(previous.norm(text).encode())
                if not 10 <= len(text) <= 16 or text_sha in excluded:
                    continue
                link = f"{audio_root}/{speaker}/{uid}.wav"
                try:
                    raw = previous.get(session, link)
                except requests.HTTPError as error:
                    if error.response.status_code == 404:
                        continue
                    raise
                with wave.open(io.BytesIO(raw)) as wf:
                    assert (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) == (16000, 1, 2)
                    duration = wf.getnframes() / 16000
                if not 2.2 <= duration <= 5.2:
                    continue
                filename = uid + ".wav"
                (calibration / filename).write_bytes(raw)
                rows.append(dict(source_id=uid, speaker=speaker, text=text, file=filename, seconds=duration,
                                 sha256=sha(raw), url=link, role="fit" if i < 4 else "check"))
                excluded.add(text_sha)
                break
            else:
                raise ValueError("No eligible voiced recording for " + speaker)
        write(outcome, dict(corpus="AISHELL-1 dev", source="https://www.openslr.org/33/", license="Apache-2.0",
                            transcript_sha256=sha(transcripts), panel_sha256=panel_sha, voices=rows))
    calibration_rows = json.loads(outcome.read_bytes())["voices"]
    for key in ("speaker", "source_id", "text", "sha256"):
        assert not ({v[key] for v in calibration_rows} & {v[key] for v in old + panel})
    assert len({v["speaker"] for v in calibration_rows}) == 6
    assert all(sha((calibration / v["file"]).read_bytes()) == v["sha256"] for v in calibration_rows)
    write(root / "voice-releases.json", dict(panel=panel_sha, calibration=sha(outcome.read_bytes()),
          prior_releases=[sha(p.read_bytes()) for p in prior], panel_speakers=6, calibration_speakers=6))
    print("Six new test speakers, four fitting speakers and two independent driver-check speakers verified", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    select(args.parse_args().root.resolve())
