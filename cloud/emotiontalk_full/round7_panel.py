"""Select eight new voices for confirmation and six older recordings for diagnosis."""

import csv
import io
import json
from pathlib import Path
import sys
import wave

import requests

import round2_voices as corpus
from round6_panel import digest


def save(path, doc):
    content = json.dumps(doc, ensure_ascii=False, indent=2).encode()
    if path.is_file() and path.read_bytes() != content:
        raise ValueError("Panel already locked differently")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_bytes(content)
    temp.replace(path)


def main(root):
    old = root.parent / "round6"
    prev = json.loads((old/"excluded-voices.json").read_bytes())["voices"]
    r6 = json.loads((old/"external/voices/voices.json").read_bytes())["voices"]
    prior = prev + r6
    used = {v["speaker"] for v in prior}
    prior_ids = {v["source_id"] for v in prior}
    older = sorted({v["speaker"] for v in r6})
    chosen = [min((v for v in r6 if v["speaker"]==speaker), key=lambda v: digest(("r7-diagnosis/"+v["source_id"]).encode()))
              for speaker in older]
    assert len(chosen)==6
    save(root/"diagnosis/voices.json",dict(voices=chosen, panel="round6", purpose="diagnosis and hybrid selection only"))
    with (corpus.PROJECT/"evidence/emotiontalk-v10-20261129/emotiontalk-full-manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        texts = {r["script_sha256"] for r in csv.DictReader(f)}
    texts.update(digest(corpus.norm(v["text"]).encode()) for v in prior)
    folder = root/"confirmation/voices"
    folder.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        tree = json.loads(corpus.get(session,corpus.TEST_TREE.removesuffix("/test")+"/dev"))
        speakers = sorted({Path(v["path"]).name for v in tree if v["type"]=="directory"}-used,
                          key=lambda s:digest(("r7-confirm-speaker/"+s).encode()))[:8]
        if len(speakers)!=8:
            raise ValueError("Eight new speakers required")
        transcript=corpus.get(session,corpus.TRANSCRIPTS)
        lines=[x.split() for x in transcript.decode("utf-8-sig").splitlines()]
        rows=[]
        for speaker in speakers:
            candidates=sorted((x for x in lines if len(x)>1 and x[0].startswith("BAC009"+speaker)),
                              key=lambda x:digest(("r7-confirm-utterance/"+x[0]).encode()))
            added=0
            for fields in candidates:
                uid,text=fields[0],"".join(fields[1:])
                text_hash=digest(corpus.norm(text).encode())
                if not 10<=len(text)<=16 or text_hash in texts or uid in prior_ids:
                    continue
                dest=folder/(uid+".wav")
                url=corpus.WAV_ROOT.removesuffix("/test")+f"/dev/{speaker}/{dest.name}"
                try:
                    data=corpus.get(session,url)
                except requests.HTTPError as exc:
                    if exc.response.status_code==404:
                        continue
                    raise
                with wave.open(io.BytesIO(data)) as w:
                    assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2)
                    seconds=w.getnframes()/16000
                if not 2.2<=seconds<=5.2:
                    continue
                if dest.exists() and dest.read_bytes()!=data:
                    raise ValueError("Different recording")
                dest.write_bytes(data)
                rows.append(dict(source_id=uid,speaker=speaker,text=text,file=dest.name,seconds=seconds,url=url,sha256=digest(data)))
                texts.add(text_hash)
                added+=1
                if added==2:
                    break
            if added!=2:
                raise ValueError("Incomplete speaker "+speaker)
            print(speaker,"two recorded voices reserved",flush=True)
    assert len(rows)==len({r["sha256"] for r in rows})==16 and not ({r["sha256"] for r in rows}&{r["sha256"] for r in prior})
    save(folder/"voices.json",dict(corpus="AISHELL-1 dev",source="https://www.openslr.org/33/",
        license="Apache-2.0",prior_speakers=len(used),prior_recordings=len(prior_ids),transcript_sha256=digest(transcript),
        voices=rows))
    print("Confirmed panel",digest((folder/"voices.json").read_bytes()),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
