"""Seal each anonymous ballot and open the key only when both copies have been written."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path

from h3.affect_replay import IMPORT, WORK, read, roster, write


LABELS = ("中性", "喜悦", "愤怒", "悲伤", "惊讶", "恐惧", "厌恶", "看不出")
ZH = {"neutral":"中性", "fear":"恐惧", "sadness":"悲伤"}
PHASES = ("source","ue")


def seal(phase, source):
    raw = source.read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    codes = {p.stem for p in (WORK/"blind"/phase).glob("*.mp4")}
    if len(codes) != 24 or len(rows) != 24 or {r["code"] for r in rows} != codes:
        raise ValueError("A complete ballot covering all 24 anonymous IDs is required")
    for r in rows:
        if r["label"] not in LABELS or not r["observation"].strip() or r.get("technical_issue","") not in ("","cut","multiple","occluded","subtitles"):
            raise ValueError("Invalid or unsupported vote")
    folder=WORK/"sealed"
    folder.mkdir(exist_ok=True)
    path=folder/(phase+".csv")
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError("This ballot has been sealed")
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    print(phase,len(rows),hashlib.sha256(raw).hexdigest())


def score():
    ballots={}
    hashes={}
    for phase in PHASES:
        raw=(WORK/"sealed"/(phase+".csv")).read_bytes()
        votes=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        ballots[phase]={r["code"]:r for r in votes}
        hashes[phase]=hashlib.sha256(raw).hexdigest()
        if len(votes)!=24 or len(ballots[phase])!=24:
            raise ValueError("Incomplete sealed ballot")
    panel=roster()
    # Record an optional blind transcription only after both visual ballots, and before opening the key.
    transcripts = {}
    audio_ballot = WORK/"sealed"/"asr.json"
    if audio_ballot.is_file():
        from h3.label import characters, distance
        candidates = [r for r in panel if read(IMPORT/"records"/r["id"]/"track.json")["cer"]>.25]
        for index, r in enumerate(candidates,1):
            entry=read(audio_ballot).get(f"Q{index:02}")
            if entry and entry.get("transcription"):
                quality=read(IMPORT/"records"/r["id"]/"track.json")
                spoken=characters(entry["transcription"])
                expected=characters(quality["intended"])
                transcripts[r["id"]]=dict(original=quality["transcript"],original_cer=quality["cer"],
                                           heard=entry["transcription"],review_cer=distance(expected,spoken)/max(1,len(expected)))
    result={}
    gate=True
    for phase in PHASES:
        confusion=defaultdict(Counter)
        valid_confusion=defaultdict(Counter)
        actor_hits=Counter()
        for r in panel:
            src=IMPORT/"records"/r["id"]
            quality=read(src/"track.json")
            vote=ballots[phase][r[phase+"_code"]]
            teacher_vote=ballots["source"][r["source_code"]]
            checked_cer=transcripts.get(r["id"],{}).get("review_cer",quality["cer"])
            keep=(checked_cer<=.25 and quality["face_coverage"]>=.90 and quality["multiple_face_frames"]==0
                  and not teacher_vote.get("technical_issue") and not vote.get("technical_issue"))
            label=vote["label"]
            actual=ZH[r["emotion"]]
            confusion[actual][label]+=1
            if keep:
                valid_confusion[actual][label]+=1
                actor_hits[r["actor"],actual]+=int(actual==label)
        stats={}
        for actual in ZH.values():
            eligible=sum(valid_confusion[actual].values())
            # Technical failures retain their planned denominator and cannot count as correct.
            hits=valid_confusion[actual][actual]
            split=[actor_hits[person,actual] for person in (0,1)]
            group_ok=eligible>=6 and hits>=6 and (actual=="中性" or min(split)>=2)
            gate=gate and group_ok
            stats[actual]=dict(planned=8,eligible=eligible,qualified_hits=hits,per_actor=split,
                               raw_predictions=dict(confusion[actual]),eligible_predictions=dict(valid_confusion[actual]),passed=group_ok)
        result[phase]=stats
    report=dict(single_rater="Codex",rating_sha256=hashes,phases=result,expand=gate,
                transcript_reviews=list(transcripts.values()))
    write(WORK/"teacher-gate.json",report)
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("seal","score"))
    parser.add_argument("--phase",choices=PHASES)
    parser.add_argument("--ballot",type=Path)
    args=parser.parse_args()
    if args.action=="seal":
        seal(args.phase,args.ballot)
    else:
        score()
