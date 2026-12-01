"""Seal single-rater votes, decode the registered experiment and apply the prespecified gates."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from round2_movie_review import LABELS, checksum, read

ROOT=Path("F:/colab/emotiontalk-full-20261129/round7")
DROP=ROOT/"handover"
REG=read(ROOT/"registration.json")
FOCAL=("anger","sadness")
RUBRIC=ROOT.parent/"round6/handover/v10-round6-silent-rubric.json"


def freeze(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError("Different locked output: "+str(path))
        return
    tmp=path.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.replace(path)


def put(path,obj):
    freeze(path,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False).encode())


def csv_data(rows):
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def remote_verified(path,remote):
    assert read(DROP/"publication.json")[remote]["sha256Checksum"]==checksum(path)


def seal_wave(phase,wave):
    root=ROOT/phase
    index=root/f"blind-waves/wave-{wave}/index.json"
    assert checksum(RUBRIC)==REG["rubric"]
    rubric=read(RUBRIC)
    entries=[]
    for i,group in enumerate(read(index)["groups"],1):
        rows=read(root/f"ballots/w{wave}-s{i:02d}.json")
        assert list(group)==[v["id"] for v in rows]
        assert all(v["label"] in rubric["labels"] and v["confidence"] in rubric["confidence"] and v["observation"].strip() for v in rows)
        entries.extend(rows)
    assert len(entries)==len({v["id"] for v in entries})==read(index)["clips"]
    doc=dict(wave=wave,clips=len(entries),rubric_sha256=checksum(RUBRIC),index_sha256=checksum(index),votes=entries)
    name=f"v10-round7-{phase}-wave-{wave}-votes.json"
    put(DROP/name,doc)
    print(name,len(entries),flush=True)


def seal(phase):
    root=ROOT/phase
    cap=read(root/"capture-receipt.json")
    assert checksum(RUBRIC)==REG["rubric"] and cap["driver"]==REG["driver"] and cap["panel"]==REG[phase+"_panel"]
    rubric=read(RUBRIC)
    rows=[]
    for wave in range(1,cap["wave_count"]+1):
        groups=read(root/f"blind-waves/wave-{wave}/index.json")["groups"]
        for i,group in enumerate(groups,1):
            votes=read(root/f"ballots/w{wave}-s{i:02d}.json")
            assert [r["id"] for r in votes]==group
            assert all(r["label"] in rubric["labels"] and r["confidence"] in rubric["confidence"] and r["observation"] for r in votes)
            rows+=votes
    assert len({r["id"] for r in rows})==len(rows)==cap["clips"]
    path=DROP/f"v10-round7-{phase}-votes.csv"
    freeze(path,csv_data(rows))
    put(root/"ballots/lock.json",dict(sha256=checksum(path),rubric=checksum(RUBRIC),count=len(rows),capture=checksum(root/"capture-receipt.json")))
    print("Sealed",len(rows),"votes",checksum(path),flush=True)


def decoded(phase):
    spec=ROOT/phase
    locked=read(spec/"ballots/lock.json")
    ballot=DROP/f"v10-round7-{phase}-votes.csv"
    remote_verified(ballot,ballot.name)
    assert checksum(ballot)==locked["sha256"] and checksum(RUBRIC)==locked["rubric"]
    with ballot.open(encoding="utf-8-sig",newline="") as stream:
        votes={r["id"]:r for r in csv.DictReader(stream)}
    key=read(spec/"organizer/key.json")
    assert set(votes)=={r["anonymous"] for r in key} and len(key)==locked["count"]
    panel=read(spec/("voices.json" if phase=="diagnosis" else "voices/voices.json"))["voices"]
    rows={}
    for r in key:
        vote=votes[r["anonymous"]]
        k=(r["voice"],r["mode"],r["emotion"])
        assert k not in rows
        rows[k]=dict(id=vote["id"],prediction=vote["label"],hit=int(vote["label"]==LABELS[r["emotion"]]))
    return spec,panel,rows


def counts(panel,rows,m,e):
    subset=[rows[v["source_id"],m,e] for v in panel]
    return dict(hits=sum(r["hit"] for r in subset),n=len(subset),predictions=dict(Counter(r["prediction"] for r in subset)))


def diagnose():
    spec,panel,rows=decoded("diagnosis")
    assert len(panel)==len({v["speaker"] for v in panel})==6
    tally={m:{e:counts(panel,rows,m,e) for e in FOCAL} for m in ("PP","PC","CP","CC","RR")}
    for m in ("PP","CP","RR"):
        tally[m]["neutral"]=counts(panel,rows,m,"neutral")
    effects={}
    for e in FOCAL:
        hits={m:tally[m][e]["hits"] for m in tally}
        effects[e]={"CP-PP":hits["CP"]-hits["PP"],"CC-PC":hits["CC"]-hits["PC"],
                    "PC-PP":hits["PC"]-hits["PP"],"CC-CP":hits["CC"]-hits["CP"],
                    "interaction":hits["CC"]-hits["PC"]-hits["CP"]+hits["PP"]}
    rank={}
    for m in ("PC","CP"):
        a,s=(tally[m][e]["hits"] for e in FOCAL)
        wrong=sum(tally[m][e]["predictions"].get(LABELS["neutral"],0) for e in FOCAL)
        rank[m]=[min(a-tally["PP"]["anger"]["hits"],s-tally["PP"]["sadness"]["hits"]),a+s,-wrong,int(m=="PC")]
    selected=max(rank,key=rank.get)
    result=dict(selected=selected,rank=rank,tallies=tally,effects=effects,diagnostic_voices=6,
        diagnosis_ballot_sha256=read(spec/"ballots/lock.json")["sha256"],plan_sha256=REG["plan"])
    speakers={v["source_id"]:v["speaker"] for v in panel}
    decoded_rows=[dict(voice=uid,speaker=speakers[uid],mode=m,emotion=e,**vote) for (uid,m,e),vote in sorted(rows.items())]
    freeze(DROP/"v10-round7-diagnosis-decoded.csv",csv_data(decoded_rows))
    put(ROOT/"selection.json",result)
    put(DROP/"v10-round7-selection.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


def bootstrap(matrix):
    matrix=np.array(matrix,dtype=float)
    assert matrix.shape==(8,7)
    rng=np.random.default_rng(8173)
    paired=matrix[rng.integers(0,8,(20000,8))]
    def interval(x):
        return [round(float(v)*100,2) for v in np.quantile(x,[.025,.975])]
    return dict(unit="speaker",draws=20000,seed=8173,units="percentage points vs published",
                overall=interval(paired.sum(axis=(1,2))/112),
                anger_sadness=interval(paired[:,:,[list(LABELS).index(e) for e in FOCAL]].sum(axis=(1,2))/32))


def controls(spec,panel):
    counts_by_mode={}
    total_frames,protected,total_entries,max_pp=0,True,0,0
    camera=dict(view="front",resolution=[800,560],eye_focus_cm=141.0,preset="portrait-800x560-noraytracing")
    for v in panel:
        work=spec/"organizer/captures"/v["source_id"]
        au=read(work/"audit.json")
        assert au["neutral_equivalences"] and au["protected"]==38 and au["audio"]==v["sha256"]
        records=read(work/"movies.json")
        rec=read(work/"audio-check.json")
        total_frames+=sum(r["frames"] for r in records)
        assert rec["clips"]==len(records) and all(r["frames"]==rec["frames"] for r in records)
        assert all(r["camera"]==camera and r["fps"]==30 and r["driver_sha256"]==REG["driver"] for r in records)
        for cond,r in au["conditions"].items():
            group=counts_by_mode.setdefault(cond,dict(frames=0,clipped={},max_clip={}))
            group["frames"]+=r["frames"]
            total_entries+=r["frames"]*13
            protected=protected and r["protected_exact"]
            max_pp=max(max_pp,r["max_pp_error"])
            for ch,n in r["clipped"].items():
                group["clipped"][ch]=group["clipped"].get(ch,0)+n
                group["max_clip"][ch]=max(r["max_clip"][ch],group["max_clip"].get(ch,0))
    return dict(conditions=counts_by_mode,verified_frames=total_frames,controlled_channel_samples=total_entries,
                camera=camera,max_pp_roundtrip_error=max_pp,protected_exact=protected,audio_matched_recordings=len(panel))


def confirm():
    spec,panel,rows=decoded("confirmation")
    sel=ROOT/"selection.json"
    remote_verified(sel,"v10-round7-selection.json")
    m=read(sel)["selected"]
    assert m in ("PC","CP") and len(panel)==16 and set(Counter(v["speaker"] for v in panel).values())=={2}
    for v in panel:
        uid=v["source_id"]
        if m=="PC":
            assert read(spec/"organizer/captures"/uid/"audit.json")["neutral_equivalences"] and (uid,m,"neutral") not in rows
            rows[uid,m,"neutral"]=rows[uid,"PP","neutral"]
    tally={mode:{e:counts(panel,rows,mode,e) for e in LABELS} for mode in ("PP",m)}
    detail=[]
    speakers={}
    for v in panel:
        uid=v["source_id"]
        person=speakers.setdefault(v["speaker"],Counter())
        for e in LABELS:
            a,b=rows[uid,"PP",e],rows[uid,m,e]
            person[e]+=b["hit"]-a["hit"]
            detail.append(dict(voice=uid,speaker=v["speaker"],emotion=e,published_id=a["id"],hybrid_id=b["id"],
                              published_vote=a["prediction"],hybrid_vote=b["prediction"],published_hit=a["hit"],hybrid_hit=b["hit"]))
    wins={e:sum(p[e]>0 for p in speakers.values()) for e in LABELS}
    delta={e:tally[m][e]["hits"]-tally["PP"][e]["hits"] for e in LABELS}
    transitions={}
    for e in LABELS:
        matching=[r for r in detail if r["emotion"]==e]
        misses=[r for r in matching if r["published_hit"]==0]
        transitions[e]=dict(rescued=sum(r["hybrid_hit"] for r in misses),
            lost=sum(r["published_hit"] and not r["hybrid_hit"] for r in matching),
            speakers_with_published_miss=len({r["speaker"] for r in misses}))
    matrix=[[p[e] for e in LABELS] for p in speakers.values()]
    phone=read(ROOT/"phonetics/gate.json")
    control=controls(spec,panel)
    gates=dict(anger_hits_increase=delta["anger"]>0,sadness_hits_increase=delta["sadness"]>0,
               anger_ge_two_speakers=wins["anger"]>=2,sadness_ge_two_speakers=wins["sadness"]>=2,overall_at_least_published=sum(delta.values())>=0,
               phonetics=phone["passed"],protected=control["protected_exact"])
    out=dict(selected=m,physical_clips=read(spec/"capture-receipt.json")["clips"],logical_pairs=len(detail),tallies=tally,net_hits=delta,
             speakers_improved=wins,per_speaker=speakers,transitions=transitions,paired_bootstrap=bootstrap(matrix),
             totals={k:sum(emo["hits"] for emo in group.values()) for k,group in tally.items()},
             gates=gates,continue_full_training=all(gates.values()),phonetics=phone,
             controls=control,diagnosis_controls=controls(ROOT/"diagnosis",read(ROOT/"diagnosis/voices.json")["voices"]),
             votes_sha256=read(spec/"ballots/lock.json")["sha256"],selection_sha256=checksum(sel),plan_sha256=REG["plan"])
    put(ROOT/"results.json",out)
    freeze(DROP/"v10-round7-heldout-pairs.csv",csv_data(detail))
    put(DROP/"v10-round7-results.json",out)
    print(json.dumps({k:out[k] for k in ("selected","physical_clips","net_hits","totals","speakers_improved","paired_bootstrap","gates","continue_full_training")},ensure_ascii=False),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="seal":
        seal(sys.argv[2])
    elif sys.argv[1]=="wave":
        seal_wave(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=="diagnose":
        diagnose()
    elif sys.argv[1]=="confirm":
        confirm()
    else:
        raise ValueError("Unknown results action")

