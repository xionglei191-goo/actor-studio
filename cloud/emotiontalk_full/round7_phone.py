"""Measure guarded speech and visible lip opening in the selected replay on annotated Mandarin."""
import msvcrt
from pathlib import Path
import sys

import numpy as np
import round7_replay as q


def prepare(folder,mode):
    engines=q.setup_engines()
    choices=q.rp.primary_choices()
    records,samples,images,clips=[],[],[],[]
    for row in q.rp.phone_cases():
        path=q.FROZEN/row["file"]
        assert q.checksum(path)==row["sha256"]
        wav=q.rp.PCM(path,row["bounds"])
        data={k:{} for k in engines}
        clock=None
        for edition,engine in engines.items():
            q.rp.serve.get_v10_engine=lambda:engine
            for e in ("neutral","anger","sadness","fear","surprise"):
                q.rp.serve.voice=wav
                times,frames=q.rp.performance(q.rp.serve.V10_MODEL_NAME,row["text"],choices[e]["affect"],wav)
                if clock is None:
                    clock=times
                assert np.array_equal(times,clock)
                data[edition][e]=frames
        a,b=row["window"]
        first=max(0,int(np.ceil((a-.20)*30)))
        last=min(int(np.floor(clock[-1]*30)),int(np.ceil((b+.26)*30)))
        timeline=np.arange(first,last+1)/30
        ix=np.rint((timeline-clock[0])*60).astype(int)
        assert np.allclose(clock[ix],timeline,atol=1e-5)
        for e in data["P"]:
            audit={}
            treatments={"published":q.combine(data,e,"PP",audit),"candidate":q.combine(data,e,mode,audit)}
            measured={}
            for name,frames in treatments.items():
                measured[name]=q.rp.measure_phone(frames,clock,row)
                ident=f"{row['id']}-{e}-{name}"
                for j in range(12):
                    samples.append(dict(label=f"{ident}-warm-{j}",packet=frames[ix[0]]))
                tags=[]
                for j,idx in enumerate(ix):
                    tag=f"{ident}-{j:03d}"
                    samples.append(dict(label=tag,packet=frames[idx]))
                    tags.append(tag)
                images.extend(tags)
                clips.append(dict(case=row["id"],emotion=e,edition=name,phone=row["phone"],window=[a,b],
                                  times=timeline.tolist(),frames=tags))
            assert measured["published"]==measured["candidate"]
            records.append(dict(case=row["id"],emotion=e,phone=row["phone"],models=measured,driver_and_gaze_exact=True,
                                recording_sha256=row["sha256"],annotation_sha256=row["grid_sha256"],audit=audit))
    assert len(clips)==30 and len(records)==15
    q.save(folder/"replay.json",dict(mode=mode,driver=q.REG["driver"],records=records))
    q.save(folder/"render.json",dict(samples=samples,settings=dict(images=images,wait_for_active_capture=True,
                  preset="portrait-800x560-noraytracing"),clips=clips,driver_sha256=q.REG["driver"],
                  candidate_sha256=q.REG["native_candidate"]))


def assess(folder):
    visible=q.read(folder/"visible.json")
    assert visible["job_sha256"]==q.checksum(folder/"render.json")
    pairs={(r["case"],r["emotion"],r["edition"]):r for r in visible["clips"]}
    replay=q.read(folder/"replay.json")
    result=[]
    for r in replay["records"]:
        c,e=r["case"],r["emotion"]
        a,b=[pairs[(c,e,k)] for k in ("published","candidate")]
        t0,t1=[v["first_open_after_end_ms"] for v in (a,b)]
        delta=None if t0 is None or t1 is None else round(t1-t0,6)
        m=r["models"]
        result.append(dict(case=c,emotion=e,phone=r["phone"],published_open_ms=t0,hybrid_open_ms=t1,delta_ms=delta,
            onset_pass=t0 is None or (delta is not None and abs(delta)<=1000/30+1e-5),
            published_bright=a["bright_inner_max"],hybrid_bright=b["bright_inner_max"],
            no_new_leak=r["phone"]!="p" or b["bright_inner_max"]<=a["bright_inner_max"]+1e-12,
            published_rules=m["published"].get("seal_rule_errors"),hybrid_rules=m["candidate"].get("seal_rule_errors"),
            closure_rule_pass=m["candidate"].get("seal_rule_errors",0)<=m["published"].get("seal_rule_errors",0),
            protected_exact=r["driver_and_gaze_exact"]))
    p=[r for r in result if r["phone"]=="p"]
    assert len(p)==5 and len(result)==15 and len(pairs)==30
    q.save(folder/"gate.json",dict(conditions=result,images=visible["images"],
         measurable_reference=sum(r["published_open_ms"] is not None for r in result),
         lost_openings=sum(r["published_open_ms"] is not None and r["hybrid_open_ms"] is None for r in result),
         passed=all(r["onset_pass"] and r["no_new_leak"] and r["closure_rule_pass"] and r["protected_exact"] for r in result)))
    print("Verified visible phonetic conditions",len(result),flush=True)


if __name__=="__main__":
    q.verify()
    folder=q.ROOT/"phonetics"
    folder.mkdir(exist_ok=True)
    sel=q.ROOT/"selection.json"
    assert q.checksum(sel)==q.read(q.ROOT/"handover/publication.json")["v10-round7-selection.json"]["sha256Checksum"]
    mode=q.read(sel)["selected"]
    if sys.argv[1]=="prepare":
        prepare(folder,mode)
    elif sys.argv[1]=="camera":
        assert q.read(folder/"replay.json")["mode"]==mode
        with (q.ROOT/"camera.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            q.stage_start()
            try:
                if not (folder/"visible.json").is_file():
                    job=folder/"render.json"
                    frame_dir=folder/("frames-"+q.checksum(job)[:12])
                    q.native.wait_capture(job,frame_dir,len(q.read(job)["settings"]["images"]))
                    q.run(sys.executable,"-u",q.FROZEN/"cloud/emotiontalk_full/round2_visible.py",job,folder/"visible.json")
                assess(folder)
            finally:
                q.stage_stop()
    else:
        raise ValueError("Unknown operation")

