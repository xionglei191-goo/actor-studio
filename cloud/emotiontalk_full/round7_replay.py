"""Produce preregistered counterfactual facial performances on the frozen private camera."""
import gzip
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import secrets
import subprocess
import sys

import numpy as np
from round2_replay_queue import PROJECT, checksum, prepare_stage, read, run

ROOT = Path("F:/colab/emotiontalk-full-20261129/round7")
OLD = ROOT.parent / "round6"
PRIVATE = ROOT.parent / "round2/animated/organizer"
FROZEN = PRIVATE / "replay-runtime"
sys.path[:0] = [str(FROZEN / "cloud/emotiontalk_full"), str(FROZEN)]
import round2_animated as native

rp = native.rp
save = native.save
REG = read(ROOT / "registration.json")
LABELS = native.LABELS
FOCAL = ("anger", "sadness")
FACE = read(FROZEN / "assets/rig.json")["face"]
UPPER = [i for i, n in enumerate(FACE) if n.startswith(("browDown","browInnerUp","browOuterUp","eyeSquint","eyeWide"))]
CORNERS = [i for i, n in enumerate(FACE) if n.startswith(("mouthFrown","mouthSmile"))]
MOVING = UPPER + CORNERS
PROTECTED = sorted(set(range(len(FACE))) - set(MOVING))
MODELS = {"P": rp.V10_PERF_ONNX, "C": OLD / "candidate.onnx"}
SIGNATURE = {"P": REG["native_published"], "C": REG["native_candidate"]}


def verify():
    assert Path(native.__file__).resolve().parents[2] == FROZEN
    assert Path(rp.__file__).resolve().is_relative_to(FROZEN)
    assert len(UPPER) == 9 and len(CORNERS) == 4 and len(PROTECTED) == 38
    assert {k:checksum(v) for k,v in MODELS.items()} == SIGNATURE
    assert hashlib.sha256(json.dumps(rp.driver_files(), sort_keys=True).encode()).hexdigest() == REG["driver"]
    assert read(PRIVATE / "stage-check/comparison.json")["passed"]


def voices(phase):
    path = ROOT / phase / ("voices.json" if phase == "diagnosis" else "voices/voices.json")
    assert checksum(path) == REG[phase + "_panel"]
    return read(path)["voices"]


def sources(phase, v):
    folder = OLD / "external/voices" if phase == "diagnosis" else ROOT / phase / "voices"
    wav = folder / v["file"]
    assert checksum(wav) == v["sha256"]
    return wav


def setup_engines():
    native.torch.set_num_threads(2)
    rp.serve.encoder = rp.serve.Semantics()
    rp.serve.director = rp.serve.ActionDirector(rp.serve.encoder)
    return {k:rp.V10PerformanceEngine(perf_onnx=m) for k,m in MODELS.items()}


def tracks(job, labels):
    by_id = {ident:e for e,ident in labels.items()}
    data = {e:[] for e in labels}
    images = set(job["settings"]["images"])
    for row in job["samples"]:
        if row["label"] in images:
            ident, ix = row["label"].split("-")
            emo = by_id[ident]
            assert int(ix) == len(data[emo])
            data[emo].append(row["packet"])
    assert len(images) == sum(map(len,data.values())) and len(set(map(len,data.values()))) == 1
    return data


def generate():
    engines = setup_engines()
    choices = rp.primary_choices()
    items = [dict(anonymous=e,emotion=e) for e in LABELS]
    for i,v in enumerate(voices("confirmation"),1):
        wav = sources("confirmation",v)
        work = ROOT / "confirmation/organizer/inputs" / v["source_id"]
        work.mkdir(parents=True,exist_ok=True)
        for edition,engine in engines.items():
            dest = work / (edition + ".json.gz")
            receipt = work / (edition + ".sha256")
            if receipt.is_file() and receipt.read_text() == checksum(dest):
                continue
            rp.serve.get_v10_engine = lambda: engine
            job,start,n = native.make_job(items,v["text"],rp.PCM(wav),choices)
            packet = dict(tracks=tracks(job,{e:e for e in LABELS}),start=start,n=n,
                          model=SIGNATURE[edition],driver=REG["driver"],audio=v["sha256"])
            temp = dest.with_suffix(".partial")
            with gzip.open(temp,"wt",encoding="utf8",compresslevel=1) as stream:
                json.dump(packet,stream,ensure_ascii=False,separators=(",",":"),allow_nan=False)
            temp.replace(dest)
            receipt.write_text(checksum(dest))
        print("Holdout recording prepared",i,flush=True)


def load_tracks(phase,v):
    uid = v["source_id"]
    data = {}
    if phase == "diagnosis":
        base = OLD / "external/organizer"
        key = read(base / "key.json")
        for edition,name in (("P","published"),("C","candidate")):
            work = base/name/uid
            job = work/"camera-job.json"
            source = read(job)
            cap = read(work/("frames-"+checksum(job)[:16])/"result.json")
            assert not cap["error"] and cap["images"] == len(source["settings"]["images"])
            rows = read(work/"movies.json")
            assert len(rows)==7 and all((r["driver_sha256"],r["model_sha256"],r["recording_sha256"]) ==
                 (REG["driver"],SIGNATURE[edition],v["sha256"]) for r in rows)
            data[edition] = tracks(source,{r["emotion"]:r["anonymous"] for r in key if r["edition"]==name and r["voice"]==uid})
        clock = data["P"]["neutral"][0]["clock"]
        start = clock["sample_index"]/clock["sample_rate"]
        n = len(data["P"]["neutral"])
    else:
        base = ROOT/phase/"organizer/inputs"/uid
        for edition in MODELS:
            file=base/(edition+".json.gz")
            assert (base/(edition+".sha256")).read_text()==checksum(file)
            with gzip.open(file,"rt",encoding="utf8") as stream:
                packet=json.load(stream)
            assert (packet["model"],packet["driver"],packet["audio"])==(SIGNATURE[edition],REG["driver"],v["sha256"])
            data[edition]=packet["tracks"]
            if edition=="P":
                start,n=packet["start"],packet["n"]
            else:
                assert (start,n)==(packet["start"],packet["n"])
    ref = [(p["seq"],p["clock"]["sample_index"],p["clock"]["sample_rate"]) for p in data["P"]["neutral"]]
    assert len(ref)==n and all([(p["seq"],p["clock"]["sample_index"],p["clock"]["sample_rate"]) for p in t]==ref
                               for ed in data.values() for t in ed.values())
    return data,start,n


def combine(data,e,mode,audit):
    if mode == "RR":
        return [dict(c,timestamp_ms=p["timestamp_ms"],clock=dict(c["clock"],utterance_id=p["clock"]["utterance_id"]))
                for p,c in zip(data["P"][e],data["C"][e],strict=True)]
    ref=data["P"][e]
    metric=audit.setdefault(mode+"/"+e,dict(frames=0,clipped={},max_clip={},max_pp_error=0.0,protected_exact=True))
    mix=[]
    for i,p in enumerate(ref):
        base=data[mode[0]]["neutral"][i]["l2_face"]
        mouth=data["P"]["neutral"][i]["l2_face"]
        neutral=data[mode[1]]["neutral"][i]["l2_face"]
        affect=data[mode[1]][e][i]["l2_face"]
        face=p["l2_face"].copy()
        for ix in MOVING:
            raw=(base[ix] if ix in UPPER else mouth[ix])+(affect[ix]-neutral[ix])
            value=min(1.,max(0.,raw))
            difference=abs(raw-value)
            if difference>1e-12:
                ch=FACE[ix]
                metric["clipped"][ch]=metric["clipped"].get(ch,0)+1
                metric["max_clip"][ch]=max(metric["max_clip"].get(ch,0),difference)
            if mode=="PP":
                metric["max_pp_error"]=max(metric["max_pp_error"],abs(value-face[ix]))
                if metric["max_pp_error"]>1e-8:
                    raise ValueError("Published round trip exceeds tolerance")
            else:
                face[ix]=value
        pkt=dict(p,l2_face=face)
        assert all(pkt[k]==p[k] for k in p if k!="l2_face") and all(face[j]==p["l2_face"][j] for j in PROTECTED)
        if mode=="PP":
            assert pkt==p
        mix.append(pkt)
    metric["frames"]+=len(mix)
    return mix


def design(phase,panel):
    keyfile=ROOT/phase/"organizer/key.json"
    if phase=="confirmation":
        selection=ROOT/"selection.json"
        assert checksum(selection)==read(ROOT/"handover/publication.json")["v10-round7-selection.json"]["sha256Checksum"]
        chosen=read(selection)["selected"]
        assert chosen in ("PC","CP")
    else:
        chosen=None
    rows=[]
    for v in panel:
        uid=v["source_id"]
        if phase=="diagnosis":
            items=[(m,e) for e in FOCAL for m in ("PP","PC","CP","CC")]
            items += [(m,"neutral") for m in ("PP","CP")] + [("RR",e) for e in ("neutral",*FOCAL)]
            for e in ("joy","surprise","fear","disgust"):
                coin=hashlib.sha256(("r7-distractor/"+uid+"/"+e).encode()).digest()[0]%2
                items.append((("PP","RR")[coin],e))
        else:
            items=[(m,e) for e in LABELS for m in ("PP",chosen) if not (e=="neutral" and m=="PC")]
        rows += [dict(voice=uid,mode=m,emotion=e) for m,e in items]
    if not keyfile.is_file():
        secrets.SystemRandom().shuffle(rows)
        for i,r in enumerate(rows,1):
            r["anonymous"]=("D" if phase=="diagnosis" else "H")+f"{i:03d}"
        save(keyfile,rows)
    stored=read(keyfile)
    assert sorted((r["voice"],r["mode"],r["emotion"]) for r in rows)==sorted((r["voice"],r["mode"],r["emotion"]) for r in stored)
    assert len(set(r["anonymous"] for r in stored))==len(rows)
    return stored,chosen


def prepare_wave(root,wave,ids):
    from round2_movie_review import sheets
    folder=root/"blind-waves"/f"wave-{wave}"
    folder.mkdir(exist_ok=True,parents=True)
    ordered=sorted(ids)
    groups=[ordered[i:i+4] for i in range(0,len(ordered),4)]
    for ix,group in enumerate(groups,1):
        path=folder/f"sheet-{ix:02}.jpg"
        if not path.is_file():
            temp=path.with_suffix(".partial.jpg")
            sheets(root,group,9,temp)
            temp.replace(path)
    save(folder/"index.json",dict(groups=groups,clips=len(ids),wave=wave,frames=9))


def stage_start():
    stage=prepare_stage(PRIVATE)
    os.environ["V10_PRIVATE_REVIEW_STAGE"]=str(stage)
    run("powershell","-NoProfile","-File",PROJECT/"training/v10_capture_affect/start_stage.ps1",
        "-PreparedStage",stage,"-LowMemoryReview")


def stage_stop():
    run(sys.executable,"-m","training.v10_capture_affect.native","quit")


def release(root,work,items,records,n):
    if {r["anonymous"] for r in records}!={r["anonymous"] for r in items}:
        raise ValueError("Camera receipt and ballot clips differ")
    audio=set()
    for r in records:
        ident=r["anonymous"]
        target=root/"movies"/(ident+".mp4")
        assert checksum(target)==r["sha256"] and r["frames"]==n
        link=root/"blind-movies"/target.name
        if not link.is_file():
            os.link(target,link)
        assert checksum(link)==r["sha256"]
        decoded=subprocess.check_output([native.imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(target),
                "-map","0:a:0","-ac","1","-ar","16000","-f","s16le","-"])
        audio.add(hashlib.sha256(decoded).hexdigest())
    assert len(audio)==1
    save(work/"audio-check.json",dict(clips=len(items),shared_decoded_pcm_sha256=audio.pop(),frames=n))


def render(phase):
    panel=voices(phase)
    root=ROOT/phase
    for name in ("movies","blind-movies","organizer"):
        (root/name).mkdir(parents=True,exist_ok=True)
    key,chosen=design(phase,panel)
    lock=(ROOT/"camera.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    stage_start()
    try:
        wave_ids=[]
        width=2 if phase=="diagnosis" else 4
        for place,v in enumerate(panel,1):
            work=root/"organizer"/"captures"/v["source_id"]
            rows=[r for r in key if r["voice"]==v["source_id"]]
            order=work/"order.json"
            if not order.is_file():
                orderids=[r["anonymous"] for r in rows]
                secrets.SystemRandom().shuffle(orderids)
                save(order,orderids)
            by_id={r["anonymous"]:r for r in rows}
            items=[by_id[ident] for ident in read(order)]
            assert len(items)==len(rows)
            data,start,n=load_tracks(phase,v)
            batch=work/"movies.json"
            if not batch.is_file():
                audit={}
                # Check both algebraic neutral equivalences directly for every timestamp.
                for a,b in (("PP","PC"),("CP","CC")):
                    assert combine(data,"neutral",a,{})==combine(data,"neutral",b,{})
                samples,images=[],[]
                for item in items:
                    ident=item["anonymous"]
                    seq=combine(data,item["emotion"],item["mode"],audit)
                    for j in range(12):
                        samples.append(dict(label=f"{ident}-warm-{j}",packet=seq[0]))
                    for j,p in enumerate(seq):
                        label=f"{ident}-{j:04d}"
                        samples.append(dict(label=label,packet=p))
                        images.append(label)
                save(work/"audit.json",dict(conditions=audit,neutral_equivalences=True,protected=len(PROTECTED),audio=v["sha256"]))
                job=work/"camera-job.json"
                save(job,dict(samples=samples,settings=dict(images=images,wait_for_active_capture=True,preset="portrait-800x560-noraytracing")))
                dest=work/("frames-"+checksum(job)[:16])
                camera=native.wait_capture(job,dest,len(images))
                save(batch,native.encode(root,dest,items,sources(phase,v),start,n,camera,
                     dict(recording_sha256=v["sha256"],driver_sha256=REG["driver"])))
            release(root,work,items,read(batch),n)
            wave_ids.extend(by_id)
            print(phase,"recording",place,"/",len(panel),"verified",flush=True)
            if place%width==0:
                prepare_wave(root,place//width,wave_ids)
                wave_ids=[]
                print("Blind wave ready",phase,place//width,flush=True)
        assert not wave_ids
        save(root/"capture-receipt.json",dict(clips=len(key),recordings=len(panel),weights=SIGNATURE,driver=REG["driver"],
              panel=REG[phase+"_panel"],wave_count=len(panel)//width))
    finally:
        stage_stop()
        lock.close()


if __name__=="__main__":
    verify()
    if sys.argv[1]=="inputs":
        generate()
    elif sys.argv[1] in ("diagnosis","confirmation"):
        render(sys.argv[1])
    else:
        raise ValueError("Unknown operation")

