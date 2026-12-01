"""Package real captured windows for a short GPU training run without Drive mounting."""
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.train import data,vectors


def main():
    rng=np.random.default_rng(3026);cache=ROOT/".cache";rows=data(cache,"A")
    table=vectors(rows,cache/"text-vectors")
    path=ROOT/"cloud/Actor_Studio_Real_Pilot.zip"
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in ["runtime/features.py","runtime/rig.py","runtime/semantics.py","runtime/student.py",
                     "assets/rig.json","training/train.py","cloud/run_pilot.py"]:
            z.write(ROOT/name,name)
        manifest=[]
        for split in ["train","val","test"]:
            for source,language in [("BEAT","zh"),("BEAT","en"),("CAVFA","zh")]:
                candidates=[r for r in rows if r["source"]==source and r["language"]==language and r["split"]==split and r["frames"]>=48]
                rng.shuffle(candidates)
                for r in candidates[:(240 if split=="train" else 30)]:
                    with np.load(r["path"]) as rec:
                        n=min(96,r["frames"]);s=r.get("offset",0)+int(rng.integers(max(1,r["frames"]-n+1)))
                        stream=io.BytesIO()
                        np.savez_compressed(stream,audio=rec["audio"][s:s+n],y=rec["y"][s:s+n],mask=rec["mask"])
                    name=f"{len(manifest):04d}.npz";z.writestr(".cache/prepared/"+name,stream.getvalue())
                    key=r["semantic"];vec=".cache/text-vectors/"+key+".npy"
                    if vec not in z.NameToInfo:
                        stream=io.BytesIO();np.save(stream,table[key]);z.writestr(vec,stream.getvalue())
                    manifest.append(dict(file=name,source=source,language=language,speaker=r["speaker"],script=r["script"],
                                  frames=n,split=split,text=r["text"],history=r["history"]))
        z.writestr(".cache/prepared/manifest.json",json.dumps({"recordings":manifest},ensure_ascii=False))
    checksum=hashlib.sha256(path.read_bytes()).hexdigest()
    report=dict(file=path.name,sha256=checksum,bytes=path.stat().st_size,windows=len(manifest),
                counts={k:sum(r["split"]==k for r in manifest) for k in ("train","val","test")})
    (ROOT/"evidence/cloud-input.json").write_text(json.dumps(report,indent=2));print(report)


if __name__=="__main__":main()
