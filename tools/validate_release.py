"""Check real held-out timing, export equivalence, and how much of this portrait actually moves."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.train import data,vectors
from training.review import predict
from runtime.rig import FACE


def layout(path):
    with path.open("rb") as f:
        magic,version,n=struct.unpack("<4sII",f.read(12));length,kind=struct.unpack("<I4s",f.read(8))
        assert magic==b"glTF" and version==2 and n==path.stat().st_size and kind==b"JSON"
        return json.loads(f.read(length))


def main():
    path=ROOT/"assets/models/selection.json";chosen=json.loads(path.read_text())["default"]
    subset=[r for r in data(ROOT/".cache","A") if r["split"]=="test"]
    table=vectors(subset,ROOT/".cache/text-vectors")
    rng=np.random.default_rng(814);rng.shuffle(subset);lags=[];corr=[]
    for row in subset:
        with np.load(row["path"]) as f:
            col=FACE.index("jawOpen")
            if not f["mask"][col]:continue
            start=row.get("offset",0);n=min(row["frames"],180)
            if n<60:continue
            observed=f["y"][start:start+n,col].astype("f");x=f["audio"][start:start+n].astype("f")
        if observed.std()<.025:continue
        predicted=predict(chosen,x,table[row["semantic"]],0)[:,col]
        measured=[]
        for lag in range(-6,7):
            a=observed[8:n-8];b=predicted[8+lag:n-8+lag]
            measured.append(np.corrcoef(a,b)[0,1] if b.std()>1e-6 else 0)
        corr.append(float(measured[6]));lags.append(int(np.argmax(measured))-6)
        if len(lags)==100:break
    rigs={}
    for key in ("portrait-bust","reference-actor"):
        doc=layout(ROOT/f"assets/{key}.glb")
        channels=set(n for m in doc["meshes"] for n in m.get("extras",{}).get("targetNames",[]))
        assert set(FACE)<=channels
        rigs[key]=dict(meshes=len(doc["meshes"]),bones=len({j for sk in doc["skins"] for j in sk["joints"]}),
                       named_morphs=len(channels),bytes=(ROOT/f"assets/{key}.glb").stat().st_size)
    values=dict(model=chosen,rigs=rigs,heldout_windows=len(lags),mean_zero_lag_jaw_correlation=float(np.mean(corr)),
                median_absolute_lag_ms=float(np.median(abs(np.array(lags)))*1000/30),
                lag_search_ms=[-200,200],fps=30)
    (ROOT/"evidence/release-check.json").write_text(json.dumps(values,indent=2));print(values)


if __name__=="__main__":main()
