import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runtime.rig import quaternions

records=[]
folder=ROOT/".cache/h3-prepared"
for path in sorted(folder.glob("*_bypass24.npz")):
    with np.load(path) as removed,np.load(path.with_name(path.name.replace("_bypass24",""))) as intact:
        n=min(len(removed["y"]),len(intact["y"]))
        y=removed["y"][:n].astype("f");target=intact["y"][:n].astype("f")
        visible=removed["mask"][:n]&intact["mask"][:n]
        orient=visible[:,51]
        from_q=lambda a:Rotation.from_quat(quaternions(a[orient,51:57]))
        angle=np.rad2deg((from_q(y).inv()*from_q(target)).magnitude()).mean()
        entry=dict(take=path.stem,frames=n,head_degrees=float(angle))
        for name,k in [("nonlip_mae",slice(0,22)),("mouth_mae",slice(22,51))]:
            entry[name]=float(abs(y[:,k]-target[:,k])[visible[:,k]].mean())
        records.append(entry)
if len(records)!=4:raise RuntimeError("Four matched ablation pairs are required")
if not any(r["mouth_mae"]>0 for r in records):raise RuntimeError("The ablation did not alter any measured frame")
(ROOT/"evidence/ablation.json").write_text(json.dumps(records,indent=2));print(records)
