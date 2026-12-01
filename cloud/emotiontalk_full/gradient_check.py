"""Exercise each full-training arm on real, published training tracks before the long run."""

from collections import defaultdict, deque
import csv
import json
from pathlib import Path
import sys
import time
import zipfile

from bootstrap import LOCAL, ROOT, RUN, digest
sys.path.insert(0, str(ROOT))
import torch
import trainer as train


def main():
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    with (RUN/"emotiontalk-full-manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        manifest = {r["id"]:r for r in csv.DictReader(f)}
    pool = defaultdict(deque)
    train.TRACKS = LOCAL/"gradient-check-tracks"
    train.TRACKS.mkdir(exist_ok=True)
    for receipt in sorted((RUN/"shards").glob("shard-*.json")):
        info = json.loads(receipt.read_text())
        path = receipt.with_suffix(".zip")
        if digest(path)!=info["sha256"]:
            raise IOError("Unexpected shard digest")
        with zipfile.ZipFile(path) as z:
            for observed in json.loads(z.read("records.json")):
                r = manifest[observed["id"]]
                if r["role"]=="train_full" and not observed.get("reason"):
                    (train.TRACKS/(r["id"]+".npz")).write_bytes(z.read(r["id"]+".npz"))
                    pool[r["visual_label"]].append(r)
        if len(pool)==7 and sum(map(len,pool.values()))>=32:
            break
    rows=[]
    while len(rows)<32:
        if not any(pool.values()):
            raise ValueError("Fewer than 32 definite official training tracks")
        for q in pool.values():
            if q and len(rows)<32:
                rows.append(q.popleft())
    assert len({r["visual_label"] for r in rows})==7
    ck=torch.load(train.fit.BASE,map_location="cpu",weights_only=True)
    teacher=train.fit.load_model(ck).to(device).requires_grad_(False).eval()
    projector=train.fit.FaceProjector(train.V10PerformanceEngine(),train.CHANNELS).to(device).requires_grad_(False).eval()
    mixed=torch.cuda.is_bf16_supported()
    scales=train.protection_scale(teacher,rows,device,mixed)
    weights={k:1.0 for k in pool}
    output={}
    for arm in train.ARMS:
        start=time.monotonic()
        torch.manual_seed(8173)
        net,opt=train.make_arm(ck,arm,device)
        loss,grad=train.update(net,teacher,projector,opt,rows,weights,scales,8173,1,device,mixed)
        weights_out=train.canonical(net,ck["config"])
        train.fit.load_model(weights_out)
        changed=[k for k,v in weights_out["state_dict"].items() if not torch.equal(v,ck["state_dict"][k])]
        if arm=="head":
            assert set(changed)=={"head_vol_muscles.weight","head_vol_muscles.bias"}
        if arm=="last_block":
            assert any(n.startswith("blocks.5.") for n in changed) and all(n.startswith(("blocks.5.","head_vol_muscles.")) for n in changed)
        if arm=="full":
            assert any(k.startswith("blocks.0.") for k in changed) and any(k.startswith("gru.") for k in changed)
        output[arm]={"trainable":sum(p.numel() for p in net.parameters() if p.requires_grad),"loss":loss,
                     "grad_norm":grad,"changed_tensors":len(changed),"seconds":round(time.monotonic()-start,2)}
        del net,opt,weights_out
    result={"device":torch.cuda.get_device_name(0),"formal_epoch":False,"training_ids":[r["id"] for r in rows],
            "classes":sorted(pool),"arms":output,"completed":time.time()}
    train.write_json(RUN/"full-gradient-check.json",result)
    print(json.dumps(output),flush=True)


if __name__=="__main__":
    main()
