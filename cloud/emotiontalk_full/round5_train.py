"""Fit and export the two paired full-data driver-response experiments on Colab."""

import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import bootstrap as b
import round2_contrast as prior
import round5_objective as loss
import trainer as t


STAGE = b.RUN / "round5-camera"
LOCAL = b.LOCAL / "round5"
TRIALS = (("camera", 8173), ("identity", 8173), ("camera", 8174), ("identity", 8174))
QC = "5477eaafae94c40a9d41023133f8046eabd90413dd2f88bc0e6dae7ca9b5b55c"
PLAN = "646c47542f195e4b4d30d5f87b5d3393ad80883b0a3127fb907348e80205f679"


def state(phase, key=None):
    t.write_json(STAGE / "queue.json", dict(state=phase, arm=key, updated=time.time(), gpu=torch.cuda.get_device_name()))


def coverage(train, result, work, seed):
    folder = work / "trials" / result["folder"]
    if (result["steps"], result["epochs"], result["unique_per_epoch"], result["trainable"]) != (4368, 12, 11640, 17070343):
        raise ValueError("Incomplete optimization budget")
    ids = [r["id"] for r in train]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate source IDs")
    ledger = []
    for epoch in range(1, 13):
        file = folder / f"epoch-{epoch:02d}-ids.json"
        order = t.read_json(file)
        ix = np.random.default_rng(t.stable_key(f"order/{seed}/{epoch}")).permutation(len(ids))
        if order != [ids[i] for i in ix] or order != t.read_json(b.RUN / "training" / result["folder"] / file.name):
            raise ValueError("Coverage or matched order differs in " + file.name)
        ledger.append(dict(epoch=epoch, distinct=len(set(order)), file_sha256=b.digest(file),
                           order_sha256=hashlib.sha256("\n".join(order).encode()).hexdigest()))
    t.write_json(work / "coverage.json", dict(result=result, epochs=ledger))
    return folder


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    guard = (LOCAL / "training.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (STAGE / "trained.json").is_file():
        return
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    state("verifying_trajectories")
    rows, qc = t.restore_tracks()
    train = [r for r in rows if r["role"] == "train_full"]
    dev = [r for r in rows if r["role"] == "dev_select"]
    if (len(train), len(dev), qc) != (11640, 598, QC):
        raise ValueError("Frozen cohorts changed")
    for key in ("speaker", "group", "script_sha256"):
        if {r[key] for r in train if r[key]} & {r[key] for r in dev if r[key]}:
            raise ValueError("Train/development overlap in " + key)
    state("computing_actor_targets")
    targets, support = prior.actor_targets(train)
    t.write_json(STAGE / "target-support.json", support)
    ck = torch.load(t.fit.BASE, map_location="cpu", weights_only=True)
    teacher = t.fit.load_model(ck).to(device).requires_grad_(False).eval()
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).requires_grad_(False).eval()
    scales = t.protection_scale(teacher, train, device, False)
    state("awaiting_driver_response")
    path = LOCAL / "round5-driver-response.json"
    while not path.is_file():
        time.sleep(8)
    response = t.read_json(path)
    if response["signature"]["plan"] != PLAN or response["runs"] != 126 or len(response["check"]) != 12:
        raise ValueError("Unexpected calibration")
    signature = dict(plan=PLAN, response=b.digest(path), trainer=b.digest(Path(t.__file__)), prior=b.digest(Path(prior.__file__)),
                     objective=b.digest(Path(loss.__file__)), controller=b.digest(Path(__file__)), qc=QC,
                     base=b.digest(t.fit.BASE), epochs=12, trials=[list(x) for x in TRIALS],
                     train=len(train), dev=len(dev), parameters=17070343)
    if (STAGE / "plan.json").is_file() and t.read_json(STAGE / "plan.json") != signature:
        raise ValueError("Different experiment in the same checkpoint directory")
    t.write_json(STAGE / "plan.json", signature)
    sealed = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    defaults = t.CONFIG.copy()
    trials, exports = {}, {}
    for arm, seed in TRIALS:
        key = f"{arm}-{seed}"
        work = STAGE / key
        t.RUN, t.OUTPUT = work, work / "trials"
        t.CONFIG = dict(defaults, min_epochs=12, max_epochs=12, round5_arm=arm, round5_signature=sealed)
        t.update = loss.objective(arm, targets, response, device)
        state("training", key)
        result = t.training_trial("full", seed, "full", train, dev, 364, qc, ck, teacher, projector, scales, device, False)
        folder = coverage(train, result, work, seed)
        state("exporting", key)
        receipt = work / "export.json"
        if not receipt.is_file():
            best = result["best"]
            weight = b.stage_file(folder / best["file"], LOCAL / (key + "-best.pt"), best["sha256"])
            net = t.fit.load_model(torch.load(weight, map_location="cpu", weights_only=True)).eval()
            export = t.export_checked(net, ck, work / "export", "full")
            t.write_json(receipt, dict(registered_arm=arm, seed=seed, best=best, export=export))
            del net
        exports[key] = t.read_json(receipt)
        if key == "camera-8173":
            t.write_json(STAGE / "candidate-export.json", exports[key])
        trials[key] = result
    t.write_json(STAGE / "trained.json", dict(signature=signature, trials=trials, exports=exports,
                 steps=sum(r["steps"] for r in trials.values()), finished=time.time()))
    state("trained")


if __name__ == "__main__":
    main()
