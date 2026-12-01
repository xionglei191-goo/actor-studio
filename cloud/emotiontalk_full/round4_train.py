"""Run the four preregistered full-parameter trials and verify every epoch's sources."""

from collections import Counter
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import bootstrap as b
import round2_contrast as prior
import round4_objective as loss
import trainer as t


STAGE = b.RUN / "round4-expression"
LOCAL = b.LOCAL / "round4"
ARMS = ("cue", "timing", "context-control", "context-new")
SEED, EPOCHS = 8173, 12
QC = "5477eaafae94c40a9d41023133f8046eabd90413dd2f88bc0e6dae7ca9b5b55c"
PLAN = "e87a7a9c0d9559a1e55c160e89c637e099c93c4b2ad59ca749dffe603f5b1881"
DEFAULT_CONFIG = dict(t.CONFIG)


def digest_order(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def pairing(train):
    receipt = t.read_json(STAGE / "short-tracks/result.json")
    short = {k: v for shard in receipt["shards"] for k, v in shard["features"].items()}
    if len(short) != 227 or receipt["signature"]["quality"] != QC:
        raise IOError("Incomplete new-source material")
    with (b.LOCAL / "full.csv").open(encoding="utf-8-sig", newline="") as handle:
        meta = {r["id"]: r for r in csv.DictReader(handle)}
    original = sorted((r for r in train if r["visual_label"] == "surprise"), key=lambda r: t.stable_key("match/" + r["id"]))
    ids = sorted(short)
    if len(original) < len(ids):
        raise ValueError("Too few distinct existing surprise controls")
    counts = np.array([len(loss.short_track(r["id"], False)[2]) for r in original])
    costs = []
    for uid in ids:
        record = meta[uid]
        frame_error = np.abs(np.minimum(counts, short[uid]["valid"]) - short[uid]["valid"])
        cost = [1e7 * (r["speaker"] != record["speaker"]) + 1e4 * (r["labels_agree"] != record["labels_agree"]) for r in original]
        costs.append(np.asarray(cost) + frame_error + np.arange(len(cost)) * 1e-8)
    ix, assigned = linear_sum_assignment(np.stack(costs))
    if ix.tolist() != list(range(len(ids))):
        raise ValueError("Incomplete short-control assignment")
    pairs = []
    for i, j in zip(ix, assigned):
        new, old = meta[ids[i]], original[j]
        n = min(short[ids[i]]["valid"], int(counts[j]))
        if n < 12 or new["role"] != "train_full" or old["role"] != "train_full":
            raise ValueError("Ineligible matched pair")
        pairs.append(dict(slot=f"short16-{i:03d}", new=new["id"], old=old["id"], positions=n,
                          available_new=short[ids[i]]["valid"], same_actor=old["speaker"] == new["speaker"],
                          same_agreement=old["labels_agree"] == new["labels_agree"]))
    if len({p["old"] for p in pairs}) != len(ids) or set(ids) & {r["id"] for r in train}:
        raise ValueError("Pairing source reuse or overlap")
    summary = dict(pairs=pairs, same_actor=sum(p["same_actor"] for p in pairs), same_agreement=sum(p["same_agreement"] for p in pairs),
                   shortened_to_match=sum(p["positions"] != p["available_new"] for p in pairs), source_sha=b.digest(STAGE / "short-tracks/result.json"))
    dest = STAGE / "pairs.json"
    if dest.exists() and t.read_json(dest) != summary:
        raise ValueError("Changed paired controls")
    t.write_json(dest, summary)
    arms = {}
    for arm, key in (("context-control", "old"), ("context-new", "new")):
        arms[arm] = [dict(meta[p[key]], id=p["slot"], source_id=p[key], new_source=key == "new", short_positions=p["positions"])
                     for p in pairs]
    return arms


def signal(state, arm, **info):
    t.write_json(STAGE / "queue.json", dict(state=state, arm=arm, updated=time.time(), gpu=torch.cuda.get_device_name(), **info))


def load_best(arm, device):
    folder = STAGE / arm / "trials" / f"full-full-{SEED}"
    stamp = t.read_json(folder / "complete.json")["best"]
    path = b.stage_file(folder / stamp["file"], LOCAL / (arm + "-best.pt"), stamp["sha256"])
    return t.fit.load_model(torch.load(path, map_location="cpu", weights_only=True)).to(device).eval(), stamp


def one_trial(arm, base, extra, dev, targets, ck, teacher, projector, scales, device, signature):
    records = base + extra
    batches = math.ceil(len(records) / DEFAULT_CONFIG["batch_clips"])
    t.RUN = STAGE / arm
    t.OUTPUT = t.RUN / "trials"
    t.CONFIG = dict(DEFAULT_CONFIG, min_epochs=EPOCHS, max_epochs=EPOCHS, round4_arm=arm, round4_release=signature,
                    short_sources=digest_order([r["source_id"] for r in extra]))
    t.update = loss.objective(arm, targets)
    signal("training", arm, steps_planned=EPOCHS * batches, committed_before=[a for a in ARMS if (STAGE / a / "coverage.json").is_file()])
    try:
        learned = t.training_trial("full", SEED, "full", records, dev, batches, QC, ck, teacher, projector, scales, device, False)
    finally:
        t.CONFIG = DEFAULT_CONFIG.copy()
        t.update = prior.ORIGINAL_UPDATE
    if (learned["steps"], learned["epochs"], learned["unique_per_epoch"], learned["trainable"]) != (EPOCHS * batches, EPOCHS, len(records), 17070343):
        raise ValueError("Full-parameter budget did not complete")
    folder = t.OUTPUT / learned["folder"]
    rows = {r["id"]: r for r in records}
    if len(rows) != len(records):
        raise ValueError("Duplicated training slot")
    ledger = []
    for epoch in range(1, EPOCHS + 1):
        name = f"epoch-{epoch:02d}-ids.json"
        order = t.read_json(folder / name)
        if len(order) != len(rows) or set(order) != set(rows):
            raise ValueError("Epoch coverage mismatch")
        paired_dir = (STAGE / "context-control/trials" / learned["folder"]) if arm == "context-new" else b.RUN / "training" / learned["folder"]
        if arm != "context-control" and order != t.read_json(paired_dir / name):
            raise ValueError("Paired seed or order changed")
        shorts = [rows[i]["source_id"] for i in order if "source_id" in rows[i]]
        resolved = [rows[i].get("source_id", i) for i in order]
        if len(set(shorts)) != len(extra) or len(set(resolved)) != len(base) + (227 if arm == "context-new" else 0):
            raise ValueError("Actual source coverage mismatch")
        ledger.append(dict(epoch=epoch, base=len(base), short=len(shorts), distinct_media=len(set(resolved)),
                           short_order_sha256=digest_order(shorts), source_order_sha256=digest_order(resolved), slot_order_sha256=digest_order(order)))
    t.write_json(STAGE / arm / "coverage.json", dict(result=learned, epochs=ledger))
    return learned


def main():
    LOCAL.mkdir(exist_ok=True, parents=True)
    guard = (LOCAL / "training.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (STAGE / "trained.json").is_file():
        return
    if not torch.cuda.is_available():
        raise RuntimeError("This round requires its Colab GPU")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    signature = dict(plan=PLAN, trainer=b.digest(Path(t.__file__)), objective=b.digest(Path(loss.__file__)),
                     controller=b.digest(Path(__file__)), prior=b.digest(Path(prior.__file__)), base=b.digest(t.fit.BASE), qc=QC,
                     arms=list(ARMS), seed=SEED, epochs=EPOCHS, parameters=17070343)
    path = STAGE / "plan.json"
    if path.is_file() and t.read_json(path) != signature:
        raise ValueError("Conflicting fourth-round release")
    t.write_json(path, signature)
    signal("checking_restored_data", None)
    t.RUN = b.RUN
    rows, qc = t.restore_tracks()
    train = [r for r in rows if r["role"] == "train_full"]
    dev = [r for r in rows if r["role"] == "dev_select"]
    if (len(train), len(dev), qc) != (11640, 598, QC):
        raise ValueError("Sealed cohort changed")
    for key in ("speaker", "group", "script_sha256"):
        if {r[key] for r in train if r[key]} & {r[key] for r in dev if r[key]}:
            raise ValueError("Data split overlap in " + key)
    signal("computing_training_targets", "cue")
    targets, support = prior.actor_targets(train)
    t.write_json(STAGE / "target-support.json", support)
    ck = torch.load(t.fit.BASE, map_location="cpu", weights_only=True)
    teacher = t.fit.load_model(ck).to(device).requires_grad_(False).eval()
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).eval().requires_grad_(False)
    scales = t.protection_scale(teacher, train, device, False)
    results, extras = {}, {}
    sealed = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    for arm in ARMS:
        if arm == "context-control":
            signal("checking_short_features", arm)
            while not (LOCAL / "short/ready").is_file():
                time.sleep(10)
            extras = pairing(train)
        results[arm] = one_trial(arm, train, extras.get(arm, []), dev, targets, ck, teacher, projector, scales, device, sealed)
        if arm == "cue" and not (STAGE / "cue-export.json").is_file():
            signal("exporting_blind_candidate", arm)
            candidate, best = load_best(arm, "cpu")
            export = t.export_checked(candidate, ck, STAGE / "candidate", "full")
            t.write_json(STAGE / "cue-export.json", dict(best=best, export=export, registered_arm=arm, seed=SEED))
            del candidate
    t.write_json(STAGE / "trained.json", dict(signature=signature, trials=results, steps=sum(r["steps"] for r in results.values()), finished=time.time()))
    signal("trained", None)


if __name__ == "__main__":
    main()
