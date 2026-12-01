"""Independently verify the four persisted L4 trials against the signed sources in private Drive."""

import hashlib
import json
import math
from statistics import fmean
import time

import health
from round3_watch import fetch, save


ROOT = health.HOME / "round6"
ARMS = ("trace-8173","mean-8173","trace-8174","mean-8174")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_sadness(metric, dev_ids, best):
    cases = metric["cases"]
    by_actor = {}
    truth = {}
    for row in cases:
        if row["id"] in truth or row["id"] not in dev_ids or not 1 <= row["pairs"] <= 9:
            raise ValueError("Repeated or ineligible held-out sample")
        if len(row["target"]) != 6 or len(row["predicted"]) != 6 or len(row["errors"]) != 3:
            raise ValueError("Unexpected held-out metric dimensions")
        truth[row["id"]] = (row["speaker"],row["pairs"],row["target"],row["errors"][2])
        by_actor.setdefault(row["speaker"],[]).append(row["errors"])
    if (metric["best_sha256"] != best["sha256"] or len(by_actor)!=2 or len(cases)!=metric["clips"]
            or sum(r["pairs"] for r in cases)!=metric["pairs"]):
        raise ValueError("Incomplete held-out sadness assessment")
    aggregated = []
    for actor, curves in by_actor.items():
        scores = [fmean(x) for x in zip(*curves)]
        if not all(math.isclose(a,b,rel_tol=2e-6) for a,b in zip(scores,metric["actors"][actor])):
            raise ValueError("Per-actor sadness errors differ")
        aggregated.append(scores)
    for expected, name in zip(map(fmean,zip(*aggregated)),("level_mae","motion_mae","fixed_motion_mae")):
        if not math.isclose(expected,metric[name],rel_tol=2e-6):
            raise ValueError("Macro-average differs for "+name)
    return truth


def verify():
    with health.drive.session() as c:
        health.drive.check_account(c)
        def children(item):
            return health.contents(c, item["id"])
        def load(item):
            return health.small_json(c, item)
        top = health.contents(c, health.FOLDER)
        stage = children(top["round6-trajectories"])
        trained = load(stage["trained.json"])
        registered = load(stage["plan.json"])
        if (trained["steps"] != 17472 or set(trained["trials"]) != set(ARMS)
                or registered != trained["signature"] or registered["qc"] != top["prepared.json"]["sha256Checksum"]):
            raise ValueError("Incomplete sixth-round experiment")
        files = {"plan":"第六轮全量训练计划.md", "objective":"round6_supervision.py", "controller":"round6_train.py", "coverage":"round5_train.py",
                 "prior":"round2_contrast.py", "trainer":"trainer.py", "panel":"v10-round6-voices.json"}
        for k, name in files.items():
            if registered[k] != top[name]["sha256Checksum"]:
                raise IOError("Different release of " + name)
        recorded = load(top["prepared.json"])["records"]
        kept = {r["id"] for r in recorded if r["role"] == "train_full" and not r.get("reason")}
        dev_ids = {r["id"] for r in recorded if r["role"] == "dev_select" and not r.get("reason")}
        if kept & dev_ids or len(dev_ids)!=598 or len(kept)!=11640:
            raise ValueError("Wrong accepted data")
        orig = children(top["training"])
        paired, verified, curves = {}, {}, {}
        metrics, expected_truth = {}, None
        duration = load(stage["sadness-duration.json"])
        if (duration["code_sha256"]!=top["round6_epochs.py"]["sha256Checksum"]
                or set(duration["trials"])!=set(ARMS)):
            raise ValueError("The duration comparison differs from the saved source")
        for key in ARMS:
            arm, seed = key.split("-")
            work = children(stage[key])
            group = children(children(work["trials"])["full-full-" + seed])
            history = load(group["history.json"])
            original = children(orig["full-full-" + seed])
            done = load(group["complete.json"])
            diagnostics = duration["trials"][key]
            for tag, name, epoch in (("first","best-epoch-01.pt",1),("selected",done["best"]["file"],done["best"]["epoch"]),
                                     ("last","resume.pt",12)):
                if (diagnostics[tag]["epoch"]!=epoch or diagnostics[tag]["sha256"]!=group[name]["sha256Checksum"]):
                    raise ValueError("Duration assessment used another checkpoint")
            coverage = load(work["coverage.json"])
            export = load(work["export.json"])
            models = children(work["export"])
            if (done != trained["trials"][key] or done != coverage["result"] or done["trainable"] != 17070343
                    or (done["steps"], done["epochs"], len(history), len(coverage["epochs"])) != (4368,12,12,12)
                    or done["best"]["sha256"] != group[done["best"]["file"]]["sha256Checksum"]):
                raise ValueError("Invalid selected checkpoint: " + key)
            if (export != trained["exports"][key] or export["best"] != done["best"] or
                    (export["registered_arm"], export["seed"]) != (arm,int(seed))):
                raise ValueError("Invalid exported edition: " + key)
            for ext in ("onnx","pt"):
                if models["v10-dualpath-60hz."+ext]["sha256Checksum"] != export["export"][ext+"_sha256"]:
                    raise IOError("Cloud model hash mismatch: " + key)
            if sha(ROOT / "models" / (key+".onnx")) != export["export"]["onnx_sha256"]:
                raise IOError("Workstation model hash mismatch: " + key)
            metric = load(work["sadness-dev.json"])
            if sha(ROOT/key/"sadness-dev.json") != work["sadness-dev.json"]["sha256Checksum"] or (metric["arm"],metric["seed"])!=(arm,int(seed)):
                raise ValueError("Sixth-round metrics differ from Drive")
            truth = check_sadness(metric,dev_ids,done["best"])
            if expected_truth is not None and truth != expected_truth:
                raise ValueError("Arms did not evaluate identical reference trajectories")
            expected_truth = truth
            metrics[key] = {k:v for k,v in metric.items() if k!="cases"}
            curve = []
            for epoch, (entry, row) in enumerate(zip(coverage["epochs"], history), 1):
                name = f"epoch-{epoch:02d}-ids.json"
                item = group[name]
                if item["sha256Checksum"] != original[name]["sha256Checksum"] or item["sha256Checksum"] != entry["file_sha256"]:
                    raise IOError("Historical source order mismatch: " + key + " " + name)
                ids = load(item)
                h = hashlib.sha256("\n".join(ids).encode()).hexdigest()
                if len(ids) != 11640 or set(ids) != kept or h != entry["order_sha256"] or entry["distinct"] != len(kept):
                    raise ValueError("Lost or duplicated training source")
                if key.startswith("mean") and h != paired[seed,epoch]:
                    raise ValueError("Unmatched sampling across paired arms")
                paired[seed,epoch] = h
                if row["epoch"] != epoch or row["step"] != epoch*364 or row["coverage"] != 1:
                    raise ValueError("Invalid validated epoch")
                curve.append(dict(epoch=epoch, skill=row["dev"]["contrast_skill"], loss=row["mean_loss"]))
            if abs(max(x["skill"] for x in curve) - done["best"]["score"]) > 1e-9:
                raise ValueError("Reported best validation epoch differs")
            verified[key] = dict(best=done["best"], parameters=done["trainable"], steps=done["steps"],
                                 epochs=12, onnx=models["v10-dualpath-60hz.onnx"]["id"], pt=models["v10-dualpath-60hz.pt"]["id"],
                                 native_parity=export["export"]["onnx_max_delta"], onnx_sha256=export["export"]["onnx_sha256"])
            curves[key] = curve
        if load(stage["candidate-export.json"]) != trained["exports"][ARMS[0]] or sha(ROOT/"candidate.onnx") != verified[ARMS[0]]["onnx_sha256"]:
            raise ValueError("Blind candidate differs from fixed seed")
        comparisons = {}
        for seed in (8173,8174):
            trace, mean = (metrics[f"{arm}-{seed}"] for arm in ("trace","mean"))
            level, motion = (trace[n]/mean[n] for n in ("level_mae","motion_mae"))
            comparisons[str(seed)] = dict(level_ratio=level,motion_ratio=motion,passes=level<=.98 and motion<=1.02)
        if comparisons!=trained["paired_development"]:
            raise ValueError("Independent computation disagrees with the registered development endpoint")
        diagnostics = load(stage["sadness-dynamics.json"])
        if (diagnostics["code_sha256"] != top["round6_dynamics.py"]["sha256Checksum"]
                or set(diagnostics["models"]) != set(ARMS)|{"published"}
                or diagnostics["models"]["published"]["pt_sha256"] != registered["base"]):
            raise ValueError("The five-model movement check changed")
        for key in ARMS:
            row = diagnostics["models"][key]
            if row["pt_sha256"]!=trained["exports"][key]["export"]["pt_sha256"] or any(
                    not math.isclose(row[name],metrics[key][name],rel_tol=2e-5) for name in ("level_mae","motion_mae")):
                raise ValueError("Independent movement breakdown or checkpoint differs")
        fetch(c,stage["sadness-dynamics.json"],ROOT/"sadness-dynamics.json")
        fetch(c,stage["sadness-duration.json"],ROOT/"sadness-duration.json")
        report=dict(development=metrics,comparisons=comparisons,steps=17472, source_lists=48, distinct_per_epoch=11640, trials=verified, curves=curves,
                    folder=top["round6-trajectories"]["id"], training=stage["trained.json"]["id"], plan=top[files["plan"]]["id"],
                    verification_time=time.time())
    save(ROOT / "verified-training.json", report)
    print("Verified 48 complete lists, four checkpoints, eight model exports, 17472 updates", flush=True)


if __name__ == "__main__":
    verify()
