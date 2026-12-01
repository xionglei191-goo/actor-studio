"""Independently verify the four persisted L4 trials against the signed sources in private Drive."""

import hashlib
import json
import time

import health
from round3_watch import save


ROOT = health.HOME / "round5"
ARMS = ("camera-8173","identity-8173","camera-8174","identity-8174")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify():
    with health.drive.session() as c:
        health.drive.check_account(c)
        def children(item):
            return health.contents(c, item["id"])
        def load(item):
            return health.small_json(c, item)
        top = health.contents(c, health.FOLDER)
        stage = children(top["round5-camera"])
        trained = load(stage["trained.json"])
        registered = load(stage["plan.json"])
        if (trained["steps"] != 17472 or set(trained["trials"]) != set(ARMS)
                or registered != trained["signature"] or registered["qc"] != top["prepared.json"]["sha256Checksum"]):
            raise ValueError("Incomplete fifth-round experiment")
        files = {"plan":"第五轮全量训练计划.md", "objective":"round5_objective.py", "controller":"round5_train.py",
                 "prior":"round2_contrast.py", "trainer":"trainer.py", "response":"round5-driver-response.json"}
        for k, name in files.items():
            if registered[k] != top[name]["sha256Checksum"]:
                raise IOError("Different release of " + name)
        recorded = load(top["prepared.json"])["records"]
        kept = {r["id"] for r in recorded if r["role"] == "train_full" and not r.get("reason")}
        if len(kept) != 11640:
            raise ValueError("Wrong accepted data")
        orig = children(top["training"])
        paired, verified, curves = {}, {}, {}
        for key in ARMS:
            arm, seed = key.split("-")
            work = children(stage[key])
            group = children(children(work["trials"])["full-full-" + seed])
            history = load(group["history.json"])
            original = children(orig["full-full-" + seed])
            done = load(group["complete.json"])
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
                if key.startswith("identity") and h != paired[seed,epoch]:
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
        report=dict(steps=17472, source_lists=48, distinct_per_epoch=11640, trials=verified, curves=curves,
                    folder=top["round5-camera"]["id"], training=stage["trained.json"]["id"], plan=top[files["plan"]]["id"],
                    verification_time=time.time())
    save(ROOT / "verified-training.json", report)
    print("Verified 48 complete lists, four checkpoints, eight model exports, 17472 updates", flush=True)


if __name__ == "__main__":
    verify()
