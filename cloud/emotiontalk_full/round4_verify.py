"""Verify the fourth-round coverage, model exports, development scores and locked camera results in Drive."""

import hashlib
import json
from pathlib import Path

import health
from round3_watch import save


ROOT = health.HOME / "round4"
ARMS = ("cue", "timing", "context-control", "context-new")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ordered(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def main():
    with health.drive.session() as c:
        health.drive.check_account(c)
        def children(e):
            return health.contents(c, e["id"])
        def load(e):
            return health.small_json(c, e)
        root = health.contents(c, health.FOLDER)
        stage = children(root["round4-expression"])
        trained = load(stage["trained.json"])
        evaluation = load(stage["assessment.json"])
        signature = load(stage["plan.json"])
        expected_qc = "5477eaafae94c40a9d41023133f8046eabd90413dd2f88bc0e6dae7ca9b5b55c"
        if (signature["qc"], root["prepared.json"]["sha256Checksum"], evaluation["training_sha256"]) != (
                expected_qc, expected_qc, stage["trained.json"]["sha256Checksum"]):
            raise IOError("Wrong training, assessment or data release")
        if (signature != trained["signature"] or signature["plan"] != root["第四轮全量训练计划.md"]["sha256Checksum"]
                or trained["steps"] != 17640 or trained["trials"] != evaluation["trials"]):
            raise ValueError("Plan or training budget mismatch")
        members = load(root["prepared.json"])["records"]
        kept = {r["id"] for r in members if r["role"] == "train_full" and not r.get("reason")}
        short_source = children(stage["short-tracks"])["result.json"]
        short = load(short_source)
        eligible = {}
        delivered = children(stage["short-tracks"])
        for bundle in short["shards"]:
            if bundle["sha256"] != delivered[bundle["name"]]["sha256Checksum"]:
                raise ValueError("Corrupt short trajectory archive")
            eligible.update(bundle["features"])
        pairs = load(stage["pairs.json"])
        slots = {p["slot"]: p for p in pairs["pairs"]}
        if (len(kept), len(slots), short["controls"], short["actors"], len(eligible)) != (11640, 227, 13, 13, 227):
            raise ValueError("Different source coverage")
        if (pairs["source_sha"] != short_source["sha256Checksum"] or {p["new"] for p in slots.values()} != set(eligible)
                or {p["old"] for p in slots.values()} - kept or set(eligible) & kept):
            raise ValueError("Wrong short experimental or control cohort")
        original = children(children(root["training"])["full-full-8173"])
        comparisons, receipts = {}, {}
        for arm in ARMS:
            contents = children(stage[arm])
            trial = children(children(contents["trials"])["full-full-8173"])
            coverage = load(contents["coverage.json"])
            report = load(trial["complete.json"])
            if coverage["result"] != report or report != trained["trials"][arm] or trial[report["best"]["file"]]["sha256Checksum"] != report["best"]["sha256"]:
                raise IOError("Stored training completion or selected checkpoint differs")
            extra = arm.startswith("context-")
            steps = 4452 if extra else 4368
            if (report["trainable"], report["epochs"], report["steps"], len(coverage["epochs"])) != (17070343, 12, steps, 12):
                raise ValueError("Incomplete full-parameter trial")
            for i, entry in enumerate(coverage["epochs"], 1):
                name = f"epoch-{i:02d}-ids.json"
                source = trial[name]
                if not extra and source["sha256Checksum"] != original[name]["sha256Checksum"]:
                    raise IOError("Baseline source order differs")
                if arm == "context-new" and comparisons[i] != source["sha256Checksum"]:
                    raise IOError("Paired short slot orders differ")
                ids = load(source)
                expected = kept | set(slots) if extra else kept
                if len(ids) != len(expected) or set(ids) != expected or ordered(ids) != entry["slot_order_sha256"]:
                    raise ValueError("Lost or duplicated epoch sources")
                if extra:
                    key = "old" if arm == "context-control" else "new"
                    actual = [slots[uid][key] if uid in slots else uid for uid in ids]
                    short_ids = [slots[uid][key] for uid in ids if uid in slots]
                    if ordered(actual) != entry["source_order_sha256"] or ordered(short_ids) != entry["short_order_sha256"]:
                        raise IOError("Short source IDs differ from the recorded optimizer inputs")
                    comparisons[i] = source["sha256Checksum"]
            history = load(trial["history.json"])
            curve = [dict(epoch=h["epoch"], step=h["step"], train_loss=h["mean_loss"], validation_skill=h["dev"]["contrast_skill"])
                     for h in history]
            if (len(curve) != 12 or [p["epoch"] for p in curve] != list(range(1, 13))
                    or any(h["coverage"] != 1 for h in history) or curve[-1]["step"] != steps
                    or abs(max(h["validation_skill"] for h in curve) - report["best"]["score"]) > 1e-8):
                raise ValueError("Validation trajectory differs from the selected checkpoint")
            receipts[arm] = dict(coverage=contents["coverage.json"]["id"], best=report["best"], steps=steps, curve=curve)
        candidate = children(stage["candidate"])
        export = load(stage["cue-export.json"])
        if (export["best"] != receipts["cue"]["best"] or export["export"]["onnx_sha256"] != digest(ROOT / "candidate.onnx")
                or any(candidate["v10-dualpath-60hz." + ext]["sha256Checksum"] != export["export"][ext + "_sha256"] for ext in ("pt", "onnx"))):
            raise IOError("Release checkpoint or one of its exported formats changed")
        result = dict(folder=root["round4-expression"]["id"], written_plan=root["第四轮全量训练计划.md"]["id"],
                      assessment=stage["assessment.json"]["id"], training=stage["trained.json"]["id"], raw_short=short_source["id"],
                      trials=receipts, source_slots=227, original_cohort=11640, total_steps=trained["steps"],
                      onnx=candidate["v10-dualpath-60hz.onnx"]["id"], onnx_sha256=export["export"]["onnx_sha256"])
    save(ROOT / "verified-training.json", result)
    print(json.dumps({k: result[k] for k in ("total_steps", "original_cohort", "source_slots", "assessment")}))


if __name__ == "__main__":
    main()
