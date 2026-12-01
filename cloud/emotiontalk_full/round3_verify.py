"""Collect completed third-round trial measurements and verify the published full-data coverage."""

import health
from round3_watch import HOME, fetch, save


def main():
    with health.drive.session() as client:
        health.drive.check_account(client)
        root = health.contents(client, health.FOLDER)

        def children(entry):
            return health.contents(client, entry["id"])

        stage = children(root["round3-supervised"])
        release = health.small_json(client, stage["result.json"])
        originals = children(root["training"])
        prepared = health.small_json(client, root["prepared.json"])
        if release["qc_sha256"] != root["prepared.json"]["sha256Checksum"]:
            raise IOError("The result and its input quality-control record refer to different releases")
        expected = {row["id"] for row in prepared["records"] if row["role"] == "train_full" and not row.get("reason")}
        if len(expected) != 11640:
            raise ValueError("Unexpected full training cohort")
        trials, validated_orders = [], set()
        for arm, evaluations in release["evaluations"].items():
            experiments = children(children(stage[arm])["trials"])
            seeds = [e["seed"] for e in evaluations]
            if seeds != ([8173, 8174, 8175] if evaluations[0]["single_seed_gate"] else [8173]):
                raise ValueError("Third-round repetitions differ from the registered rule")
            for evaluation in evaluations:
                seed = evaluation["seed"]
                name = f"full-full-{seed}"
                trial = children(experiments[name])
                original = children(originals[name])
                complete = health.small_json(client, trial["complete.json"])
                if (complete["steps"], complete["epochs"], complete["unique_per_epoch"], complete["trainable"]) != (4368, 12, 11640, 17070343):
                    raise ValueError("Incomplete full-parameter training")
                epochs = []
                for epoch in range(1, 13):
                    file = f"epoch-{epoch:02d}-ids.json"
                    order_sha = trial[file]["sha256Checksum"]
                    if original[file]["sha256Checksum"] != order_sha:
                        raise ValueError(f"Incomplete or unpaired coverage for {arm}/{seed}, epoch {epoch}")
                    if order_sha not in validated_orders:
                        ids = health.small_json(client, trial[file])
                        if len(ids) != len(expected) or set(ids) != expected:
                            raise ValueError(f"Incomplete or repeated samples for {arm}/{seed}, epoch {epoch}")
                        validated_orders.add(order_sha)
                    epochs.append(order_sha)
                detail = health.small_json(client, trial["paired-evaluation.json"])
                if any(detail[key] != value for key, value in evaluation.items()):
                    raise IOError("Trial metrics differ from the final selection receipt")
                local = HOME / "trials" / arm / str(seed)
                for file in ("config.json", "complete.json", "paired-evaluation.json", "history.json"):
                    fetch(client, trial[file], local / file)
                trials.append(dict(arm=arm, seed=seed, steps=complete["steps"], parameters=complete["trainable"],
                                   unique_per_epoch=len(expected), coverage_sha256=epochs,
                                   development_evaluation_id=trial["paired-evaluation.json"]["id"], history_id=trial["history.json"]["id"]))
        extra = {}
        context_sha = None
        if "short-window-audit" in stage:
            audits = children(stage["short-window-audit"])
            if "result.json" in audits:
                item = audits["result.json"]
                assessment = health.small_json(client, item)
                if (assessment["reference_actors"], assessment["observed"], assessment["signature"]["qc_sha256"]) != (13, 392, release["qc_sha256"]):
                    raise ValueError("Short-clip measurements differ from the registered cohort")
                fetch(client, item, HOME / "short-window-audit.json")
                extra["short_clip_audit_id"] = item["id"]
                if "context-lengths" in audits:
                    context_files = children(audits["context-lengths"])
                    context = context_files["result.json"]
                    detail = health.small_json(client, context)
                    table = detail["coverage"]
                    counts = [r["count"] for r in table]
                    if (detail["signature"]["source_sha256"] != item["sha256Checksum"] or detail["examined"] != 392 or
                            [r["context_frames"] for r in table] != [0, 8, 16, 24, 32] or counts != sorted(counts, reverse=True) or
                            (counts[0], counts[-1]) != (assessment["clips_with_at_least_12_real_frames"], 0)):
                        raise ValueError("The context-length comparison differs from the source audit")
                    fetch(client, context, HOME / "context-lengths.json")
                    extra["real_context_lengths_id"] = context["id"]
                    context_sha = context["sha256Checksum"]
        if "postselection-temporal.json" in stage:
            item = stage["postselection-temporal.json"]
            timing = health.small_json(client, item)
            if timing["selection_sha256"] != stage["result.json"]["sha256Checksum"] or (timing["clips"], timing["pairs"]) != (598, 13794):
                raise ValueError("The temporal diagnostic used a different selection or different time pairs")
            fetch(client, item, HOME / "postselection-temporal.json")
            extra["temporal_diagnostic_id"] = item["id"]
        if "context-inference.json" in stage:
            item = stage["context-inference.json"]
            inference = health.small_json(client, item)
            if (not context_sha or inference["signature"]["availability_sha256"] != context_sha or
                    inference["signature"]["qc_sha256"] != release["qc_sha256"] or inference["previous_frames"] != [32, 24, 16, 8] or
                    (inference["clips"], inference["per_clip"], inference["evaluated_windows"]) != (598, 48, 28704)):
                raise ValueError("The shortened-input diagnostic used a different cohort or frame budget")
            fetch(client, item, HOME / "context-inference.json")
            extra["context_inference_id"] = item["id"]
        save(HOME / "v10-round3-coverage.json", dict(result_id=stage["result.json"]["id"], result_sha256=stage["result.json"]["sha256Checksum"],
             qc_sha256=release["qc_sha256"], verified_epochs=sum(len(row["coverage_sha256"]) for row in trials), trials=trials, **extra))


if __name__ == "__main__":
    main()
