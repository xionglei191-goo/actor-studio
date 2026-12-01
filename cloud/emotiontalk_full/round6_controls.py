"""Compare the five frozen-driver outputs on the same speech after unblinding."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


EMOTIONS = ("neutral", "anger", "sadness")
CUES = ("browInnerUp", "browOuterUp", "browDown", "eyeSquint", "mouthFrown", "mouthSmile")
ARMS = ("published", "trace-8173", "mean-8173", "trace-8174", "mean-8174")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sequences(job, items):
    displayed = set(job["settings"]["images"])
    by_id = {item["anonymous"]: item["emotion"] for item in items}
    poses = {label: [] for label in EMOTIONS}
    clocks = {label: [] for label in EMOTIONS}
    for row in job["samples"]:
        name = row["label"]
        ident = name.split("-", 1)[0]
        if ident not in by_id or name not in displayed:
            continue
        label = by_id[ident]
        packet = row["packet"]
        if name != f"{ident}-{len(poses[label]):04d}":
            raise ValueError("Missing or reordered frame")
        poses[label].append(packet["l2_face"])
        clocks[label].append((packet["clock"]["sample_index"], packet["clock"]["sample_rate"]))
    if not clocks["neutral"] or any(v != clocks["neutral"] for v in clocks.values()):
        raise ValueError("Emotion conditions used different speech clocks")
    return {k: np.array(v) for k, v in poses.items()}, clocks["neutral"]


def measure(root, arm):
    ext = root / "external"
    ready = read(ext / "review-ready.json")
    verdict = read(ext / "ballots/summary.json")
    if "registered_endpoints" not in verdict or sha(ext / "ballots/silent.csv") != verdict["votes_sha256"]:
        raise ValueError("Complete the registered blind assessment first")
    if sha(ext / "voices/voices.json") != ready["voices_sha256"]:
        raise ValueError("Different speech panel")
    stage = root.parent / "round2/animated/organizer/replay-runtime"
    sys.path[:0] = [str(stage / "cloud/emotiontalk_full"), str(stage)]
    import round2_animated as frozen

    if Path(frozen.__file__).resolve().parents[2] != stage.resolve():
        raise ValueError("The native evaluation runtime is required")
    rp = frozen.rp
    driver = hashlib.sha256(json.dumps(rp.driver_files(), sort_keys=True).encode()).hexdigest()
    if driver != ready["driver_sha256"]:
        raise ValueError("Frozen driver changed")
    model = rp.V10_PERF_ONNX if arm == "published" else root / "models" / (arm + ".onnx")
    model_hash = sha(model)
    expected = (ready["control_sha256"] if arm == "published"
                else read(root / arm / "export.json")["export"]["onnx_sha256"])
    if model_hash != expected or arm == "trace-8173" and model_hash != ready["candidate_sha256"]:
        raise ValueError("Wrong exported model")
    edition = "candidate" if arm == "trace-8173" else "published"
    compare_poses = arm in ("published", "trace-8173")
    key = read(ext / "organizer/key.json")
    face = read(stage / "assets/rig.json")["face"]
    groups = {cue: [i for i, ch in enumerate(face) if ch.startswith(cue)] for cue in CUES}
    if [len(v) for v in groups.values()] != [1, 2, 2, 2, 2, 2]:
        raise ValueError("Different face rig")
    frozen.torch.set_num_threads(2)
    engine = rp.V10PerformanceEngine(perf_onnx=model)
    rp.serve.get_v10_engine = lambda: engine
    rp.serve.encoder = rp.serve.Semantics()
    rp.serve.director = rp.serve.ActionDirector(rp.serve.encoder)
    choices = rp.primary_choices()
    rows, max_error = [], 0.
    for voice in read(ext / "voices/voices.json")["voices"]:
        recording = voice["source_id"]
        items = [r for r in key if r["edition"] == edition and r["voice"] == recording and r["emotion"] in EMOTIONS]
        if len(items) != 3 or sha(ext / "voices" / voice["file"]) != voice["sha256"]:
            raise ValueError("Wrong voice or emotion condition")
        ref, ref_clock = sequences(read(ext / "organizer" / edition / recording / "camera-job.json"), items)
        wav = rp.PCM(ext / "voices" / voice["file"])
        job, _, count = frozen.make_job(items, voice["text"], wav, choices)
        seq, clock = sequences(job, items)
        if count != len(ref_clock) or clock != ref_clock:
            raise ValueError("Replay and native movie clocks differ")
        if compare_poses:
            max_error = max(max_error, *(float(np.max(np.abs(seq[k] - ref[k]))) for k in EMOTIONS))
        values = {label: {cue: float(curve[:, ix].mean()) for cue, ix in groups.items()}
                  for label, curve in seq.items()}
        rows.append(dict(recording=recording, speaker=voice["speaker"], frames=count, values=values))
    if max_error > 1e-6 or len(rows) != 12 or len({r["speaker"] for r in rows}) != 6:
        raise ValueError(f"Native replay reference differs, maximum error {max_error:.6g}")
    if 7 * sum(r["frames"] for r in rows) != ready["verified_frames"] // 2:
        raise ValueError("Timing differs from the primary review")
    contrasts = {emo: {cue: float(np.mean([r["values"][emo][cue] - r["values"]["neutral"][cue]
                                           for r in rows])) for cue in CUES} for emo in ("anger", "sadness")}
    dest = root / "playback-audit" / (arm + ".json")
    dest.parent.mkdir(exist_ok=True)
    out = dict(arm=arm, model_sha256=model_hash, driver_sha256=driver, panel_sha256=ready["voices_sha256"],
               code_sha256=sha(Path(__file__)), verified_against_rendered_pose=compare_poses,
               max_native_pose_error=max_error if compare_poses else None, contrasts=contrasts, recordings=rows)
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(dest)
    print(arm, "12 recordings, 3 conditions", contrasts["sadness"]["browInnerUp"], flush=True)


if __name__ == "__main__":
    if sys.argv[2] not in ARMS:
        raise ValueError("Unknown edition")
    measure(Path(sys.argv[1]).resolve(), sys.argv[2])
