"""Prepare synchronized partner/character observations and labelled motions on the same clock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf
from scipy.spatial.transform import Rotation

from runtime.features import offline
from runtime.reaction_spec import Appraisal, BODY_LIMIT, FACE_IDS, JOINTS, MICRO_LIMIT, STRIDE, bounded_pose
from runtime.rig import FACE, ROOT
from training.fetch_reactions import CACHE

PREPARED = ROOT / ".cache/reaction-prepared"


def body_rotations(path):
    header, data = path.read_text(encoding="ascii").split("MOTION", 1)
    lines = data.strip().splitlines()
    frame_count = int(lines[0].split(":")[1])
    dt = float(lines[1].split(":")[1])
    if abs(dt - 1/30) > 0.00001:
        raise ValueError(f"Unexpected BVH clock in {path}")
    values = np.fromstring(" ".join(lines[2:]), sep=" ", dtype=np.float64).reshape(frame_count, -1)
    start, joint = 0, ""
    selected = {}
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] in ("ROOT", "JOINT"):
            joint = parts[1]
        elif parts[0] == "CHANNELS":
            channels = parts[2:]
            rot = [(start+i, name[0]) for i, name in enumerate(channels) if name.endswith("rotation")]
            if joint in JOINTS:
                order = "".join(axis for _,axis in rot)
                reference = Rotation.from_euler(order, values[:, [i for i,_ in rot]], degrees=True)
                selected[joint] = (reference[0].inv() * reference).as_rotvec()
            start += len(channels)
    if start != values.shape[1]:
        raise ValueError(f"BVH channels do not match {path}")
    return np.column_stack([selected[j] for j in JOINTS]).astype("f")


def group_labels(body, face):
    smooth = np.empty_like(face)
    smooth[0] = face[0]
    for i in range(1, len(face)):
        smooth[i] = 0.22 * face[i] + 0.78 * smooth[i-1]
    body = body / BODY_LIMIT
    micro = (face - smooth) / MICRO_LIMIT
    pose = bounded_pose(body, smooth, micro)
    def speed(a):
        return np.max(np.abs(np.diff(a, axis=0, prepend=a[:1])), axis=1)
    activity = np.column_stack((speed(body) > 0.024, speed(smooth) > 0.016,
                                np.max(abs(face - smooth), axis=1) > 0.035))
    remaining = np.zeros_like(activity, dtype="f")
    for i in range(len(activity)-1, -1, -1):
        prev = remaining[i+1] if i+1 < len(activity) else 0
        remaining[i] = np.where(activity[i], np.minimum(prev + 1/30, 1.0), 0.0)
    return pose, activity.astype("f"), remaining


def paired_features(other, own, words_other=(), words_own=(), intent=None):
    state = Appraisal(intent) if intent is not None else Appraisal()
    c_other = {r["frame"]: r["affect"] for r in words_other}
    c_self = {r["frame"]: r["affect"] for r in words_own}
    return np.stack([state.step(a, b, c_other.get(i), c_self.get(i)) for i,(a,b) in enumerate(zip(other, own))])


def prepare_pair(row, with_words=False):
    from runtime.reaction_words import recognize_commits
    tracks = []
    for actor in row["actors"]:
        name = f"{row['day']}_{actor}_{row['scenario']}"
        pcm, rate = sf.read(CACHE / "wav" / (name+".wav"), dtype="float32")
        face = np.load(CACHE / "face_arkit" / (name+".npy"), allow_pickle=False).astype("f")
        body = body_rotations(CACHE / "bvhs" / (name+".bvh"))
        audio = offline(pcm, rate)
        lengths = (len(audio), len(face), len(body))
        if face.ndim != 2 or face.shape[1] != len(FACE) or max(lengths)-min(lengths) > 6:
            raise ValueError(f"Unaligned recording {name}: {audio.shape}, {face.shape}, {body.shape}")
        if not np.isfinite(face).all() or not np.isfinite(body).all():
            raise ValueError(f"Nonfinite capture {name}")
        events = recognize_commits(pcm, rate, audio) if with_words else []
        tracks.append((audio, face[:, FACE_IDS], body, events))
    n = min(len(arr) for track in tracks for arr in track[:3])
    if max(len(arr) for track in tracks for arr in track[:3]) - n > 6:
        raise ValueError(f"Role clocks diverge in {row['id']}")
    out = {}
    for i,(audio,face,body,events) in enumerate(tracks):
        other = tracks[1-i]
        x = paired_features(other[0][:n], audio[:n], other[3], events)
        pose, gate, duration = group_labels(body[:n], face[:n])
        for key, arr in (("x",x), ("pose",pose), ("gate",gate), ("duration",duration)):
            out[f"{key}{i}"] = arr[::STRIDE].astype("float16")
        out[f"words{i}"] = np.asarray(json.dumps(events,ensure_ascii=False))
    target = PREPARED / (row["id"]+".npz")
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(target)
    return {**row, "file":target.name, "frames30":n, "sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
            "commits":sum(len(t[3]) for t in tracks),
            "source_lengths30":[[len(arr) for arr in track[:3]] for track in tracks]}


def prepare(with_words=False):
    PREPARED.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((CACHE / "selection.json").read_text("utf8"))
    if with_words:
        from runtime.reaction_words import language_tools
        language_tools()
    records = []
    with ThreadPoolExecutor(2 if with_words else 4) as pool:
        for rec in pool.map(lambda r: prepare_pair(r, with_words), manifest["records"]):
            records.append(rec)
            print(rec["id"],rec["split"],rec["frames30"],rec["commits"],flush=True)
    for split in ("train","val","test"):
        here = [r for r in records if r["split"] == split]
        rest = [r for r in records if r["split"] != split]
        assert {a for r in here for a in r["actors"]}.isdisjoint(a for r in rest for a in r["actors"])
        assert {r["scenario"] for r in here}.isdisjoint(r["scenario"] for r in rest)
    target = PREPARED / "manifest.json"
    target.write_text(json.dumps({"source":manifest["source"],"revision":manifest["revision"],
        "license":manifest["license"],"word_cues":with_words,"stride":STRIDE,"records":records}, indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-words", action="store_true")
    prepare(parser.parse_args().with_words)
