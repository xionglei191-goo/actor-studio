"""Build a small, speaker-separated V10 expression pilot from EmotionTalk utterances."""

from collections import Counter, defaultdict, deque
import csv
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time
import unicodedata
import zipfile

import numpy as np

from runtime.features import offline
from runtime.rig import FACE
from training.v10_capture_affect.data import REGIONS, read, write


HF_REV = "adbc17fc944e8cf2873643906160c6ca0259ab61"
LABEL_REV = "1b69c059efc3b5448b25897d1c8b716ba4da32c3"
CLASSES = {"neutral": "neutral", "fearful": "fear", "surprised": "surprise"}
PROFILES = {"quick": {"train": 5, "dev": 2, "test": 2}, "pilot": {"train": 40, "dev": 10, "test": 10}}
SPLITS = {"G00001": "dev", "G00012": "dev", "G00003": "test", "G00015": "test"}
SOURCES = {"Multimodal.tar": 21294498304, "Video.tar": 526286, "Audio.tar": 14811722752}
CLIP_ID = re.compile(r"G\d{5}_\d+_\d+_\d+", re.I)
VIDEO = {".mp4", ".m4v", ".avi", ".mov", ".mkv", ".webm"}
AUDIO = {".wav", ".flac", ".m4a"}


def clip_id(value):
    match = CLIP_ID.search(Path(str(value).replace("\\", "/")).name)
    return match.group().upper() if match else None


def annotations(folder):
    def table(name, key):
        with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            result = {}
            for row in csv.DictReader(stream):
                uid = clip_id(row[key])
                if not uid or uid in result:
                    raise ValueError(f"Duplicate or invalid utterance in {name}: {row[key]}")
                result[uid] = row
            return result

    visual, multi, texts = table("video", "file_name"), table("mm", "file_name"), table("transcription", "name")
    by_text = defaultdict(set)
    rows = []
    for uid, face in visual.items():
        group = uid.split("_")[0]
        part = SPLITS.get(group, "train")
        transcript = texts.get(uid, {}).get("chinese", "").strip()
        clean = re.sub(r"\[[^\]]*\]", "", unicodedata.normalize("NFKC", transcript))
        clean = "".join(c for c in clean.casefold() if c.isalnum())
        if not clean:
            continue
        by_text[clean].add(part)
        label = CLASSES.get(face["emotion"])
        if label and multi.get(uid, {}).get("emotion") == face["emotion"]:
            # EmotionTalk appendix A.1 defines the third field as its cross-session speaker ID.
            rows.append(dict(id=uid, part=part, group=group, speaker=uid.split("_")[2], label=label, script=clean))
    return [r for r in rows if len(by_text[r["script"]]) == 1]


def planned(rows, profile):
    """Round-robin across recording groups, with deterministic spare clips for missing tracks."""
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        buckets[row["part"], row["label"]][row["group"]].append(row)
    result = []
    for (part, label), groups in sorted(buckets.items()):
        queues = []
        for group, clips in sorted(groups.items()):
            key = lambda r: hashlib.sha256(("emotiontalk-v1/" + r["id"]).encode()).digest()
            queues.append(deque(sorted(clips, key=key)))
        limit = PROFILES[profile][part] * 4 + 4
        for _ in range(limit):
            queues = [q for q in queues if q]
            if not queues:
                break
            queue = queues.pop(0)
            result.append(queue.popleft())
            queues.append(queue)
    return result


def stage(archive, rows, cache):
    """Scan a release archive once. Only requested media are written, under locally chosen names."""
    requested = {r["id"] for r in rows}
    raw = cache / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    media = {}

    def handle(name, size, stream, depth):
        path = Path(name.replace("\\", "/"))
        uid, suffix = clip_id(name), path.suffix.lower()
        if name.lower().endswith((".tar", ".tar.gz", ".tgz")) and depth == 0:
            with tarfile.open(fileobj=stream, mode="r|*") as nested:
                walk(nested, depth + 1)
        elif uid in requested and suffix in VIDEO | AUDIO and size > 0:
            kind = "video" if suffix in VIDEO else "audio"
            key = (uid, kind)
            target = raw / (uid + suffix)
            # The target-speaker crop takes precedence when both views are distributed.
            priority = int("subvideo-tgt" in name.lower() or "subvideo_tgt" in name.lower())
            if key in media:
                previous_priority, previous_name = media[key]
                if priority == previous_priority and previous_name != name:
                    raise ValueError(f"Ambiguous {kind} for {uid}: {previous_name}, {name}")
                if priority <= previous_priority:
                    return
            with target.with_suffix(suffix + ".part").open("wb") as out:
                shutil.copyfileobj(stream, out, length=2**20)
            target.with_suffix(suffix + ".part").replace(target)
            media[key] = (priority, name)
            if kind == "video":
                # If source extensions differ, keep an explicit pointer to the preferred stream.
                (raw / (uid + ".video")).write_text(target.name, encoding="utf8")

    def walk(tar, depth):
        for item in tar:
            if item.isfile():
                with tar.extractfile(item) as stream:
                    handle(item.name, item.size, stream, depth)

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if not item.is_dir():
                    with z.open(item) as stream:
                        handle(item.filename, item.file_size, stream, 0)
    else:
        with tarfile.open(archive, "r|*", bufsize=1024**2) as tar:
            walk(tar, 0)
    counts = dict(Counter(k[1] for k in media))
    print(Path(archive).name, counts, flush=True)
    return counts


def video_file(raw, uid):
    pointer = raw / (uid + ".video")
    return raw / pointer.read_text(encoding="utf8") if pointer.is_file() else None


class MissingAudio(ValueError):
    pass


def ffmpeg_path():
    path = shutil.which("ffmpeg")
    if path:
        return path
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def track(video, audio_source, task, output):
    """Align both streams at 30 Hz. Only voiced frames with one visible face enter the loss."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    ff = [ffmpeg_path(), "-nostdin", "-v", "error", "-threads", "2", "-copyts", "-start_at_zero", "-i"]
    sound = subprocess.run(ff + [str(audio_source or video), "-map", "0:a:0", "-af",
                           "aresample=16000:async=1:first_pts=0", "-ac", "1", "-f", "f32le", "pipe:1"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if sound.returncode:
        message = sound.stderr.decode(errors="replace")[-300:]
        if "matches no streams" in message or "does not contain any stream" in message:
            raise MissingAudio("No audio stream. Supply the matching Audio.tar.") from None
        raise ValueError("Audio decode failed: " + message)
    pcm = np.frombuffer(sound.stdout, "<f4")
    if len(pcm) < 16000:
        raise ValueError("Less than one second of audio")
    audio = offline(pcm, 16000)
    size = 384
    filters = f"fps=30:start_time=0,scale={size}:{size}:force_original_aspect_ratio=decrease,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
    command = ff + [str(video), "-map", "0:v:0", "-an", "-vf", filters, "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(task)),
                                           running_mode=vision.RunningMode.VIDEO, num_faces=2,
                                           output_face_blendshapes=True)
    values, visible, ambiguous = [], [], 0
    with vision.FaceLandmarker.create_from_options(options) as detector, subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            while data := process.stdout.read(size * size * 3):
                if len(data) != size * size * 3:
                    raise ValueError("Incomplete video frame")
                pixels = np.frombuffer(data, np.uint8).reshape(size, size, 3)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
                observed = detector.detect_for_video(image, round(len(values) * 1000 / 30)).face_blendshapes
                visible.append(len(observed) == 1)
                ambiguous += int(len(observed) > 1)
                if len(observed) == 1:
                    coeff = {c.category_name: c.score for c in observed[0]}
                    values.append([coeff[k] for k in FACE])
                else:
                    values.append([0.0] * len(FACE))
            if process.wait():
                raise ValueError("Video decode failed")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
    n = min(len(audio), len(values))
    if not n or abs(len(audio) - len(values)) > 6:
        raise ValueError(f"Audio/video duration mismatch ({len(audio)}/{len(values)} frames)")
    if ambiguous or np.mean(visible[:n]) < 0.75:
        raise ValueError(f"Target face ambiguous or poorly visible ({ambiguous} multiple-face frames)")
    rms = 10 ** (audio[:n, 64] - 2)
    speech = (rms > max(0.001, float(np.quantile(rms, .9)) * .12)) & np.asarray(visible[:n])
    if np.count_nonzero(speech[32:]) < 12:
        raise ValueError("Fewer than 12 usable speech frames after the V10 warm-up")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".part")
    with tmp.open("wb") as out:
        np.savez_compressed(out, audio=audio[:n], face=np.asarray(values[:n], dtype="f4"), speech=speech)
    tmp.replace(output)
    return {"frames": n, "voiced": int(speech.sum()), "single_face_fraction": float(np.mean(visible[:n]))}


def prepare(rows, profile, cache, task, fetch_audio=None):
    limits = PROFILES[profile]
    report = cache / "reports" / profile
    raw = cache / "raw"
    rejected, accepted = [], []
    ownership, counts = {}, Counter()
    used_pairs = defaultdict(Counter)
    audio_attempted = False
    started = time.monotonic()
    for part in ("test", "dev", "train"):
        for label in CLASSES.values():
            pool = [r for r in rows if (r["part"], r["label"]) == (part, label)]
            while pool and counts[part, label] < limits[part]:
                # Give each held-out expression a neutral reference for the same individual.
                def priority(r):
                    sp = r["speaker"]
                    return (0 if label == "neutral" or used_pairs[part, "neutral"][sp] else 1,
                            used_pairs[part, label][sp])
                idx = min(range(len(pool)), key=lambda i: priority(pool[i]))
                r = pool.pop(idx)
                uid = r["id"]
                actor = r["speaker"]
                if ownership.get(actor, part) != part or (label != "neutral" and not used_pairs[part, "neutral"][actor]):
                    continue
                dest = cache / "prepared" / (uid + ".npz")
                meta = dest.with_suffix(".json")
                if dest.is_file() and meta.is_file():
                    result = read(meta)
                else:
                    video = video_file(raw, uid)
                    if not video:
                        rejected.append({"id": uid, "reason": "missing video"})
                        continue
                    def extract():
                        audio = next((f for f in sorted(raw.glob(uid + ".*")) if f.suffix in AUDIO), None)
                        return track(video, audio, task, dest)
                    try:
                        try:
                            result = extract()
                        except MissingAudio:
                            if fetch_audio is None or audio_attempted:
                                raise
                            fetch_audio()
                            audio_attempted = True
                            result = extract()
                    except ValueError as e:
                        rejected.append({"id": uid, "reason": str(e)})
                        continue
                    write(meta, result)
                ownership[actor] = part
                used_pairs[part, label][actor] += 1
                counts[part, label] += 1
                accepted.append(dict(r, file=dest.name, **result))
                if len(accepted) % 10 == 0:
                    minutes = (time.monotonic() - started) / 60
                    print(f"{len(accepted)} usable clips in {minutes:.1f} min", flush=True)
    write(report / "rejected.json", rejected)
    count_table = {part: {label: counts[part, label] for label in CLASSES.values()} for part in limits}
    write(report / "coverage.json", dict(counts=count_table, goals=limits, speaker_split=ownership,
          annotated_candidates=len(rows), seconds=round(time.monotonic()-started, 2)))
    print("Usable clips:", count_table, flush=True)
    if any(counts[p, l] < 1 for p in limits for l in CLASSES.values()):
        raise ValueError(f"Missing a class or speaker-linked neutral example. Inspect {report}/coverage.json and rejected.json.")
    if any(counts[p, l] < limits[p] for p in limits for l in CLASSES.values()):
        print("A quota was not filled. The measured counts above are used.", flush=True)
    write(report / "prepared.json", accepted)
    write(report / "mapping.json", {"retained": [n for n in FACE if n.startswith(REGIONS)],
          "source": "MediaPipe face blendshapes from single-face voiced video frames"})
    return report
