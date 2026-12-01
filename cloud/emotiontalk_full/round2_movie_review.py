"""Prepare blinded views, lock one AI ballot per animation, then compare the two editions."""

import argparse
from collections import Counter
import csv
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import time
import unicodedata
import zipfile

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


LABELS = {"neutral": "中性", "joy": "喜悦", "anger": "愤怒", "sadness": "悲伤",
          "surprise": "惊讶", "fear": "恐惧", "disgust": "厌恶"}
IDS = [f"A{i:03d}" for i in range(1, 169)]


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ready(root):
    rec = read(root / "review-ready.json")
    if rec["movies"] != 168 or rec["recordings"] != 12 or rec["speakers"] != 6:
        raise ValueError("The complete matched review set is required")


def blind_movies(root):
    return root / "blind-movies"


def prepare_ballot_ids(root):
    """Give the evaluator a fresh anonymous order, independent of the render queue and its logs."""
    private = root / "organizer"
    sealed = root / "review-order.json"
    if sealed.is_file():
        if read(sealed)["count"] != len(IDS):
            raise ValueError("Unexpected blind review order")
        return
    old = read(private / "key.json")
    if sorted(r["anonymous"] for r in old) != IDS:
        raise ValueError("The registered rendered set is incomplete")
    dest = blind_movies(root)
    dest.mkdir(exist_ok=True)
    permutation = private / "ballot-permutation.json"
    if not permutation.is_file():
        labels = IDS.copy()
        rng = secrets.SystemRandom()
        while any(x==y for x,y in zip(labels, IDS)):
            rng.shuffle(labels)
        write(permutation, dict(zip(IDS, labels)))
    mapping = read(permutation)
    if sorted(mapping) != IDS or sorted(mapping.values()) != IDS or any(k==v for k,v in mapping.items()):
        raise ValueError("Invalid blind permutation")
    labels = []
    for row in old:
        original = row["anonymous"]
        source = root / "movies" / (original + ".mp4")
        new = dest / (mapping[original] + ".mp4")
        if not new.is_file():
            try:
                os.link(source, new)
            except OSError:
                shutil.copyfile(source, new)
        if checksum(source) != checksum(new):
            raise IOError("A reblinded clip differs from the verified render")
        labels.append(dict(row, anonymous=mapping[original]))
    key = private / "ballot-key.json"
    write(key, sorted(labels, key=lambda r:r["anonymous"]))
    write(sealed, dict(count=len(IDS), created=time.time(), independent_of_render_ids=True,
                       permutation_sha256=checksum(permutation), scoring_key_sha256=checksum(key)))


def archive(root):
    review_round = 3 if read(root / "review-ready.json").get("candidate_round") == 3 else 2
    target = root / f"v10-round{review_round}-anonymous-animations.zip"
    partial = target.with_suffix(".partial")
    movie_names = [i + ".mp4" for i in IDS]
    if not target.is_file():
        with zipfile.ZipFile(partial, "w") as z:
            for name in movie_names:
                z.writestr(zipfile.ZipInfo(name), (blind_movies(root) / name).read_bytes())
            z.writestr(zipfile.ZipInfo("SOURCES.txt"),
                       "Speech from AISHELL-1 (Beijing Shell Shell Technology Co., Ltd.). "
                       "https://www.openslr.org/33/ ; Apache License 2.0. "
                       "Animations rendered by ActorStudio.\n")
        with zipfile.ZipFile(partial) as z:
            if z.testzip() is not None:
                raise IOError("Corrupt animation archive")
        partial.replace(target)
    with zipfile.ZipFile(target) as z:
        if z.namelist() != movie_names + ["SOURCES.txt"] or any(
                hashlib.sha256(z.read(name)).hexdigest() != checksum(blind_movies(root) / name) for name in movie_names):
            raise IOError("Anonymous archive differs from the verified local movies")
    return target


def sheets(root, ids, n, path):
    tile = 180
    per_line = min(9, n)
    height = (n + per_line - 1) // per_line * tile + 32
    plate = Image.new("RGB", (per_line * tile, height * len(ids)), "white")
    draw = ImageDraw.Draw(plate)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 23)
    for j, name in enumerate(ids):
        cap = cv2.VideoCapture(str(blind_movies(root) / (name + ".mp4")))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < n:
            raise ValueError("Short or missing clip " + name)
        draw.text((6, j*height + 1), f"{name}     0.0 s  -  {total/30:.2f} s", font=font, fill="#142b35")
        for i, f in enumerate(np.rint(np.linspace(0, total - 1, n)).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, pixels = cap.read()
            if not ok:
                raise ValueError("Frame unavailable in " + name)
            # Identical calibrated front-camera crop for both editions. Includes forehead, brows and chin.
            crop = pixels[61:451, 207:597]
            if crop.shape != (390, 390, 3):
                raise ValueError("Unexpected native portrait framing")
            thumb = cv2.cvtColor(cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            plate.paste(Image.fromarray(thumb), (i % per_line * tile, j*height + 30 + i//per_line*tile))
        cap.release()
    plate.save(path, quality=92, subsampling=0)


def sound(root, ids, file):
    if not (root / "ballots/silent.lock.json").is_file():
        raise ValueError("Lock the complete silent ballot before the sound pass")
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    chunks = []
    for key in ids:
        command = [ff, "-v", "error", "-i", str(blind_movies(root) / (key + ".mp4")), "-map", "0:a:0",
                   "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
        chunks.append(subprocess.check_output(command))
    pcm = bytes(16000)  # half-second divider between anonymous clips
    command = [ff, "-v", "error", "-y", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "-",
               "-c:a", "libmp3lame", "-b:a", "24k", str(file)]
    subprocess.run(command, input=pcm.join(chunks), check=True)


def locked(root, mode):
    dest = root / f"ballots/{mode}.csv"
    receipt = read(root / f"ballots/{mode}.lock.json")
    if checksum(dest) != receipt["sha256"]:
        raise ValueError("The locked ballot changed")
    with dest.open(encoding="utf-8-sig", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def lock(root, mode):
    folder = root / "ballots"
    if mode == "sound":
        locked(root, "silent")
    dest, receipt = folder / (mode + ".csv"), folder / (mode + ".lock.json")
    if receipt.is_file():
        locked(root, mode)
        return
    rows = []
    for part in sorted(folder.glob(mode + "-part-*.json")):
        rows.extend(read(part))
    if sorted(r["id"] for r in rows) != IDS:
        raise ValueError("Each of the 168 clips needs exactly one ballot")
    for r in rows:
        if not str(r["observation"]).strip():
            raise ValueError("Missing individual observation")
        if mode == "silent":
            if r["label"] not in (*LABELS.values(), "看不出") or r["confidence"] not in ("高", "中", "低"):
                raise ValueError("Unexpected silent ballot")
        elif type(r["naturalness"]) != int or not 1 <= r["naturalness"] <= 5:
            raise ValueError("Invalid naturalness rating")
    buffer = io.StringIO(newline="")
    columns = ["id", "label", "confidence", "observation"] if mode == "silent" else ["id", "naturalness", "observation"]
    out = csv.DictWriter(buffer, fieldnames=columns, extrasaction="raise")
    out.writeheader()
    out.writerows(sorted(rows, key=lambda r: r["id"]))
    tmp = dest.with_suffix(".partial")
    tmp.write_text(buffer.getvalue(), encoding="utf-8-sig", newline="")
    tmp.replace(dest)
    if mode == "silent":
        method = dict(reviewer="Codex", archive_sha256=checksum(archive(root)), blind_order_sha256=checksum(root / "review-order.json"))
    else:
        cal = read(folder / "calibration.json")
        method = dict(reviewer=cal["model"], revision=cal["revision"], calibration_qualified=cal["qualified"],
                      calibration_sha256=checksum(folder / "calibration.json"))
    write(receipt, dict(count=len(rows), **method, sha256=checksum(dest), locked=time.time()))
    print(mode, "locked", checksum(dest), flush=True)


def analyze(root):
    silent, sound_ballot = locked(root, "silent"), locked(root, "sound")
    seal = read(root / "review-order.json")
    key = root / "organizer/ballot-key.json"
    if (checksum(key) != seal["scoring_key_sha256"] or
            checksum(root/"review-order.json") != read(root/"ballots/silent.lock.json")["blind_order_sha256"]):
        raise ValueError("The review order or score key changed after blinding")
    pairs = read(key)
    recordings = {r["source_id"]: r for r in read(root / "voices/voices.json")["voices"]}
    voices = {k:v["speaker"] for k,v in recordings.items()}
    audiovisual = {r["id"]: r for r in read(root / "ballots/scores.json")["scores"]}
    timing = read(root / "ballots/sync-movies.json")["scores"]
    timing_controls = read(root / "ballots/sync-controls.json")
    if sorted(timing) != IDS:
        raise ValueError("Objective speech timing did not cover the sealed archive")
    def normalize(value):
        return "".join(c for c in unicodedata.normalize("NFKC",value) if c.isalnum())
    editions = ("published", "candidate")
    rows = []
    for r in pairs:
        key = r["anonymous"]
        truth, vote = LABELS[r["emotion"]], silent[key]
        transcript = recordings[r["voice"]]["text"]
        heard = audiovisual[key]["answer"]["heard"]
        matching = difflib.SequenceMatcher(None, normalize(heard), normalize(transcript), autojunk=False).find_longest_match()
        if timing[key]["sha256"] != audiovisual[key]["media_sha256"]:
            raise ValueError("The temporal measurement used a different animation")
        sync = timing[key]["measurement"]
        delay = sync["reliable_delay_seconds"]
        rows.append(dict(id=key, speaker=voices[r["voice"]], recording=r["voice"], edition=r["edition"],
                         target=truth, selected=vote["label"], correct=int(truth == vote["label"]),
                         silent_confidence=vote["confidence"], visual_observation=vote["observation"],
                         naturalness=int(sound_ballot[key]["naturalness"]), sound_observation=sound_ballot[key]["observation"],
                         heard=heard, source_transcript=transcript, longest_matching_phrase_chars=matching.size,
                         sync_delay_ms=None if delay is None else round(1000*delay), sync_confidence=sync["confidence"]))
    if len(rows) != 168 or len({(r["recording"], r["target"], r["edition"]) for r in rows}) != 168:
        raise ValueError("Incomplete paired animation review")
    out = root / "ballots"
    with (out / "decoded.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(sorted(rows, key=lambda r: r["id"]))
    by_edition = {}
    for model in editions:
        study = [r for r in rows if r["edition"] == model]
        delays = [abs(r["sync_delay_ms"]) for r in study if r["sync_delay_ms"] is not None]
        by_edition[model] = dict(total=len(study), correct=sum(r["correct"] for r in study),
                                 unclear=sum(r["selected"] == "看不出" for r in study),
                                 naturalness=float(np.mean([r["naturalness"] for r in study])),
                                 naturalness_counts={i:sum(r["naturalness"] == i for r in study) for i in range(1,6)},
                                 heard_three_consecutive_characters=sum(r["longest_matching_phrase_chars"] >= 3 for r in study),
                                 timing_reliable=len(delays), timing_median_abs_ms=float(np.median(delays)) if delays else None,
                                 correct_by_label={t: sum(r["correct"] for r in study if r["target"] == t) for t in LABELS.values()},
                                 confusion={t:{v:sum(r["selected"]==v for r in study if r["target"]==t)
                                               for v in (*LABELS.values(),"看不出")} for t in LABELS.values()},
                                 fear_to_surprise=sum(r["target"] == "恐惧" and r["selected"] == "惊讶" for r in study),
                                 surprise_to_fear=sum(r["target"] == "惊讶" and r["selected"] == "恐惧" for r in study))
    diffs = []
    for speaker in sorted(set(voices.values())):
        means = []
        for model in editions:
            group = [r for r in rows if r["speaker"] == speaker and r["edition"] == model]
            if len(group) != 14:
                raise ValueError("Unbalanced speaker group")
            means.append(np.mean([[r["correct"], r["naturalness"]] for r in group], axis=0))
        diffs.append(means[1] - means[0])
    diffs = np.array(diffs)
    rng = np.random.default_rng(8173)
    sampled = diffs[rng.integers(len(diffs), size=(20000, len(diffs)))].mean(axis=1)
    ci = np.percentile(sampled, [2.5, 97.5], axis=0).T
    gain, delta = diffs.mean(axis=0)
    numeric = bool(gain >= .05 and ci[0, 0] > 0 and delta >= -.3)
    audio_qualified = read(out / "sound.lock.json")["calibration_qualified"]
    timing_pairs = {}
    for row in rows:
        timing_pairs.setdefault((row["recording"],row["target"]), {})[row["edition"]] = row["sync_delay_ms"]
    comparable = [v for v in timing_pairs.values() if all(x is not None for x in v.values())]
    timing_summary = dict(control_qualified=timing_controls["calibrated"], both_reliable=len(comparable), total_paired=84,
                          median_abs_ms_common={e:float(np.median([abs(v[e]) for v in comparable])) if comparable else None for e in editions})
    write(out / "summary.json", dict(by_edition=by_edition, paired_recall_difference=float(gain),
                                     paired_naturalness_difference=float(delta), ci95_speaker_bootstrap=ci.tolist(),
                                     meets_predeclared_numeric_targets=numeric, audio_judge_qualified=audio_qualified, speech_timing=timing_summary,
                                     passes_animation_gate=bool(numeric and audio_qualified),
                                     scope="six paired speakers; Codex assessed silent faces, Qwen2.5-Omni assessed audio with video; speaker bootstrap conditions on these raters"))


def import_sound(root):
    locked(root, "silent")
    out = root / "ballots"
    report = read(out / "scores.json")
    calibration = read(out / "calibration.json")
    seal = read(out / "silent.lock.json")
    if (report["silent_sha256"] != seal["sha256"] or report["archive_sha256"] != seal["archive_sha256"] or
            (report["model"], report["revision"], report["calibration_qualified"]) !=
            (calibration["model"], calibration["revision"], calibration["qualified"])):
        raise ValueError("Audiovisual inputs or evaluator differ from the sealed experiment")
    rows = []
    for vote in report["scores"]:
        key, answer = vote["id"], vote["answer"]
        if key not in IDS or checksum(blind_movies(root) / (key + ".mp4")) != vote["media_sha256"]:
            raise ValueError("Audiovisual vote does not match an anonymous movie")
        if (vote["revision"] != calibration["revision"] or vote["prompt_sha256"] != calibration["prompt_sha256"]
                or not answer["heard"].strip() or not answer["observation"].strip()):
            raise ValueError("Incomplete or mismatched audiovisual assessment")
        rows.append(dict(id=key, naturalness=answer["score"], observation=answer["observation"]))
    if sorted(r["id"] for r in rows) != IDS:
        raise ValueError("The audiovisual scorer did not finish all 168 animations")
    write(out / "sound-part-omni.json", rows)
    lock(root, "sound")


def check_paired_audio(root):
    """Verify that each paired animation used exactly the same decoded speech samples."""
    locked(root, "silent")
    locked(root, "sound")
    folder = root / "ballots"
    with (folder / "decoded.csv").open(encoding="utf-8-sig", newline="") as table:
        rows = list(csv.DictReader(table))
    if sorted(row["id"] for row in rows) != IDS:
        raise ValueError("The decoded review table does not cover all 168 sealed animations")
    groups = {}
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for row in rows:
        movie = blind_movies(root) / (row["id"] + ".mp4")
        pcm = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(movie), "-map", "0:a:0", "-vn",
                                       "-ar", "16000", "-ac", "1", "-f", "s16le", "-"])
        if not pcm or len(pcm) % 2:
            raise ValueError("Incomplete PCM in the sealed movie " + row["id"])
        group = groups.setdefault(row["recording"], {})
        cell = (row["edition"], row["target"])
        if cell in group:
            raise ValueError("Duplicate edition and target for one recording")
        group[cell] = (hashlib.sha256(pcm).hexdigest(), len(pcm) // 2)
    expected = {(edition, target) for edition in ("published", "candidate") for target in LABELS.values()}
    if len(groups) != 12 or any(set(group) != expected for group in groups.values()):
        raise ValueError("The decoded speech comparison is missing paired conditions")
    sources = {name: sorted(set(group.values())) for name, group in sorted(groups.items())}
    identical = sum(len(variants) == 1 for variants in sources.values())
    unique = len({digest for variants in sources.values() for digest, _ in variants})
    report = dict(recordings=len(groups), movies=len(rows), conditions_per_recording=len(expected), sample_rate=16000,
                  encoding="mono signed 16-bit little-endian PCM decoded from the final MP4 audio streams",
                  identical_across_all_conditions=identical, distinct_soundtracks=unique, passed=identical == 12 and unique == 12,
                  archive_sha256=read(folder / "silent.lock.json")["archive_sha256"], groups=sources)
    write(folder / "paired-audio.json", report)
    print(f"Decoded PCM identical across all 14 conditions for {identical}/12 recordings; {unique} distinct tracks", flush=True)


def prepare_sheets(root):
    import msvcrt

    (root / "ballots").mkdir(exist_ok=True)
    with (root / "organizer/ballot-order.lock").open("a+b") as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(), msvcrt.LK_LOCK, 1)
        prepare_ballot_ids(root)
    sheets_dir = root / "review-sheets"
    sheets_dir.mkdir(exist_ok=True)
    for start in range(0, len(IDS), 4):
        ids = IDS[start:start+4]
        file = sheets_dir / (ids[0] + "-" + ids[-1] + ".jpg")
        if not file.exists():
            tmp = sheets_dir / (ids[0] + f".{os.getpid()}.partial.jpg")
            sheets(root, ids, 9, tmp)
            tmp.replace(file)


def prepare_views(root):
    """Allow silent review of the complete movies while the separate phonetic camera job runs."""
    from round2_replay_queue import FIRST_SHA, verified_records

    voices = read(root / "voices/voices.json")["voices"]
    expected = Counter({v["sha256"]: 7 for v in voices})
    if len(expected) != 12 or sorted(Counter(v["speaker"] for v in voices).values()) != [2] * 6:
        raise ValueError("The paired speaker panel is incomplete")
    experiment = root.parent
    if root.name == "external":
        prior = read(experiment.parent / "round2/evaluation.json")
        release = read(experiment / "result.json")
        if not release["selected"] or release["selected"] not in release["passing"]:
            raise ValueError("A qualified third-round candidate is required")
        control = prior["export"]["onnx_sha256"] if prior["advance_to_blind_review"] else FIRST_SHA
        candidate = release["export"]["onnx_sha256"]
    else:
        release = read(experiment / "evaluation.json")
        control = read(experiment / "phonetics/first-round.json")["published_sha256"]
        candidate = release["export"]["onnx_sha256"] if release["advance_to_blind_review"] else FIRST_SHA
    records = []
    for edition, selected_sha in (("published", control), ("candidate", candidate)):
        rows = verified_records(root, edition)
        if (len(rows) != 84 or Counter(r["recording_sha256"] for r in rows) != expected or
                {r["model_sha256"] for r in rows} != {selected_sha}):
            raise ValueError("Incomplete or mixed movie edition")
        records.extend(rows)
    if (sorted(r["anonymous"] for r in records) != IDS or {r["fps"] for r in records} != {30} or
            len({r["driver_sha256"] for r in records}) != 1):
        raise ValueError("The 168 verified movies do not share the registered driver and frame rate")
    prepare_sheets(root)
    write(root / "views-ready.json", dict(movies=len(records), verified_frames=sum(r["frames"] for r in records),
          review_order_sha256=checksum(root / "review-order.json")))
    print("All 168 movie checksums verified and 42 silent contact sheets ready", flush=True)


def prepare(root):
    ready(root)
    prepare_sheets(root)
    archive(root)


def follow(root):
    import msvcrt
    ballots = root / "ballots"
    ballots.mkdir(parents=True, exist_ok=True)
    guard = (ballots / "review-flow.lock").open("a+b")
    guard.seek(0)
    msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
    def wait_for(path):
        while not path.is_file():
            time.sleep(15)
    wait_for(root / "review-ready.json")
    third = read(root / "review-ready.json").get("candidate_round") == 3
    def deliver(action):
        path = Path(__file__).resolve().with_name("round3_close.py" if third else "round2_close.py")
        wsl = "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]
        cmd = ["wsl", "-d", "Colab-Ubuntu", "-u", "colab", "--", "/home/colab/.local/share/uv/tools/google-colab-cli/bin/python", wsl, action]
        for attempt in range(4):
            result = subprocess.run(cmd)
            if not result.returncode:
                return
            if attempt != 3:
                time.sleep(12)
        raise RuntimeError("Could not verify the private upload for " + action)
    prepare(root)
    deliver("archive")
    print("42 anonymous contact sheets and verified movie archive ready", flush=True)
    wait_for(ballots / "silent.lock.json")
    deliver("silent")
    if third:
        deliver("await-audio")
    wait_for(ballots / "scores.json")
    wait_for(ballots / "calibration.json")
    wait_for(ballots / "sync-controls.json")
    wait_for(ballots / "sync-movies.json")
    import_sound(root)
    analyze(root)
    check_paired_audio(root)
    deliver("finish")
    print("Both ballot sets and phonetic checks are sealed", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("action", choices=("prepare", "prepare-views", "sheet", "audio", "archive", "lock-silent", "lock-sound", "import-sound", "analyze", "check-audio", "follow"))
    ap.add_argument("--ids", nargs="+", choices=IDS)
    ap.add_argument("--frames", type=int, choices=(9, 18, 27), default=9)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    root = args.root.resolve()
    if args.action == "prepare-views":
        prepare_views(root)
        return
    if args.action == "prepare":
        prepare(root)
        return
    if args.action == "follow":
        follow(root)
        return
    if args.action == "sheet" and (root / "views-ready.json").is_file():
        if read(root / "views-ready.json")["review_order_sha256"] != checksum(root / "review-order.json"):
            raise ValueError("Silent review order changed")
    else:
        ready(root)
    if not (root / "review-order.json").is_file():
        raise ValueError("Wait for the independent anonymous review order")
    if args.action in ("sheet", "audio"):
        if not args.ids or not args.output:
            ap.error("Pass anonymous clip IDs and an output file")
        if args.action == "sheet":
            sheets(root, args.ids, args.frames, args.output)
        else:
            sound(root, args.ids, args.output)
    elif args.action == "archive":
        print(archive(root))
    elif args.action == "import-sound":
        import_sound(root)
    elif args.action == "check-audio":
        check_paired_audio(root)
    elif args.action.startswith("lock-"):
        lock(root, args.action.removeprefix("lock-"))
    else:
        analyze(root)


if __name__ == "__main__":
    main()
