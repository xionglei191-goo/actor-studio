"""Compare visible brows and mouth corners on previously rated sad clips and same-dialogue neutral controls."""

from collections import defaultdict
import csv
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tempfile

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import bootstrap as b
import prepare
import trainer as t
from round5_rated_cues import QC_SHA, RATINGS_SHA


NAMES = ("inner_height", "outer_height", "inner_minus_outer", "mouth_corner_drop", "tracked_inner_up", "tracked_frown")
TOLERANCE = np.array([.12, .08, .08])


def observe(uid, video, tracker):
    _, face, valid = t.track(uid)
    positions = valid[np.rint(np.quantile(np.arange(len(valid)), np.linspace(.1, .9, 9))).astype(int)]
    if len(set(positions)) != 9:
        raise ValueError("Duplicate voiced samples")
    pick = "+".join(f"eq(n,{int(k)})" for k in positions)
    size = 768
    vf = (f"fps=30:start_time=0,select='{pick}',scale={size}:{size}:force_original_aspect_ratio=decrease,"
          f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2")
    args = [prepare.et.ffmpeg_path(), "-nostdin", "-v", "error", "-threads", "1", "-copyts", "-start_at_zero",
            "-i", str(video), "-map", "0:v:0", "-an", "-vf", vf, "-vsync", "0", "-threads", "1",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    raw = subprocess.check_output(args)
    if len(raw) != 9 * size * size * 3:
        raise ValueError("Source video missed the registered trajectory sample times")
    frames = np.frombuffer(raw, np.uint8).reshape(9, size, size, 3)
    columns = [[i for i,c in enumerate(t.CHANNELS) if t.FACE[c].startswith(g)] for g in ("browInnerUp","mouthFrown")]
    results = []
    for position, frame in zip(positions, frames):
        obs = tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)).face_landmarks
        if len(obs) != 1:
            continue
        p = np.array([(v.x, v.y) for v in obs[0]]) * size
        left, right = p[[33,133]].mean(0), p[[362,263]].mean(0)
        axis = right-left
        d2 = axis @ axis
        if d2 < 225:
            continue
        centered = p - (left+right)/2
        x = centered @ axis / d2
        y = centered @ np.array([-axis[1], axis[0]]) / d2
        inner, outer = -y[[107,336]].mean(), -y[[70,300]].mean()
        geometry = [inner, outer, inner-outer, y[[61,291]].mean()-y[[13,14]].mean()]
        tracked = [face[position,c].mean() for c in columns]
        results.append(dict(frame=int(position), pose=np.array([x[1],y[1],y[14]-y[13]]),
                            values=np.array(geometry + tracked)))
    return results


def differences(focus, references):
    pool = [(uid,row) for uid,rows in references for row in rows]
    pairs = []
    for i, a in enumerate(focus):
        for j, (_, z) in enumerate(pool):
            cost = np.abs(a["pose"]-z["pose"]) / TOLERANCE
            if np.all(cost <= 1):
                pairs.append((float(cost @ cost), i, j))
    used_a, used_b, accepted = set(), set(), []
    for cost,i,j in sorted(pairs):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        uid,z = pool[j]
        a = focus[i]
        accepted.append(dict(frame=a["frame"], neutral_id=uid, neutral_frame=z["frame"],
            pose_difference=(a["pose"]-z["pose"]).tolist(), delta=(a["values"]-z["values"]).tolist()))
    return accepted


def main():
    os.nice(10)
    ratings = b.RUN / "真人训练标签-逐段AI复核.csv"
    if b.digest(ratings) != RATINGS_SHA:
        raise ValueError("Historical annotation changed")
    ballots = list(csv.DictReader(io.StringIO(ratings.read_text(encoding="utf-8-sig"))))
    rated = [v for v in ballots if v["原视觉标注"] == "悲伤"]
    rows, qc = t.restore_tracks()
    train = {r["id"]:r for r in rows if r["role"] == "train_full"}
    if len(train) != 11640 or qc != QC_SHA or len(rated) != 20:
        raise ValueError("Different training sources")
    neutral = defaultdict(list)
    for row in train.values():
        if row["visual_label"] == "neutral":
            neutral[row["speaker"], row["group"]].append(row["id"])
    cases, selected = [], set()
    for vote in rated:
        uid = vote["源片段编号"]
        row = train[uid]
        if row["speaker"] != vote["演员编号"] or row["visual_label"] != "sadness":
            raise ValueError("Mismatched actor or annotation")
        pool = neutral[row["speaker"], row["group"]]
        ordered = sorted(pool, key=lambda z: hashlib.sha256(f"r5-real-pixels/{uid}/{z}".encode()).digest())
        chosen = ordered[:3]
        cases.append(dict(id=uid, anonymous=vote["匿名编号"], speaker=row["speaker"], recognized=vote["AI判断"] == "悲伤",
                          neutral_ids=chosen, available_neutral=len(pool)))
        selected.update([uid, *chosen])
    raw = b.stage_file(b.HOME/"archives/Multimodal.tar", b.LOCAL/"Multimodal.tar", b.SOURCE_SHA)
    media = prepare.indexed_media()
    approved = {r["id"]:r["media_sha256"] for r in t.read_json(b.RUN/"prepared.json")["records"] if r["id"] in selected}
    model = b.ROOT / "assets/face_landmarker.task"
    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE, num_faces=2)
    result = {}
    with tempfile.TemporaryDirectory(dir=b.LOCAL) as tmp, raw.open("rb") as f, vision.FaceLandmarker.create_from_options(options) as track:
        for uid in sorted(selected):
            _,offset,size,ext = media[uid]
            f.seek(offset)
            data = f.read(size)
            if hashlib.sha256(data).hexdigest() != approved[uid]:
                raise ValueError("Selected original differs from signed training recording: " + uid)
            video = Path(tmp) / (uid+ext)
            video.write_bytes(data)
            result[uid] = observe(uid, video, track)
            video.unlink()
    for c in cases:
        frames = result[c["id"]]
        paired = differences(frames, [(uid,result[uid]) for uid in c["neutral_ids"]])
        c.update(valid=len(frames), matched=len(paired), pairs=paired)
        if len(paired) >= 4:
            c["mean_delta"] = np.mean([r["delta"] for r in paired], axis=0).tolist()
    summary = {}
    for title,group in (("all",cases),("recognized",[c for c in cases if c["recognized"]]),
                        ("other",[c for c in cases if not c["recognized"]])):
        kept = [c for c in group if "mean_delta" in c]
        outcomes = {}
        for i,name in enumerate(NAMES):
            if kept:
                vals = np.array([c["mean_delta"][i] for c in kept])
                actors = {a:float(np.mean([c["mean_delta"][i] for c in kept if c["speaker"]==a]))
                          for a in sorted({c["speaker"] for c in kept})}
                outcomes[name] = dict(mean=float(vals.mean()), median=float(np.median(vals)), positive=int((vals>0).sum()),
                                      negative=int((vals<0).sum()), actor_mean=float(np.mean(list(actors.values()))),
                                      positive_actors=sum(v>0 for v in actors.values()))
        summary[title] = dict(rated=len(group), measured=len(kept), actors=len({c["speaker"] for c in kept}),
                              matched_frames=sum(c["matched"] for c in kept), cues=outcomes)
    target = b.RUN / "round5-camera/rated-real-pixels.json"
    t.write_json(target, dict(source=b.SOURCE_SHA, qc=qc, ratings=RATINGS_SHA, landmarks=b.digest(model), code=b.digest(Path(__file__)),
        groups=NAMES, units="first four fractions of eye-centre distance; final two stored blendshape coefficients",
        matching="up to three hashed same-actor, same-dialogue neutral clips; nine voiced times per clip; no replacement per focal clip; require four matched times",
        pose_tolerance=TOLERANCE.tolist(), unique_videos=len(selected), requested_frames=9*len(selected),
        detected_frames=sum(len(z) for z in result.values()), summary=summary, cases=cases))
    print("REAL_PIXEL_AUDIT_OK", len(selected), summary["recognized"]["measured"], b.digest(target), flush=True)


if __name__ == "__main__":
    main()
