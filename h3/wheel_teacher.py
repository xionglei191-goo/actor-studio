"""Register, generate, and archive two portraits performing the eight primary emotions."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import time
import zipfile

import requests

from h3.affect_pilot import WORKFLOW, checkpointed_take, read, save, sha


STORE = Path("/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/wheel72")
LINES = ("纸放在柜子上。", "这扇门朝里开。", "这边还有一张桌子。", "我把本子放回去了。")
CONDITIONS = {
    "neutral": ("中性", "An ordinary fact. Keep a resting brow, easy eyelids and relaxed mouth corners, without reacting to an event."),
    "joy": ("喜悦", "Welcome news has already arrived. Cheeks lift, the eyes crinkle and both mouth corners rise into a genuine smile that lasts into speech."),
    "trust": ("信任", "A familiar partner has earned this person's confidence. Initial caution melts, the eyes soften, lids relax and the speaker maintains warm steady eye contact, with a subtle accepting nod. Mouth corners stay relaxed. Quiet assurance, a natural restrained expression."),
    "fear": ("恐惧", "A real danger is close. Both eyes widen, brows lift and pull together and lips stretch laterally. The face and upper body recoil slightly, hold tension through speech, then release."),
    "surprise": ("惊讶", "Something entirely unexpected has just happened. A sudden brief lift of both brows, open round eyes and a dropped jaw, then quick recovery into speech."),
    "sadness": ("悲伤", "A quiet irreversible loss. The inner eyebrows pull up and together, upper lids droop, both lip corners turn down, gaze dips. The sorrow lingers through the words."),
    "disgust": ("厌恶", "An unpleasant smell just reached the speaker. Wrinkle the nose and raise the upper lip, narrow the eyes and pull slightly back; keep a trace of revulsion while speaking."),
    "anger": ("愤怒", "The speaker has been deliberately wronged. The inner brows lower and draw firmly inward, eyes narrow and fix straight ahead, lips press and jaw tightens before speech."),
    "anticipation": ("期待", "An expected event is about to begin but has not happened yet. The gaze seeks the same point expectantly, brows lift gradually, the head leans forward a little and the alert expression holds. Lips remain together before speech without a startled jaw drop."),
}
REFERENCES = ("r8_f3f0f8ea97e487f98a544f39", "r8_2b237046e8c6d883bc1cf484")
PHASES = ("source", "ue")


def register(directory):
    panel_file = directory / "panel.json"
    if not panel_file.exists():
        rng = secrets.SystemRandom()
        items = []
        for actor in range(2):
            for line, words in enumerate(LINES):
                for condition, (_, cue) in CONDITIONS.items():
                    prompt = (
                        "Photorealistic continuous frontal close-up. Exactly the same adult Mandarin speaker, clothing, "
                        "background, light and camera framing as the provided first image. One unobstructed face. "
                        f"{cue} A clear, moderate performance. Show the onset before the line, then a short natural release. "
                        f'The person says exactly once in Mandarin: “{words}”. Plain unlettered picture, only this voice.'
                    )
                    items.append(dict(id="w72_" + secrets.token_hex(10), actor=actor, line=line, text=words,
                                      condition=condition, emotion=condition, history=cue, prompt=prompt,
                                      seed=34811 + 37 * actor + line))
        rng.shuffle(items)
        for phase, prefix in (("source", "H"), ("ue", "R")):
            for row, number in zip(items, rng.sample(range(10000, 99999), len(items)), strict=True):
                row[phase + "_code"] = prefix + str(number)
        save(panel_file, items, immutable=True)
    rows = read(panel_file)
    assert len(rows) == len({r["id"] for r in rows}) == 72
    assert Counter((r["actor"], r["line"], r["emotion"]) for r in rows) == Counter(
        (a, l, e) for a in range(2) for l in range(4) for e in CONDITIONS)
    for phase in PHASES:
        assert len({r[phase+"_code"] for r in rows}) == 72
    info = dict(actors=2, lines=list(LINES), labels={k:v[0] for k,v in CONDITIONS.items()}, takes=72,
                frames_requested=100, width=512, height=384, fps=24, steps=6, strength="moderate",
                seeds="matched within actor and line", references=[
                    dict(file=f"actor-{i}.png", sha256=sha(directory/f"actor-{i}.png"), previous_h3_take=u, frame=0)
                    for i,u in enumerate(REFERENCES)], panel_sha256=sha(panel_file), workflow_sha256=sha(WORKFLOW),
                gate=dict(planned_each=8, qualified_hits_min=6, qualified_hits_min_each_portrait=2,
                          mandarin_cer_max=.25, single_face_min=.90),
                ratings="Independent randomized IDs per phase. A single Codex observer rates silent, unlabeled visual sequences and may abstain. Seal both ballots before unblinding. Count all eight planned takes per label.")
    save(directory / "registration.json", info, immutable=True)
    return rows


def archive_results(store, rows):
    archive = store / "teacher-review.zip"
    tmp = archive.with_suffix(".writing")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for r in rows:
            uid = r["id"]
            dest = store / "teacher" / uid
            receipt = read(dest / "take.json")
            if receipt["movie_sha256"] != sha(dest / "performance.mp4"):
                raise ValueError("Teacher movie differs from its receipt")
            z.write(dest / "performance.mp4", f"records/{uid}/movie.mp4")
            for suffix in (".npz", ".json"):
                z.write(store / "trajectories" / (uid + suffix), f"records/{uid}/track{suffix}")
    tmp.replace(archive)
    save(store / "teacher-ready.json", dict(completed=72, bytes=archive.stat().st_size, sha256=sha(archive),
                                            panel_sha256=sha(store/"panel.json"), utc=time.time()))


def generate():
    from h3.affect_colab import COMFY, HTTP, LOCAL
    from h3.label import make_asr, prepare
    from cloud.emotiontalk_full.wheel_teacher_host import progress

    assets = Path(__file__).resolve().parents[1] / "wheel72"
    spec = read(assets/"registration.json")
    if spec["panel_sha256"] != sha(assets/"panel.json") or spec["workflow_sha256"] != sha(WORKFLOW):
        raise ValueError("Wheel teacher registration changed")
    rows = register(assets)
    for name in ("registration.json", "panel.json"):
        save(STORE/name, read(assets/name), immutable=True)
    templates = []
    for i, ref in enumerate(spec["references"]):
        name = ref["file"]
        if sha(assets/name) != ref["sha256"]:
            raise ValueError("Teacher portrait changed")
        staged = "wheel72-" + name
        shutil.copyfile(assets/name, COMFY/"input"/staged)
        graph = read(WORKFLOW)
        graph["anchor"] = {"class_type":"LoadImage", "inputs":{"image":staged}}
        graph["104"]["inputs"]["first_frame"] = ["anchor", 0]
        templates.append(graph)
    os.environ["ACTOR_ASR"] = str(LOCAL/"asr")
    asr = make_asr()
    traces = STORE / "trajectories"
    traces.mkdir(exist_ok=True)
    completion = lambda: sum((traces/(r["id"] + ".json")).exists() for r in rows)
    try:
        with requests.Session() as session:
            for row in rows:
                count = completion()
                if not (traces/(row["id"]+".json")).is_file():
                    progress("生成 H3 原片并提取面部轨迹", count)
                folder = STORE / "teacher" / row["id"]
                checkpointed_take(session, HTTP, folder, row, templates[row["actor"]], timeout=3600)
                prepare(folder/"take.json", traces, asr, "ffmpeg", require_single_face=True)
        progress("打包 72 段教师原片和轨迹", completion())
        archive_results(STORE, rows)
        progress("72 段 H3 原片与轨迹已归档，进入匿名评分", 72, terminal=True)
    except Exception as error:
        progress("工作进程中断", completion(), detail=str(error)[-450:], terminal=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path)
    args = parser.parse_args()
    if args.register:
        print("registered", len(register(args.register)), "takes")
    else:
        generate()
