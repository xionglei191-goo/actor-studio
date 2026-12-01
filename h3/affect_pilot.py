"""Register and resume the 24 fixed H3 performances. Keep rating keys out of the review packs."""

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import time
import uuid

import requests

from h3.pilot import ROOT, performance_graph


REPORT = ROOT / "evidence/h3-affect-round8-20261130"
WORKFLOW = ROOT / "h3/workflow.json"
PROTOCOL = REPORT / "实验方案.md"
TEXT = ("门已经打开了。", "我刚才看到了。", "你把它放在这里。", "我会在这里等你。")
ACTORS = (
    "A fictional Mandarin-speaking adult woman in her thirties with a straight black bob and a plain gray crewneck",
    "A fictional Mandarin-speaking adult man in his forties with cropped black hair and a plain navy crewneck",
)
CONTEXT = {
    "neutral": "An ordinary uneventful conversation. The speaker shares a simple fact in a calm, matter-of-fact way.",
    "fear": "The speaker has just sensed credible danger beyond the room and feels afraid while trying to keep speaking steadily.",
    "sadness": "The speaker is remembering an irreversible personal loss and feels quietly sad while trying to keep speaking steadily.",
}
PHASES = ("source", "ue")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, value, *, immutable=False):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + secrets.token_hex(6) + ".part")
    tmp.write_bytes(data)
    try:
        if immutable:
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError(f"Registered content differs: {path.name}")
            except OSError as error:
                if error.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV):
                    raise
                try:
                    with path.open("xb") as handle:
                        handle.write(data)
                except FileExistsError:
                    if path.read_bytes() != data:
                        raise ValueError(f"Registered content differs: {path.name}")
        else:
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def panel():
    items = []
    for person, description in enumerate(ACTORS):
        for line, words in enumerate(TEXT):
            for condition, (emotion, context) in enumerate(CONTEXT.items()):
                prompt = (
                    f"{description}, in a fixed front-facing head-and-shoulders close-up against an empty gray wall. "
                    f"Even soft lighting, unobstructed face and eyes, neutral clothes, hands outside the shot. {context} "
                    f'The speaker says exactly once in natural Mandarin Chinese: “{words}”. '
                    "One continuous realistic take, including a brief settling moment and a natural release. "
                    "Only the speaker and their synchronized voice. No props, action outside the room, text, captions, or music."
                )
                items.append(dict(actor=person, line=line, condition=condition, emotion=emotion, history=context, text=words,
                                  seed=58321 + 31 * person + line, prompt=prompt, source="H3 generated audio and video"))
    return items


def register(work):
    key = work / "organizer/panel.json"
    receipt = work / "registration.json"
    if not key.exists():
        rng = secrets.SystemRandom()
        takes = panel()
        rng.shuffle(takes)
        for row in takes:
            row["id"] = "r8_" + secrets.token_hex(12)
        for phase in PHASES:
            numbers = rng.sample(range(1000, 9999), len(takes))
            for row, number in zip(takes, numbers, strict=True):
                row[phase + "_code"] = ("S" if phase == "source" else "U") + str(number)
        save(key, takes, immutable=True)
    takes = read(key)
    expected = {(r["actor"], r["line"], r["emotion"]): r for r in panel()}
    if len(takes) != len(expected) or len({r["id"] for r in takes}) != 24:
        raise ValueError("Incomplete or duplicated pilot panel")
    for row in takes:
        spec = expected.pop((row["actor"], row["line"], row["emotion"]))
        if any(row[k] != v for k, v in spec.items()):
            raise ValueError("Generation plan changed after registration")
    for phase in PHASES:
        if len({r[phase + "_code"] for r in takes}) != 24:
            raise ValueError("Duplicate rating code")
    sources = read(ROOT / "source-manifest.json")
    inputs = {"h3": [r for r in sources["source_files"] if "minimax_h3" in r["name"].lower()],
              "comfy": sources["software"]["ComfyUI"], "turbo": sources["software"]["H3 Turbo node"]}
    registration = dict(takes=len(takes), blocks=8, takes_per_instruction=8, width=512, height=384, frames_requested=100,
                        fps=24, steps=6, protocol_sha256=sha(PROTOCOL), workflow_sha256=sha(WORKFLOW),
                        panel_sha256=sha(key), sources_sha256=hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest())
    save(receipt, registration, immutable=True)
    return takes


def checkpointed_take(session, server, folder, row, template, timeout):
    folder.mkdir(parents=True, exist_ok=True)
    done, movie, feature = folder / "take.json", folder / "performance.mp4", folder / "layer24_step02.npz"
    if done.exists():
        info = read(done)
        if info["id"] != row["id"] or info["movie_sha256"] != sha(movie) or info["feature_sha256"] != sha(feature):
            raise ValueError("Existing output does not match its receipt")
        return
    job = str(uuid.uuid5(uuid.NAMESPACE_URL, "actor-studio/h3/r8/" + row["id"]))
    graph = performance_graph(row, template)
    history_url = f"{server}/history/{job}"
    def get_json(path):
        response = session.get(path, timeout=20)
        response.raise_for_status()
        return response.json()
    def history():
        return get_json(history_url).get(job)
    start = time.monotonic()
    result = history()
    if not result:
        queue = get_json(server + "/queue")
        present = any(item[1] == job for section in ("queue_running", "queue_pending") for item in queue[section])
        # Recheck history because the job can move out of the queue during the queries.
        if not present and not history():
            response = session.post(server + "/prompt", json={"prompt": graph, "prompt_id": job, "client_id": job}, timeout=45)
            response.raise_for_status()
            if response.json()["prompt_id"] != job:
                raise ValueError("ComfyUI did not accept the registered job ID")
    while not result:
        if time.monotonic() - start > timeout:
            raise TimeoutError("Job still pending; rerun to rejoin the registered job")
        time.sleep(3)
        result = history()
    if result["status"].get("status_str") != "success":
        failures = [e[1].get("exception_message", "") for e in result["status"].get("messages", [])
                    if e[0] == "execution_error"]
        raise RuntimeError("H3 stopped: " + " ".join(failures)[-400:])
    output = result["outputs"]["92"]
    entry = next(items[0] for items in output.values() if isinstance(items, list) and items
                 and isinstance(items[0], dict) and "filename" in items[0])
    partial = movie.with_suffix(".partial")
    with session.get(server + "/view", params={k: entry[k] for k in ("filename", "subfolder", "type")},
                     stream=True, timeout=180) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            shutil.copyfileobj(response.raw, handle)
    partial.replace(movie)
    if not movie.stat().st_size or not feature.is_file():
        raise ValueError("Decoded movie or synchronized layer 24 features missing")
    info = {k: v for k, v in row.items() if k not in ("source_code", "ue_code")}
    save(done, dict(info, job=job, movie_sha256=sha(movie), feature_sha256=sha(feature), fps=24,
                    width=512, height=384, observed_wait_s=round(time.monotonic() - start, 2)), immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "generate"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=ROOT / ".cache/teacher")
    parser.add_argument("--server", default="http://127.0.0.1:8216")
    parser.add_argument("--limit", type=int, choices=range(1, 25), default=24)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    takes = register(args.work)
    if args.action == "register":
        print("Registered", len(takes), "takes;", sha(args.work / "registration.json"))
        return
    template = read(WORKFLOW)
    with requests.Session() as session:
        nodes = session.get(args.server + "/object_info/ActorH3Features", timeout=12)
        nodes.raise_for_status()
        if "ActorH3Features" not in nodes.json():
            raise ValueError("H3 teacher instrument missing")
        for i, row in enumerate(takes[:args.limit], 1):
            checkpointed_take(session, args.server, args.teacher / row["id"], row, template, args.timeout)
            print(f"{i}/{len(takes)} checked", flush=True)


if __name__ == "__main__":
    main()
