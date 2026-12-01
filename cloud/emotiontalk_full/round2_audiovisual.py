"""Read anonymous speech movies with their actual audio using a frozen Qwen2.5-Omni Thinker."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


REPO = "Qwen/Qwen2.5-Omni-7B"
REV = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
LOCAL = Path("/content/emotiontalk-av-review")
FPS = 8
SIZE = 336
PROMPT = """请同时听这段普通话并看人物说话。先写你确实听到的几个连续汉字，然后给整段说话表演的自然度一个整数分。
看口型是否与声音同时开合，停顿是否一致，眉眼、嘴角和下颌的动作是否连贯。说话音色和脸的外形不计分。
1 分是明显持续错位、说话时嘴不动或频繁跳变。3 分是大体连贯但有显眼的僵硬或时序问题。5 分是整句自然连贯。2 和 4 取中间档。
只输出一行 JSON，格式为 {"heard":"实际听到的片段","score":3,"observation":"具体指出一个听到的时刻以及可见动作，确实难以判断同步就说明"}。"""


def save(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(file)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch():
    import requests
    from huggingface_hub import snapshot_download

    raw = LOCAL / "upstream"
    view = LOCAL / "thinker"
    metadata = requests.get(f"https://huggingface.co/api/models/{REPO}/revision/{REV}", params={"blobs": "true"}, timeout=45)
    metadata.raise_for_status()
    remote = {f["rfilename"]: f for f in metadata.json()["siblings"]}
    index = requests.get(f"https://huggingface.co/{REPO}/resolve/{REV}/model.safetensors.index.json", timeout=45)
    index.raise_for_status()
    selected = {k: v for k, v in index.json()["weight_map"].items() if k.startswith("thinker.")}
    shards = set(selected.values())
    assets = {name for name in remote if name.endswith((".json", ".txt")) or name in ("LICENSE", "spk_dict.pt")}
    if not selected or not shards:
        raise ValueError("No Thinker weights in the pinned official checkpoint")
    snapshot_download(REPO, revision=REV, local_dir=raw, allow_patterns=sorted(assets | shards), token=False, max_workers=2)
    view.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in sorted(assets | shards):
        path = raw / name
        if name in shards or name == "spk_dict.pt":
            hashes[name] = digest(path)
            if remote[name]["lfs"]["sha256"] != hashes[name] or remote[name]["size"] != path.stat().st_size:
                raise IOError("Model shard does not match its official digest")
        if name not in ("config.json", "model.safetensors.index.json") and not (view / name).exists():
            (view / name).symlink_to(path)
    config = json.loads((raw / "config.json").read_bytes())
    config["enable_audio_output"] = False
    save(view / "config.json", config)
    save(view / "model.safetensors.index.json", {"metadata": {}, "weight_map": selected})
    save(LOCAL / "model-ready.json", dict(repo=REPO, revision=REV, sha256=hashes, audio_input=True, audio_output=False))
    print("Verified audiovisual Thinker:", len(selected), "tensors in", len(shards), "shards", flush=True)


def decoded(file):
    import numpy as np

    base = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(file)]
    audio = subprocess.check_output(base + ["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
    crop = "crop=390:390:207:61," if file.stem.startswith("A") else ""
    raw = subprocess.check_output(base + ["-map", "0:v:0", "-vf",
                                  f"{crop}fps={FPS},scale={SIZE}:{SIZE}:force_original_aspect_ratio=decrease,pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2",
                                  "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    pcm = np.frombuffer(audio, "<f4").copy()
    frames = np.frombuffer(raw, np.uint8).copy().reshape(-1, SIZE, SIZE, 3)
    if not 1 <= len(pcm)/16000 <= 10 or abs(len(frames)/FPS-len(pcm)/16000) > .22:
        raise ValueError("Missing audio or video, or the media clocks differ")
    return frames, pcm


def score(folder, destination):
    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    if not (LOCAL / "model-ready.json").exists():
        raise IOError("Verified model is not ready")
    files = sorted(folder.glob("*.mp4"))
    if not files:
        raise ValueError("No anonymous review clips")
    destination.mkdir(parents=True, exist_ok=True)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        LOCAL / "thinker", dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"},
        local_files_only=True).eval()
    if model.has_talker:
        raise RuntimeError("Unexpected audio generation branch")
    proc = Qwen2_5OmniProcessor.from_pretrained(LOCAL / "thinker", local_files_only=True)
    for file in files:
        if not re.fullmatch(r"[AC]\d{3}", file.stem):
            raise ValueError("Expected an anonymous ID")
        result = destination / (file.stem + ".json")
        source_sha = digest(file)
        if result.exists():
            saved = json.loads(result.read_bytes())
            if saved["media_sha256"] != source_sha or saved["revision"] != REV or saved["prompt_sha256"] != hashlib.sha256(PROMPT.encode()).hexdigest():
                raise ValueError("Existing audiovisual rating has a different source")
            continue
        frames, pcm = decoded(file)
        chat = [{"role":"system","content":[{"type":"text","text":"你是普通话数字人表演的视听评审。请依据实际声音和画面作判断。"}]},
                {"role":"user","content":[{"type":"video","video":str(file)},{"type":"text","text":PROMPT}]}]
        prompt = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[prompt], audio=[pcm], videos=[frames], return_tensors="pt", padding=True,
                      videos_kwargs={"fps": FPS, "do_sample_frames": False, "use_audio_in_video": True,
                                     "size": {"shortest_edge": SIZE*SIZE, "longest_edge": SIZE*SIZE}})
        if "input_features" not in inputs or "pixel_values_videos" not in inputs:
            raise ValueError("A modality is missing from model input")
        inputs = inputs.to(model.device)
        for k, value in inputs.items():
            if torch.is_floating_point(value):
                inputs[k] = value.to(torch.bfloat16)
        with torch.inference_mode():
            ids = model.thinker.generate(**inputs, use_audio_in_video=True, max_new_tokens=160, do_sample=False)
        rendered = proc.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        match = re.search(r"\{.*?\}", rendered, flags=re.S)
        try:
            answer = json.loads(match[0]) if match else {}
        except ValueError:
            answer = {}
        if (type(answer.get("score")) is not int or not 1 <= answer["score"] <= 5 or
                not str(answer.get("heard", "")).strip() or not str(answer.get("observation", "")).strip()):
            save(destination / (file.stem + ".invalid.json"), {"response": rendered, "revision": REV})
            raise ValueError("Unable to parse audiovisual judgment for " + file.stem)
        save(result, dict(id=file.stem, media_sha256=source_sha, repo=REPO, revision=REV, fps=FPS, input_video_frames=len(frames),
                          audio_samples=len(pcm), sample_rate=16000, prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
                          answer=answer, raw=rendered, timestamp=time.time()))
        print(file.stem, "completed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fetch", "score"))
    p.add_argument("--media", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.action == "fetch":
        os.nice(8)
        fetch()
    elif args.media and args.output:
        score(args.media, args.output)
    else:
        p.error("Scoring requires both --media and --output")
