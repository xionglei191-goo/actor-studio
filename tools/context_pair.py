"""Render one stock Mandarin voice line against two preceding circumstances, with identical PCM and style."""
import base64
import json
import os
import subprocess

import numpy as np
import requests
import soundfile as sf
import torch
from websockets.sync.client import connect

from runtime.features import offline
from runtime.rig import ROOT
from runtime.semantics import Semantics
from runtime.serve import encode_array
from training.review import predict


def build():
    torch.set_num_threads(2)
    folder = ROOT / ".cache/context-pair"
    folder.mkdir(exist_ok=True)
    model = requests.get("http://127.0.0.1:8764/api/meta", timeout=5).json()["default"]
    words, seed = "你回来了。", 23
    context = ["等候很久的亲人终于平安到家。", "刚发生了争执，两个人又在门口见面。"]
    audio = []
    with connect("ws://127.0.0.1:8764/api/perform") as ws:
        ws.send(json.dumps(dict(model=model, text=words, history="", seed=seed)))
        for raw in ws:
            packet = json.loads(raw)
            if packet["type"] == "error":
                raise RuntimeError(packet["message"])
            if packet["type"] == "end":
                break
            if packet["type"] == "chunk" and packet["pcm"]:
                audio.append(np.frombuffer(base64.b64decode(packet["pcm"]), dtype="<i2"))
                rate = packet["rate"]
    pcm = np.concatenate(audio)
    sf.write(folder/"voice.wav", pcm, rate, subtype="PCM_16")
    audio_features = offline(pcm.astype("f")/32768, rate)
    encoder = Semantics()
    tracks = []
    for side, history in zip(("left","right"), context):
        motion = predict(model, audio_features, encoder.encode(words,history), seed)
        tracks.append(motion)
        packets = [dict(type="chunk", rate=rate, frame=0, sample=0, count=len(motion),
                        pcm=encode_array(pcm,"<i2"), motion=encode_array(motion,"<f4")),
                   dict(type="end", samples=len(pcm), frames=len(motion))]
        (folder/(side+".json")).write_text(json.dumps(dict(text=words,history=history,model=model,seed=seed,
                                                     packets=packets),ensure_ascii=False),encoding="utf8")
    change = np.abs(tracks[0][:,:22]-tracks[1][:,:22])
    report = dict(text=words,history=context,model=model,seed=seed,voice="Vivian",audio_s=len(pcm)/rate,
                  frames=len(audio_features), mean_nonlip_change=float(change.mean()), max_nonlip_change=float(change.max()))
    (ROOT/"evidence/portrait-context.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print({k:report[k] for k in ("model","audio_s","frames","mean_nonlip_change","max_nonlip_change")})
    export_pair(folder,report["audio_s"])


def export_pair(folder,duration):
    from PIL import Image, ImageDraw, ImageFont
    for side in ("left","right"):
        subprocess.run(["node","tools/export-video.mjs",side],cwd=ROOT,check=True)
    labels=Image.new("RGB",(1392,85),"#141820")
    draw=ImageDraw.Draw(labels)
    font=ImageFont.truetype(os.getenv("ACTOR_CAPTION_FONT","C:/Windows/Fonts/msyh.ttc"),26)
    for x,text in [(348,"等候很久的亲人平安到家"),(1044,"两人争执后在门口再次见面")]:
        draw.text((x,41),text,font=font,fill="#f7f1e5",anchor="mm")
    labels.save(folder/"contexts.png")
    filters=("[0:v]scale=696:464,setsar=1[left];[1:v]scale=696:464,setsar=1[right];"
             "[left][right]hstack[pair];[pair][2:v]vstack=shortest=1,"
             "pad=iw:ceil(ih/2)*2,tpad=start_duration=0.9:stop_duration=0.5:start_mode=clone:stop_mode=clone[v];"
             "[3:a]adelay=900:all=1,apad=pad_dur=0.5[a]")
    ffmpeg=os.getenv("ACTOR_FFMPEG","F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe")
    subprocess.run([ffmpeg,"-v","error","-y","-i",str(folder/"left.mp4"),"-i",str(folder/"right.mp4"),
                    "-loop","1","-framerate","30","-i",str(folder/"contexts.png"),"-i",str(folder/"voice.wav"),
                    "-filter_complex",filters,"-map","[v]","-map","[a]","-t",str(duration+1.4),
                    "-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-c:a","aac","-b:a","128k",
                    "-movflags","+faststart",str(ROOT/"evidence/portrait-context.mp4")],check=True)


if __name__ == "__main__":
    build()
