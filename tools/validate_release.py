"""Read-only integrity check for the installed studio, released assets and offline scene."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_release(root=ROOT):
    manifest = json.loads((root / "source-manifest.json").read_bytes())
    artifacts = manifest["artifacts"]
    release = manifest["release"]
    scene = release["dialogue_response"]
    selected = json.loads((root / "assets/models/selection.json").read_bytes())
    roles = {"default": "default_speaking", "body": "companion_body", "listener": "listening"}
    if any(selected[role] != release[name] for role, name in roles.items()):
        raise ValueError("Runtime selection disagrees with release")
    verification = json.loads((root / scene["verification"]).read_bytes())
    film = verification["film"]
    if (film["file"] != scene["film"] or
            any(film[k] != artifacts[scene["film"]][k] for k in ("sha256", "bytes"))):
        raise ValueError("Wrong film in verification record")
    if any(verification["model"][role] != selected[role] for role in roles):
        raise ValueError("Wrong model in verification record")
    required = {"assets/models/selection.json", scene["script"], scene["verification"],
                scene["listener_fit"], scene["film"], "web/studio.bundle.js", "web/neutral.json",
                "runtime/conversation.py", "runtime/serve.py", release["conversation"]["model"],
                "runtime/local_reply.py", "runtime/local-signal.cjs", "runtime/launch.py", "Start-Actor.cmd",
                "runtime/voice.py", "runtime/voice_step.py", "runtime/speech_alignment.py",
                "runtime/reaction_live.py", "runtime/dialogue_motion.py", "runtime/dialogue_intent.py",
                "runtime/phrase_intent.py",
                "runtime/bioframe_stream.py", "web/speech-playout.js", "web/speech-worker.js",
                "web/audio-worklet.js", "web/pixel-streaming.js"}
    for group in ("speaking_weights", "listener_weights", "surface_inference", "surface_training_inputs"):
        required.update(release[group])
    for name in ("model.int8.onnx", "tokens.txt"):
        required.add(f"{release['conversation']['asr']}/{name}")
    for i in range(film["turns"]):
        required.add(str(Path(scene["film"]).parent.as_posix() + f"/audio/{i:02d}.wav"))
    if missing := required.difference(artifacts):
        raise ValueError(f"Missing entries: {sorted(missing)}")
    errors = []
    for name, expected in artifacts.items():
        file = root / name
        if not file.is_file() or file.stat().st_size != expected["bytes"]:
            errors.append(name)
            continue
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                errors.append(name)
    if errors:
        raise ValueError(f"Missing or changed files: {errors}")
    return {"verified": len(artifacts), "selected": selected, "audio_turns": film["turns"]}


if __name__ == "__main__":
    print(json.dumps(verify_release(), ensure_ascii=False))
