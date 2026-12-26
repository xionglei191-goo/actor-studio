"""Local, paired dialogue regression using the actual streaming performer and one audio clock."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = ROOT / "tests/fixtures/expression/dialogue.json"
RATE = 24000
HZ = 60
ABLATIONS = ("reference", "posture", "selection", "joint")
TRIALS = ("classic", "combined", "dialogue", "responsive", "prior", "reactive", *ABLATIONS)


def synthesize(rows, folder):
    """Synthesize each line only once. Both sides must consume the same samples."""
    import torch
    from runtime.voice import Voice

    torch.set_num_threads(2)
    voice = Voice()
    for i, row in enumerate(rows):
        target = folder / f"{i:02d}.wav"
        if target.exists() or "audio_from" in row:
            continue
        seed = row.get("voice_seed", 23 + i)
        torch.manual_seed(seed)
        speaker = row.get("speaker", "Vivian" if row["who"] == "actor" else "Ryan")
        if voice.native is not None:
            blocks = voice.stream(row["text"], seed=seed, instruct_override=row.get("instruct"))
        else:
            blocks = ((x, rate) for x, rate, _ in voice.model.generate_custom_voice_streaming(
                text=row["text"], language="Chinese", speaker=speaker,
                instruct=row.get("instruct", "用自然的普通话跟朋友交谈。"),
                chunk_size=4, max_new_tokens=voice.token_limit(row["text"])))
        pcm = []
        for block, rate in blocks:
            assert rate == RATE
            pcm.append(np.asarray(block).reshape(-1))
        samples = np.concatenate(pcm)
        sf.write(target, samples, RATE)
        print(i, speaker, round(len(samples)/RATE, 2), row["text"], flush=True)


class RecordedLine:
    def __init__(self, pcm):
        self.pcm = pcm

    def stream(self, text, history, seed, instruct_override=None):
        for offset in range(0, len(self.pcm), 4800):
            yield self.pcm[offset:offset+4800], RATE


def timeline(rows, folder):
    cursor = 0
    events, samples, parts = [], [], []
    for i, row in enumerate(rows):
        source = row.get("audio_from", i)
        assert 0 <= source <= i and rows[source]["text"] == row["text"] and rows[source]["who"] == row["who"]
        pcm, rate = sf.read(folder / f"{source:02d}.wav", dtype="float32")
        assert pcm.ndim == 1 and rate == RATE and np.isfinite(pcm).all()
        gap = round(row["gap"] * HZ)
        start = cursor + gap
        size = round(len(pcm) * row.get("interrupt", 1.) * HZ / RATE)
        stop = start + size
        if row["who"] == "actor":
            # TTS preparation begins before PCM zero, including a real device wait.
            begin = start - min(round(.85 * HZ), gap // 2)
        else:
            begin = start
        events.append(dict(**row, index=i, begin=begin, start=start, stop=stop))
        samples.append(pcm)
        audio = np.zeros((size + gap) * 400, "f")
        take = pcm[:size*400].copy()
        if "interrupt" in row:
            take[-240:] *= np.linspace(1, 0, 240)
        audio[gap*400:gap*400+len(take)] = take
        parts.append(audio)
        cursor = stop
    parts.append(np.zeros(3 * RATE, "f"))
    return events, samples, np.concatenate(parts)


def listen(events, audio, seed, responsive, *, dialogue=False):
    from runtime.listener_response import SpeechSegments, recognize, appraisal
    from runtime.reaction_replay import mono
    from runtime.reaction_live import LiveListener
    from runtime.reaction_spec import DEFAULT_INTENT

    tracks, cues = {}, []
    for i, event in enumerate(events):
        if event["who"] != "peer" or i and events[i-1]["who"] == "peer":
            continue
        start = event["begin"]
        stop = next((e["begin"] for e in events[i+1:] if e["who"] == "actor"), len(audio)//400)
        x = mono(audio[start*400:stop*400], RATE)
        live = LiveListener("small-timing", seed, DEFAULT_INTENT, str(i), responsive=responsive,
                            dialogue=dialogue)
        segments = SpeechSegments()
        # Decode complete phrases only. Hold results for a fixed 200 ms so all
        # runs get the same information at the same time, independent of CPU load.
        queue = {}
        for j in range(0, stop - start, 2):
            chunk = x[round(j*16000/60):round((j+2)*16000/60)]
            if j in queue:
                words, decision = queue[j]
                label = None
                if decision is not None:
                    label = decision[0]
                    live.confirm_recognized(decision)
                cues.append(dict(tick=start+j, label=label, words=words))
            if responsive:
                for _, block in segments.push(chunk):
                    words = recognize(block)
                    queue[j+14] = (words, appraisal(words, contextual=dialogue))
            tracks[start+j] = live.push(chunk)
    return tracks, cues


def replay(events, samples, audio, name, folder, seed, model, profile):
    import threading
    from runtime import serve
    from runtime.attention import SpatialAttentionController
    from runtime.bioframe_stream import AudioPlayoutClock, BioFrameBroadcaster

    # Hold blink policy and textual direction fixed across the four acoustic
    # trials. Change only the source selector and the listening posture.
    class PairedStage(BioFrameBroadcaster):
        def _claim_stage(self, *args, **kwargs):
            super()._claim_stage(*args, **kwargs)
            if self._turns and self._turns.dialogue:
                self._turns.dialogue.contextual = False
                if name in ABLATIONS:
                    self._turns.dialogue.retain_posture = name in ("posture", "joint")
                    self.ocular.left.pace_dialogue = self.ocular.right.pace_dialogue = False

    factory = PairedStage if name == "prior" or name in ABLATIONS else BioFrameBroadcaster
    stage = factory(fps=HZ, udp_enabled=False)
    SpatialAttentionController().attach_to_broadcaster(stage)
    stage._stream_start_mono = 10000.
    session = None if name == "classic" else "audit"
    dialogue = profile if name not in ("classic", "combined", "responsive") else None
    tracks, cues = listen(events, audio, seed, name in ("responsive", "prior", "reactive"),
                          dialogue=bool(dialogue) and name not in ("reference", "posture"))
    start = {row["begin"]: row for row in events}
    frames, plans = [], []
    clock, token = None, None
    for k in range(len(audio)//400):
        now = stage._stream_start_mono + k/HZ
        if k in start:
            line = start[k]
            i = line["index"]
            if line["who"] == "peer":
                if token is None:
                    token = f"peer-{i}"
                    stage.open_listener(token, performance_session=session, dialogue_profile=dialogue, seed=seed)
                clock = None
            else:
                clock = AudioPlayoutClock()
                token = None
                pcm = samples[i]
                serve.voice = RecordedLine(pcm)
                # Never supply the unplayed portion of an interrupted utterance as context.
                history = "".join(e["text"] for e in events[:i] if "interrupt" not in e)[-220:]
                req = dict(text=line["text"], history=history, seed=seed, model=model,
                           delivery_note=line.get("instruct"),
                           expression_style="auto", response_profile=profile, dialogue_profile=dialogue,
                           utterance_id=f"actor-{i}", performance_session=session,
                           expression_profile="coordinated" if session else "classic")
                packets = []
                if name in ABLATIONS:
                    from unittest.mock import patch
                    with patch("runtime.dialogue_intent.reply_attitude", return_value=None):
                        serve.perform(req, threading.Event(), packets.append, stage, audio_playout=clock)
                else:
                    serve.perform(req, threading.Event(), packets.append, stage, audio_playout=clock)
                if packets[-1]["type"] != "end":
                    raise RuntimeError(packets[-1])
                plans.append(packets[0])
                onset = line["start"]
            print(name, i, k, flush=True)
        if k in tracks:
            stage._recording[1].append(tracks[k], now)
        if clock is not None and not clock.finished and k >= onset-14:
            sample = min(len(pcm), max(0, (k-onset)*400))
            done = sample == len(pcm)
            if done or (k-onset) % 2 == 0:
                clock.update(dict(sample=sample, rate=RATE, buffered=len(pcm),
                                  lead_ms=min(0., (k-onset)/HZ)*1000,
                                  moving=not done, finished=done), now=now)
        frame = stage.emit_tick(1/HZ, now)
        assert frame.seq == k and abs(frame.timestamp_ms - k*1000/HZ) < 1.e-5
        frames.append(frame.to_dict(suppress_face_blink=True))
    out = folder / name
    out.mkdir(exist_ok=True)
    for key, data in (("frames", frames), ("plans", plans), ("cues", cues)):
        (out/f"{key}.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,
                                                 separators=(",",":")), encoding="utf8")
    print(name, len(frames), cues, flush=True)


def same_audio_motion(rows, events):
    """Direction similarity after removing each take's own static pose.

    Compare equal audio windows in the input schedule, without stretching them
    to maximise correlation. A stationary take has no direction to compare.
    """
    from scipy.spatial.transform import Rotation
    from runtime.bioframe import JOINT_NAMES
    from runtime.bioframe_stream import _NEUTRAL_FRAME_219

    neutral = _NEUTRAL_FRAME_219[51:].reshape(-1, 4)
    pairs = []
    for event in events:
        if event["who"] != "actor" or "audio_from" not in event:
            continue
        prior = events[event["audio_from"]]
        count = min(r["stop"] - r["start"] for r in (prior, event))
        item = dict(ticks=count, start=[prior["start"], event["start"]], joints={})
        if count < 2:
            continue
        for name in ("Head", "Spine2", "Spine1", "Spine", "LeftShoulder", "RightShoulder"):
            rest = Rotation.from_quat(neutral[JOINT_NAMES.index(name)])
            paths = []
            for start in item["start"]:
                path = Rotation.from_quat([r["l1_body"][name] for r in rows[start:start+count]])
                paths.append(np.degrees((rest.inv() * path).as_rotvec()))
            a, b = paths
            u, v = a - a.mean(0), b - b.mean(0)
            size = np.linalg.norm(u) * np.linalg.norm(v)
            item["joints"][name] = dict(similarity=float((u*v).sum()/size) if size > 1.e-9 else None,
                                       rms_deg=float(np.sqrt(np.square(a-b).sum(1).mean())))
        pairs.append(item)
    return pairs


def measurement(folder, name, events):
    from scipy.spatial.transform import Rotation
    from runtime.bioframe import JOINT_NAMES
    from runtime.bioframe_stream import _NEUTRAL_FRAME_219
    from runtime.rig import FACE
    from runtime.ocular_physiology import DEFAULT_HEAD_WORLD_M

    rows = json.loads((folder/name/"frames.json").read_bytes())
    region = [i for i, s in enumerate(FACE) if s.startswith(("brow", "eyeSquint", "cheekSquint"))]
    face = np.array([f["l2_face"] for f in rows])[:, region]
    steps = np.r_[0., abs(np.diff(face, axis=0)).max(axis=1)]
    stages = np.asarray([f["clock"]["stage"] for f in rows])
    def joint(key):
        return Rotation.from_quat([f["l1_body"][key] for f in rows])
    def travel(q):
        return np.r_[0., np.degrees((q[:-1].inv()*q[1:]).magnitude())]

    head = joint("Head")
    head_step = travel(head)
    shoulder = np.maximum(travel(joint("LeftShoulder")), travel(joint("RightShoulder")))
    eyes = [f["l3_organs"] for f in rows]
    local = np.array([o["gaze_target_mm"] for o in eyes])
    world = np.array([o["gaze_target_world"] for o in eyes])
    # This scene has a stationary interlocutor and no external attention offsets.
    error = np.linalg.norm(head.apply(local) - (world - DEFAULT_HEAD_WORLD_M)*1000., axis=1)
    closed = np.asarray([o["blink_pulse"] > .75 for o in eyes])
    starts = np.flatnonzero(np.diff(np.r_[0,closed.astype(int)]) == 1)
    rest = Rotation.from_quat(_NEUTRAL_FRAME_219[51:].reshape(-1, 4)[JOINT_NAMES.index("Head")])
    offset = np.degrees((rest.inv() * head).as_rotvec())
    waits = stages == "pre_speech"
    listening = stages == "listening"
    result = dict(frames=len(rows), stages={key:int(sum(stages == key)) for key in np.unique(stages)},
                  same_audio=same_audio_motion(rows, events),
                  listening_points=len(np.unique(np.round(world[listening], 4), axis=0)),
                  listening_shifts=int(np.sum((np.linalg.norm(np.diff(world, axis=0), axis=1) > .01)
                                              & listening[1:] & listening[:-1])),
                  head_max_deg=float(head_step.max()), shoulder_max_deg=float(shoulder.max()),
                  gaze_transform_max_mm=float(error.max()), gaze_transform_over_1mm=int(sum(error > 1.)),
                  brow_peak=float(face[:, :5].max()), upper_step=float(steps.max()),
                  waiting_flat_steps=int(sum(waits & (steps < .00001))),
                  listening_inactive=int(sum(listening & (face.max(1) < .0001))),
                  listening_median=float(np.median(face[listening].max(1))),
                  blink_events=len(starts), blink_ticks=starts.tolist(),
                  blink_min_gap_s=float(np.diff(starts).min()/HZ) if len(starts)>1 else None,
                  blink_max_gap_s=float(np.diff(np.r_[0, starts, len(rows)]).max()/HZ),
                  blink_peak_in_second=max((int(sum((starts >= i) & (starts < i+HZ))) for i in starts), default=0),
                  blink_frames=int(closed.sum()), changes=[])
    for i, event in enumerate(events):
        if i and event["who"] != events[i-1]["who"]:
            k = event["begin"]
            w = slice(k, k+24)
            result["changes"].append(dict(tick=k, to=event["who"], head=float(head_step[w].max()),
                shoulder=float(shoulder[w].max()), gaze=float(error[w].max()), face=float(steps[w].max())))
            if event["who"] == "peer" and k+HZ < len(rows) and listening[k:k+HZ+1].all():
                # Projection removes a new sideways gesture unrelated to the
                # outgoing pose. Keep its sign to catch a return past neutral.
                prior = offset[k-1]
                angle = float(np.linalg.norm(prior))
                if angle > .1:
                    result["changes"][-1].update(head_start_deg=angle,
                        along_prior_after_1s_deg=float(offset[k+HZ] @ prior / angle))
    return result


def _same_clock(a, b):
    return all(a[k] == b[k] for k in ("seq", "timestamp_ms", "clock"))


def protected(folder, old, new):
    from runtime.rig import FACE

    original, candidate = [json.loads((folder/n/"frames.json").read_bytes()) for n in (old, new)]
    phonetic = [i for i, s in enumerate(FACE) if s.startswith(("jaw", "mouth"))]
    organs = ("bilabial_seal", "tongue", "upper_lip_forward", "lower_lip_forward",
              "tongue_lateral_aperture", "tongue_tip_height_mm")
    counts = dict(clock=0, articulators=0, speaking_mouth=0)
    for x,y in zip(original, candidate, strict=True):
        counts["clock"] += int(not _same_clock(x, y))
        counts["articulators"] += int(any(x["l3_organs"].get(k) != y["l3_organs"].get(k) for k in organs))
        if x["clock"]["stage"] != "listening":
            counts["speaking_mouth"] += int(any(x["l2_face"][i] != y["l2_face"][i] for i in phonetic))
    if any(counts.values()):
        raise ValueError(f"{old} -> {new}: {counts}")
    return counts


def compare_listener_response(folder, old, new, *, different_cues=False):
    """Allow a diminishing trace of the last smile only on a silent lead.

    Different ASR decisions can also change the underlying expression and
    either corner during the original 320 ms handoff. Use protected() for
    ablations that should change neither the expression nor its release.
    """
    from runtime.rig import FACE

    original, candidate = [json.loads((folder/n/"frames.json").read_bytes()) for n in (old, new)]
    allowed = ("mouthSmile", "mouthFrown") if different_cues else ("mouthSmile",)
    corners = [i for i, s in enumerate(FACE) if s.startswith(allowed)]
    fixed = [i for i, s in enumerate(FACE) if s.startswith(("jaw", "mouth")) and i not in corners]
    organs = ("bilabial_seal", "tongue", "upper_lip_forward", "lower_lip_forward",
              "tongue_lateral_aperture", "tongue_tip_height_mm")
    handoff = 0
    last_listening = -HZ
    limit = .32 if different_cues else .15
    previous = np.zeros(len(corners))
    for i, (x, y) in enumerate(zip(original, candidate, strict=True)):
        if not _same_clock(x, y) or any(x["l3_organs"].get(k) != y["l3_organs"].get(k) for k in organs):
            raise ValueError(f"Articulation or clock changed at {i}")
        stage = x["clock"]["stage"]
        delta = np.array([y["l2_face"][j] - x["l2_face"][j] for j in corners])
        if stage == "listening":
            last_listening = i
            previous = np.maximum(0., delta)
            continue
        if any(x["l2_face"][j] != y["l2_face"][j] for j in fixed):
            raise ValueError(f"Oral motion changed at {i}")
        if stage != "pre_speech" or x["clock"]["sample_index"]:
            last_listening = -HZ
        if delta.any():
            if i-last_listening > limit*HZ:
                raise ValueError(f"Corner drive changed outside the handoff at {i}")
            if not different_cues and (np.any(delta < -1e-8) or np.any(delta > previous + 1e-8)):
                raise ValueError(f"Unobserved or increasing smile during handoff at {i}")
            handoff += 1
        previous = delta
    return dict(clock=0, articulators=0, speaking_mouth=0, pre_speech_corner_frames=handoff)


def compare_different_cues(folder, old, new):
    return compare_listener_response(folder, old, new, different_cues=True)


def audio_alignment(reference, decoded, events):
    """Check the mux clock, not phoneme accuracy. Measure each turn independently."""
    from scipy.signal import correlate

    if (reference.ndim != 1 or decoded.ndim != 1 or len(decoded) < len(reference)
            or len(decoded) - len(reference) >= 1024 or not events):
        raise ValueError("Missing samples or excessive AAC padding")
    lags, similarity = [], []
    for event in events:
        span = slice(event["start"] * 400, event["stop"] * 400)
        a = reference[span].astype(float)
        b = decoded[span].astype(float)
        energy = np.linalg.norm(a) * np.linalg.norm(b)
        if not np.isfinite(energy) or energy <= 1.e-8:
            raise ValueError("Silent or invalid dialogue turn")
        scores = correlate(b, a, mode="full", method="fft") / energy
        lags.append(int(scores.argmax()) - len(a) + 1)
        similarity.append(float(scores[len(a)-1]))
    return dict(decoded_audio_samples=len(decoded), largest_abs_audio_offset_samples=max(map(abs, lags)),
                min_audio_correlation=round(min(similarity), 6))


def check_recorded_audio(path, info):
    import imageio_ffmpeg
    import subprocess

    source = path.parent.parent / "dialogue.wav"
    if hashlib.sha256(source.read_bytes()).hexdigest() != info["audio_sha256"]:
        raise ValueError("Reference audio changed")
    reference, rate = sf.read(source, dtype="float32")
    if rate != RATE or info["fps"] != HZ:
        raise ValueError("Unexpected dialogue clock")
    pcm = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
                                   "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-"])
    result = audio_alignment(reference, np.frombuffer(pcm, "<f4"), info["events"])
    if result["largest_abs_audio_offset_samples"] or result["min_audio_correlation"] < .99:
        raise ValueError(f"Different soundtrack or clock slip: {result}")
    return result


def screen_measurement(path, info):
    """Measure the decoded image independently of rig values at the locked camera."""
    import cv2
    cv2.setNumThreads(1)
    src = cv2.VideoCapture(str(path))
    fps = src.get(cv2.CAP_PROP_FPS)
    assert fps == 30.
    previous = None
    steps = [0.]
    # A fixed lattice over the upper face in the production 85 mm medium shot.
    # Avoid mouth motion and do not use the face controls in the flow estimate.
    grid = np.mgrid[.404:.597:19j, .305:.529:13j].reshape(2, -1).T
    while True:
        ok, rgb = src.read()
        if not ok:
            break
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        if previous is None:
            size = gray.shape[::-1]
            points = (grid * size).astype("f")
        else:
            q, valid, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None,
                                                  winSize=(25, 25), maxLevel=2)
            assert valid.sum() > len(points)*.7
            steps.append(float(np.median(np.linalg.norm(q - points, axis=1)[valid[:, 0] > 0])))
        previous = gray
    src.release()
    assert len(steps) == int(np.ceil(round(info["seconds"]*fps, 6)))
    events = info["events"]
    changes = []
    for i, event in enumerate(events):
        if i and events[i-1]["who"] != event["who"]:
            k = event["begin"] // 2
            window = steps[k:k+13]
            changes.append(dict(input_tick=event["begin"], to=event["who"],
                                peak_px=max(window), peak_frame=k+int(np.argmax(window))))
    return dict(size=size, fps=fps, frames=len(steps), peak_px=max(steps), audio=check_recorded_audio(path, info),
                peak_frame=int(np.argmax(steps)), p95_px=float(np.percentile(steps, 95)),
                median_px=float(np.median(steps)), changes=changes)


def check_replies():
    """Same neutral answer after two explicit, opposite actor reactions, away from the main scene."""
    import threading
    import torch
    from runtime import serve
    from runtime.attention import attach_to_broadcaster
    from runtime.bioframe_stream import AudioPlayoutClock, BioFrameBroadcaster
    from runtime.phrase_intent import primary
    from runtime.reaction_live import LiveListener
    from runtime.reaction_spec import DEFAULT_INTENT
    from runtime.rig import FACE

    torch.set_num_threads(2)
    records = []
    folder = ROOT / "tests/fixtures/speech"
    rows = json.loads((folder/"phrases.json").read_bytes())
    # A control cue specifies the listener's attitude. It is deliberately not an ASR test.
    peer, rate = sf.read(folder/"zh-01-partner.wav", dtype="float32")
    assert rate == 16000
    for model, index, seed, profile in ((serve.BODY_MODEL, 0, 11, "generic"),
                                         (serve.V10_MODEL_NAME, 2, 47, "beat-03")):
        row = rows[index]
        pcm, rate = sf.read(folder/row["file"], dtype="float32")
        assert rate == RATE
        for mode in ("combined", "dialogue"):
            tracks = []
            for attitude in (0, 4):
                stage = BioFrameBroadcaster(udp_enabled=False)
                attach_to_broadcaster(stage)
                stage._stream_start_mono = 10000.
                session = dict(performance_session="counterfactual",
                               dialogue_profile=profile if mode == "dialogue" else None)
                stage.open_listener("peer", seed=seed, **session)
                listener = LiveListener("small-timing", seed, DEFAULT_INTENT, "peer", dialogue=mode == "dialogue")
                listener.confirm_partner(.4, .1, 1500, primary(attitude, .52))
                for k in range(72):
                    now = 10000 + k/HZ
                    if k%2 == 0:
                        audio = peer[round(k*16000/HZ):round((k+2)*16000/HZ)]
                        stage._recording[1].append(listener.push(audio), now)
                    stage.emit_tick(1/HZ, now)
                clock, packets = AudioPlayoutClock(), []
                serve.voice = RecordedLine(pcm)
                request = dict(text=row["text"], history="", seed=seed, model=model,
                               utterance_id="reply", response_profile=profile,
                               expression_profile="coordinated", expression_style="auto", **session)
                serve.perform(request, threading.Event(), packets.append, stage, audio_playout=clock)
                if packets[-1]["type"] != "end":
                    raise RuntimeError(packets[-1])
                frames = []
                for k in range(-54, int(np.ceil(len(pcm)/400))+60):
                    now = 10000 + (k+126)/HZ
                    if k >= -14 and not clock.finished:
                        sample = min(len(pcm), max(0, k*400))
                        end = sample == len(pcm)
                        clock.update(dict(sample=sample, rate=RATE, buffered=len(pcm),
                                          lead_ms=min(0., k/HZ)*1000, moving=not end, finished=end), now=now)
                    f = stage.emit_tick(1/HZ, now)
                    frames.append([f.l2_face[FACE.index(ch)] for ch in
                                   ("browInnerUp", "cheekSquintLeft", "eyeSquintLeft", "jawOpen")]
                                  + [f.clock.sample_index, f.l3_organs.bilabial_seal])
                tracks.append(np.asarray(frames))
            diff = np.abs(tracks[0] - tracks[1])
            assert not diff[:, 3:].any()
            records.append(dict(model=model, profile=profile, seed=seed, mode=mode, text=row["text"],
                                reply_ticks=len(diff), wait_difference=float(diff[26:38, :3].max()),
                                ending_difference=float(diff[-30:, :3].max())))
            print(records[-1], flush=True)
    return records


def check_cadence():
    """Loopback only. Exercise the same WebSocket with both display timer implementations."""
    import threading
    from unittest.mock import patch

    import torch
    from fastapi.testclient import TestClient
    from runtime import serve
    from runtime.bioframe import validate_bioframe
    from runtime.bioframe_stream import BioFrameBroadcaster

    torch.set_num_threads(2)
    fixture = ROOT / "tests/fixtures/speech"
    line = json.loads((fixture/"phrases.json").read_bytes())[0]
    pcm, rate = sf.read(fixture/line["file"], dtype="float32")
    assert rate == RATE
    stage = serve.bioframe_broadcaster
    stage.configure_udp(enabled=False)
    serve.voice = RecordedLine(pcm)
    request = dict(type="perform", text=line["text"], history="", seed=11, model=serve.V10_MODEL_NAME,
                   expression_profile="coordinated", dialogue_profile="generic",
                   performance_session="realtime-audit", utterance_id="live-probe")
    packets = []
    serve.perform(request, threading.Event(), packets.append, BioFrameBroadcaster(udp_enabled=False))
    assert packets[-1]["type"] == "end"
    results = []
    for index, worker in enumerate((False, True, True, False)):
        with (patch("runtime.bioframe_stream._COARSE_CLOCK", worker), patch.object(serve, "warm", lambda: None),
              TestClient(serve.app) as client, client.websocket_connect("/api/bioframe?fps=60") as ws):
            for _ in range(12):
                ws.receive_text()
            ws.send_json(dict(request, performance_session=f"clock-{index}"))
            clock, stages = [], []
            for _ in range(900):
                frame = json.loads(ws.receive_text())
                validate_bioframe(frame)
                kind = frame["clock"]["stage"]
                if not stages or kind != stages[-1]:
                    stages.append(kind)
                if kind == "speaking":
                    clock.append([frame["seq"], frame["timestamp_ms"], 1000*frame["clock"]["audio_time_s"]])
                if "post_speech" in stages and kind == "listening":
                    break
            assert stages[-4:] == ["pre_speech", "speaking", "post_speech", "listening"], stages
            c = np.array(clock)
            dt = np.diff(c[:, 1])
            lag = (c[:, 1]-c[0, 1]) - (c[:, 2]-c[0, 2])
            results.append(dict(worker=worker, frames=len(clock), seq_skips=int(sum(np.diff(c[:, 0]) != 1)),
                                ms_p05_p50_p95_max=np.percentile(dt, [5,50,95,100]).round(3).tolist(),
                                over_25ms=int(sum(dt > 25)), peak_relative_error_ms=float(abs(lag).max())))
            print(results[-1], flush=True)
    return results


def run(args, scene):
    import torch
    from runtime import serve

    torch.set_num_threads(2)
    events, samples, audio = timeline(scene, args.folder)
    sf.write(args.folder / "dialogue.wav", audio, RATE)
    info = dict(events=events, fps=HZ, seconds=len(audio)/RATE, seed=args.seed,
                audio_sha256=hashlib.sha256((args.folder/"dialogue.wav").read_bytes()).hexdigest())
    (args.folder/"timeline.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
    model = serve.BODY_MODEL if args.model == "H" else serve.V10_MODEL_NAME
    for name in args.trials:
        replay(events, samples, audio, name, args.folder, args.seed, model, args.profile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--synthesize", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--replies", action="store_true")
    parser.add_argument("--cadence", action="store_true")
    parser.add_argument("--screen", nargs="+", choices=TRIALS)
    parser.add_argument("--render", nargs="+", choices=TRIALS,
                        help="Record the selected 60 Hz tracks in an independent local UE game")
    parser.add_argument("--trials", nargs="+", choices=TRIALS)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--model", choices=["V10", "H"], default="V10")
    parser.add_argument("--profile", default="generic")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    scene = json.loads(args.scene.read_bytes())
    if args.synthesize:
        synthesize(scene, args.folder)
    if args.trials:
        run(args, scene)
    if args.cadence:
        (args.folder/"cadence.json").write_text(json.dumps(check_cadence(), indent=2), encoding="utf8")
    if args.replies:
        (args.folder/"replies.json").write_text(json.dumps(check_replies(), ensure_ascii=False,
                                                         indent=2, allow_nan=False), encoding="utf8")
    if args.render:
        from tools.solo_performance_study.stage import render_performance
        for name in args.render:
            render_performance(args.folder, name)
    if args.screen:
        info = json.loads((args.folder/"timeline.json").read_bytes())
        for name in args.screen:
            dest = args.folder/name
            stats = screen_measurement(dest/"performance.mp4", info)
            (dest/"screen.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")
    if args.measure:
        info = json.loads((args.folder/"timeline.json").read_bytes())
        results = {n:measurement(args.folder, n, info["events"]) for n in TRIALS
                   if (args.folder/n/"frames.json").exists()}
        for old, new in (("combined", "dialogue"), ("responsive", "reactive"),
                         *(("reference", t) for t in ABLATIONS[1:])):
            if old in results and new in results:
                compare = protected if new in ABLATIONS else compare_listener_response
                if new == "reactive" and (args.folder/old/"cues.json").read_bytes() != (args.folder/new/"cues.json").read_bytes():
                    compare = compare_different_cues
                results[new]["different_frames"] = compare(args.folder, old, new)
        if "dialogue" in results and "reactive" in results:
            results["reactive"]["vs_acoustic"] = compare_different_cues(args.folder, "dialogue", "reactive")
        if "prior" in results and "reactive" in results:
            results["reactive"]["vs_prior"] = compare_listener_response(args.folder, "prior", "reactive")
        (args.folder/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
