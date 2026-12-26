import asyncio
import base64
import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketState

from runtime.action_director import ActionDirector
from runtime.acting import ActingDirector, validate_beats
from runtime.affect_engine import AffectiveNeuromuscularEngine
from runtime.articulation import JawRefiner, NativeFaceAnchor, jaw_session
from runtime.respiration import Respiration
from runtime.speaking_posture import SpeakingPosture
from runtime.performance_motion import PerformanceMotion
from runtime.expressive_motion import ExpressionMotion, ListeningMotion
from runtime.expression_state import PROFILE
from runtime.oral_detail import LOWER_PROFILE, OralDetail
from runtime.phrase_intent import PROFILES, validate_keys
from runtime.speaking_intent import EXPRESSION_STYLES, primary_choices, resolve_speaking_plan
from runtime.speech_alignment import SpeechAlignment, aligner_recognizer, articulation_packets
# Keep the original feature and packet imports available to external stream consumers.
from runtime.features import AUDIO_DIM as AUDIO_DIM, AudioFrames as AudioFrames
from runtime.speech_alignment import analysis_packets as analysis_packets
from runtime.mandarin_tongue import approach_alveolar_ridge
from runtime.lip_contact import fit_labiodental_contact
from runtime.facial_response import FacialStream, response_profiles
from runtime.speaking_intent import expression_plan as expression_plan
from runtime.attention import attach_to_broadcaster, router as attention_router
from runtime.bioframe_stream import AudioPlayoutClock, BioFrameBroadcaster, build_bioframes_for_chunk, native_speech_track
from runtime.turn_continuity import valid_session
from runtime.ocular_physiology import BinocularOcularSystem
from runtime.reaction_api import router_for as reaction_router
from runtime.rig import FACE, JOINTS, ROOT, quaternions
from runtime.semantics import Semantics
from runtime.v9_performance import (
    PLUTCHIK_PRESETS,
    V10_MODEL_NAME,
    affect_vector_from_plan,
    get_v10_engine,
    is_v10_performance_available,
    v10_model_report,
)
from runtime.voice import AzureVoice, Voice, configured_voice, prepare_voice_decoder, speech_stream
from runtime.web_assets import browser_filename

web=ROOT/"web"
voice_lock=threading.Lock()
voice=None
encoder=None
director=None
sessions={}
model_dir=ROOT/"assets/models"
BODY_MODEL = "H-dialogue-w128-s23"
warm_state={"state":"loading"}
bioframe_broadcaster=BioFrameBroadcaster()
attach_to_broadcaster(bioframe_broadcaster)


def warm():
    global encoder,voice,director
    try:
        with voice_lock:
            import torch
            torch.set_num_threads(2)
            encoder=Semantics();director=ActionDirector(encoder);voice=configured_voice()
            vec=encoder.encode("你好。")
            director.direct("你好。", "", embedding=vec)
            # Fill the fixed gaze and phrase reference banks before the first
            # unmarked reply. No microphone, LLM or speech provider is called.
            resolve_speaking_plan(encoder, director, "今天聊些什么呢？", "", auto_reply=True)
            if BODY_MODEL in (available := models()):
                session(available[BODY_MODEL])
            jaw_session()
            aligner_recognizer()
            if is_v10_performance_available():
                get_v10_engine()
            if not isinstance(voice, AzureVoice):
                for _ in speech_stream(voice, "你好。", "", 23, threading.Event()):
                    pass
                if voice.worker is not None:
                    warm_state["codec_graphs"] = voice.worker.submit(prepare_voice_decoder, voice.model).result()
                    warm_state["voice_step"] = voice.worker.submit(voice.prepare_stream).result()
        if isinstance(voice, AzureVoice):
            warm_state.update(engine="azure-neural", device="cloud", remote_verified=False)
        elif voice.native is not None:
            warm_state.update(engine="qwentts.cpp", device=voice.native.device)
        else:
            warm_state.update(engine="faster-qwen3-tts", device="cuda")
        warm_state["state"]="ready"
    except (RuntimeError, OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        warm_state.update(state="error",message=str(exc))


@asynccontextmanager
async def lifespan(app):
    bioframe_broadcaster.start()
    threading.Thread(target=warm,daemon=True).start()
    try:
        yield
    finally:
        await bioframe_broadcaster.stop()


app=FastAPI(docs_url=None,redoc_url=None,lifespan=lifespan)
app.include_router(attention_router)
app.include_router(reaction_router(bioframe_broadcaster))


@app.get("/api/voice")
def voice_status():
    return warm_state


def models():
    available = {}
    path = model_dir / f"{BODY_MODEL}.json"
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf8"))
        if report["name"] == BODY_MODEL and (model_dir / report["onnx"]).is_file():
            available[BODY_MODEL] = report
            if is_v10_performance_available():
                available[V10_MODEL_NAME] = v10_model_report()
    return available


@app.get("/")
def index():
    return FileResponse(web/"index.html")


def _default_model_name(found):
    selection = model_dir / "selection.json"
    preferred = json.loads(selection.read_text(encoding="utf8"))["default"] if selection.is_file() else V10_MODEL_NAME
    return preferred if preferred in found else next((name for name in (V10_MODEL_NAME, BODY_MODEL) if name in found), "")


@app.get("/api/meta")
def meta():
    found=models()
    return {"application":"actor-studio","models":list(found),"default":_default_model_name(found),
            "cloud_speech":os.environ.get("ACTOR_TTS_PROVIDER") == "azure-neural",
            "face":FACE,"joints":["Head",*JOINTS],"fps":30,
            "model_sources":{k:r.get("training_device","") for k,r in found.items()},
            "v9_native_models":[V10_MODEL_NAME] if V10_MODEL_NAME in found else [],
            "plutchik_presets":["live",*PLUTCHIK_PRESETS.keys()], "primary_affects":primary_choices(),
            "face_dynamics":True,"oral_timing":True,"lip_support":True,"response_profiles":list(response_profiles()),
            "expressivity":list(PROFILES),"continuous_expression":PROFILE.is_file() and LOWER_PROFILE.is_file()}


def session(report):
    name=report["name"]
    if name not in sessions:
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        sessions[name]=ort.InferenceSession(str(model_dir/report["onnx"]),options,providers=["CPUExecutionProvider"])
    return sessions[name]


def encode_array(x,dtype):
    return base64.b64encode(np.ascontiguousarray(x,dtype=dtype).tobytes()).decode("ascii")


@app.get("/api/direct")
def direct_preview(text: str = "", history: str = "", affect_preset: str = "live",
                   expressivity: str = "balanced", ending_nod: bool | None = None):
    global encoder, director
    if encoder is None:
        import torch
        torch.set_num_threads(2)
        encoder = Semantics()
    if director is None:
        director = ActionDirector(encoder)
    error = _validate_affect_params({"affect_preset": affect_preset, "expressivity":expressivity})
    if error:
        raise HTTPException(422, detail=error)
    plan, _ = resolve_speaking_plan(encoder, director, text[:260], history[:1000], preset=affect_preset,
                                    expressivity=expressivity, ending_nod=ending_nod)
    acting = ActingDirector(plan, text[:260])
    return {**acting.public_plan(plan, history), "acting_beats": acting.describe()}


def _stream_breathing(track, audio_frames, frame_start, plan, state):
    """Compatibility entry point for the offline sample generator."""
    state = state if isinstance(state, Respiration) else Respiration()
    return state.apply(track, audio_frames, plan)[0], state


def _validate_affect_params(req: dict) -> str | None:
    if not valid_session(req.get("performance_session")):
        return "invalid performance_session"
    if type(req.get("face_dynamics", True)) is not bool:
        return "invalid face_dynamics"
    if type(req.get("oral_timing", True)) is not bool:
        return "invalid oral_timing"
    if type(req.get("lip_support", True)) is not bool:
        return "invalid lip_support"
    dialogue = req.get("dialogue_profile")
    if type(req.get("auto_reply", False)) is not bool or (req.get("auto_reply") and not dialogue):
        return "invalid auto_reply"
    note = req.get("delivery_note")
    if note is not None and (not isinstance(note, str) or not note.strip() or len(note)>160):
        return "invalid delivery_note"
    if dialogue is not None and (not req.get("performance_session") or not PROFILE.is_file()
                                 or not isinstance(dialogue, str) or dialogue not in response_profiles()
                                 or req.get("response_profile", dialogue) != dialogue):
        return "invalid dialogue_profile"
    response = req.get("response_profile", "generic")
    if not isinstance(response, str) or response not in response_profiles():
        return "invalid response_profile"
    mode = req.get("expression_profile", "classic")
    if mode not in ("classic", "continuous", "coordinated") or (mode != "classic" and not (PROFILE.is_file() and LOWER_PROFILE.is_file())):
        return "invalid expression_profile"
    if req.get("ending_nod") is not None and type(req["ending_nod"]) is not bool:
        return "invalid ending_nod"
    profile = req.get("expressivity", "balanced")
    if not isinstance(profile,str) or profile not in PROFILES:
        return "invalid expressivity"
    try:
        validate_keys(req.get("affect_keys"), req.get("text",""))
        validate_beats(req.get("acting_beats"), req.get("text",""))
    except (TypeError, ValueError) as exc:
        return str(exc)
    style = req.get("expression_style", "auto")
    if not isinstance(style, str) or style not in ("auto", *EXPRESSION_STYLES):
        return "invalid expression_style"
    preset = req.get("affect_preset")
    if preset is not None:
        if not isinstance(preset, str) or len(preset) > 32:
            return "invalid affect_preset"
        key = preset.strip().lower()
        if key not in ("", "live") and key not in PLUTCHIK_PRESETS:
            return f"unknown affect_preset: {preset}"
    affect = req.get("affect")
    if affect is not None:
        try:
            affect_vector_from_plan(None, affect=affect)
        except (ValueError, TypeError):
            return "invalid affect vector"
    return None


def perform(request, cancelled, publish, broadcaster=None, audio_playout=None):
    global encoder,voice,director
    bc=bioframe_broadcaster if broadcaster is None else broadcaster
    utt_id=None
    while not voice_lock.acquire(timeout=.2):
        if cancelled.is_set():return
    try:
        if cancelled.is_set():return
        found=models()
        req_model=request["model"]
        use_v9=bool(found[req_model].get("v9_native"))
        use_v10=bool(found[req_model].get("v10_dualpath"))
        model=found[BODY_MODEL] if use_v10 else found[req_model]
        runner=session(model)
        if encoder is None:
            import torch
            torch.set_num_threads(2)
            encoder=Semantics()
        if director is None:
            director=ActionDirector(encoder)
        plan,vec=resolve_speaking_plan(encoder,director,request["text"],request["history"],
                                       affect=request.get("affect"), preset=request.get("affect_preset"),
                                       style=request.get("expression_style"), gaze_seed=request["seed"],
                                       affect_keys=request.get("affect_keys"), expressivity=request.get("expressivity","balanced"),
                                       ending_nod=request.get("ending_nod"),
                                       auto_reply=bool(request.get("auto_reply")) and request.get("acting_beats") is None,
                                       delivery_note=request.get("delivery_note") if request.get("acting_beats") is None else None)
        director_motion = PerformanceMotion(plan, encoder, request["text"], vec)
        # Even an unclassified delivery note is an explicit voice direction.
        history = request["history"] if request.get("dialogue_profile") and not request.get("delivery_note") else None
        acting = ActingDirector(plan, request["text"], request.get("acting_beats"), dialogue_history=history)
        profile = request.get("expression_profile", "classic")
        continuous = profile in ("continuous", "coordinated")
        detail = (ExpressionMotion(plan, request["text"], acting.scored, coordinated=profile == "coordinated")
                  if continuous else None)
        if cancelled.is_set():return
        v9_affect=np.asarray(plan.affect, dtype=np.float32)
        if use_v10:
            v9_streamer=get_v10_engine().create_streamer(v9_affect,lookback=32,fps=60.0)
        else:
            v9_streamer=None
        plan_pkt={"type":"plan","plan":acting.public_plan(plan, request["history"]),"model":req_model}
        plan_pkt["acting_beats"] = acting.describe()
        plan_pkt["face_dynamics"] = request.get("face_dynamics", True)
        plan_pkt["oral_timing"] = plan_pkt["face_dynamics"] and request.get("oral_timing", True)
        plan_pkt["lip_support"] = plan_pkt["oral_timing"] and request.get("lip_support", True)
        dialogue = request.get("dialogue_profile")
        if dialogue is not None:
            plan_pkt["dialogue_profile"] = dialogue
        if plan_pkt["face_dynamics"]:
            plan_pkt["response_profile"] = dialogue or request.get("response_profile", "generic")
        if detail is not None:
            plan_pkt["expression_profile"] = profile
            plan_pkt["expression_cues"] = [vars(cue) for cue in detail.control.cues]
        duration_limit = getattr(voice, "max_audio_seconds", None)
        if callable(duration_limit):
            plan_pkt["max_audio_seconds"] = duration_limit(request["text"])
        if use_v9:
            plan_pkt["v9_affect"]=[round(float(x),4) for x in v9_affect]
        publish(plan_pkt)
        include_bioframe=bool(request.get("include_bioframe",False))
        bf_ocular=BinocularOcularSystem(seed=plan.gaze_seed) if include_bioframe else None
        bf_affect=AffectiveNeuromuscularEngine() if include_bioframe else None
        bf_seq=0
        respiration=None
        noise=np.random.default_rng(request["seed"]).standard_normal((1,12)).astype("f")
        state=np.zeros((2,1,model["width"]),"f")
        if voice is None:voice=configured_voice()
        if cancelled.is_set():
            return
        audio_start=0; frame_start=0; rate=24000
        batch = phonetics = features = native_out = None
        refiner = JawRefiner(text=request["text"], valence=plan.valence, arousal=plan.arousal,
                             restraint=plan.restraint, question=plan.discourse_cues.get("question"),
                             affect=plan.affect, prepared=True)
        if cancelled.is_set():
            return
        refiner.use_lip_support = plan_pkt["lip_support"]
        if continuous:
            refiner.oral_detail = OralDetail()
        posture = SpeakingPosture()
        native_anchor = NativeFaceAnchor()
        recognizer = aligner_recognizer() if len(refiner.coarticulator.syllables) >= 2 else None
        alignment = SpeechAlignment(refiner.coarticulator.syllables, recognizer) if recognizer is not None else None
        refiner.coarticulator.timing = alignment

        def drive(centers, phon):
            nonlocal state, batch, phonetics, features, native_out
            nonlocal stance, body_noise, body_state
            features, phonetics = centers, phon
            batch = director_motion.advance(features, refiner.coarticulator, phon['focus'])
            refiner.expression.curve = batch.affect
            if stance is not None and len(features):
                from runtime.dialogue_delivery import select_body_style
                body_noise = select_body_style(runner, request["seed"], state,
                                               batch.embedding[None, 0], stance, kind,
                                               onset=features, delivery=delivery)
                stance = None
                if not use_v10 and not np.array_equal(body_noise, noise):
                    body_state = state.copy()
            # Preserve H's recurrent state through transitions. No additional audio lookahead.
            step = 3 if len(plan.affect_keys)>1 else len(features)
            body = []
            for start in range(0,len(features),step):
                end = min(start+step,len(features))
                inp = {"audio":features[None,start:end], "style_noise":body_noise if use_v10 else noise, "state":state,
                       "embedding":batch.embedding[None,(start+end)//2]}
                out, state = runner.run(None, inp)
                if body_state is not None:
                    # H-only mode shares one model for face and body. Keep the
                    # original face, jaw and its hidden state bit-for-bit.
                    pose, body_state = runner.run(None, {**inp, "style_noise":body_noise, "state":body_state})
                    out = np.concatenate((out[..., :51], pose[..., 51:]), axis=-1)
                body.append(out[0])
            sample = np.concatenate(body)
            quat = quaternions(sample[:,51:].reshape(len(features),-1,6)).reshape(len(features),-1)
            if use_v10:
                native_out = v9_streamer.push(features, affect_curve=batch.affect)
                return np.column_stack([native_out["face_51"],quat])
            return np.column_stack([sample[:,:51],quat])

        muscles = None
        if request.get("face_dynamics", True):
            muscles = FacialStream(plan_pkt["response_profile"], use_v10,
                                   oral_timing=plan_pkt["oral_timing"])

        def compose_rows(motion, tongue, seal):
            nonlocal respiration
            if not len(motion):
                return {}
            if respiration is None:
                respiration = bc.respiratory_state() if isinstance(bc, BioFrameBroadcaster) else Respiration()
            controls = refiner.frame_axes
            motion = posture.apply_track(motion, features, controls[:,2], arousal=controls[:,0])
            director_motion.compose(motion, batch, phonetics, seal)
            attention = acting.apply(motion, refiner.coarticulator, phonetics, seal)
            if detail is not None:
                attention = detail.apply(motion, features, refiner.coarticulator, phonetics, seal, attention)
            attention = acting.apply_reply(motion, refiner.coarticulator, phonetics, seal, attention)
            if delivery is not None:
                attention = delivery.apply(motion, features, attention)
            motion, breaths = respiration.apply(motion, features, plan, arousal=controls[:,0])
            # All arrays share the 30 Hz frame index. Store native half-steps in
            # pairs so a release spanning two audio packets cannot split a phone.
            rows = dict(motion=motion, tongue=tongue, seal=seal, breaths=breaths, attention=attention,
                        affect=batch.affect, lateral=refiner.last_lateral, height=refiner.last_tip_height_mm,
                        apical=refiner.last_apical, projection=refiner.projection_targets,
                        forward=refiner.oral_detail.lower_forward if refiner.oral_detail is not None else None)
            rows.update({k: phonetics[k] for k in contact_channels})
            if refiner.use_lip_support:
                rows["lip_support"] = phonetics["lip_support"]
            if use_v10:
                native = native_anchor.apply(native_out["face_51_60"], motion[:, :51], seal)
                if detail is not None:
                    detail.apply_native(native, seal, phonetics)
                rows.update(native=native.reshape(-1,2,51), muscles=native_out["v9_muscles"],
                            native_tongue=native_out["tongue_4_60"].reshape(-1,2,4),
                            autonomic=native_out["autonomic_4_60"].reshape(-1,2,4))
            return rows

        contact_channels = ("labiodental_stiffness", "bilabial_stiffness", "rounding_stiffness", "speech_gate")
        pending_pcm = np.empty(0, dtype=np.float32)

        def publish_chunk(pcm, motion, tongue, seal, *, final=False):
            nonlocal audio_start, frame_start, bf_seq, pending_pcm
            rows = compose_rows(motion, tongue, seal)
            if muscles is not None:
                rows = muscles.push(rows, final)
                if use_v10 and muscles.oral_timing:
                    native_anchor.preview = muscles.tail
                # Retain the matching PCM suffix as well. Frames and samples
                # preserve their absolute offsets and the existing playout lead.
                pcm = np.concatenate((pending_pcm, pcm))
                retained = round(len(muscles.tail.get("motion", ())) * rate / 30)
                end = max(0, len(pcm) - retained)
                pcm, pending_pcm = pcm[:end], pcm[end:].copy()
            motion = rows["motion"] if rows else motion[:0]
            tongue = rows["tongue"] if rows else tongue[:0]
            n = len(motion)
            if not n and not len(pcm):
                return
            packet = {"type": "chunk", "rate": rate, "sample": audio_start, "frame": frame_start,
                      "pcm": encode_array(np.rint(pcm.clip(-1, 1) * 32767), "<i2"), "count": n}
            if n:
                seal, breaths, attention = rows["seal"], rows["breaths"], rows["attention"]
                pose_affect = rows["affect"]
                timing = dict(sample_start=audio_start, pcm_samples=len(pcm), sample_rate=rate)
                mirror_ans = None
                lateral, height = rows["lateral"], rows["height"]
                projection = rows["projection"], rows["forward"]
                contact = {k: rows[k] for k in contact_channels}
                # Project on the final expression so the smile and the lip
                # surface estimate always refer to the same geometry.
                fit_labiodental_contact(motion[:, :51], contact, seal)
                if use_v10:
                    packet["v9_muscles"] = encode_array(rows["muscles"], "<f4")
                    ans60 = rows["autonomic"].reshape(-1,4)
                    if include_bioframe:
                        mirror_ans = rows["autonomic"].mean(axis=1)
                    native = rows["native"].reshape(-1,51)
                    fit_labiodental_contact(native, contact, seal, subframes=2)
                    packet["face60"] = encode_array(native, "<f4")
                    native_tongue = native_anchor.tongue(rows["native_tongue"].reshape(-1,4), tongue)
                    native_tongue = approach_alveolar_ridge(native_tongue, native, native_anchor.apical(rows["apical"]))
                    native_lateral = native_anchor.lateral(lateral)
                    packet["tongue60"] = encode_array(native_tongue, "<f4")
                    tongue = native_tongue.reshape(n, 2, 4).mean(axis=1)
                    depth = refiner.lip_offsets(native.reshape(n, 2, 51).mean(axis=1), seal, projection=projection)
                    contact_pressure = np.maximum(contact["labiodental_stiffness"], contact["bilabial_stiffness"])
                    native_track = native_speech_track(native, motion[:, 51:])
                    bc.push_speech_chunk(utt_id, native_track, native_tongue, np.repeat(seal, 2),
                                         body_at_half_rate=True, fps_in=60, autonomic_4=ans60,
                                         affect_curve=np.repeat(pose_affect,2,axis=0),
                                         attention_curve=np.repeat(attention,2,axis=0) if attention is not None else None,
                                         tongue_lateral_aperture=native_lateral,
                                         tongue_tip_height_mm=native_anchor.tip_height_mm(height),
                                         lip_forward=native_anchor.lip_forward(depth, seal, contact_pressure),
                                         respiration=[b for b in breaths for _ in range(2)], **timing)

                else:
                    tongue = approach_alveolar_ridge(tongue, motion[:, :51], rows["apical"])
                    depth = refiner.lip_offsets(motion[:, :51], seal, projection=projection)
                    bc.push_speech_chunk(utt_id, motion, tongue, seal, respiration=breaths, lip_forward=depth,
                                         affect_curve=pose_affect, attention_curve=attention,
                                         tongue_lateral_aperture=lateral, tongue_tip_height_mm=height, **timing)
                if include_bioframe:
                    packet["bioframe"] = build_bioframes_for_chunk(
                        motion, tongue, seal, plan=plan, frame_start=frame_start, utterance_id=utt_id,
                        ocular=bf_ocular, affect_engine=bf_affect, start_seq=bf_seq,
                        respiration=breaths, autonomic_4=mirror_ans, lip_forward=depth, affect_curve=pose_affect,
                        attention_curve=attention,
                        tongue_lateral_aperture=lateral, tongue_tip_height_mm=height, **timing)
                    bf_seq += n
            packet["motion"] = encode_array(motion, "<f4")
            packet["tongue"] = encode_array(tongue, "<f4")
            publish(packet)
            audio_start += len(pcm)
            frame_start += n

        # Claim the stage only after models and phonetic alignment are ready. Loading a
        # cold recognizer must not expose a premature pre-speech pose to other clients.
        if cancelled.is_set():
            return
        playout_options = {"audio_playout": audio_playout} if audio_playout is not None else {}
        if request.get("performance_session") and isinstance(bc, BioFrameBroadcaster):
            playout_options["performance_session"] = request["performance_session"]
            if dialogue is not None:
                playout_options["dialogue_profile"] = dialogue
                if request.get("auto_reply") and plan.affect_source == "text" and not acting.scored:
                    playout_options["auto_reply"] = True
        if continuous and isinstance(bc, BioFrameBroadcaster):
            playout_options["listening_motion"] = ListeningMotion(plan)
        utt_id=bc.start_utterance(request.get("utterance_id"),plan,sample_rate=24000,**playout_options)
        stance, body_state, body_noise = None, None, noise
        delivery = kind = None
        if (dialogue and isinstance(bc, BioFrameBroadcaster) and model["name"] == BODY_MODEL
                and not acting.scored and plan.affect_source in ("text", "delivery") and not plan.affect_keys
                and request.get("ending_nod") is None):
            stance = bc.dialogue_stance(utt_id)
            if stance is not None:
                from runtime.dialogue_delivery import Delivery
                if acting.reply is not None:
                    kind = acting.reply.beats[0].kind
                elif plan.affect_source == "delivery" and acting.beats:
                    kind = acting.beats[0].kind
                delivery = Delivery(plan, request.get("delivery_note"), kind, stance)
        parallel = (alignment is not None and request.get("auto_reply") and
                    isinstance(voice, Voice) and voice.worker is not None)
        stream = speech_stream(voice, request["text"], request["history"], request["seed"], cancelled,
                               instruct_override=plan_pkt["plan"]["tts_instruct"], pair=parallel,
                               activity=audio_playout.synthesizing if audio_playout is not None else None)
        packets = articulation_packets(stream, cancelled, refiner.coarticulator)
        if parallel:
            packets = alignment.pipelined(packets, cancelled, refiner.coarticulator)
        try:
            for pcm,rate,last_partial,frames in packets:
                if cancelled.is_set():
                    bc.interrupt(utt_id)
                    return
                if alignment is not None and not parallel:
                    alignment.push(pcm, rate, refiner.coarticulator.syl_idx, final=last_partial)
                track,tongue4=refiner.push_driven(frames,drive)
                publish_chunk(pcm,track,tongue4,refiner.last_bilabial)
        finally:
            packets.close()
            stream.close()
        if cancelled.is_set():
            bc.interrupt(utt_id)
            return
        if not (audio_start or len(pending_pcm)):
            raise RuntimeError("Voice returned an empty stream")
        if alignment is not None:
            alignment.finish(rate, refiner.coarticulator.syl_idx)
        tail,tail_tongue=refiner.push_driven(frames[:0],drive,final=True)
        publish_chunk(np.empty(0,dtype=np.float32), tail, tail_tongue, refiner.last_bilabial, final=True)
        if isinstance(bc, BioFrameBroadcaster) and refiner.expression is not None:
            bc.finish_utterance(utt_id, refiner.expression.pause.quiet)
        else:
            bc.finish_utterance(utt_id)
        publish({"type":"end","samples":audio_start,"frames":frame_start,"plan":plan_pkt["plan"],"model":req_model})
    except (RuntimeError, OSError, ValueError, TypeError, KeyError, LookupError) as exc:
        if utt_id is not None:
            bc.interrupt(utt_id)
        publish({"type":"error","message":f"{type(exc).__name__}: {exc}"})
    finally:
        voice_lock.release()


@app.websocket("/api/perform")
async def socket(ws:WebSocket):
    origin=ws.headers.get("origin")
    if origin and urlparse(origin).netloc!=ws.headers.get("host"):
        await ws.close(code=1008);return
    await ws.accept()
    stop=threading.Event();receiver=None;producer=None;audio_playout=None
    try:
        try:
            req=await asyncio.wait_for(ws.receive_json(),25)
        except (json.JSONDecodeError, ValueError, KeyError, UnicodeDecodeError):
            await ws.send_json({"type":"error","message":"invalid json"});return
        if (not isinstance(req,dict) or
            not isinstance(req.get("text"),str) or not req["text"].strip() or len(req["text"])>260 or
            not isinstance(req.get("history",""),str) or len(req.get("history",""))>1000 or
            not isinstance(req.get("model"),str) or
            type(req.get("seed")) is not int or not 0<=req["seed"]<2**31 or
            req.get("model") not in models()):
            await ws.send_json({"type":"error","message":"请检查台词、上下文、模型和种子。"});return
        utt_id=req.get("utterance_id")
        if utt_id is not None and (not isinstance(utt_id,str) or not utt_id.strip() or len(utt_id)>128):
            await ws.send_json({"type":"error","message":"invalid utterance_id"});return
        aff_err=_validate_affect_params(req)
        if aff_err is not None:
            await ws.send_json({"type":"error","message":aff_err});return
        req.setdefault("history","")
        if req.get("playback_clock") == "browser-audio":
            audio_playout = AudioPlayoutClock()
        buffer=asyncio.Queue(maxsize=8);loop=asyncio.get_running_loop()
        def publish(packet):
            if stop.is_set():return
            future=asyncio.run_coroutine_threadsafe(buffer.put(packet),loop)
            while not stop.is_set():
                try:future.result(timeout=.2);return
                except TimeoutError:continue
            future.cancel()
        async def disconnect():
            try:
                while True:
                    event = await ws.receive()
                    if audio_playout is None or event["type"] == "websocket.disconnect":
                        return
                    message = json.loads(event.get("text") or "null")
                    if not isinstance(message, dict) or message.get("type") != "playout":
                        return
                    audio_playout.update(message)
                    if audio_playout.finished:
                        return
            except (ValueError, TypeError, WebSocketDisconnect):
                return
            finally:stop.set()
        await ws.send_json({"type":"start","fps":30})
        receiver=asyncio.create_task(disconnect())
        clock_args = {"audio_playout": audio_playout} if audio_playout is not None else {}
        producer=asyncio.create_task(asyncio.to_thread(perform,req,stop,publish,**clock_args))
        while not stop.is_set():
            try:packet=await asyncio.wait_for(buffer.get(),.2)
            except TimeoutError:continue
            await ws.send_json(packet)
            if packet["type"] == "end" and audio_playout is not None:
                # Synthesis can finish well before the last sample is heard. Keep this owner's
                # cursor and cancellation channel open through playout.
                await asyncio.wait_for(asyncio.shield(receiver), timeout=15. + packet["samples"]/24000)
            if packet["type"] in ("end","error"):break
    except (TimeoutError, WebSocketDisconnect):
        pass
    finally:
        stop.set()
        if audio_playout is not None:
            bioframe_broadcaster.disconnect_playout(audio_playout)
        try:
            if receiver:
                if not receiver.done():
                    receiver.cancel()
                    await asyncio.wait({receiver}, return_when=asyncio.ALL_COMPLETED)
            if producer:
                await producer
        finally:
            if receiver:
                if receiver.done():
                    if not receiver.cancelled():
                        receiver.exception()
                else:
                    receiver.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            try:
                await ws.close()
            except (RuntimeError, WebSocketDisconnect, OSError):
                pass


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def _is_allowed_ws_origin(origin: str | None, host: str | None) -> bool:
    if not origin:
        return True
    parsed = urlparse(origin)
    if parsed.netloc and parsed.netloc == host:
        return True
    # Native UE5 FLwsWebSocket sends Origin without port or scheme (e.g. "127.0.0.1" or "http://127.0.0.1")
    origin_host = parsed.hostname if parsed.scheme else origin.split(":", 1)[0]
    if origin_host in _LOOPBACK_HOSTS and host:
        host_only = host.split(":", 1)[0] if not host.startswith("[") else host.split("]", 1)[0] + "]"
        if host_only in _LOOPBACK_HOSTS:
            return True
    return False


@app.websocket("/api/bioframe")
async def bioframe_socket(ws:WebSocket):
    origin=ws.headers.get("origin")
    if not _is_allowed_ws_origin(origin, ws.headers.get("host")):
        await ws.close(code=1008);return
    fps_param=ws.query_params.get("fps")
    client_fps:int|None=None
    if fps_param is not None:
        try:
            client_fps=max(30,min(60,int(fps_param)))
        except ValueError:
            client_fps=None
    await ws.accept()
    queue=bioframe_broadcaster.register_client(target_fps=client_fps)
    stop_event=asyncio.Event()
    send_lock=asyncio.Lock()
    active_launch_id:int|None=None

    async def send_error(message:str)->None:
        async with send_lock:
            await ws.send_json({"type":"error","message":message})

    async def sender():
        try:
            while not stop_event.is_set():
                payload=await queue.get()
                async with send_lock:
                    await ws.send_text(payload)
        except (WebSocketDisconnect,RuntimeError,asyncio.CancelledError):
            stop_event.set()

    async def receiver():
        nonlocal active_launch_id
        try:
            while not stop_event.is_set():
                raw_msg=await ws.receive()
                if raw_msg.get("type")=="websocket.disconnect":
                    stop_event.set()
                    break
                raw_text=raw_msg.get("text")
                if raw_text is None:
                    raw_bytes=raw_msg.get("bytes")
                    if raw_bytes is None:
                        continue
                    try:
                        raw_text=raw_bytes.decode("utf-8",errors="strict")
                    except UnicodeDecodeError:
                        await send_error("invalid json")
                        continue
                try:
                    msg=json.loads(raw_text)
                except (json.JSONDecodeError,ValueError,TypeError):
                    await send_error("invalid json")
                    continue
                if not isinstance(msg,dict):
                    await send_error("invalid json")
                    continue
                kind=msg.get("type")
                if kind=="perform":
                    raw_model=msg.get("model")
                    seed=msg.get("seed",17)
                    text=msg.get("text","")
                    history=msg.get("history","")
                    if (not isinstance(text,str) or not text.strip() or len(text)>260 or
                        not isinstance(history,str) or len(history)>1000 or
                        (raw_model is not None and not isinstance(raw_model,str)) or
                        type(seed) is not int or not 0<=seed<2**31):
                        await send_error("请检查台词、上下文、模型和种子。")
                        continue
                    avail=models()
                    chosen_model=_default_model_name(avail) if raw_model is None else raw_model
                    if not isinstance(chosen_model,str) or chosen_model not in avail:
                        await send_error("请检查台词、上下文、模型和种子。")
                        continue
                    req={"text":text,"history":history,"model":chosen_model,"seed":seed}
                    for key in ("face_dynamics","oral_timing","lip_support","response_profile","dialogue_profile","expression_style","expression_profile","performance_session","affect_preset","affect","affect_keys","acting_beats","expressivity","ending_nod","delivery_note"):
                        if key in msg:
                            req[key]=msg[key]
                    aff_err=_validate_affect_params(req)
                    if aff_err is not None:
                        await send_error(aff_err)
                        continue
                    utt_id=msg.get("utterance_id")
                    if utt_id is not None:
                        if not isinstance(utt_id,str) or not utt_id.strip() or len(utt_id)>128:
                            await send_error("invalid utterance_id")
                            continue
                        req["utterance_id"]=utt_id
                    active_launch_id=bioframe_broadcaster.launch_perform(perform,req)
                elif kind=="stop":
                    bioframe_broadcaster.interrupt()
                    active_launch_id=None
                elif kind=="attention":
                    try:
                        space=msg.get("space")
                        if space is None:
                            space="world"
                        elif not isinstance(space,str):
                            raise TypeError("attention space must be a string")
                        label=msg.get("label")
                        if label is None:
                            label="target"
                        elif not isinstance(label,str):
                            raise TypeError("attention label must be a string")
                        bioframe_broadcaster.set_attention(
                            msg["target"],
                            space=space,
                            salience=msg.get("salience",0.8),
                            duration_s=msg.get("duration_s",4.0),
                            label=label,
                        )
                    except (ValueError, TypeError, KeyError) as exc:
                        await send_error(str(exc))
                elif kind=="config":
                    try:
                        bioframe_broadcaster.set_config(
                            fps=msg.get("fps"),
                            luminance=msg.get("luminance"),
                            blink_override=msg.get("blink_override"),
                            pupil_override=msg.get("pupil_override"),
                            clear_blink_override=("blink_override" in msg and msg["blink_override"] is None),
                            clear_pupil_override=("pupil_override" in msg and msg["pupil_override"] is None),
                        )
                    except (ValueError, TypeError, KeyError) as exc:
                        await send_error(str(exc))
        except (WebSocketDisconnect,RuntimeError,asyncio.CancelledError):
            stop_event.set()

    send_task=asyncio.create_task(sender())
    recv_task=asyncio.create_task(receiver())
    cancelled=False
    try:
        _,pending=await asyncio.wait({send_task,recv_task},return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
    except asyncio.CancelledError:
        cancelled=True
        stop_event.set()
        raise
    finally:
        stop_event.set()
        for task in (send_task,recv_task):
            if not task.done():
                task.cancel()
        try:
            pending_cleanup=[task for task in (send_task,recv_task) if not task.done()]
            if pending_cleanup:
                await asyncio.wait(pending_cleanup,return_when=asyncio.ALL_COMPLETED)
        except asyncio.CancelledError:
            cancelled=True
            raise
        finally:
            for task in (send_task,recv_task):
                if task.done():
                    if not task.cancelled():
                        task.exception()
                else:
                    task.add_done_callback(lambda t:None if t.cancelled() else t.exception())
            bioframe_broadcaster.unregister_client(queue)
            if active_launch_id is not None:
                bioframe_broadcaster.interrupt_launch(active_launch_id)
                active_launch_id=None
            if not cancelled:
                try:
                    if ws.client_state==WebSocketState.CONNECTED:
                        await ws.close()
                except (RuntimeError,WebSocketDisconnect,OSError):
                    pass


@app.api_route("/assets/{name}", methods=["GET", "HEAD"])
def asset(name:str):
    if name not in {"reference-actor.glb","portrait-bust.glb","detailed-actor.glb","studio-plate.jpg"}:raise HTTPException(404)
    return FileResponse(ROOT/"assets"/name)


class BrowserFiles(StaticFiles):
    def lookup_path(self, path):
        return super().lookup_path(browser_filename(Path(self.directory), path))


app.mount("/assets/detail",StaticFiles(directory=ROOT/"assets/detail",check_dir=False),name="detail-assets")
app.mount("/assets/detail-graph",StaticFiles(directory=ROOT/"assets/detail-graph",check_dir=False),name="detail-graph")
app.mount("/reference",StaticFiles(directory=ROOT/"reference"),name="reference")
app.mount("/web",BrowserFiles(directory=web),name="web")
