"""Real-time listening and user-supplied dialogue recordings."""
import asyncio
from collections import OrderedDict
import io
import secrets
import threading
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
from fastapi import APIRouter, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field

from runtime.reaction_replay import RATE, make_take, mono, render_take
from runtime.reaction_live import LiveListener
from runtime.listener_response import SpeechSegments, appraisal, prepare_decoder, recognize
from runtime.turn_continuity import SESSION_PATTERN
from runtime.facial_response import response_profiles
from runtime.expression_state import PROFILE
from runtime.reaction_timing import TIMING_PATH, load_timing
from runtime.conversation import converse, private_origin
from runtime.local_reply import LocalReply

LIMIT_SECONDS = 90
LIMIT_BYTES = 20*1024*1024


class PartnerCue(BaseModel):
    """Optional directorial information on a scoped listening socket, never inferred from PCM."""
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    type: Literal["partner_cue"]
    arousal: float = Field(ge=0, le=1)
    valence: float = Field(ge=-1, le=1)
    duration_ms: int = Field(default=1000, ge=100, le=5000)
    response_affect: list[float] | None = Field(default=None, min_length=14, max_length=14)


class Prepare(BaseModel):
    model_config = ConfigDict(extra="forbid")

    partner: str = Field(min_length=1, max_length=80)
    own: str | None = Field(default=None, max_length=80)
    condition: Literal["small-timing"] = "small-timing"
    seed: int = Field(default=23, ge=0, le=2147483647)
    intent: tuple[float, float, float] = (0.20, 0.10, 0.15)


def mix_wav(take):
    mix = take.partner + take.own
    # Preserve the relative levels of the independently recorded speakers.
    mix = mix/max(1.0,float(np.max(np.abs(mix)))/0.98)
    output = io.BytesIO()
    sf.write(output,mix,RATE,format="WAV",subtype="PCM_16")
    return output.getvalue()


def read_upload(raw):
    try:
        with sf.SoundFile(io.BytesIO(raw)) as source:
            if source.format not in ("WAV","WAVEX") or source.channels!=1 or not 8000 <= source.samplerate <= 96000:
                raise ValueError("请为每个角色上传一条 8–96 kHz 单声道 WAV")
            if not 0.1 <= source.frames/source.samplerate <= LIMIT_SECONDS:
                raise ValueError("每条录音时长须在 0.1 至 90 秒之间")
            return mono(source.read(dtype="float32"),source.samplerate)
    except (ValueError,RuntimeError) as exc:
        raise HTTPException(422,detail=str(exc)) from exc


def timing_available():
    if not TIMING_PATH.is_file() or not (TIMING_PATH.parent/"small.pt").is_file():
        return False
    try:
        load_timing()
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def router_for(broadcaster):
    routes = APIRouter(prefix="/api/reactions")
    uploads, prepared = OrderedDict(), OrderedDict()
    prepare_lock = threading.Lock()
    conversation_lock = asyncio.Lock()
    @routes.get("")
    def index():
        conditions = ["small-timing"] if timing_available() else []
        return {"recordings": [], "conditions": conditions, "preferred": next(iter(conditions), None),
                "comparisons": [], "sample_rate": RATE, "max_seconds": LIMIT_SECONDS}

    @routes.post("/listen/prepare")
    async def prepare_listener(request: Request, conversation: bool = False):
        # Prime on explicit opt-in, before a browser requests microphone access.
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            raise HTTPException(403, "请从本机工作台开启单麦回应")
        if conversation:
            if not private_origin(request):
                raise HTTPException(403, "语音对话仅限本机使用")
            try:
                LocalReply.paths()
            except FileNotFoundError as exc:
                raise HTTPException(503, str(exc)) from exc
        try:
            await asyncio.to_thread(prepare_decoder)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(503, "本地识别不可用，请关闭单麦回应后使用普通倾听") from exc
        return {"ready": True}

    @routes.post("/audio")
    async def upload(request:Request):
        body = bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>LIMIT_BYTES:
                raise HTTPException(413,"WAV 太大")
            body.extend(chunk)
        samples = await asyncio.to_thread(read_upload,body)
        key = secrets.token_urlsafe(18)
        uploads[key] = samples
        if len(uploads)>24:
            uploads.popitem(last=False)
        return {"id":key,"seconds":len(samples)/RATE}

    @routes.websocket("/listen")
    async def listen(ws:WebSocket, mode:Literal["small-timing"]="small-timing",
                     responsive:bool=False, conversation:bool=False,
                     dialogue_profile:str|None=None,
                     seed:int=Query(default=23,ge=0,le=2147483647),
                     arousal:float=Query(default=.2,ge=0,le=1), valence:float=Query(default=.1,ge=-1,le=1),
                     restraint:float=Query(default=.15,ge=0,le=1),
                     performance_session:str|None=Query(default=None,pattern=SESSION_PATTERN)):
        origin=ws.headers.get("origin")
        if (dialogue_profile is not None and (not performance_session or not PROFILE.is_file()
                                               or dialogue_profile not in response_profiles())):
            await ws.close(code=1008)
            return
        if origin and urlsplit(origin).netloc!=ws.headers.get("host"):
            await ws.close(code=1008)
            return
        if conversation:
            if not private_origin(ws) or not dialogue_profile or not responsive:
                await ws.close(code=1008)
                return
            if conversation_lock.locked() or not timing_available():
                await ws.close(code=1013)
                return
            async with conversation_lock:
                await converse(ws, broadcaster, seed=seed, intent=(arousal, valence, restraint),
                               performance_session=performance_session, dialogue_profile=dialogue_profile)
            return
        await ws.accept()
        token=secrets.token_urlsafe(20)
        segments = SpeechSegments() if responsive else None
        pending = warmup = None
        manual_until = completed = 0
        try:
            if not timing_available():
                await ws.close(code=1011,reason="Listener model unavailable")
                return
            if responsive:
                warmup = asyncio.create_task(asyncio.to_thread(prepare_decoder))
            options = dict(dialogue_profile=dialogue_profile, seed=seed) if dialogue_profile else {}
            broadcaster.open_listener(token,performance_session=performance_session, **options)
            args = (mode, seed, (arousal, valence, restraint), token)
            flags = {"responsive": True} if responsive else {}
            if dialogue_profile:
                flags["dialogue"] = True
            listener = await asyncio.to_thread(LiveListener, *args, **flags)
            if not broadcaster.append_listener(token,[]):
                await ws.close(code=1000,reason="Another performance started")
                return
            await ws.send_json({"id":token,"rate":RATE,"format":"pcm_s16le_mono"})
            while True:
                message=await asyncio.wait_for(ws.receive(),timeout=8)
                if message["type"]=="websocket.disconnect":
                    break
                text = message.get("text")
                if text is not None and performance_session:
                    if not broadcaster.append_listener(token, []):
                        await ws.close(code=1000, reason="Another performance started")
                        break
                    try:
                        if len(text) > 512:
                            raise ValueError("Cue too long")
                        cue = PartnerCue.model_validate_json(text)
                        timing = listener.confirm_partner(cue.arousal, cue.valence, cue.duration_ms,
                                                          cue.response_affect)
                    except ValueError:
                        await ws.close(code=1003, reason="Invalid partner cue")
                        break
                    manual_until = (timing["end_hop_exclusive"] * RATE + 29) // 30
                    await ws.send_json({"type": "cue_queued", "id": token, **timing})
                    continue
                data=message.get("bytes")
                if not data or len(data)>3200 or len(data)%2:
                    await ws.close(code=1003,reason="Expected 16 kHz mono PCM in blocks up to 100 ms")
                    break
                pcm=np.frombuffer(data,dtype="<i2").astype("f")/32768
                # At most one decode in flight. Late interpretations cannot replace a
                # director cue, reanimate a previous socket, or alter published frames.
                reply = None
                if pending is not None and pending.done():
                    try:
                        words = pending.result()
                    except (ImportError, RuntimeError, OSError, ValueError):
                        segments = None
                        reply = {"type": "acoustic_only"}
                    else:
                        event = appraisal(words, contextual=True) if dialogue_profile else appraisal(words)
                        if event and manual_until <= completed <= listener.samples <= completed + RATE:
                            label = event[0]
                            timing = listener.confirm_recognized(event)
                            reply = {**timing, "source": "local_asr", "type": "response",
                                     "segment_end": completed, "label": label}
                    pending = None
                if segments is not None:
                    for end, segment in segments.push(pcm):
                        if pending is None and end >= manual_until:
                            completed = end
                            pending = asyncio.create_task(asyncio.to_thread(recognize, segment))
                frames=await asyncio.to_thread(listener.push,pcm)
                if not broadcaster.append_listener(token,frames):
                    await ws.close(code=1000,reason="Another performance started")
                    break
                if reply:
                    await ws.send_json(reply)
        except TimeoutError:
            await ws.close(code=1001,reason="Microphone input stopped")
        except WebSocketDisconnect:
            pass
        except (OSError, ValueError, KeyError):
            await ws.close(code=1011,reason="Listener model unavailable")
        finally:
            tasks = [task for task in (pending, warmup) if task is not None]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            broadcaster.stop_recording(token)

    @routes.post("/prepare")
    async def prepare(data:Prepare):
        arousal, valence, restraint = data.intent
        if not (0 <= arousal <= 1 and -1 <= valence <= 1 and 0 <= restraint <= 1):
            raise HTTPException(422, "角色情绪范围无效")
        if not timing_available():
            raise HTTPException(503, "倾听模型尚未就绪")
        if data.partner not in uploads or (data.own is not None and data.own not in uploads):
            raise HTTPException(404, "找不到录音，请重新上传")
        partner = uploads[data.partner], RATE
        own = (uploads[data.own], RATE) if data.own else None

        def generate():
            with prepare_lock:
                take = make_take(partner, own)
                frames, stats, _ = render_take(take, data.condition, data.seed, intent=data.intent)
                return frames, mix_wav(take), stats

        frames,sound,stats = await asyncio.to_thread(generate)
        token = secrets.token_urlsafe(20)
        prepared[token] = (frames,sound)
        while len(prepared)>3:
            prepared.popitem(last=False)
        return {"id":token,"seconds":len(frames)/60,"audio":f"/api/reactions/{token}/mix.wav",
                "metrics":stats}

    @routes.get("/{token}/mix.wav")
    async def audio(token:str):
        if token not in prepared:
            raise HTTPException(404,"这次回放已过期")
        return Response(prepared[token][1],media_type="audio/wav",headers={"Cache-Control":"private, no-store"})

    @routes.post("/{token}/play")
    async def play(token:str,performance_session:str|None=Query(default=None,pattern=SESSION_PATTERN),
                   dialogue_profile:str|None=None):
        if token not in prepared:
            raise HTTPException(404,"这次回放已过期")
        if dialogue_profile is not None and (not performance_session or not PROFILE.is_file()
                                              or dialogue_profile not in response_profiles()):
            raise HTTPException(422,"invalid dialogue_profile")
        options = dict(dialogue_profile=dialogue_profile) if dialogue_profile else {}
        broadcaster.start_recording(token,prepared[token][0],performance_session=performance_session, **options)
        return {"playing":token}

    @routes.post("/{token}/stop")
    async def stop(token:str):
        broadcaster.stop_recording(token)
        return {"stopped":token}

    return routes
