"""One microphone, one local conversation. Audio never enters the language model."""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import json
import re
import secrets
import time
from urllib.parse import urlsplit

import httpx
import numpy as np
from starlette.websockets import WebSocketDisconnect

from runtime.listener_response import appraisal, recognize
from runtime.local_reply import LocalReply
from runtime.reaction_live import LiveListener
from runtime.reaction_replay import RATE


BLOCK = RATE // 50
END_HOPS = 20
WAIT = re.compile(r"(?:^|[，,。！ ]|请)(?:你先?|先|再)?(?:等一下|等一?等|稍等(?:一下)?|等一会儿?|别说(?:话)?|"
                  r"别插话|别打断我?|听我[说讲](?:完)?|让我[说讲]完|我(?:的[^，,。！ ]{1,4})?还没[说讲]完|停一下|等我[说讲]完)"
                  r"(?:再回答|再说)?[啊吧呀呢，,。！! ]*$")
QUIET = re.compile(r"(?:^|[，,。！ ])(?:其实|现在|那)?(?:我(?:就|只)?想|(?:请)?(?:先)?让我)(?:先)?(?:一个人)?"
                   r"(?:静一静|静静|安静一会儿?|静一会儿?)[啊吧呀呢，,。！! ]*$")
OPEN_END = re.compile(r"(因为|但是|不过|所以|如果|要是|就是|还有|然后|我想说|我觉得)[，、… ]*$")


@dataclass(frozen=True)
class Segment:
    end_sample: int
    pcm: np.ndarray
    final: bool


class Endpoint:
    """20 ms detector. Keep the attack, tolerate brief closures and bound audio in RAM."""
    def __init__(self):
        import webrtcvad

        self.residue = np.empty(0, "f")
        self.lead = deque(maxlen=16)
        self.chunks = []
        self.samples = self.active = self.quiet = 0
        self.noise = .001
        self.strong = 0
        self.talking = False
        self.last_voice = 0
        self.vad = webrtcvad.Vad(2)
        self.peaks = deque(maxlen=12)

    def preview(self):
        """Speculate on the same 400 ms endpoint. No turn or word is committed here."""
        if not self.talking or not END_HOPS // 2 <= self.quiet < END_HOPS:
            return None
        remaining = END_HOPS - self.quiet
        if len(self.chunks) + remaining > 600:
            return None
        # Keep the recognizer's trailing context and token alignment. Only
        # the unobserved quiet tail is zero-filled, never spoken samples.
        return np.pad(np.concatenate(self.chunks), (0, remaining * BLOCK))

    def feed(self, pcm, playing):
        x = np.concatenate((self.residue, pcm))
        stop = len(x) // BLOCK * BLOCK
        self.residue = x[stop:].copy()
        for block in x[:stop].reshape(-1, BLOCK):
            self.samples += BLOCK
            rms = float(np.sqrt(np.mean(block * block)))
            speech = self.vad.is_speech((block * 32767).astype("<i2").tobytes(), RATE)
            threshold = max(.003 if playing else .0025, 2.8 * self.noise)
            voiced = rms >= threshold and (speech or self.talking)
            if not self.talking:
                if not speech or rms < .0018:
                    self.noise = min(.015, .96 * self.noise + .04 * rms)
                self.lead.append(block)
                self.active = min(10, self.active + 1) if voiced else max(0, self.active - 1)
                self.strong = min(5, self.strong + 1) if voiced and rms >= .005 else max(0, self.strong - 2)
                if voiced:
                    self.peaks.append(rms)
                if not self.active:
                    self.peaks.clear()
                # Reject the short VAD response to a click or a continuous fan.
                # Neither the device gain nor the presence of noise is a turn.
                required = 10 if playing else 5 if self.strong >= 5 else 8
                if self.active < required or max(self.peaks) < 1.7 * min(self.peaks):
                    continue
                self.talking = True
                self.chunks.extend(self.lead)
                self.lead.clear()
                self.peaks.clear()
                self.active = self.strong = 0
                yield "start"
            else:
                self.chunks.append(block)
            self.quiet = 0 if voiced else self.quiet + 1
            if voiced:
                self.last_voice = self.samples
            final = self.quiet >= END_HOPS
            if final or len(self.chunks) >= 600:
                audio = np.concatenate(self.chunks)
                self.chunks.clear()
                if final:
                    self.talking = False
                    self.quiet = 0
                yield Segment(self.samples, audio, final)


class Exchange:
    """A proposed reply stays provisional until the browser's playout clock has drained."""
    def __init__(self):
        self.memory = deque(maxlen=4)
        self.heard = ""
        self.proposal = None
        self.ended = 0
        self.ready = False
        self.continued = False

    def recognized(self, words, segment):
        # A request to hold the floor is a turn-taking instruction. Preserve the
        # unfinished thought, but do not ask the model to respond to the instruction.
        words = words.strip()
        content = words
        # A request for silence ends a thought. A request to finish speaking
        # retains the unfinished part for the next breath instead.
        if (segment.final and (pause := QUIET.search(words))
                and not re.search(r'(?:他|她|别人).{0,3}(?:说|问)|[“「『"]|比如|假如|翻译', words[:pause.start()])):
            thought = (self.heard + words[:pause.start()].rstrip())[-240:]
            if thought:
                self.memory.append((thought, ""))
            self.heard = ""
            self.ended = segment.end_sample
            self.ready = self.continued = False
            return
        while match := WAIT.search(content):
            content = content[:match.start()].rstrip()
        wait = content != words
        if content:
            self.heard = (self.heard + content)[-240:]
        if wait and self.heard and self.heard[-1].isalnum():
            # Keep the boundary that was removed with the floor-holding request.
            # A recognition window split mid-word has no such boundary.
            self.heard = self.heard[-239:] + "，"
        self.ended = segment.end_sample
        self.ready = bool(segment.final and (content or self.continued) and self.heard and not wait)
        self.continued = not segment.final

    def propose(self, text):
        # Multi-turn facts belong to the writer. Only the partner's current turn
        # is the immediate acting context. Physical memory lives in TurnContinuity.
        history = self.heard
        self.proposal = {"type": "reply", "utterance_id": secrets.token_hex(16),
                         "text": text, "history": history}
        self.ready = False
        return self.proposal

    def finish(self, uid, *, played, continuing=False):
        if self.proposal is None or self.proposal["utterance_id"] != uid:
            return False
        if played or not continuing:
            self.memory.append((self.heard, self.proposal["text"] if played else ""))
            self.heard = ""
        self.proposal = None
        return True


class Conversation:
    def __init__(self, model, listener, stage, token, options):
        self.model, self.listener, self.stage = model, listener, stage
        self.token, self.options = token, options
        self.turn = Exchange()
        self.endpoint = Endpoint()
        self.pending = deque()
        self.preview = None
        self.generating = None
        self.started = 0.
        self.last_reply = 0.

    def resume(self, uid, played):
        # A brief pause may outlast the endpoint and even the language model.
        # If no audio played, keep the same input as during slow generation.
        # An actual interruption or a later topic starts a separate turn.
        continuing = (not played and self.endpoint.samples - self.turn.ended <= RATE
                      and self.stage.awaiting_playout(self.token, uid))
        if not self.turn.finish(uid, played=played, continuing=continuing):
            return
        if not self.stage.resume_listener(self.token, uid, **self.options):
            raise WebSocketDisconnect(1000, "Another performance started")

    async def cancel_generation(self):
        if self.generating is not None:
            self.generating.cancel()
            await asyncio.gather(self.generating, return_exceptions=True)
            self.generating = None

    async def recognize_segment(self, event):
        if self.preview is not None:
            end, missing, task = self.preview
            self.preview = None
            # Any new speech moves the endpoint. Even with an adaptive
            # noise floor, never replace a potentially audible tail.
            if event.final and event.end_sample == end:
                tail = event.pcm[-missing:].reshape(-1, BLOCK)
                if np.max(np.mean(tail * tail, axis=1)) < .0025**2:
                    return task
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return asyncio.create_task(asyncio.to_thread(recognize, event.pcm))

    async def push(self, pcm):
        turn, endpoint = self.turn, self.endpoint
        messages = []
        for event in endpoint.feed(pcm, turn.proposal is not None):
            if event == "start":
                await self.cancel_generation()
                turn.ready = False
                if turn.proposal:
                    uid = turn.proposal["utterance_id"]
                    self.resume(uid, False)
                    messages.append({"type": "interrupt", "utterance_id": uid})
            else:
                if len(self.pending) >= 3:
                    raise ValueError("Recognition cannot keep up")
                self.pending.append((event, await self.recognize_segment(event)))

        # At most one speculative decode per segment. An internal pause
        # cannot trigger an unlimited series of increasingly long decodes.
        if not self.pending and self.preview is None and (candidate := endpoint.preview()) is not None:
            missing = (END_HOPS - endpoint.quiet) * BLOCK
            self.preview = (endpoint.samples + missing, missing,
                            asyncio.create_task(asyncio.to_thread(recognize, candidate)))

        # ASR may finish late. Merge consecutive phrases in capture order, never resurrect
        # a previous response after the user has resumed speaking.
        while self.pending and self.pending[0][1].done():
            segment, task = self.pending.popleft()
            words = task.result()
            if not any(c.isalnum() for c in words):
                words = ""
            turn.recognized(words, segment)
            cue = appraisal(words, contextual=True)
            if cue and not endpoint.talking and endpoint.samples - segment.end_sample < RATE:
                self.listener.confirm_recognized(cue)
            if words:
                messages.append({"type": "heard", "text": turn.heard or words,
                                 "label": cue[0] if cue else None, "waiting": not turn.ready})

        if turn.proposal:
            if time.monotonic() - self.last_reply > 45:
                raise TimeoutError("Playback confirmation timed out")
            return messages

        awaiting = turn.ready and not self.pending and not endpoint.talking
        frames = await asyncio.to_thread(self.listener.push, pcm, awaiting_reply=awaiting)
        if not self.stage.append_listener(self.token, frames):
            raise WebSocketDisconnect(1000, "Another performance started")
        if self.pending or endpoint.talking or not turn.ready:
            return messages
        if self.generating is None:
            if OPEN_END.search(turn.heard) and endpoint.samples - turn.ended < .8 * RATE:
                return messages
            self.started = time.monotonic()
            self.generating = asyncio.create_task(self.model.answer(turn.heard, list(turn.memory)))
        elif self.generating.done() and not endpoint.active:
            task, self.generating = self.generating, None
            try:
                answer = task.result()
                if not answer:
                    raise ValueError("Empty reply")
            except (ValueError, KeyError, IndexError, TypeError, httpx.HTTPError):
                turn.ready = False
                messages.append({"type": "retry"})
            else:
                proposal = turn.propose(answer)
                self.last_reply = time.monotonic()
                messages.append({**proposal, "generation_ms": round(1000 * (self.last_reply - self.started)),
                                 "since_voice_ms": round(1000 * (endpoint.samples - endpoint.last_voice) / RATE)})
        return messages

    async def close(self):
        await self.cancel_generation()
        tasks = [task for _, task in self.pending]
        if self.preview is not None:
            tasks.append(self.preview[2])
            self.preview = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self.turn.proposal:
            self.stage.interrupt(self.turn.proposal["utterance_id"])
        self.stage.stop_recording(self.token)


def private_origin(ws):
    host, origin = ws.headers.get("host", ""), ws.headers.get("origin")
    try:
        return (ws.client and ws.client.host in ("127.0.0.1", "::1")
                and urlsplit("//" + host).hostname in ("127.0.0.1", "::1", "localhost")
                and (not origin or (urlsplit(origin).scheme in ("http", "https") and urlsplit(origin).netloc == host)))
    except ValueError:
        return False


async def converse(ws, stage, *, seed, intent, performance_session, dialogue_profile):
    token = secrets.token_urlsafe(20)
    options = dict(performance_session=performance_session, dialogue_profile=dialogue_profile, seed=seed)
    await ws.accept()
    try:
        async with LocalReply().session() as model:
            listener = await asyncio.to_thread(LiveListener, "small-timing", seed, intent, token,
                                               responsive=True, dialogue=True)
            dialog = Conversation(model, listener, stage, token, options)
            stage.open_listener(token, **options)
            try:
                await ws.send_json({"id": token, "rate": RATE, "format": "pcm_s16le_mono",
                                    "reply_device": getattr(model, "device", None)})
                while True:
                    message = await asyncio.wait_for(ws.receive(), timeout=8)
                    if message["type"] == "websocket.disconnect":
                        return
                    if (text := message.get("text")) is not None:
                        ack = json.loads(text) if len(text) <= 128 else None
                        if (not isinstance(ack, dict) or ack.get("type") != "played"
                                or not isinstance(ack.get("utterance_id"), str)):
                            raise ValueError("Invalid playout confirmation")
                        dialog.resume(ack["utterance_id"], True)
                        continue
                    raw = message.get("bytes")
                    if not raw or len(raw) > 3200 or len(raw) % 2:
                        raise ValueError("Invalid mono microphone packet")
                    for event in await dialog.push(np.frombuffer(raw, dtype="<i2").astype("f") / 32768):
                        await ws.send_json(event)
            finally:
                await dialog.close()
    except WebSocketDisconnect:
        if ws.client_state.name == "CONNECTED":
            await ws.close(code=1000)
    except (ValueError, OSError, RuntimeError, ImportError, TimeoutError, httpx.HTTPError):
        await ws.close(code=1011, reason="Local conversation stopped")
