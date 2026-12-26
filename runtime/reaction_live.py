"""Bounded, causal listener from a live mono microphone on the same clock as replay."""
from collections import deque

import numpy as np

from runtime.features import AudioFrames
from runtime.listener_focus import ListenerFocus
from runtime.listener_coordination import ListenerCadence
from runtime.reaction_replay import RATE, FrameMixer, make_control
from runtime.reaction_control import ListeningEvidence
from runtime.reaction_timing import DuplexActivity
from runtime.reaction_spec import DEFAULT_INTENT
from runtime.rig import FACE
from runtime.speaking_expression import SpeakingExpression
from runtime.turn_face import SLOTS


# Soften the release of a recognized attitude while an answer is pending.
# Blinks, widening, breath, attention and the actual articulation keep their clocks.
_SETTLE = np.array([.020 if FACE[i].startswith(("brow", "cheekSquint", "mouthSmile", "mouthFrown"))
                    else .066 for i in SLOTS])


class LiveListener:
    def __init__(self, mode, seed, intent, token, responsive=False, *, dialogue=False):
        self.motion = None
        if responsive:
            from runtime.listener_response import MonoMotion
            self.motion = MonoMotion(seed)
        self.ctrl=make_control(mode,seed,intent)
        self.focus = ListenerFocus() if dialogue else None
        self.cadence = ListenerCadence() if dialogue else None
        if dialogue:
            self.ctrl.evidence = ListeningEvidence()
        self.ctrl.call_ms=deque(maxlen=1024)
        self.mixer=FrameMixer(seed,token)
        self.audio=AudioFrames(RATE)
        self.voice=DuplexActivity()
        self.silence=AudioFrames(RATE).push(np.zeros(RATE//30,"f"))[0]
        self.pending=deque()
        self.samples=0
        self.tick=0
        self._cue = None
        self._laugh_at = None
        self._release_at = None
        self._settle_until = 0
        self._target = self._expression = None

    def confirm_recognized(self, event):
        """Apply the same causal policy in the local socket and the offline replay."""
        label, arousal, valence, affect = event
        if label != "笑声":
            timing = self.confirm_partner(arousal, valence, 1150, affect)
            if label in ("关切", "宽心", "欣慰"):
                self._settle_until = timing["end_hop_exclusive"] + 60
            return timing
        self._settle_until = 0
        first = (30 * self.samples + RATE - 1) // RATE
        self._laugh_at = first
        return {"received_sample": self.samples, "first_hop": first, "end_hop_exclusive": first + 30}

    def confirm_partner(self, arousal, valence, duration_ms, response_affect=None):
        """An explicit cue applies to the next complete, unheard hop. Last cue wins."""
        if not (0 <= arousal <= 1 and -1 <= valence <= 1 and 100 <= duration_ms <= 5000):
            raise ValueError("Invalid partner cue")
        first = (30 * self.samples + RATE - 1) // RATE
        end = first + (30 * duration_ms + 999) // 1000
        target = None
        if response_affect is not None:
            # Never assume the actor agrees with, or mirrors, the other speaker.
            a = np.asarray(response_affect, dtype=float)
            if a.shape != (14,) or not np.all((0 <= a) & (a <= 1)):
                raise ValueError("Invalid response affect")
            target = SpeakingExpression(a).silent_response(a)[SLOTS]
        self._laugh_at = None
        self._settle_until = 0
        self._cue = (first, end, (arousal, valence, DEFAULT_INTENT[2]), target)
        return {"source": "explicit", "received_sample": self.samples,
                "first_hop": first, "end_hop_exclusive": end}

    def _partner_cue(self):
        hop = self.tick // 2 - 1
        if self._cue is not None and hop >= self._cue[0]:
            _, self._release_at, affect, self._target = self._cue
            self._cue = None
            return affect
        if self._release_at is not None and hop >= self._release_at:
            # Returning to the listening prior is not a new salient event.
            self.ctrl.appraisal.partner[:] = DEFAULT_INTENT
            self._release_at = self._target = None
        return None

    def _respond(self, frame):
        if self._expression is None:
            if self._target is None:
                return
            self._expression = np.zeros(len(SLOTS))
        # A target supplies missing expression only. Let native variation through
        # and settle continuously after a reversal, expiry or replacement.
        target = self._target if self._target is not None else 0.
        change = target - self._expression
        decay = _SETTLE if self._target is None and self.tick < 2*self._settle_until else .066
        self._expression += change * np.where(change > 0., .105, decay)
        if self._target is None and self._expression.max() < 1e-5:
            self._expression = None
            return
        face = np.asarray(frame.l2_face, dtype=float)
        face[SLOTS] += (1. - face[SLOTS]) * self._expression
        frame.l2_face = face.tolist()

    def push(self, pcm, *, awaiting_reply=False):
        if not awaiting_reply:
            self._settle_until = 0
        samples=np.asarray(pcm,dtype="f")
        acoustic=self.audio.push(samples)
        flags=self.voice.push(samples,np.zeros_like(samples))
        self.pending.extend(zip(acoustic,flags,strict=True))
        self.samples+=len(samples)
        frames=[]
        limit=(self.samples*60+RATE-1)//RATE
        while self.tick<limit:
            if self.tick>=2 and self.tick%2==0:
                x,voice=self.pending.popleft()
                cue = self._partner_cue()
                self.ctrl.observe(x, self.silence, cue, voice=voice)
                if self.focus is not None:
                    self.focus.observe(x, self.ctrl.evidence.strength, cue)
                    laugh = self._laugh_at is not None and self.tick // 2 - 1 >= self._laugh_at
                    self.cadence.observe(x, self.ctrl.evidence.strength, cue,
                                         directed=self._target is not None, laughter=laugh)
                    if laugh:
                        self._laugh_at = None
                if self.motion is not None:
                    self.motion.observe(x, voice[0], self.tick, cue is not None and self._target is not None,
                                        attitude=cue if self.ctrl.evidence is not None else None)
            frame = self.mixer.step(self.tick, self.ctrl, mono_motion=self.motion)[0]
            if self.focus is not None:
                frame.listener_focus_mm = self.focus.point
                frame.listener_observation = self.cadence.observation
            self._respond(frame)
            frames.append(frame)
            self.tick+=1
        return frames
