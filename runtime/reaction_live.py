"""Bounded, causal listener from a live mono microphone on the same clock as replay."""
from collections import deque

import numpy as np

from runtime.features import AudioFrames
from runtime.reaction_replay import RATE, FrameMixer, make_control
from runtime.reaction_timing import DuplexActivity


class LiveListener:
    def __init__(self, mode, seed, intent, token):
        self.ctrl=make_control(mode,seed,intent)
        self.ctrl.call_ms=deque(maxlen=1024)
        self.mixer=FrameMixer(seed,token)
        self.audio=AudioFrames(RATE)
        self.voice=DuplexActivity()
        self.silence=AudioFrames(RATE).push(np.zeros(RATE//30,"f"))[0]
        self.pending=deque()
        self.samples=0
        self.tick=0

    def push(self, pcm):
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
                self.ctrl.observe(x,self.silence,voice=voice)
            frames.append(self.mixer.step(self.tick,self.ctrl)[0])
            self.tick+=1
        return frames
