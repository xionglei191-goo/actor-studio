"""Causal Mandarin turn projection and listener response selection from recent two-microphone history."""
from functools import lru_cache
import hashlib
import json

import numpy as np
from scipy.special import expit

from runtime.rig import ROOT


PATH = ROOT/"assets/reactions/models/listener-turns.json"


def acoustic_features(features):
    x=np.asarray(features, dtype="f")
    # Recent-minus-background differences retain the change in prosody across different microphones.
    return np.concatenate((x, x[...,16:32] - x[...,48:64]),axis=-1)


class Head:
    def __init__(self, data, width, outputs):
        self.mean,self.scale,self.w,self.b,self.out,self.bias = (
            np.asarray(data[k],dtype="f") for k in ("mean","scale","w","b","out","bias"))
        if (self.mean.shape!=(width,) or self.scale.shape!=(width,) or self.w.ndim!=2 or self.w.shape[0]!=width
                or self.b.shape!=(self.w.shape[1],) or self.out.shape!=(len(self.b),outputs)
                or self.bias.shape!=(outputs,) or np.any(self.scale<=0)
                or not all(np.isfinite(a).all() for a in (self.mean,self.scale,self.w,self.b,self.out,self.bias))):
            raise ValueError("Invalid dialogue head dimensions or coefficients")

    def __call__(self,x):
        norm=np.clip((x-self.mean)/self.scale,-6,6)
        return expit(np.tanh(norm@self.w+self.b)@self.out+self.bias)


class TurnModel:
    def __init__(self, data):
        self.floor=Head(data["floor"],84,5)
        self.face=Head(data["face"],89,2)
        self.config=data["operating_point"]

    def scores(self, features):
        x=acoustic_features(features)
        floor=self.floor(x)
        return self.face(np.concatenate((x,floor),axis=-1))


def eligible(x):
    # A response can follow a brief silence. Silence before anyone has spoken is ineligible.
    return (x[...,1]<.5) & (x[...,-2] <= np.log1p(27.)/4.8 + 1e-6)


class TurnSampler:
    def __init__(self, config, seed):
        self.config=config
        self.rng=np.random.default_rng(seed)
        self.average=config["event_prior"]
        self.last=-10000

    def accept(self, hop, allowed, event, still, hold_end):
        if not allowed:
            return False
        c=self.config
        old=self.average
        self.average += .035*(float(event)-self.average)
        if hop < hold_end+c["rest_frames"] or hop-self.last<c["rest_frames"]:
            return False
        pace = (float(event)/max(old,.005))**c["contrast"]
        chance = min(.85,c["gain"]*float(event)*pace*(max(0.,1-float(still))**c["still_power"]))
        if self.rng.random() >= chance:
            return False
        self.last=hop
        return True


@lru_cache(maxsize=1)
def load_turn_model():
    data=json.loads(PATH.read_bytes())
    if data.get("format")!=1 or not data.get("small_sha256")==hashlib.sha256((PATH.parent/"small.pt").read_bytes()).hexdigest():
        raise ValueError("Incompatible turn-aware listener checkpoint")
    return TurnModel(data)
