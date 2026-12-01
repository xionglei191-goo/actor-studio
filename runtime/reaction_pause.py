"""Causal state and measured joint trajectories for the listener during pauses."""
from functools import lru_cache
import hashlib
import json

import numpy as np
from scipy.special import expit

from runtime.reaction_spec import BODY_DIM, FACE_DIM, MICRO_LIMIT, STRIDE
from runtime.reaction_turns import acoustic_features, load_turn_model
from runtime.rig import ROOT


PATH = ROOT/"assets/reactions/models/listener-pause.json"
FAMILIES = ("brow","cheek","eyelid","mouth_corner")
RIG_FAMILY = np.array([0,0,0,0,0,1,1,2,2,2,2,3,3,3,3])
AU_FAMILY = np.array([0,0,0,2,1,2,3,3])
RATES = (1-np.exp(-1/(30*np.array([.7,3.,12.]))))[:,None]
N_CONTEXT = 6+4+2+2+8+5
N_MOTOR = 5


class PauseContext:
    """Elapsed floor times, remembered prosody and multi-timescale evidence for each speaker."""
    def __init__(self):
        self.mass=np.zeros((3,2))
        self.prosody=np.zeros((2,2))
        self.last=np.full(2,-100000)
        self.last_role=np.zeros(2)
        self.contact=0
        self.engaged=False
        self.quiet=False
        self.age=0

    def observe(self,hop,x):
        flags=x[:2]>.5
        self.mass+=RATES*(flags-self.mass)
        self.last[flags]=hop
        self.age=hop-int(self.last.max())
        if flags.any():
            self.last_role=flags/flags.sum()
            self.contact=min(6,self.contact+2)
            self.engaged |= self.contact>=6
            if hop%STRIDE==0:
                for role in np.flatnonzero(flags):
                    self.prosody[role]+=.36*(x[[2+role,6+role]]-self.prosody[role])
        else:
            self.contact=max(0,self.contact-1)
        self.quiet=bool(self.engaged and not flags.any() and hop-self.last[0]>27)

    def vector(self,hop,x,floor):
        seen=np.minimum(60*30,hop-self.last)
        return np.concatenate((self.mass.ravel(),self.prosody.ravel(),np.log1p(seen)/5,
                               self.last_role,x[[2,3,6,7,8,9,34,35]],floor))


class MotorHistory:
    def __init__(self):
        self.last=np.full(len(FAMILIES),-100000)

    def finish(self,hop,family):
        self.last[family]=hop

    def vector(self,hop):
        elapsed=hop-self.last
        return np.r_[np.exp(-elapsed/72),np.log1p(min(900,elapsed.min()))/6.8]


class Projection:
    def __init__(self,raw,nout,extra=0):
        self.mean,self.scale,self.w,self.b=(np.asarray(raw[k],dtype="d") for k in ("mean","scale","w","bias"))
        width=N_CONTEXT+N_MOTOR+extra
        if (self.w.shape!=(width,nout) or self.mean.shape!=(width,) or self.scale.shape!=(width,)
                or self.b.shape!=(nout,) or np.any(self.scale<=0)
                or not all(np.isfinite(a).all() for a in (self.w,self.mean,self.scale,self.b))):
            raise ValueError("Invalid pause projection weights")

    def __call__(self,values):
        return expit(np.clip((values-self.mean)/self.scale,-5,5)@self.w+self.b)


class PauseModel:
    def __init__(self,data):
        self.onset=Projection(data["onset"],3)
        self.mark=Projection(data["mark"],6,extra=1)
        self.floor=load_turn_model().floor
        self.operating=data["operating"]
        self.rest=int(data["rest_frames"])
        self.horizon=float(data["supported_gap_frames"])
        self.retention=np.asarray(data["retention_seconds"])
        self.variants=data["variants"]
        self.curves=np.asarray([a["curve"] for a in self.variants],dtype="f")
        if self.curves.ndim!=3 or self.curves.shape[2]!=BODY_DIM+2*FACE_DIM or not np.isfinite(self.curves).all():
            raise ValueError("Invalid coordinated movement trajectories")
        self.by_family=[np.flatnonzero([v["family"]==i for v in self.variants]) for i in range(len(FAMILIES))]
        if any(not len(group) for group in self.by_family) or self.retention.shape!=(2,):
            raise ValueError("Incomplete pause movement model")


@lru_cache(maxsize=1)
def load_pause_model():
    data=json.loads(PATH.read_bytes())
    if data["format"]!=1 or data["turn_sha256"]!=hashlib.sha256((PATH.parent/"listener-turns.json").read_bytes()).hexdigest():
        raise ValueError("Pause model and dialogue model revisions differ")
    return PauseModel(data)


class PausePolicy:
    """Closed-loop point process. Only completed self-generated actions enter its motor memory."""
    def __init__(self,model,seed,*,operating=None):
        self.model=model
        self.operating=operating or model.operating
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,381]))
        self.shape_rng=np.random.default_rng(np.random.SeedSequence([seed,997]))
        self.motor=MotorHistory()
        self.pending=None
        self.next_slot=0
        self.count=0

    def advance(self,hop,voiced):
        if self.pending is not None:
            end,family,start=self.pending
            if hop>=end or voiced:
                if hop-start>=2:
                    self.motor.finish(min(end,hop),family)
                self.pending=None
                self.next_slot=min(end,hop)+self.model.rest

    def track(self,hop,end,family):
        self.pending=(end,family,hop)
        self.next_slot=max(self.next_slot,end+self.model.rest)

    def decide(self,hop,values,age):
        if hop<self.next_slot or age>3*self.model.horizon:
            return None
        state=np.r_[values,self.motor.vector(hop)]
        event,stable,preparing=self.model.onset(state)
        rate=self.operating["gain"]*event*(1-stable)**self.operating["stable_power"]
        rate*=np.exp(-max(0,age-self.model.horizon)/self.model.horizon)
        if self.rng.random()>=min(.8,rate):
            return None
        mark=self.model.mark(np.r_[state,preparing])
        probs=np.maximum(mark[:4],1e-6)
        family=int(self.shape_rng.choice(len(probs),p=probs/probs.sum()))
        options=self.model.by_family[family]
        intensity=np.array([self.model.variants[i]["body_intensity"] for i in options])
        weights=np.exp(-np.sum((intensity-mark[4:])**2,axis=1)/.12)
        variant=int(self.shape_rng.choice(options,p=weights/weights.sum()))
        length=self.model.variants[variant]["frames"]
        self.track(hop,hop+length,family)
        self.count+=1
        return variant


class PauseMotion:
    def __init__(self,model,seed,*,generate=True):
        self.model=model
        self.context=PauseContext()
        self.policy=PausePolicy(model,seed)
        self.generate=generate
        self.variant=None
        self.start=-10000
        self.end=-10000
        self.interrupt_at=None
        self.last_body=np.zeros(BODY_DIM,"f")
        self.last_face=np.zeros(FACE_DIM,"f")
        self.carried_body=self.last_body.copy()
        self.carried_face=self.last_face.copy()
        self.reentry_body=self.last_body.copy()
        self.reentry_face=self.last_face.copy()
        self.reentry_start=-10000
        self.was_quiet=False
        self.slots=0

    def observe(self,hop,x):
        self.context.observe(hop,x)
        if not self.generate:
            return
        voiced=bool((x[:2]>.5).any())
        self.policy.advance(hop,voiced)
        if voiced and self.variant is not None and self.interrupt_at is None:
            self.interrupt_at=hop
        if hop%STRIDE or not self.context.quiet or hop<self.policy.next_slot or self.context.age>3*self.model.horizon:
            return
        self.slots+=1
        floor=self.model.floor(acoustic_features(x))
        values=self.context.vector(hop,x,floor)
        variant=self.policy.decide(hop,values,self.context.age)
        if variant is not None:
            self.variant=variant
            self.start=hop
            self.end=self.policy.pending[0]
            self.interrupt_at=None

    def compose(self,hop,body,face,micro,voice):
        if voice.any():
            if self.was_quiet:
                self.reentry_body[:]=self.carried_body-body
                self.reentry_face[:]=self.carried_face-face
                self.reentry_start=hop
            if hop-self.reentry_start<6:
                release=.5+.5*np.cos(np.pi*(hop-self.reentry_start)/6)
                body=np.clip(body+release*self.reentry_body,-1,1)
                face=np.clip(face+release*self.reentry_face,0,1)
            self.last_body[:]=body
            self.last_face[:]=face
            self.was_quiet=False
        elif self.context.engaged:
            elapsed=max(0,self.context.age+hop%1)/30
            carry=(1-np.exp(-elapsed/.20))*np.exp(-elapsed/self.model.retention)
            body=body+(self.last_body-body)*carry[0]
            face=face+(self.last_face-face)*carry[1]
            self.carried_body[:]=body
            self.carried_face[:]=face
            self.was_quiet=True
        if self.variant is None:
            return body,face,micro
        release=1. if self.interrupt_at is None else max(0.,1-(hop-self.interrupt_at)/3)
        if hop>=self.end or release<=0:
            self.variant=None
            return body,face,micro
        curve=self.model.curves[self.variant]
        pos=np.clip((hop-self.start)/(self.end-self.start),0,1)*(len(curve)-1)
        left=int(pos)
        delta=(curve[left]+(pos-left)*(curve[min(left+1,len(curve)-1)]-curve[left]))*release
        body=np.clip(body+delta[:BODY_DIM],-1,1)
        if not voice[1]:
            face=np.clip(face+delta[BODY_DIM:BODY_DIM+FACE_DIM],0,1)
            micro=np.clip(micro+delta[BODY_DIM+FACE_DIM:],-MICRO_LIMIT,MICRO_LIMIT)
        return body,face,micro
