"""Stateful, multi-rate listener control. One observation becomes available per 30 Hz audio hop."""
from collections import deque
from functools import lru_cache
import time

import numpy as np
import torch

from runtime.reaction_model import ReactionModel
from runtime.reaction_pause import PauseMotion, load_pause_model
from runtime.reaction_timing import ListeningClock, TimingFeatures
from runtime.reaction_spec import (Appraisal, BODY_DIM, CONTEXT, DEFAULT_INTENT, FACE_DIM,
                                   MICRO_LIMIT, POSE_DIM, STRIDE)
from runtime.rig import ROOT

MODEL_DIR = ROOT / "assets/reactions/models"
GROUPS = (slice(0,BODY_DIM), slice(BODY_DIM,BODY_DIM+FACE_DIM), slice(BODY_DIM+FACE_DIM,None))
_BODY_PERIOD = 4
_BODY_GAIN = .24
# Integrate the same 15 Hz response in four display steps. The last step
# reaches the original endpoint even if a new observation arrived meanwhile.
_BODY_PROGRESS = ((1. - (1. - _BODY_GAIN) ** (np.arange(1, _BODY_PERIOD + 1) / _BODY_PERIOD)) / _BODY_GAIN).astype("f")


class ListeningEvidence:
    """Accumulate support for quiet attention, independently of full acting beats.

    Scores arrive every four acoustic hops. A small score should have to
    persist through several voiced observations, not clear a lower per-frame
    threshold. Samples overlap, so this is a bounded score, not a probability.
    """
    def __init__(self):
        self.recent = deque(maxlen=12)
        self.support = deque(maxlen=4)
        self.strength = 0.
        self.accepted = np.zeros(2, dtype=int)

    def observe(self, acoustic, voice):
        level, pitch, harmonic = acoustic[64:67]
        voiced = voice[0] and not voice[1] and harmonic > .32 and level > -.75
        self.recent.append((float(level), float(pitch)) if voiced else None)
        valid = [p for p in self.recent if p is not None]
        if voice[1] or len(valid) < 5 or not any(list(self.recent)[-4:]):
            self.support.clear()
            self.strength = 0.
            return
        energy, tone = np.ptp(valid, axis=0)
        variation = max(energy, .65 * tone)
        self.strength = float(np.clip((variation - .075) / .65, 0., 1.))
        if not self.strength:
            self.support.clear()

    def select(self, scores):
        if not self.strength:
            return np.zeros(2)
        self.support.append(np.clip(scores[:2], 0., 1.))
        if len(self.support) < 2:
            return np.zeros(2)
        score = 1. - np.prod(1. - np.asarray(self.support), axis=0)
        gain = np.clip((score - (.33, .37)) / (.21, .34), 0., 1.)
        self.accepted += gain > 0.
        return gain * (.35 + .65 * self.strength)


@lru_cache(maxsize=4)
def load_decoder(size, device="cpu"):
    if size not in ("small","large"):
        raise ValueError("Unknown reaction model")
    checkpoint = torch.load(MODEL_DIR/(size+".pt"), map_location="cpu", weights_only=True)
    if checkpoint["format"] != 1 or checkpoint["size"] != size:
        raise ValueError("Incompatible reaction checkpoint")
    model = ReactionModel(size).eval().to(device)
    model.load_state_dict(checkpoint["weights"])
    return model


class ReactionController:
    def __init__(self, decoder, *, seed=23, intent=DEFAULT_INTENT, dense=False):
        self.decoder = decoder
        self.device = next(decoder.parameters()).device if decoder is not None else None
        self.rng = np.random.default_rng(seed)
        self.appraisal = Appraisal(intent)
        self.dense = dense
        self.history = deque(maxlen=CONTEXT)
        self.target = np.zeros(POSE_DIM, "f")
        self.pose = self.target.copy()
        self.previous_body = self.pose[GROUPS[0]].copy()
        self.hold = np.zeros(3, dtype=int)
        self.gates = np.zeros(3,"f")
        self.feedback = np.zeros(2,"f")  # L3 -> L2 and L2 -> L1, driven by corroborated discrepancy
        self.sustain = 0
        self.ticks = self.calls = self.opportunities = self.idle_calls = self.idle_slots = 0
        self.wake = 0
        self.received = False
        self.call_ms = []
        self.updates = np.zeros(3, dtype=int)
        self.phase = np.zeros(3,"f")
        self.recruitment = np.zeros(3,"f")
        self.evidence = None
        self.strong_hold = 0
        self.strong_age = 0
        self.micro_cooldown = 0
        self.micro_events = 0

    @torch.inference_mode()
    def predict(self):
        started = time.perf_counter()
        x = torch.from_numpy(np.stack(self.history)).unsqueeze(0).to(self.device)
        pose, logits, duration, spread = self.decoder(x)
        mean = pose[0,-1].cpu().numpy()
        prob = logits[0,-1].sigmoid().cpu().numpy()
        seconds = duration[0,-1].cpu().numpy()
        sigma = spread[0,-1].cpu().numpy()
        self.calls += 1
        self.call_ms.append(1000*(time.perf_counter()-started))
        self.apply_proposal(mean, prob, seconds, sigma)

    def apply_proposal(self, mean, prob, seconds, sigma):
        listening = self.evidence is not None and not self.appraisal.self_speaking
        if listening:
            gain = self.evidence.select(prob)
        for j, group in enumerate(GROUPS):
            # Event duration and spread are learned. Sample once at event onset to avoid frame noise.
            if j == 2:
                # Each eligible proposal is one onset opportunity. A quiet listener can
                # still give a plausible low-probability response on an unfamiliar microphone.
                if (self.appraisal.self_speaking or not self.received or self.hold[j] > 0
                        or self.micro_cooldown or self.rng.random() >= prob[j]):
                    continue
            elif listening:
                # Use the learned joint directions. Sound without a known attitude
                # may recruit the brows and cheeks but cannot prescribe a smile.
                pose = mean[group].copy()
                if j == 1:
                    pose[11:] = 0.
                cap = .16 if j == 0 else .14
                self.target[group] = np.clip(pose * gain[j] * (.35 if j == 0 else .24),
                                              -cap if j == 0 else 0., cap)
                continue
            elif prob[j] < (0.33,0.37)[j]:
                continue
            if self.hold[j] <= 0:
                self.phase[j] = self.rng.normal(0, 0.25)
                self.hold[j] = max(2, round(30*float(seconds[j])))
                if j == 2:
                    self.hold[j] = min(7,self.hold[j])
                    self.micro_cooldown = self.hold[j]+18
                    self.micro_events += 1
            lo = 0 if j==1 else -1
            self.target[group] = np.clip(mean[group] + self.phase[j]*sigma[j], lo, 1)
        self.gates = prob

    def observe(self, other, own, partner_words=None, own_words=None, *, voice=None):
        was = (self.appraisal.other_speaking,self.appraisal.self_speaking)
        x = self.appraisal.step(other, own, partner_words, own_words, voice=voice)
        received = self.appraisal.other_speaking
        self.received = received
        active = received or self.appraisal.self_speaking
        changed = was != (received,self.appraisal.self_speaking)
        fresh = changed or partner_words is not None or own_words is not None
        self.wake = 10 if fresh else max(0,self.wake-1)
        self.sustain = min(45,self.sustain+1) if received else max(0,self.sustain-3)
        discrepancy = abs(self.appraisal.partner[1] - self.appraisal.goal[1])
        residual = float(np.max(abs(self.pose[GROUPS[2]])))
        corroboration = received and self.sustain >= 9 and self.appraisal.external > 0.08
        arousal_error = abs(self.appraisal.inner[0]-self.appraisal.goal[0])
        face_feedback = min(1, 0.55*discrepancy + 0.30*residual + 0.15*arousal_error) if corroboration else 0.0
        self.feedback[0] += 0.12*(face_feedback-self.feedback[0])
        body_feedback = self.feedback[0] if corroboration and self.sustain >= 19 else 0.0
        self.feedback[1] += 0.08*(body_feedback-self.feedback[1])
        confirmed = partner_words if partner_words is not None else own_words
        semantic_change = confirmed is not None and (confirmed[0] > .52 or abs(confirmed[1]) > .46)
        salience = max(float(other[64]),float(own[64]))
        strong = semantic_change or active and salience > .75 and (changed or x[-6]>.16)
        if strong and self.strong_hold == 0:
            self.strong_age = 0
        self.strong_hold = 18 if strong else max(0,self.strong_hold-1)
        if self.strong_hold:
            # A salient cue recruits the broad movement first, then the visible face and residual.
            recruit = (1.0, min(1.0,self.strong_age/3), min(1.0,max(0,self.strong_age-2)/4))
            self.strong_age += 1
        elif active:
            # Quiet, restrained cues enter at L3. Sustained outside evidence raises L2, then L1.
            recruit = (min(1.0,2.5*self.feedback[1]),min(1.0,2.2*self.feedback[0]),0.85)
            if self.appraisal.self_speaking:
                recruit = (max(0.4,recruit[0]),max(0.5,recruit[1]),0.0)
        else:
            recruit = (0.0,0.0,0.0)
        if self.evidence is not None and not self.appraisal.self_speaking:
            if self.evidence.strength:
                recruit = (max(.72, recruit[0]), max(.75, recruit[1]), recruit[2])
            else:
                self.target[:BODY_DIM+FACE_DIM] *= .78
        self.recruitment += (0.32 if active or self.strong_hold else 0.13)*(np.asarray(recruit)-self.recruitment)
        self.hold = np.maximum(0,self.hold-1)
        self.micro_cooldown = max(0,self.micro_cooldown-1)
        if self.ticks % STRIDE == 0:
            self.history.append(x)
            self.opportunities += 1
            quiet = not active and not self.wake
            self.idle_slots += int(quiet)
            if self.decoder is not None and (self.dense or not quiet):
                self.predict()
                self.idle_calls += int(quiet)
        if not active and not self.wake:
            self.target *= 0.90
        if self.hold[2] == 0 or self.appraisal.self_speaking:
            self.target[GROUPS[2]] *= 0.68
        self.ticks += 1

    def sample(self, k60):
        # Held targets have independent integration clocks on one sample timeline.
        phase = k60 % _BODY_PERIOD
        if phase == 0:
            self.previous_body[:] = self.pose[GROUPS[0]]
        for j, (period, alpha) in enumerate(((_BODY_PERIOD,_BODY_GAIN),(2,0.25),(1,0.27))):
            if k60 % period:
                continue
            g = GROUPS[j]
            self.pose[g] += alpha * (self.recruitment[j]*self.target[g] - self.pose[g])
            self.updates[j] += 1
        b,f,m = (self.pose[g] for g in GROUPS)
        body = (self.previous_body + _BODY_PROGRESS[phase] * (b-self.previous_body)) * (0.70 + 0.20*self.feedback[1])
        face = f * (0.65 + 0.20*self.feedback[0])
        # Only a sustained, corroborated conflict can make a residual recruit coarser layers.
        micro = np.clip(m*MICRO_LIMIT, -MICRO_LIMIT, MICRO_LIMIT)
        return body,face,micro

    def stats(self):
        return {"compute_opportunities":self.opportunities,"model_calls":self.calls,
                "idle_opportunities":self.idle_slots,"idle_model_calls":self.idle_calls,
                "layer_ticks":self.updates.tolist(),"micro_events":self.micro_events,"model_wall_ms":sum(self.call_ms),
                "inference_p95_ms":float(np.percentile(self.call_ms,95)) if self.call_ms else 0.0}

    @property
    def voices(self):
        return self.appraisal.other_speaking, self.appraisal.self_speaking


class TimedReactionController(ReactionController):
    """Keep the trained motion proposal and arbitrate its listener events against the two microphones."""
    def __init__(self, decoder, timing, **kwargs):
        super().__init__(decoder, **kwargs)
        self.turn = TimingFeatures()
        self.clock = ListeningClock(timing, kwargs.get("seed", 23))
        self.latest_direction = np.zeros(FACE_DIM, "f")
        self.last_proposal = -1000
        self.direction = self.latest_direction.copy()
        self.emitted = 0
        self.pause = None
        if timing.get("policy") in ("duplex-hold","duplex-pause"):
            self.pause=PauseMotion(load_pause_model(),kwargs.get("seed",23),generate=timing["policy"]=="duplex-pause")

    def apply_proposal(self, mean, prob, seconds, sigma):
        self.latest_direction = mean[GROUPS[2]].copy()
        self.last_proposal = self.ticks
        super().apply_proposal(mean, prob, seconds, sigma)

    def observe(self, other, own, partner_words=None, own_words=None, *, voice=None):
        if voice is None:
            raise ValueError("Timed reactions require synchronized voice activity for both roles")
        if self.evidence is not None:
            self.evidence.observe(other, voice)
        hop = self.ticks
        count = self.micro_events
        # The original decoder must receive the exact acoustic convention it was trained on.
        super().observe(other, own, partner_words, own_words)
        x = self.turn.observe(other, own, voice)
        if self.voices[1]:
            self.clock.cancel(hop)
        if hop % STRIDE == 0 and self.clock.propose(hop, x, self.turn.eligible, self.micro_events > count):
            if hop - self.last_proposal > 15:
                # A quiet microphone can pass the duplex detector before the base model wakes.
                # Refresh the direction without advancing the original proposal sampler.
                started = time.perf_counter()
                observations = torch.from_numpy(np.stack(self.history)).unsqueeze(0).to(self.device)
                with torch.inference_mode():
                    pose = self.decoder(observations)[0][0, -1].cpu().numpy()
                self.latest_direction = pose[GROUPS[2]].copy()
                self.last_proposal = hop
                self.calls += 1
                self.call_ms.append(1000*(time.perf_counter()-started))
            self.direction = self.latest_direction * self.clock.config["amplitude"] / max(
                .20, float(np.max(abs(self.latest_direction))))
            self.emitted += 1
        if self.pause is not None:
            self.pause.observe(hop,x)

    def sample(self, k60):
        body, face, _ = super().sample(k60)
        envelope = self.clock.envelope(self.ticks - 1 + (k60 % 2) / 2)
        available = (not self.turn.flags[1] and self.turn.since[0] <= 27
                     if self.clock.turn_sampler is not None else self.turn.eligible)
        gain = max(float(self.recruitment[2]), .65 if available else 0.)
        micro = np.clip(self.direction * gain * envelope, -MICRO_LIMIT, MICRO_LIMIT)
        if self.pause is not None:
            body,face,micro=self.pause.compose(self.ticks-1+(k60%2)/2,body,face,micro,self.turn.flags)
        self.pose[GROUPS[2]] = micro / MICRO_LIMIT
        return body, face, micro

    @property
    def voices(self):
        return super().voices if self.clock.config.get("policy") == "original-onset" else self.turn.flags

    def stats(self):
        result={**super().stats(), "micro_proposals_v1": self.micro_events, "micro_events": self.emitted}
        if self.pause is not None:
            result.update(ordinary_micro_events=self.emitted,pause_events=self.pause.policy.count,
                          pause_policy_calls=self.pause.slots,micro_events=self.emitted+self.pause.policy.count)
        return result
