"""Causal playback of two synchronised recordings through the normal BioFrame contract."""
from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.signal import resample_poly
from scipy.spatial.transform import Rotation

from runtime.action_director import ActionPlan
from runtime.articulation import JawRefiner, NativeFaceAnchor
from runtime.mandarin_tongue import approach_alveolar_ridge
from runtime.speaking_posture import SpeakingPosture
from runtime.speaking_blinks import speech_blink_scale
from runtime.speaking_intent import resolve_speaking_plan
from runtime.respiration import Respiration, thoracic_offsets
from runtime.bioframe import (BioFrame, BioFrameAffect, BioFrameClock, BioFrameOrgans,
                              BioFrameTongue, JOINT_NAMES, tongue_dict_from_array)
from runtime.bioframe_stream import _NEUTRAL_FRAME_219, _slerp_quats
from runtime.features import offline
from runtime.ocular_physiology import BinocularOcularSystem
from runtime.reaction_control import ReactionController, TimedReactionController, load_decoder
from runtime.reaction_timing import duplex_activity, load_timing
from runtime.reaction_spec import BODY_LIMIT, DEFAULT_INTENT, FACE_IDS, JOINTS
from runtime.reaction_words import language_tools, recognize_commits
from runtime.rig import FACE, quaternions
from runtime.v9_performance import affect_vector_from_plan, get_v10_engine

RATE = 16000
TIMING_MODES = {"small-timing":"original-onset", "small-duplex":"duplex", "small-turns":"turn-aware",
                "small-hold":"duplex-hold", "small-pause":"duplex-pause"}
JAW, CLOSE = FACE.index("jawOpen"), FACE.index("mouthClose")
BLINK = [FACE.index("eyeBlinkLeft"), FACE.index("eyeBlinkRight")]
JOINT_INDEX = [JOINT_NAMES.index(name) for name in JOINTS if name != "Neck"]
NONARTICULATORY = set(FACE_IDS.tolist())
ORAL = [i for i,n in enumerate(FACE) if n.startswith(("jaw","mouth")) and i not in NONARTICULATORY]
EYE_KEYS = ("gaze_target_mm","gaze_target_world","left_eye_dir","right_eye_dir","pupil_mm",
            "upper_lid_l","upper_lid_r","lower_lid_l","lower_lid_r","blink_pulse","tear_film")
NEUTRAL_Q = _NEUTRAL_FRAME_219[51:].reshape(-1,4)


def mono(pcm, rate):
    array = np.asarray(pcm, dtype="f")
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:,0]
    if array.ndim != 1 or not array.size or not np.isfinite(array).all() or not 8000 <= rate <= 96000:
        raise ValueError("每个角色需要一条有效的单声道录音，采样率为 8–96 kHz")
    if rate != RATE:
        divisor = gcd(RATE,rate)
        array = resample_poly(array, RATE//divisor, rate//divisor).astype("f")
    return array


@dataclass
class Take:
    partner: np.ndarray
    own: np.ndarray
    other_x: np.ndarray
    own_x: np.ndarray
    other_words: dict
    own_words: dict

    @property
    def duration(self):
        return len(self.partner)/RATE


def make_take(partner, own=None, *, words=None):
    a = mono(*partner)
    b = mono(*own) if own is not None else np.zeros_like(a)
    n = max(len(a),len(b))
    a, b = np.pad(a, (0,n-len(a))), np.pad(b, (0,n-len(b)))
    ax, bx = offline(a,RATE), offline(b,RATE)
    if words is None:
        words = (recognize_commits(a,RATE,ax), recognize_commits(b,RATE,bx) if own is not None else [])
    return Take(a,b,ax,bx,*({item["frame"]:item for item in side} for side in words))


class Speaker:
    """The retained H body, V10 native 60 Hz face, autonomics and causal audio-only mouth."""
    def __init__(self, seed):
        from runtime.serve import BODY_MODEL, models, session
        h = models()[BODY_MODEL]
        self.h = session(h)
        self.width = h["width"]
        self.state = np.zeros((2,1,self.width),"f")
        self.embedding = np.zeros((1,512),"f")
        self.style = np.random.default_rng(seed).normal(size=(1,12)).astype("f")
        self.engine = get_v10_engine()
        self.stream = self.engine.create_streamer(affect_vector_from_plan(None), lookback=32)
        self.refiner = JawRefiner(affect=self.stream.affect[0])
        self.native_anchor = NativeFaceAnchor()
        self.posture = SpeakingPosture()
        self.face = np.zeros((2,len(FACE)),"f")
        self.tongue = np.zeros((2,4),"f")
        self.lateral = np.zeros(2,"f")
        self.tip_height_mm = None
        self.ans = np.zeros((2,4),"f")
        self.body = NEUTRAL_Q.copy()
        self.seal = 0.0
        self.voice_frames = 0
        self.plan = None
        self.speech_blink_scale = 1.
        self.axes = np.asarray(DEFAULT_INTENT, dtype='f')
        self.blend = 0.0
        self.gap = 120
        self.history = ""

    def observe(self, take, i, talking, own_word, other_word, intent):
        if self.gap > 18:
            self.plan = None
            self.speech_blink_scale = 1.
        if other_word:
            self.history = (self.history+" "+other_word["text"])[-480:]
        if own_word:
            words = own_word["text"]
            director = language_tools()[1]
            if own_word.get("affect_14") is not None:
                self.plan, vector = resolve_speaking_plan(director.semantics, director, words, self.history,
                                                          affect=own_word["affect_14"])
                self.speech_blink_scale = self.plan.speech_blink_scale
            else:
                self.plan = None
                vector = director.semantics.encode(words,self.history)
                self.speech_blink_scale = speech_blink_scale(director.semantics.encode(words, ''))
            self.embedding = vector[None]
            self.history = (self.history+" "+words)[-480:]
        self.blend += (0.55 if talking else 0.28)*(float(talking)-self.blend)
        self.gap = 0 if talking else self.gap+1
        if self.gap > 3:
            self.lateral.fill(0.)
            self.tip_height_mm = None
            return
        audio = take.own_x[i:i+1]
        if self.plan is not None:
            intent = (self.plan.arousal, self.plan.valence, self.plan.restraint)
        self.axes = np.asarray(intent, dtype='f')
        affect = self.plan or dict(zip(("arousal","valence","restraint"),intent))
        self.stream.affect = affect_vector_from_plan(affect)[None]
        output,self.state = self.h.run(None,dict(audio=audio[None],embedding=self.embedding,
                                                style_noise=self.style,state=self.state))
        raw_body = quaternions(output[0,-1,51:].reshape(-1,6))
        self.body = self.posture.apply(raw_body,audio[0],float(intent[2]),arousal=float(intent[0]))
        pair = self.stream.push(audio)
        self.ans = pair["autonomic_4_60"]
        self.refiner.set_emotion(float(intent[1]),float(intent[0]),float(intent[2]))
        self.refiner.expression.set_affect(self.stream.affect[0])
        recent = take.own_x[max(0,i-16):i+1]
        ref,tng,self.seal = self.refiner.observed_frame(recent,pair["face_51"][0])
        self.face = self.native_anchor.apply(pair["face_51_60"], ref[None], [self.seal])
        self.tongue = self.native_anchor.tongue(pair["tongue_4_60"], tng[None])
        self.tongue = approach_alveolar_ridge(self.tongue, self.face, self.native_anchor.apical(self.refiner.last_apical))
        self.lateral = self.native_anchor.lateral(self.refiner.last_lateral)
        self.tip_height_mm = self.native_anchor.tip_height_mm(self.refiner.last_tip_height_mm)
        self.voice_frames += 1


def make_control(mode, seed, intent=DEFAULT_INTENT, dense=False, device="cpu"):
    if mode not in ("legacy", "small", "large", *TIMING_MODES):
        raise ValueError("Unknown playback condition")
    options = dict(seed=seed, intent=intent, dense=dense)
    if mode in TIMING_MODES:
        timing = dict(load_timing(), policy=TIMING_MODES[mode])
        return TimedReactionController(load_decoder("small",device),timing,**options)
    decoder = None if mode=="legacy" else load_decoder(mode,device)
    return ReactionController(decoder,**options)


class FrameMixer:
    """The same 60 Hz body, facial and physiological composition for recorded and live input."""
    def __init__(self, seed, utterance_id):
        self.ocular = BinocularOcularSystem(seed=seed)
        self.seed = seed
        self.utterance_id = utterance_id
        self.last_voice = -120
        self.respiration = Respiration()
        self.previous_speaker_body = None

    def step(self, k, ctrl, speaker=None, mono_motion=None):
        peer_voice, own_voice = ctrl.voices
        if own_voice:
            self.last_voice = k
        stage = "speaking" if own_voice else "post_speech" if k-self.last_voice<=18 else "listening"
        body,face,micro = ctrl.sample(k)
        if mono_motion is not None:
            body = mono_motion.mix(k, body)
        blend = speaker.blend if speaker else 0.
        axes = ctrl.appraisal.goal if ctrl.decoder is None else ctrl.appraisal.inner
        if speaker:
            axes = (1. - blend) * np.asarray(axes) + blend * speaker.axes
        arousal,valence,restraint = map(float, axes)
        hz = 0.22+0.10*arousal
        if speaker:
            base_face = speaker.face[k%2]*blend
            current = speaker.body
            if k % 2 == 0:
                # The next audio hop is still unheard. Travel to the newly
                # observed body pose over this pair of display frames.
                previous = self.previous_speaker_body
                self.previous_speaker_body = current.copy()
                if previous is not None:
                    current = _slerp_quats(previous, current, .5)
            qs = _slerp_quats(NEUTRAL_Q,current,blend).copy()
            tongue = speaker.tongue[k%2]*blend
            lateral = getattr(speaker,"lateral",(0.,0.))[k%2]*blend
            signed_tip = getattr(speaker, "tip_height_mm", None)
            height = float(signed_tip[k%2] * blend) if signed_tip is not None else None
            ans = speaker.ans[k%2]*blend
            seal = speaker.seal*blend
        else:
            self.previous_speaker_body = None
            base_face,qs,tongue,ans,seal = np.zeros(len(FACE),"f"),NEUTRAL_Q.copy(),np.zeros(4),np.zeros(4),0.0
            lateral = 0.
            height = None
        base_face[BLINK] = 0.0
        rotations = ((1. - blend)*body*BODY_LIMIT).reshape(-1,3)
        breath = self.respiration.step(1/60, float(own_voice), float(base_face[JAW]), hz)
        # BioFrame's Head represents both the BVH neck and head above the upper spine.
        head_delta = Rotation.from_rotvec(rotations[1]) * Rotation.from_rotvec(rotations[0])
        rig_deltas = np.vstack((head_delta.as_rotvec(),rotations[2:]))
        qs[JOINT_INDEX] = (Rotation.from_quat(qs[JOINT_INDEX])*Rotation.from_rotvec(rig_deltas)).as_quat()
        for name, offset in thoracic_offsets(breath.volume).items():
            idx = JOINT_NAMES.index(name)
            qs[idx] = (Rotation.from_quat(qs[idx]) * Rotation.from_rotvec(offset[0])).as_quat()
        # Native speaking micro-events keep authority. Expression cannot drive phonetic closure.
        if ctrl.decoder is not None:
            reaction = face if own_voice else face + micro
            base_face[FACE_IDS] = np.clip(base_face[FACE_IDS] + (1. - blend) * reaction, 0, 1)
        if seal > 0.5:
            base_face[JAW] = min(0.15,base_face[JAW])
            base_face[CLOSE] = max(base_face[CLOSE],base_face[JAW])
        plan = getattr(speaker, "plan", None)
        eye = self.ocular.step_stage(1/60,stage=stage,head_quat_xyzw=qs[0],arousal=arousal,
                                 affect=plan.affect if isinstance(plan, ActionPlan) else None,
                                 gaze_seed=self.seed, speech_time_s=k / 60,
                                 speech_active=bool(own_voice),
                                 speech_blink_scale=getattr(speaker, "speech_blink_scale", 1.),
                                 discourse_cues=plan.discourse_cues if isinstance(plan, ActionPlan) else None,
                                 restraint=restraint,jaw_open=float(base_face[JAW]),
                                 pupil_delta_mm=float(ans[1]),blink_inhibit=float(ans[2]),blink_rebound=float(ans[3]))
        organs = BioFrameOrgans(**{n:eye[n] for n in EYE_KEYS},tongue=BioFrameTongue(**tongue_dict_from_array(tongue)),
                                bilabial_seal=float(seal),tongue_lateral_aperture=float(lateral),tongue_tip_height_mm=height)
        sample = k*RATE//60
        packet = BioFrame(k,k*1000/60,BioFrameClock(sample,RATE,sample/RATE,stage,self.utterance_id),
                      BioFrameAffect(arousal,valence,restraint,breath.phase,hz,breath_volume=breath.volume,nasal_inhale=breath.nasal,tear_wetness=float(eye["meniscus_wetness"])),
                      dict(zip(JOINT_NAMES,qs.tolist())),base_face.tolist(),organs)
        trace = [k/60, float(peer_voice),float(own_voice),arousal,valence,restraint,
                      *map(float,ctrl.feedback),float(abs(micro).max()) if not own_voice else 0.0,ctrl.calls,
                      *map(float,ctrl.recruitment)]
        return packet, trace


def render_take(take, mode, seed=23, *, intent=DEFAULT_INTENT, dense=False, device="cpu", utterance_id="recording"):
    ctrl = make_control(mode,seed,intent,dense,device)
    timed = mode in TIMING_MODES
    voice = duplex_activity(take.partner, take.own) if timed else None
    mixer = FrameMixer(seed,utterance_id)
    has_voice = (np.any(voice[:,1]) if timed and TIMING_MODES[mode] != "original-onset"
                 else np.any(take.own_x[:,64] > -0.73))
    speaker = Speaker(seed) if has_voice else None
    frames, trace = [], []
    for k in range((len(take.partner)*60+RATE-1)//RATE):
        # Hop i contains samples up to (i+1)/30 s. It cannot affect an earlier display tick.
        i = k//2-1
        if i >= 0 and k%2==0 and i<len(take.own_x):
            other_word, own_word = take.other_words.get(i),take.own_words.get(i)
            ctrl.observe(take.other_x[i],take.own_x[i],
                         other_word["affect"] if other_word else None, own_word["affect"] if own_word else None,
                         voice=voice[i] if timed else None)
            if speaker:
                speaker.observe(take,i,ctrl.voices[1],own_word,other_word,ctrl.appraisal.goal)
        packet, row = mixer.step(k, ctrl, speaker)
        frames.append(packet)
        trace.append(row)
    stats = ctrl.stats()
    stats.update(frames60=len(frames),speech_model_calls=speaker.voice_frames if speaker else 0,
                 trace_columns=["t","partner_voice","own_voice","arousal","valence","restraint",
                                "l3_to_l2","l2_to_l1","micro_peak","reaction_calls","body_gain","face_gain","micro_gain"])
    return frames, stats, np.asarray(trace)
