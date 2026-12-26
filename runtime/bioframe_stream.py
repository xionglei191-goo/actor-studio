"""Continuous 30-60 Hz BioFrame v1 broadcaster over WebSocket (/api/bioframe) and UDP."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import socket
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.action_director import (
    ActionPlan,
    ORAL_DYNAMIC_CHANNELS,
    generate_post_speech_frames,
    generate_pre_speech_frames,
)
from runtime.affect_engine import (
    AffectiveNeuromuscularEngine,
    AppraisalState,
    appraisal_from_plan,
)
from runtime.bioframe import (
    BIOFRAME_VERSION,
    FACE_CHANNELS,
    JOINT_NAMES,
    UDP_MAX_BYTES,
    BioFrame,
    BioFrameAffect,
    BioFrameClock,
    BioFrameOrgans,
    BioFrameTongue,
    tongue_dict_from_array,
)
from runtime.respiration import Breath, Respiration, thoracic_offsets
from runtime.ocular_physiology import (
    DEFAULT_GAZE_TARGET_WORLD_M,
    DEFAULT_HEAD_WORLD_M,
    BinocularOcularSystem,
    partner_feature_world,
)
from runtime.rig import FACE, ROOT
from runtime.speaking_expression import SpeakingExpression
from runtime.turn_face import TurnOnset, ease
from runtime.turn_continuity import TurnContinuity
from runtime.lip_projection import STRONG_LIP_CONTACT

_LOGGER = logging.getLogger(__name__)

# Older Windows asyncio loops use a 15.625 ms clock, almost a whole display
# period. A private sleeper avoids coalescing frames with ASR and worker timers.
_COARSE_CLOCK = os.name == "nt" and time.get_clock_info("monotonic").resolution > .001


def _wait_for_display(deadline):
    # Re-read the deadline on the worker so queue time is not added to the wait.
    remaining = deadline - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)

_TAU = 2.0 * math.pi
_N_FACE = len(FACE_CHANNELS)
_N_JOINTS = len(JOINT_NAMES)
_JOINT_INDEX = {name: i for i, name in enumerate(JOINT_NAMES)}
_JAW_OPEN_IDX = FACE.index("jawOpen")
_LIP_ROUND = [FACE.index("mouthPucker"), FACE.index("mouthFunnel")]


def _load_neutral_motion_frame() -> np.ndarray:
    """Load relaxed 219-D neutral pose (51 zero face + 42 neutral quaternions from web/neutral.json)."""
    out = np.zeros(_N_FACE + _N_JOINTS * 4, dtype=np.float32)
    quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (_N_JOINTS, 1))
    neutral_path = ROOT / "web" / "neutral.json"
    if neutral_path.is_file():
        try:
            raw = json.loads(neutral_path.read_text(encoding="utf-8"))
            for idx, name in enumerate(JOINT_NAMES):
                if name in raw and len(raw[name]) == 4:
                    q = np.asarray(raw[name], dtype=np.float32)
                    n = float(np.linalg.norm(q))
                    if n > 1e-6:
                        quats[idx] = q / n
        except (OSError, ValueError, TypeError) as exc:
            _LOGGER.debug("Falling back to identity neutral frame: %s", exc)
    out[_N_FACE:] = quats.reshape(-1)
    return out


_NEUTRAL_FRAME_219 = _load_neutral_motion_frame()


class AudioPlayoutClock:
    """A single browser performance owns this clock, including while generation has already ended."""

    def __init__(self):
        self._anchor = None
        self._source = None
        self._clock_offset = None
        self.synthesizing = threading.Event()
        self._render_margin = 0.
        self.finished = False

    @property
    def started(self):
        # The clock may be advancing the visual lead with zero samples played.
        return self._source is not None and self._source[0] > 0

    def update(self, message, now=None):
        sample = message.get("sample")
        rate = message.get("rate")
        limit = message.get("buffered")
        lead = message.get("lead_ms")
        margin = message.get("synthesis_lead_ms", 0)
        stage = message.get("stage_lead_ms", 0)
        moving = message.get("moving")
        ended = message.get("finished", False)
        sent_ms = message.get("sent_ms")
        if (type(sample) is not int or type(limit) is not int or not 0 <= sample <= limit
                or type(rate) is not int or not 8000 <= rate <= 192000 or limit > rate * 3600
                or type(lead) not in (int, float) or not -1500 <= lead <= 1500
                or type(margin) not in (int, float) or not 0 <= margin <= 125
                or type(stage) not in (int, float) or not 0 <= stage <= 50
                or (sent_ms is not None and (type(sent_ms) not in (int, float) or not 0 <= sent_ms < 1e12))
                or type(moving) is not bool or type(ended) is not bool or (ended and (sample != limit or moving))):
            raise ValueError("invalid audio playout cursor")
        if self.finished:
            return
        if self._source is not None:
            previous, buffered, previous_rate = self._source
            if sample < previous or limit < buffered or rate != previous_rate:
                raise ValueError("audio playout cursor is out of sequence")
        self._source = (sample, limit, rate)
        stamp = time.perf_counter() if now is None else now
        if sent_ms is not None:
            # Map this worker's monotonic clock to the broadcaster without assuming shared clock origins.
            # A delayed websocket message retains the time its sample position was measured.
            offset = stamp - sent_ms / 1000.
            self._clock_offset = offset if self._clock_offset is None else min(offset, self._clock_offset)
            stamp = sent_ms / 1000. + self._clock_offset
        # Rendering and local speech share the GPU only while the voice
        # worker is producing. Alignment and network delivery can finish much
        # later. Slew the correction on audio reports, not on video callbacks:
        # a sudden 120 ms step down would hold the mouth still for four frames.
        # Both estimates describe the same render queue. Retain a bounded
        # floor only for a stage already slow before the request.
        target = max(stage, margin if self.synthesizing.is_set() else 0.) / 1000 if moving else 0.
        if moving and self._anchor and self._anchor[3]:
            dt = min(.064, max(0., stamp - self._anchor[0]))
            self._render_margin += _clamp(target - self._render_margin, -.50 * dt, .26 * dt)
        else:
            self._render_margin = target
        position = sample / rate + (lead / 1000 + self._render_margin if moving else 0.)
        self._anchor = (stamp, position, limit / rate, moving)
        self.finished = ended

    def position(self, now):
        anchor = self._anchor
        if anchor is None:
            return None
        stamp, position, limit, moving = anchor
        # A suspended or disconnected audio device must not free-run through queued speech.
        elapsed = min(.15, max(0., now - stamp)) if moving else 0.
        return min(limit, position + elapsed)


def _slerp_quats(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Vectorized shortest-arc unit quaternion SLERP for [J, 4] arrays."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 1e-7:
        return q0
    if a >= 1.0 - 1e-7:
        return q1
    dots = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1_adj = np.where(dots < 0.0, -q1, q1)
    dots = np.clip(np.abs(dots), 0.0, 1.0)

    linear = (1.0 - a) * q0 + a * q1_adj
    theta = np.arccos(dots)
    sin_t = np.sin(theta)
    safe_sin = np.where(sin_t > 1e-6, sin_t, 1.0)
    w0 = np.sin((1.0 - a) * theta) / safe_sin
    w1 = np.sin(a * theta) / safe_sin
    slerped = w0 * q0 + w1 * q1_adj

    out = np.where(dots > 0.9995, linear, slerped)
    norms = np.maximum(1e-8, np.linalg.norm(out, axis=-1, keepdims=True))
    return (out / norms).astype(np.float32)


def _compose_joint_rotvec(quat_xyzw: np.ndarray, rotvec: Sequence[float]) -> np.ndarray:
    r_base = Rotation.from_quat(np.asarray(quat_xyzw, dtype=np.float64))
    r_delta = Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64))
    q = (r_base * r_delta).as_quat()
    n = float(np.linalg.norm(q))
    return (q / max(n, 1e-8)).astype(np.float32)


def native_speech_track(face_60hz: np.ndarray, body_30hz: np.ndarray) -> np.ndarray:
    """Place H's rotations on the same sample grid as the V10 face."""
    body = np.asarray(body_30hz, dtype=np.float32)
    n = len(body)
    if body.shape != (n, _N_JOINTS * 4) or face_60hz.shape != (2 * n, _N_FACE):
        raise ValueError("Expected two native face samples per 30 Hz body pose")
    result = np.empty((2 * n, _N_FACE + _N_JOINTS * 4), dtype=np.float32)
    result[:, :_N_FACE] = face_60hz
    if n:
        keys = body.reshape(n, _N_JOINTS, 4)
        result[::2, _N_FACE:] = body
        result[1:-1:2, _N_FACE:] = _slerp_quats(keys[:-1], keys[1:], .5).reshape(n - 1, _N_JOINTS * 4)
        # At an utterance end the last pose holds. If more audio comes in, the
        # broadcaster fills this half step using the first key of the next block.
        result[-1, _N_FACE:] = body[-1]
    return result


def _neutral_appraisal(arousal: float = 0.20, valence: float = 0.10, restraint: float = 0.15) -> AppraisalState:
    return AppraisalState(
        novelty=0.0,
        goal_congruence=float(np.clip(valence, -1.0, 1.0)),
        coping_control=0.35,
        social_restraint=float(np.clip(restraint, 0.0, 1.0)),
        intimacy=0.45,
        subtext_conflict=0.0,
        archetype="listening",
        objective="专注倾听并保持自然临场感",
    )


@dataclass
class _Keyframe:
    motion_219: np.ndarray
    tongue4: np.ndarray
    bilabial: float
    sample_index: int
    sample_rate: int
    speech_time_s: float
    autonomic_4: np.ndarray | None = None
    breath: Breath | None = None
    lip_forward: tuple[float, float] = (0., 0.)
    tongue_lateral_aperture: float = 0.
    tongue_tip_height_mm: float | None = None
    needs_body_midpoint: bool = False
    affect: np.ndarray | None = None
    attention: np.ndarray | None = None


def _lip_forward_rows(values, count):
    if values is None:
        return np.zeros((count, 2), dtype=np.float32)
    rows = np.asarray(values, dtype=np.float32)
    if rows.shape != (count, 2) or not np.isfinite(rows).all():
        raise ValueError("Expected a finite upper and lower lip correction for each speech frame")
    return np.clip(rows, -1., 1.)


def _interpolate_keyframes(k0: _Keyframe, k1: _Keyframe, alpha: float):
    a = float(np.clip(alpha, 0.0, 1.0))
    smooth_a = a * a * (3.0 - 2.0 * a)
    face = (1.0 - smooth_a) * k0.motion_219[:_N_FACE] + smooth_a * k1.motion_219[:_N_FACE]
    q0 = k0.motion_219[_N_FACE:].reshape(_N_JOINTS, 4)
    q1 = k1.motion_219[_N_FACE:].reshape(_N_JOINTS, 4)
    quats = _slerp_quats(q0, q1, a).reshape(-1)
    motion = np.concatenate([np.clip(face, 0.0, 1.0), quats]).astype(np.float32)
    tongue4 = np.clip((1.0 - smooth_a) * k0.tongue4 + smooth_a * k1.tongue4, 0.0, 1.0).astype(np.float32)
    bilabial = float(np.clip((1.0 - smooth_a) * k0.bilabial + smooth_a * k1.bilabial, 0.0, 1.0))
    sample_idx = round((1.0 - a) * k0.sample_index + a * k1.sample_index)
    if max(k0.bilabial, k1.bilabial) >= STRONG_LIP_CONTACT:
        # The renderer can interpolate faster than the speech keyframes. Finish
        # retracting the correction at the moment contact takes over.
        open_end = k0 if k0.bilabial <= k1.bilabial else k1
        room = max(0., STRONG_LIP_CONTACT - bilabial)
        fraction = min(1., room / max(1e-8, STRONG_LIP_CONTACT - open_end.bilabial))
        depth = tuple(x * fraction for x in open_end.lip_forward)
    else:
        depth = tuple(x + smooth_a * (y - x) for x, y in zip(k0.lip_forward, k1.lip_forward))
    lateral = k0.tongue_lateral_aperture + smooth_a*(k1.tongue_lateral_aperture-k0.tongue_lateral_aperture)
    h0, h1 = k0.tongue_tip_height_mm, k1.tongue_tip_height_mm
    if a <= 0. or a >= 1.:
        height = h0 if a <= 0. else h1
    elif h0 is None and h1 is None:
        height = None
    else:
        height = (1. - smooth_a) * (h0 or 0.) + smooth_a * (h1 or 0.)
    return motion, tongue4, bilabial, depth, max(0, sample_idx), lateral, height


def _tip_height_rows(values, count):
    if values is None:
        return [None] * count
    rows = np.asarray(values, dtype=np.float32)
    if rows.shape != (count,) or not np.isfinite(rows).all():
        raise ValueError("Expected one finite tongue-tip height per speech frame")
    return rows.clip(-8., 8.).tolist()


def _lateral_rows(values,count):
    if values is None:
        return np.zeros(count,dtype="f")
    rows = np.asarray(values,dtype="f")
    if rows.shape != (count,) or not np.isfinite(rows).all():
        raise ValueError("Expected a finite lateral tongue aperture for each speech frame")
    return rows.clip(-1.,1.)


def _attention_rows(curve, count):
    if curve is None:
        return None
    rows = np.asarray(curve, dtype='f')
    if (rows.shape != (count, 5) or not np.isfinite(rows).all()
            or np.any(rows < [0., -25., -25., 0., 0.])
            or np.any(rows > [1., 25., 25., 1., 1.])):
        raise ValueError('Expected one finite focus, yaw, pitch, lid and rebound row per speech frame')
    return rows


def _condition_rows(curve, count):
    if curve is None:
        return None
    rows = np.asarray(curve, dtype='f')
    if rows.shape != (count,14) or not np.isfinite(rows).all() or (rows<0).any() or (rows>1).any():
        raise ValueError('Expected a finite 14D affect vector per speech frame in [0,1]')
    return rows


def _condition(plan, values):
    from runtime.performance_motion import axes
    arousal, valence, restraint = axes(values)
    return replace(plan, affect=tuple(map(float,values)), arousal=arousal,
                   valence=valence, restraint=restraint, breathing_hz=.22+.10*arousal)


def _speaking_plan(plan):
    if isinstance(plan, ActionPlan):
        return plan
    affect = plan.get("affect")
    return ActionPlan(
        objective=str(plan.get("objective", "")), arousal=float(plan.get("arousal", .3)),
        valence=float(plan.get("valence", 0.)), restraint=float(plan.get("restraint", .2)),
        tts_instruct=str(plan.get("tts_instruct", "")), archetype=str(plan.get("archetype", "calm_routine")),
        confidence=float(plan.get("confidence", .5)), breathing_hz=float(plan.get("breathing_hz", .25)),
        discourse_cues=dict(plan.get("discourse_cues") or {}),
        affect=tuple(affect) if affect is not None else None, affect_source=plan.get("affect_source", "text"),
        gaze_seed=int(plan.get("gaze_seed", 23)),
        speech_blink_scale=plan.get("speech_blink_scale", 1.),
        affect_keys=tuple(plan.get('affect_keys', ())), expressivity=plan.get('expressivity','balanced'),
    )


def build_bioframes_for_chunk(
    track: np.ndarray,
    tongue4: np.ndarray,
    bilabial: np.ndarray | Sequence[float] | None,
    *,
    plan: ActionPlan | Mapping[str, Any],
    sample_start: int,
    pcm_samples: int,
    sample_rate: int,
    frame_start: int,
    utterance_id: str,
    ocular: BinocularOcularSystem | None = None,
    affect_engine: AffectiveNeuromuscularEngine | None = None,
    target_world_m: Sequence[float] = DEFAULT_GAZE_TARGET_WORLD_M,
    start_seq: int = 0,
    breath_phase_start: float = 0.0,
    respiration: Sequence[Breath] | None = None,
    autonomic_4: np.ndarray | None = None,
    lip_forward: np.ndarray | None = None,
    tongue_lateral_aperture: np.ndarray | None = None,
    tongue_tip_height_mm: np.ndarray | None = None,
    affect_curve: np.ndarray | None = None,
    attention_curve: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Convert a 30 Hz speech chunk into validated BioFrame v1 dicts for opt-in /api/perform mirroring."""
    n = len(track)
    if n == 0:
        return []
    depth = _lip_forward_rows(lip_forward, n)
    lateral = _lateral_rows(tongue_lateral_aperture,n)
    heights = _tip_height_rows(tongue_tip_height_mm, n)
    conditions = _condition_rows(affect_curve, n)
    attention = _attention_rows(attention_curve, n)
    oc = ocular or BinocularOcularSystem(seed=plan.get("gaze_seed", 23))
    if frame_start == 0 and plan.get("affect") is not None:
        oc.prepare_speech(plan.get("gaze_seed", 23))
    eng = affect_engine or AffectiveNeuromuscularEngine()
    arousal = float(plan["arousal"])
    valence = float(plan["valence"])
    restraint = float(plan["restraint"])
    if isinstance(plan, ActionPlan) or plan.get("affect") is not None:
        appraisal = appraisal_from_plan(_speaking_plan(plan))
    else:
        appraisal = _neutral_appraisal(arousal, valence, restraint)
    cues = plan.get("discourse_cues") or {}
    dt = 1.0 / 30.0
    breath_phase = float(breath_phase_start) % _TAU
    frames: list[dict[str, Any]] = []
    base_time_s = (frame_start / 30.0)

    for i in range(n):
        row = np.asarray(track[i], dtype=np.float32)
        t4 = np.asarray(tongue4[i], dtype=np.float32) if i < len(tongue4) else np.zeros(4, dtype=np.float32)
        s_bi = float(bilabial[i]) if bilabial is not None and i < len(bilabial) else 0.0

        if conditions is not None:
            plan = _condition(_speaking_plan(plan), conditions[i])
            arousal, valence, restraint = plan.arousal, plan.valence, plan.restraint
            appraisal = appraisal_from_plan(plan)
        ans_out = eng.step(dt, appraisal)
        ans = ans_out["autonomic"]
        breath_hz = float(ans.breathing_hz)
        breath = respiration[i] if respiration is not None else None
        breath_phase = breath.phase if breath else (breath_phase + _TAU * breath_hz * dt) % _TAU
        sweat = float(np.clip(0.65 * max(0.0, ans.sympathetic - 0.35) + 0.25 * max(0.0, arousal - 0.55), 0.0, 1.0))

        l2_face = np.clip(row[:_N_FACE], 0.0, 1.0).tolist()
        quats = row[_N_FACE:].reshape(_N_JOINTS, 4)
        l1_body = dict(zip(JOINT_NAMES, quats.tolist()))
        head_q = quats[0]

        gate, pupil, inhibit, rebound = autonomic_4[i] if autonomic_4 is not None else (0., 0., 0., 0.)
        oc_state = oc.step_stage(
            dt,
            stage="speaking",
            target_world_m=target_world_m,
            head_quat_xyzw=head_q,
            arousal=arousal,
            restraint=restraint,
            discourse_cues=cues,
            affect=plan.get("affect"), speech_time_s=(frame_start + i) / 30., gaze_seed=plan.get("gaze_seed", 23),
            speech_active=breath.speech_active if breath is not None else None,
            speech_blink_scale=plan.get("speech_blink_scale", 1.),
            reaction=attention[i] if attention is not None else None,
            jaw_open=float(l2_face[_JAW_OPEN_IDX]),
            pupil_delta_mm=float(pupil), blink_inhibit=float(inhibit), blink_rebound=float(rebound),
        )
        tear_wetness = float(np.clip(0.55 * ans.tear_secretion + 0.45 * oc_state["meniscus_wetness"] + .08 * gate, 0.0, 1.0))

        rel_t = (frame_start + i) / 30.0
        local_sample = round(rel_t * sample_rate)
        audio_time_s = local_sample / float(sample_rate)

        bf = BioFrame(
            seq=start_seq + i,
            timestamp_ms=(base_time_s + i / 30.0) * 1000.0,
            clock=BioFrameClock(
                sample_index=local_sample,
                sample_rate=sample_rate,
                audio_time_s=audio_time_s,
                stage="speaking",
                utterance_id=utterance_id,
            ),
            l0_affect=BioFrameAffect(
                arousal=float(np.clip(arousal, 0.0, 1.0)),
                valence=float(np.clip(valence, -1.0, 1.0)),
                restraint=float(np.clip(restraint, 0.0, 1.0)),
                breath_phase=breath_phase,
                breath_hz=breath.hz if breath else breath_hz,
                breath_volume=breath.volume if breath else None,
                nasal_inhale=breath.nasal if breath else None,
                vasodilation=float(np.clip(ans.vasodilation, -1.0, 1.0)),
                sweat=sweat,
                tear_wetness=tear_wetness,
            ),
            l1_body=l1_body,
            l2_face=l2_face,
            l3_organs=BioFrameOrgans(
                gaze_target_mm=oc_state["gaze_target_mm"],
                gaze_target_world=oc_state["gaze_target_world"],
                left_eye_dir=oc_state["left_eye_dir"],
                right_eye_dir=oc_state["right_eye_dir"],
                pupil_mm=oc_state["pupil_mm"],
                upper_lid_l=oc_state["upper_lid_l"],
                upper_lid_r=oc_state["upper_lid_r"],
                lower_lid_l=oc_state["lower_lid_l"],
                lower_lid_r=oc_state["lower_lid_r"],
                blink_pulse=oc_state["blink_pulse"],
                tear_film=oc_state["tear_film"],
                tongue=BioFrameTongue(**tongue_dict_from_array(t4)),
                bilabial_seal=float(np.clip(s_bi, 0.0, 1.0)),
                upper_lip_forward=float(depth[i, 0]),
                lower_lip_forward=float(depth[i, 1]),
                tongue_lateral_aperture=float(lateral[i]),
                tongue_tip_height_mm=heights[i],
            ),
        )
        frames.append(bf.to_dict())
    return frames


class LiveFrameBuffer:
    def __init__(self):
        self.frames = deque(maxlen=12)
        self.start_at = 0.
        self.cursor = 0.
        self.received = float("-inf")

    def append(self, frames, now):
        if frames:
            # Rebase after a stalled input. Never replay a backlog of stale gestures.
            if now-self.received > .20:
                self.frames.clear()
                self.start_at = now+2/60
                self.cursor = frames[0].seq
            self.frames.extend(frames)
            self.received = now

    def at(self, now, fps=60):
        if not self.frames or now-self.received > .20 or now<self.start_at:
            return None
        # The display ticker can issue adjacent callbacks after a late OS wakeup.
        # Advance in display slots rather than rounding wall time twice to the same pose.
        target = max(self.cursor,self.frames[0].seq)
        while len(self.frames)>1 and self.frames[1].seq <= target:
            self.frames.popleft()
        self.cursor = min(target+60/fps, self.frames[-1].seq+1)
        return self.frames[0]


class BioFrameBroadcaster:
    """Continuous 30-60 Hz BioFrame v1 physiological ticker & WS/UDP publisher."""

    def __init__(
        self,
        *,
        fps: int = 60,
        udp_host: str | None = None,
        udp_port: int | None = None,
        udp_enabled: bool = True,
        max_pupil_diameter: float = 7.4,
    ) -> None:
        self._lock = threading.RLock()
        self.fps = int(np.clip(fps, 30, 60))
        self.udp_host = udp_host or (os.environ.get("ACTOR_BIOFRAME_UDP_HOST") or "127.0.0.1")
        env_port = os.environ.get("ACTOR_BIOFRAME_UDP_PORT") or "9765"
        self.udp_port = int(udp_port if udp_port is not None else env_port)
        self.udp_enabled = bool(udp_enabled and self.udp_port > 0)
        self._udp_sock: socket.socket | None = None

        self.affect_engine = AffectiveNeuromuscularEngine()
        self.ocular = BinocularOcularSystem(max_pupil_diameter=max_pupil_diameter)

        self._clients: set[asyncio.Queue[str]] = set()
        self._client_pacing: dict[asyncio.Queue[str], list[float]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._frame_error_count = 0

        # Continuous physiological clock & state machine
        self._seq = 0
        self._turns: TurnContinuity | None = None
        self._source_generation = 0
        self._recording = None
        self._stream_start_mono = time.perf_counter()
        self._idle_elapsed_s = 0.0
        self._listening_motion = None
        self._breath_phase = 0.0
        self._respiration = Respiration()
        self._pre_breath_volume = self._post_breath_volume = self._respiration.volume
        self._sweat = 0.0
        self._stage = "listening"
        self._utterance_id: str | None = None
        self._plan: ActionPlan | None = None
        self._appraisal: AppraisalState = _neutral_appraisal()
        self._sample_rate = 24000
        self._sample_index = 0
        self._last_speech_sample_index = 0

        # Spatial attention target
        self._attention_world = list(DEFAULT_GAZE_TARGET_WORLD_M)
        self._attention_salience = 0.5
        self._attention_expires_at: float | None = None
        self._attention_label = "camera"
        self._external_target = False
        self._head_yaw_offset = 0.0
        self._head_pitch_offset = 0.0

        # Active performance keyframes
        self._neutral_frame = _NEUTRAL_FRAME_219.copy()
        self._idle_base_motion = _NEUTRAL_FRAME_219.copy()
        self._current_motion = _NEUTRAL_FRAME_219.copy()
        self._pre_keyframes: list[_Keyframe] = []
        self._pre_elapsed_s = 0.0
        self._pre_duration_s = 0.30
        self._body_entry_s = 0.
        self._body_entry_base = self._current_motion[_N_FACE:].reshape(_N_JOINTS, 4).copy()
        self._turn_onset: TurnOnset | None = None
        self._pre_gaze_cursor: float | None = None
        self._gaze_speech_active: bool | None = None
        self._expression_reaction = None
        self._frame_autonomic = (0., 0., 0., 0.)
        self._audio_playout: AudioPlayoutClock | None = None
        self._live_reply = False
        self._speech_keyframes: deque[_Keyframe] = deque()
        self._speech_clock_s = 0.0
        self._speech_started_emit = False
        self._speech_frames_pushed = 0
        self._speech_time_cursor_s = 0.0
        self._last_speech_fps = 30.0
        self._speech_finished = False
        self._post_keyframes: list[_Keyframe] = []
        self._post_elapsed_s = 0.0
        self._post_duration_s = 0.60
        self._last_speaking_frame: np.ndarray | None = None

        # Active perform worker task cancellation
        self._perform_stop_event: threading.Event | None = None
        self._perform_thread: threading.Thread | None = None
        self._launch_seq = 0
        self._launch_events: dict[int, threading.Event] = {}
        self._thread_launch_id: dict[int, int] = {}
        self._active_utterance_stop_event: threading.Event | None = None
        self._owner_launch_id: int | None = None

    def _ensure_udp_socket(self) -> socket.socket | None:
        if not self.udp_enabled or self.udp_port <= 0:
            return None
        if self._udp_sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setblocking(False)
            self._udp_sock = sock
        return self._udp_sock

    def configure_udp(self, host: str | None = None, port: int | None = None, enabled: bool | None = None) -> None:
        with self._lock:
            if host is not None:
                self.udp_host = str(host)
            if port is not None:
                self.udp_port = int(port)
            if enabled is not None:
                self.udp_enabled = bool(enabled)
            if self._udp_sock is not None:
                try:
                    self._udp_sock.close()
                except OSError:
                    pass
                self._udp_sock = None

    def set_fps(self, fps: int) -> int:
        val = _require_finite_number("fps", fps)
        with self._lock:
            self.fps = int(np.clip(int(val), 30, 60))
            return self.fps

    def set_config(
        self,
        *,
        fps: int | None = None,
        luminance: float | None = None,
        blink_override: float | None = None,
        pupil_override: float | None = None,
        clear_blink_override: bool = False,
        clear_pupil_override: bool = False,
    ) -> dict[str, Any]:
        fps_val = _require_finite_number("fps", fps) if fps is not None else None
        lum_val = _require_finite_number("luminance", luminance) if luminance is not None else None
        blink_val = (
            _require_finite_number("blink_override", blink_override)
            if (not clear_blink_override and blink_override is not None)
            else None
        )
        pupil_val = (
            _require_finite_number("pupil_override", pupil_override)
            if (not clear_pupil_override and pupil_override is not None)
            else None
        )
        with self._lock:
            if fps_val is not None:
                self.fps = int(np.clip(int(fps_val), 30, 60))
            if lum_val is not None:
                self.ocular.luminance = max(0.0001, lum_val)
            if clear_blink_override:
                self.ocular.blink_override = None
            elif blink_val is not None:
                self.ocular.blink_override = float(np.clip(blink_val, 0.0, 1.0))
            if clear_pupil_override:
                self.ocular.pupil_override = None
            elif pupil_val is not None:
                self.ocular.pupil_override = float(np.clip(pupil_val, 1.8, 8.5))
            return {
                "fps": self.fps,
                "luminance": self.ocular.luminance,
                "blink_override": self.ocular.blink_override,
                "pupil_override": self.ocular.pupil_override,
            }

    def set_attention(
        self,
        target: Sequence[float],
        *,
        space: str = "world",
        salience: float = 0.8,
        duration_s: float = 4.0,
        label: str = "target",
    ) -> dict[str, Any]:
        if isinstance(target, (str, bytes, bytearray, Mapping)) or not isinstance(target, (Sequence, np.ndarray)):
            raise TypeError("Attention target must be a 3-element sequence of finite numbers")
        if len(target) != 3:
            raise ValueError("Attention target must be 3 finite coordinates")
        coords = [_require_finite_number("target coordinate", x) for x in target]
        sal_val = _require_finite_number("salience", salience)
        dur = _require_finite_number("duration_s", duration_s)
        with self._lock:
            if space == "head_mm":
                from runtime.ocular_physiology import head_mm_to_world_m

                world = head_mm_to_world_m(coords, DEFAULT_HEAD_WORLD_M)
            elif space == "world":
                world = list(coords)
            else:
                raise ValueError(f"Unsupported attention space {space!r}")

            self._attention_world = world
            self._external_target = True
            self._attention_salience = float(np.clip(sal_val, 0.0, 1.0))
            self._attention_label = str(label or "target")
            self._attention_expires_at = (time.perf_counter() + dur) if dur > 0 else None

            # Compute natural partial head turn toward target (35% of gaze offset)
            dx = world[0] - DEFAULT_HEAD_WORLD_M[0]
            dy = world[1] - DEFAULT_HEAD_WORLD_M[1]
            dz = max(0.15, world[2] - DEFAULT_HEAD_WORLD_M[2])
            raw_yaw = math.atan2(dx, dz)
            raw_pitch = math.atan2(dy, math.hypot(dx, dz))
            head_yaw = float(np.clip(0.35 * raw_yaw, -25.0 * math.pi / 180.0, 25.0 * math.pi / 180.0))
            head_pitch = float(np.clip(-0.35 * raw_pitch, -15.0 * math.pi / 180.0, 15.0 * math.pi / 180.0))
            return {
                "accepted": True,
                "target_world": list(world),
                "head_yaw_deg": round(math.degrees(head_yaw), 3),
                "head_pitch_deg": round(math.degrees(-head_pitch), 3),
                "label": self._attention_label,
            }

    def _claim_stage(self, session, dialogue_profile=None, seed=23):
        """Only explicit continuations in the same client performance share a tail."""
        if dialogue_profile is not None and session is None:
            raise ValueError("dialogue_profile requires performance_session")
        if self._turns is None and session is None:
            return
        self._source_generation += 1
        if (self._turns is not None and session == self._turns.session
                and getattr(self._turns.dialogue, "profile", None) == dialogue_profile):
            return
        dialogue = None
        if dialogue_profile is not None:
            from runtime.dialogue_motion import DialogueMotion
            dialogue = DialogueMotion(dialogue_profile, seed)
        # The first client can take over a running neutral idle without breaking
        # its blink. Switching between clients always discards the old history.
        from_idle = dialogue is not None and self._turns is None and self._idle_elapsed_s > 0. and self._stage == "listening"
        self._turns = TurnContinuity(session, dialogue) if session is not None else None
        self._current_motion = self._neutral_frame.copy()
        self._idle_base_motion = self._neutral_frame.copy()
        self._idle_elapsed_s = self._head_yaw_offset = self._head_pitch_offset = 0.
        self._listening_motion = None
        if not from_idle:
            self._respiration = Respiration()
            self.ocular.reset()
        for eye in (self.ocular.left, self.ocular.right):
            eye.pace_dialogue = dialogue is not None
        if dialogue is not None:
            self.ocular.prepare_speech(seed)
        self._sweat = 0.
        self.affect_engine = AffectiveNeuromuscularEngine()
        ctrl = getattr(self, "_attention_controller", None)
        if ctrl is not None:
            ctrl.reset_head_offsets()

    def start_utterance(
        self,
        utterance_id: str | None,
        plan: ActionPlan | Mapping[str, Any],
        *,
        sample_rate: int = 24000,
        pre_duration_s: float = 0.30,
        post_duration_s: float = 0.60,
        audio_playout: AudioPlayoutClock | None = None,
        listening_motion=None,
        performance_session: str | None = None,
        dialogue_profile: str | None = None,
        auto_reply: bool = False,
    ) -> str:
        if utterance_id is None:
            utt_id = f"utt_{uuid.uuid4().hex[:10]}"
        elif not isinstance(utterance_id, str):
            raise TypeError("utterance_id must be a str or None")
        elif not utterance_id.strip():
            utt_id = f"utt_{uuid.uuid4().hex[:10]}"
        else:
            utt_id = utterance_id[:128]
        with self._lock:
            tid = threading.get_ident()
            lid = self._thread_launch_id.get(tid)
            if lid is not None and self._launch_events.get(lid) is not None and self._launch_events[lid].is_set():
                return utt_id
            planned = _speaking_plan(plan)
            self._claim_stage(performance_session, dialogue_profile, planned.gaze_seed)
            self._recording = None
            self._active_utterance_stop_event = self._launch_events.get(lid) if lid is not None else None
            self._owner_launch_id = lid
            self._utterance_id = utt_id
            self._audio_playout = audio_playout
            self._live_reply = bool(auto_reply and audio_playout is not None)
            self._listening_motion = listening_motion
            self._pre_breath_volume = self._respiration.volume
            self._plan = planned
            if self._plan.affect is not None:
                self.ocular.prepare_speech(self._plan.gaze_seed)
            self._appraisal = appraisal_from_plan(self._plan)
            self._sample_rate = max(1, int(sample_rate))
            self._sample_index = 0
            self._last_speech_sample_index = 0

            # Generate 30 Hz pre-speech anticipation keyframes smoothly from current posture
            pre_frames = generate_pre_speech_frames(
                self._current_motion,
                self._plan,
                fps=30,
                duration_s=pre_duration_s,
                neutral_frame=self._current_motion,
            )
            self._pre_keyframes = [
                _Keyframe(
                    motion_219=pre_frames[i],
                    tongue4=np.zeros(4, dtype=np.float32),
                    bilabial=0.0,
                    sample_index=0,
                    sample_rate=self._sample_rate,
                    speech_time_s=i / 30.0,
                )
                for i in range(len(pre_frames))
            ]
            self._pre_elapsed_s = 0.0
            self._pre_duration_s = float(pre_duration_s)
            self._direct_wait_s = 0.
            self._body_entry_s = 0.0
            self._body_entry_base[:] = self._current_motion[_N_FACE:].reshape(_N_JOINTS, 4)
            self._turn_onset = None
            if self._plan.affect is not None and pre_duration_s > 0.:
                response = self._turns.dialogue if self._live_reply and self._turns else None
                self._turn_onset = TurnOnset(
                    self._current_motion, SpeakingExpression(self._plan.affect),
                    response=self._plan.affect if response else None, attack=response.attack if response else 1.)
            self._speech_keyframes.clear()
            self._speech_clock_s = 0.0
            self._speech_started_emit = False
            self._speech_frames_pushed = 0
            self._speech_time_cursor_s = 0.0
            self._last_speech_fps = 30.0
            self._speech_finished = False
            self._post_keyframes.clear()
            self._post_elapsed_s = 0.0
            self._post_duration_s = float(post_duration_s)
            self._last_speaking_frame = None
            self._head_yaw_offset = 0.0
            self._head_pitch_offset = 0.0
            self._stage = "pre_speech"
        return utt_id

    def dialogue_stance(self, utterance_id):
        with self._lock:
            if self._utterance_id == utterance_id and self._turns and self._turns.dialogue:
                return self._turns.dialogue.stance()
            return None

    def respiratory_state(self):
        from copy import copy
        with self._lock:
            return copy(self._respiration)

    def push_speech_chunk(
        self,
        utterance_id: str,
        track: np.ndarray,
        tongue4: np.ndarray,
        bilabial: np.ndarray | Sequence[float] | None,
        *,
        sample_start: int,
        pcm_samples: int,
        sample_rate: int,
        fps_in: float = 30.0,
        autonomic_4: np.ndarray | None = None,
        respiration: Sequence[Breath] | None = None,
        lip_forward: np.ndarray | None = None,
        tongue_lateral_aperture: np.ndarray | None = None,
        tongue_tip_height_mm: np.ndarray | None = None,
        body_at_half_rate: bool = False,
        affect_curve: np.ndarray | None = None,
        attention_curve: np.ndarray | None = None,
    ) -> None:
        n = len(track)
        if n == 0:
            return
        fps_eff = max(1.0, float(fps_in))
        conditions = _condition_rows(affect_curve, n)
        attention = _attention_rows(attention_curve, n)
        depth = _lip_forward_rows(lip_forward, n)
        lateral = _lateral_rows(tongue_lateral_aperture,n)
        heights = _tip_height_rows(tongue_tip_height_mm, n)
        with self._lock:
            if self._utterance_id != utterance_id:
                return
            if body_at_half_rate and self._speech_keyframes and self._speech_keyframes[-1].needs_body_midpoint:
                tail = self._speech_keyframes[-1]
                previous = tail.motion_219[_N_FACE:].reshape(_N_JOINTS, 4)
                following = track[0, _N_FACE:].reshape(_N_JOINTS, 4)
                previous[:] = _slerp_quats(previous, following, .5)
                if tail.affect is not None and conditions is not None:
                    tail.affect = (tail.affect + conditions[0])*.5
                if tail.attention is not None and attention is not None:
                    tail.attention = (tail.attention + attention[0])*.5
                tail.needs_body_midpoint = False
            self._sample_rate = max(1, int(sample_rate))
            self._last_speech_fps = fps_eff
            if self._turn_onset is not None:
                self._turn_onset.observe(track, fps_eff)
            for i in range(n):
                if abs(fps_eff - 30.0) < 1e-6 and abs(self._speech_time_cursor_s - self._speech_frames_pushed / 30.0) < 1e-6:
                    t_s = self._speech_frames_pushed / 30.0
                else:
                    t_s = self._speech_time_cursor_s
                s_idx = round(t_s * self._sample_rate)
                t4 = (
                    np.asarray(tongue4[i], dtype=np.float32)
                    if i < len(tongue4)
                    else np.zeros(4, dtype=np.float32)
                )
                s_bi = float(bilabial[i]) if bilabial is not None and i < len(bilabial) else 0.0
                ans_i = (
                    np.asarray(autonomic_4[i], dtype=np.float32).reshape(4).copy()
                    if autonomic_4 is not None and i < len(autonomic_4)
                    else None
                )
                affect = None if conditions is None else conditions[i].copy()
                if affect is not None and body_at_half_rate and i%2 and i+1<n:
                    affect = (affect + conditions[i+1])*.5
                reaction = None if attention is None else attention[i].copy()
                if reaction is not None and body_at_half_rate and i%2 and i+1<n:
                    reaction = (reaction + attention[i+1])*.5
                self._speech_keyframes.append(
                    _Keyframe(
                        affect=affect,
                        attention=reaction,
                        motion_219=np.asarray(track[i], dtype=np.float32).copy(),
                        tongue4=t4.copy(),
                        bilabial=float(np.clip(s_bi, 0.0, 1.0)),
                        sample_index=int(s_idx),
                        sample_rate=self._sample_rate,
                        speech_time_s=t_s,
                        autonomic_4=ans_i,
                        breath=respiration[i] if respiration is not None else None,
                        lip_forward=(float(depth[i, 0]), float(depth[i, 1])),
                        tongue_lateral_aperture=float(lateral[i]),
                        tongue_tip_height_mm=heights[i],
                        needs_body_midpoint=body_at_half_rate and i == n-1,
                    )
                )
                self._last_speaking_frame = np.asarray(track[i], dtype=np.float32).copy()
                self._last_speech_sample_index = int(s_idx)
                self._speech_frames_pushed += 1
                self._speech_time_cursor_s += 1.0 / fps_eff

    def finish_utterance(self, utterance_id: str, trailing_silence_s: float = 0.) -> None:
        with self._lock:
            if self._utterance_id != utterance_id:
                return
            self._speech_finished = True
            last_m = self._last_speaking_frame if self._last_speaking_frame is not None else self._current_motion
            last_breath = self._speech_keyframes[-1].breath if self._speech_keyframes else None
            self._post_breath_volume = last_breath.volume if last_breath else self._respiration.volume
            end_plan = self._plan
            if self._speech_keyframes and self._speech_keyframes[-1].affect is not None:
                end_plan = _condition(self._plan,self._speech_keyframes[-1].affect)
            post_frames = generate_post_speech_frames(
                last_m,
                neutral_frame=self._neutral_frame,
                plan=end_plan,
                fps=30,
                duration_s=self._post_duration_s,
                trailing_silence_s=trailing_silence_s,
            )
            post_frames = np.vstack((last_m, post_frames))
            last_depth = self._speech_keyframes[-1].lip_forward if self._speech_keyframes else (0., 0.)
            last_side = self._speech_keyframes[-1].tongue_lateral_aperture if self._speech_keyframes else 0.
            last_height = self._speech_keyframes[-1].tongue_tip_height_mm if self._speech_keyframes else None
            end_focus = self._speech_keyframes[-1].attention if self._speech_keyframes else None
            if end_focus is not None:
                end_focus = end_focus.copy()
                end_focus[-1] = 0.  # A rebound edge belongs to speech only.
            self._post_keyframes = [
                _Keyframe(
                    motion_219=post_frames[i],
                    attention=end_focus*math.exp(-i/3.) if end_focus is not None else None,
                    lip_forward=tuple(x * math.exp(-i / 2.5) for x in last_depth),
                    tongue_lateral_aperture=last_side*math.exp(-i / 2.5),
                    tongue_tip_height_mm=last_height*math.exp(-i / 2.5) if last_height is not None else None,
                    tongue4=np.zeros(4, dtype=np.float32),
                    bilabial=0.0,
                    sample_index=self._last_speech_sample_index,
                    sample_rate=self._sample_rate,
                    speech_time_s=i / 30.0,
                )
                for i in range(len(post_frames))
            ]
            self._post_elapsed_s = 0.0

    def disconnect_playout(self, clock: AudioPlayoutClock) -> None:
        with self._lock:
            if self._audio_playout is clock and not clock.finished:
                self.interrupt(self._utterance_id)

    def interrupt(self, utterance_id: str | None = None) -> None:
        with self._lock:
            if utterance_id is None:
                self._recording = None
                for ev in list(self._launch_events.values()):
                    ev.set()
                if self._perform_stop_event is not None:
                    self._perform_stop_event.set()
                self._active_utterance_stop_event = None
            else:
                if self._utterance_id != utterance_id:
                    return
                if self._active_utterance_stop_event is not None:
                    self._active_utterance_stop_event.set()
                    self._active_utterance_stop_event = None
            if self._stage != "listening":
                if self._turns is not None:
                    self._source_generation += 1
                    self._listening_motion = None
                    # Avoid carrying a stopped vowel into a new anticipation.
                    self._current_motion[ORAL_DYNAMIC_CHANNELS] = self._neutral_frame[ORAL_DYNAMIC_CHANNELS]
                self._idle_base_motion = self._current_motion.copy()
            self._stage = "listening"
            self._head_yaw_offset = 0.0
            self._head_pitch_offset = 0.0
            self._utterance_id = None
            self._audio_playout = None
            self._live_reply = False
            self._turn_onset = None
            self._pre_gaze_cursor = None
            self._owner_launch_id = None
            self._plan = None
            self._appraisal = _neutral_appraisal()
            self._sample_index = 0
            self._pre_keyframes.clear()
            self._speech_keyframes.clear()
            self._post_keyframes.clear()
            self._speech_finished = False

    def launch_perform(
        self,
        perform_fn: Callable[[dict[str, Any], threading.Event, Callable[[dict[str, Any]], None]], None],
        request: dict[str, Any],
    ) -> int:
        """Start a perform request from /api/bioframe, interrupting any previous active utterance."""
        with self._lock:
            self._recording = None
            for ev in list(self._launch_events.values()):
                ev.set()
            if self._active_utterance_stop_event is not None:
                self._active_utterance_stop_event.set()
                self._active_utterance_stop_event = None
            self._launch_seq += 1
            launch_id = self._launch_seq
            stop_ev = threading.Event()
            self._launch_events[launch_id] = stop_ev
            self._perform_stop_event = stop_ev

            def _noop_publish(_pkt: dict[str, Any]) -> None:
                return None

            def _run() -> None:
                tid = threading.get_ident()
                with self._lock:
                    self._thread_launch_id[tid] = launch_id
                try:
                    perform_fn(request, stop_ev, _noop_publish)
                finally:
                    with self._lock:
                        self._thread_launch_id.pop(tid, None)
                        self._launch_events.pop(launch_id, None)
                        if self._perform_stop_event is stop_ev:
                            self._perform_stop_event = None

            t = threading.Thread(
                target=_run,
                daemon=True,
            )
            self._perform_thread = t
            t.start()
            return launch_id

    def interrupt_launch(self, launch_id: int) -> None:
        """Interrupt an active utterance only if it still belongs to launch_id."""
        with self._lock:
            ev = self._launch_events.get(launch_id)
            if ev is not None:
                ev.set()
            if self._owner_launch_id == launch_id and self._stage != "listening":
                if self._utterance_id is not None:
                    self.interrupt(self._utterance_id)
                else:
                    if self._active_utterance_stop_event is not None:
                        self._active_utterance_stop_event.set()
                        self._active_utterance_stop_event = None
                    self._idle_base_motion = self._current_motion.copy()
                    self._stage = "listening"
                    self._head_yaw_offset = 0.0
                    self._head_pitch_offset = 0.0
                    self._utterance_id = None
                    self._owner_launch_id = None
                    self._plan = None
                    self._appraisal = _neutral_appraisal()
                    self._sample_index = 0
                    self._pre_keyframes.clear()
                    self._speech_keyframes.clear()
                    self._post_keyframes.clear()
                    self._speech_finished = False
                    ctrl = getattr(self, "_attention_controller", None)
                    if ctrl is not None:
                        ctrl.reset_head_offsets()
                        ctrl.on_stage_change("listening", plan=None)

    def step_frame(self, dt: float | None = None, *, timestamp_now: float | None = None) -> BioFrame:
        """Advance physiological state machine by dt (default 1/fps) and emit next BioFrame v1."""
        return self._step_frame_impl(dt, timestamp_now=timestamp_now, apply_attention=True)

    def _step_frame_impl(
        self,
        dt: float | None = None,
        *,
        timestamp_now: float | None = None,
        apply_attention: bool = True,
    ) -> BioFrame:
        with self._lock:
            raw_dt = _require_finite_number("dt", dt) if dt is not None else (1.0 / float(self.fps))
            if raw_dt < 0.0:
                raise ValueError(f"dt must be >= 0, got {raw_dt!r}")
            now_mono = (
                _require_finite_number("timestamp_now", timestamp_now)
                if timestamp_now is not None
                else time.perf_counter()
            )
            timeline_dt = float(np.clip(raw_dt, 1e-4, 1.0))
            step_dt = float(np.clip(raw_dt, 1e-4, 0.25))
            ode_dt = min(step_dt, 0.08)

            if apply_attention and self._attention_expires_at is not None and now_mono >= self._attention_expires_at:
                self._attention_world = list(DEFAULT_GAZE_TARGET_WORLD_M)
                self._attention_expires_at = None
                self._attention_label = "camera"
                self._external_target = False

            # 1. Step L0/ANS ODEs
            emit_stage = self._stage
            reaction = None
            emit_utterance_id = self._utterance_id
            ans_out = self.affect_engine.step(ode_dt, self._appraisal)
            ans = ans_out["autonomic"]
            if self._plan is not None and emit_stage in ("pre_speech", "speaking", "post_speech"):
                arousal = float(self._plan.arousal)
                valence = float(self._plan.valence)
                restraint = float(self._plan.restraint)
                cues = self._plan.discourse_cues
            else:
                arousal = 0.20
                valence = 0.10
                restraint = 0.15
                cues = {}

            breath_hz = float(ans.breathing_hz)
            breath = None
            target_sweat = float(
                np.clip(0.65 * max(0.0, ans.sympathetic - 0.35) + 0.25 * max(0.0, arousal - 0.55), 0.0, 1.0)
            )
            tau_sweat = 4.5 if target_sweat > self._sweat else 8.0
            self._sweat += (target_sweat - self._sweat) * (1.0 - math.exp(-step_dt / tau_sweat))

            # 2. Advance 4-stage timeline & interpolate 30/60 Hz keyframes -> 60 Hz frame
            tongue4 = np.zeros(4, dtype=np.float32)
            bilabial = 0.0
            lip_forward = (0., 0.)
            lateral = 0.
            height = None
            active_ans4: np.ndarray | None = None
            post_dt: float | None = None
            audio_clock = self._audio_playout
            cursor = audio_clock.position(now_mono) if audio_clock is not None else None
            self._pre_gaze_cursor = None

            started_in_pre = emit_stage == "pre_speech"
            if started_in_pre:
                self._pre_elapsed_s += timeline_dt
                to_onset = self._pre_duration_s - self._pre_elapsed_s
                if audio_clock is not None:
                    to_onset = -cursor if cursor is not None else float("inf")
                elif (self._owner_launch_id is not None and self._speech_keyframes
                      and not self._speech_finished and self._speech_time_cursor_s < .20 - 1e-6):
                    # A direct /api/bioframe perform command has no playback
                    # clock. Its first chunk can contain only 50 ms of usable
                    # motion. Some publishers block after the first packet
                    # until playback starts, so bound the wait for more data.
                    if to_onset <= 0.:
                        self._direct_wait_s += timeline_dt
                    to_onset = max(to_onset, .20 - self._direct_wait_s)
                if self._pre_keyframes:
                    progress = self._pre_elapsed_s
                    if self._turn_onset is not None and audio_clock is not None:
                        progress = max(0., self._pre_duration_s - to_onset)
                    pos = progress * 30.
                    idx0 = min(len(self._pre_keyframes) - 1, math.floor(pos))
                    idx1 = min(len(self._pre_keyframes) - 1, idx0 + 1)
                    alpha = pos - idx0
                    motion, tongue4, bilabial, lip_forward, _, lateral, height = _interpolate_keyframes(
                        self._pre_keyframes[idx0], self._pre_keyframes[idx1], alpha
                    )
                else:
                    motion = self._current_motion.copy()
                if not self._speech_keyframes and self._turn_onset is not None:
                    self._turn_onset.prepare(motion, to_onset, self._pre_duration_s, timeline_dt)
                if self._speech_keyframes:
                    first = self._speech_keyframes[0]
                    if self._pre_duration_s > 0.:
                        # Prepare the actual entry posture only after the audio clock arms.
                        # If the first key arrives late, use the remaining blend during speech.
                        wanted = max(0., min(self._pre_duration_s, self._pre_duration_s - to_onset))
                        self._body_entry_s = max(self._body_entry_s, min(wanted, self._body_entry_s + timeline_dt))
                        base = motion[_N_FACE:].reshape(_N_JOINTS, 4)
                        self._body_entry_base[:] = base
                        base[:] = _slerp_quats(base, first.motion_219[_N_FACE:].reshape(_N_JOINTS, 4),
                                               ease(self._body_entry_s / self._pre_duration_s))
                    if self._turn_onset is not None:
                        self._turn_onset.prepare(motion, to_onset, self._pre_duration_s, timeline_dt)
                        if 0. < to_onset <= self._pre_duration_s:
                            self._pre_gaze_cursor = -to_onset
                        # Follow this utterance's actual first oral posture. In
                        # particular /b,p,m/ can already be sealed at PCM zero.
                        u = ease(1. - to_onset / .14)
                        prev = self._current_motion[ORAL_DYNAMIC_CHANNELS]
                        desired = motion[ORAL_DYNAMIC_CHANNELS] + u * (
                            first.motion_219[ORAL_DYNAMIC_CHANNELS] - motion[ORAL_DYNAMIC_CHANNELS])
                        limit = 9.0 * timeline_dt
                        motion[ORAL_DYNAMIC_CHANNELS] = prev + np.clip(desired-prev, -limit, limit)
                        bilabial = u * first.bilabial
                        lip_forward = tuple(u * x for x in first.lip_forward)
                        lateral = u*first.tongue_lateral_aperture
                        height = u*first.tongue_tip_height_mm if first.tongue_tip_height_mm is not None else None
                    elif first.bilabial < .35:
                        # Use the actual first sound on the existing clock. A late audio
                        # packet can only move the lips by one display step before onset.
                        u = float(np.clip(1. - to_onset / .14, 0., 1.))
                        desired = motion[_LIP_ROUND] + u*u*(3.-2.*u) * np.maximum(
                            0., first.motion_219[_LIP_ROUND] - motion[_LIP_ROUND])
                        prev = self._current_motion[_LIP_ROUND]
                        motion[_LIP_ROUND] = prev + np.clip(desired - prev, -5.*timeline_dt, 5.*timeline_dt)
                        lip_forward = tuple(u * x for x in first.lip_forward)
                        lateral = u*first.tongue_lateral_aperture
                        height = u*first.tongue_tip_height_mm if first.tongue_tip_height_mm is not None else None
                self._sample_index = 0
                emit_sample_index = 0
                audio_time_s = 0.0
                if to_onset <= 0.:
                    if self._speech_keyframes:
                        self._stage = "speaking"
                        self._speech_clock_s = max(0., cursor or 0.)
                        self._speech_started_emit = False
                        if audio_clock is not None:
                            emit_stage = "speaking"
                    elif self._speech_finished:
                        self._stage = "post_speech"
                        self._post_elapsed_s = 0.0
            if emit_stage == "speaking":
                if self._speech_keyframes:
                    if cursor is not None:
                        self._speech_clock_s = max(self._speech_clock_s, cursor)
                    elif self._speech_started_emit:
                        if len(self._speech_keyframes) >= 2 or self._speech_finished:
                            self._speech_clock_s += timeline_dt
                    else:
                        self._speech_started_emit = True
                    while len(self._speech_keyframes) >= 2 and self._speech_clock_s >= self._speech_keyframes[1].speech_time_s:
                        self._speech_keyframes.popleft()
                    k0 = self._speech_keyframes[0]
                    if k0.affect is not None and self._plan is not None:
                        values = k0.affect
                        if len(self._speech_keyframes) >= 2 and self._speech_keyframes[1].affect is not None:
                            nxt = self._speech_keyframes[1]
                            fraction = _clamp((self._speech_clock_s-k0.speech_time_s) /
                                              max(1.e-6,nxt.speech_time_s-k0.speech_time_s), 0., 1.)
                            values = values + fraction*(nxt.affect-values)
                        # Commit only the audible state. Never leak a queued future emotion.
                        self._plan = _condition(self._plan,values)
                        arousal,valence,restraint = self._plan.arousal,self._plan.valence,self._plan.restraint
                        self._appraisal = appraisal_from_plan(self._plan)
                    breath = k0.breath
                    reaction = k0.attention
                    if len(self._speech_keyframes) >= 2:
                        k1 = self._speech_keyframes[1]
                        span = max(1e-6, k1.speech_time_s - k0.speech_time_s)
                        alpha = _clamp((self._speech_clock_s - k0.speech_time_s) / span, 0.0, 1.0)
                        motion, tongue4, bilabial, lip_forward, sample_idx, lateral, height = _interpolate_keyframes(k0, k1, alpha)
                        if reaction is not None and k1.attention is not None:
                            reaction = reaction + alpha*(k1.attention-reaction)
                        if breath is not None and k1.breath is not None:
                            breath = breath.between(k1.breath, alpha)
                        if k0.autonomic_4 is not None and k1.autonomic_4 is not None:
                            active_ans4 = (1.0 - alpha) * k0.autonomic_4 + alpha * k1.autonomic_4
                        elif k0.autonomic_4 is not None:
                            active_ans4 = k0.autonomic_4
                        self._sample_index = sample_idx
                        emit_sample_index = sample_idx
                        audio_time_s = emit_sample_index / float(self._sample_rate)
                    elif self._speech_finished:
                        end_time_s = k0.speech_time_s + (1.0 / self._last_speech_fps)
                        if self._speech_clock_s >= end_time_s - 1e-6 or (audio_clock is not None and audio_clock.finished):
                            end_sample_idx = max(
                                k0.sample_index,
                                round(end_time_s * self._sample_rate),
                            )
                            self._last_speech_sample_index = max(self._last_speech_sample_index, end_sample_idx)
                            self._stage = "post_speech"
                            emit_stage = "post_speech"
                            self._post_elapsed_s = 0.0
                            post_dt = min(max(0.0, self._speech_clock_s - end_time_s), 0.12)
                        else:
                            motion = k0.motion_219.copy()
                            tongue4 = k0.tongue4.copy()
                            bilabial = k0.bilabial
                            lip_forward = k0.lip_forward
                            lateral = k0.tongue_lateral_aperture
                            height = k0.tongue_tip_height_mm
                            active_ans4 = k0.autonomic_4
                            sample_idx = max(
                                k0.sample_index,
                                round(self._speech_clock_s * self._sample_rate),
                            )
                            self._last_speech_sample_index = max(self._last_speech_sample_index, sample_idx)
                            self._sample_index = sample_idx
                            emit_sample_index = sample_idx
                            audio_time_s = emit_sample_index / float(self._sample_rate)
                    else:
                        motion = k0.motion_219.copy()
                        tongue4 = k0.tongue4.copy()
                        bilabial = k0.bilabial
                        lip_forward = k0.lip_forward
                        lateral = k0.tongue_lateral_aperture
                        height = k0.tongue_tip_height_mm
                        active_ans4 = k0.autonomic_4
                        sample_idx = k0.sample_index
                        self._sample_index = sample_idx
                        emit_sample_index = sample_idx
                        audio_time_s = emit_sample_index / float(self._sample_rate)
                else:
                    if self._speech_finished:
                        self._stage = "post_speech"
                        emit_stage = "post_speech"
                        self._post_elapsed_s = 0.0
                        post_dt = min(timeline_dt, 0.12)
                    else:
                        motion = self._current_motion.copy()
                        emit_sample_index = self._sample_index
                        audio_time_s = emit_sample_index / float(self._sample_rate)

            if emit_stage == "post_speech":
                post_step_dt = post_dt if post_dt is not None else step_dt
                self._post_elapsed_s += post_step_dt
                if self._post_keyframes:
                    pos = self._post_elapsed_s * 30.0
                    idx0 = min(len(self._post_keyframes) - 1, math.floor(pos))
                    idx1 = min(len(self._post_keyframes) - 1, idx0 + 1)
                    alpha = pos - idx0
                    motion, tongue4, bilabial, lip_forward, _, lateral, height = _interpolate_keyframes(
                        self._post_keyframes[idx0], self._post_keyframes[idx1], alpha
                    )
                    focus0 = self._post_keyframes[idx0].attention
                    if focus0 is not None:
                        reaction = focus0 + alpha*(self._post_keyframes[idx1].attention-focus0)
                else:
                    motion = self._neutral_frame.copy()
                self._sample_index = self._last_speech_sample_index
                emit_sample_index = self._last_speech_sample_index
                audio_time_s = emit_sample_index / float(self._sample_rate)
                if self._post_elapsed_s >= self._post_duration_s:
                    self._stage = "listening"
                    self._turn_onset = None
                    self._audio_playout = None
                    self._idle_base_motion = motion.copy()
                    if apply_attention:
                        self._head_yaw_offset = 0.0
                        self._head_pitch_offset = 0.0
                    self._utterance_id = None
                    self._plan = None
                    self._appraisal = _neutral_appraisal()
                    self._sample_index = 0
                    self._active_utterance_stop_event = None
                    self._owner_launch_id = None
            elif emit_stage == "listening":
                # listening idle posture: blend clean base toward neutral, then apply breathing & head turn non-recursively
                self._idle_elapsed_s += step_dt
                blend = 1.0 - math.exp(-step_dt / 0.25)
                face_idle = (1.0 - blend) * self._idle_base_motion[:_N_FACE] + blend * self._neutral_frame[:_N_FACE]
                q_cur = self._idle_base_motion[_N_FACE:].reshape(_N_JOINTS, 4)
                q_neu = self._neutral_frame[_N_FACE:].reshape(_N_JOINTS, 4)
                q_base = _slerp_quats(q_cur, q_neu, blend)
                self._idle_base_motion = np.concatenate([np.clip(face_idle, 0.0, 1.0), q_base.reshape(-1)]).astype(
                    np.float32
                )

                q_idle = q_base.copy()

                breath = self._respiration.step(step_dt, 0, float(face_idle[_JAW_OPEN_IDX]), breath_hz)
                for name, offset in thoracic_offsets(breath.volume).items():
                    jidx = _JOINT_INDEX[name]
                    q_idle[jidx] = _compose_joint_rotvec(q_idle[jidx], offset[0])

                if apply_attention:
                    # Smooth partial head turn toward spatial attention target
                    dx = self._attention_world[0] - DEFAULT_HEAD_WORLD_M[0]
                    dy = self._attention_world[1] - DEFAULT_HEAD_WORLD_M[1]
                    dz = max(0.15, self._attention_world[2] - DEFAULT_HEAD_WORLD_M[2])
                    tgt_yaw = float(np.clip(0.35 * math.atan2(dx, dz), -25.0 * math.pi / 180.0, 25.0 * math.pi / 180.0))
                    tgt_pitch = float(np.clip(-0.35 * math.atan2(dy, math.hypot(dx, dz)), -15.0 * math.pi / 180.0, 15.0 * math.pi / 180.0))
                    head_blend = 1.0 - math.exp(-step_dt / 0.22)
                    self._head_yaw_offset += (tgt_yaw - self._head_yaw_offset) * head_blend
                    self._head_pitch_offset += (tgt_pitch - self._head_pitch_offset) * head_blend
                    if abs(self._head_yaw_offset) > 1e-5 or abs(self._head_pitch_offset) > 1e-5:
                        q_idle[0] = _compose_joint_rotvec(q_idle[0], [self._head_pitch_offset, self._head_yaw_offset, 0.0])

                motion = np.concatenate([np.clip(face_idle, 0.0, 1.0), q_idle.reshape(-1)]).astype(np.float32)
                # Keep the neutral relaxation path clean. Advance only on actual listening frames.
                if self._listening_motion is not None and not (self._turns and self._turns.dialogue):
                    self._listening_motion.apply(motion, step_dt)
                self._sample_index = 0
                emit_sample_index = 0
                audio_time_s = self._idle_elapsed_s

            if emit_stage == "speaking" and self._body_entry_s < self._pre_duration_s:
                if not started_in_pre:
                    self._body_entry_s = min(self._pre_duration_s, self._body_entry_s + timeline_dt)
                body = motion[_N_FACE:].reshape(_N_JOINTS, 4)
                body[:] = _slerp_quats(self._body_entry_base, body, ease(self._body_entry_s / self._pre_duration_s))

            if emit_stage == "speaking" and self._turn_onset is not None:
                self._turn_onset.handoff(motion, self._speech_clock_s, bilabial)
                if self._speech_clock_s >= .24:
                    self._turn_onset = None

            if breath is None:
                breath = self._respiration.step(step_dt, float(emit_stage == "speaking"),
                                                float(motion[_JAW_OPEN_IDX]), breath_hz)
            elif emit_stage == "speaking":
                self._respiration.adopt(breath, step_dt)
            self._breath_phase = breath.phase
            self._gaze_speech_active = breath.speech_active if emit_stage == "speaking" else None
            # The spatial-attention wrapper owns the ocular step on a live stage.
            self._expression_reaction = (reaction if self._listening_motion is not None
                                         and emit_stage in ("speaking", "post_speech") else None)

            if emit_stage in ("pre_speech", "post_speech"):
                baseline = self._pre_breath_volume if emit_stage == "pre_speech" else self._post_breath_volume
                qs = motion[_N_FACE:].reshape(_N_JOINTS, 4)
                for name, offset in thoracic_offsets(breath.volume, baseline).items():
                    jidx = _JOINT_INDEX[name]
                    qs[jidx] = _compose_joint_rotvec(qs[jidx], offset[0])

            self._current_motion = motion
            l2_face = np.clip(motion[:_N_FACE], 0.0, 1.0).tolist()
            quats = motion[_N_FACE:].reshape(_N_JOINTS, 4)
            l1_body = dict(zip(JOINT_NAMES, quats.tolist()))
            if self._turns and self._turns.dialogue:
                lead = to_onset if emit_stage == "pre_speech" else None
                l1_body = self._turns.dialogue.prepare_body(
                    l1_body, step_dt, emit_stage, lead=lead, live_reply=self._live_reply)

            # 3. Step 240 Hz binocular ocular physiology (coupled to V10 60Hz ANS co-leakage when active)
            self._frame_autonomic = tuple(map(float, active_ans4)) if active_ans4 is not None else (0., 0., 0., 0.)
            micro_gate_val, pup_delta, blk_inh, blk_reb = self._frame_autonomic
            if apply_attention:
                oc_state = self.ocular.step_stage(
                    step_dt,
                    stage=emit_stage,
                    target_world_m=self._attention_world,
                    head_quat_xyzw=l1_body["Head"],
                    arousal=arousal,
                    restraint=restraint,
                    discourse_cues=cues,
                    affect=self._plan.get("affect") if self._plan else None,
                    speech_time_s=self._pre_gaze_cursor if emit_stage == "pre_speech" else audio_time_s,
                    speech_active=self._gaze_speech_active,
                    reaction=reaction if emit_stage in ("speaking","post_speech") else None,
                    speech_blink_scale=self._plan.get("speech_blink_scale", 1.) if self._plan else 1.,
                    gaze_seed=self._plan.get("gaze_seed", 23) if self._plan else 23,
                    jaw_open=float(l2_face[_JAW_OPEN_IDX]),
                    pupil_delta_mm=pup_delta,
                    blink_inhibit=blk_inh,
                    blink_rebound=blk_reb,
                )
                tear_wetness = float(
                    np.clip(0.55 * ans.tear_secretion + 0.45 * oc_state["meniscus_wetness"] + 0.08 * micro_gate_val, 0.0, 1.0)
                )
            else:
                oc_state = {
                    "gaze_target_mm": [0.0, 0.0, 920.0],
                    "gaze_target_world": list(self._attention_world),
                    "left_eye_dir": [0.0, 0.0, 1.0],
                    "right_eye_dir": [0.0, 0.0, 1.0],
                    "pupil_mm": 3.5,
                    "upper_lid_l": 0.0,
                    "upper_lid_r": 0.0,
                    "lower_lid_l": 0.0,
                    "lower_lid_r": 0.0,
                    "blink_pulse": 0.0,
                    "tear_film": 0.82,
                    "meniscus_wetness": 0.5,
                }
                tear_wetness = float(np.clip(ans.tear_secretion, 0.0, 1.0))

            frame = BioFrame(
                version=BIOFRAME_VERSION,
                seq=self._seq,
                timestamp_ms=(now_mono - self._stream_start_mono) * 1000.0,
                clock=BioFrameClock(
                    sample_index=emit_sample_index,
                    sample_rate=self._sample_rate,
                    audio_time_s=float(audio_time_s),
                    stage=emit_stage,
                    utterance_id=emit_utterance_id,
                ),
                l0_affect=BioFrameAffect(
                    arousal=float(np.clip(arousal, 0.0, 1.0)),
                    valence=float(np.clip(valence, -1.0, 1.0)),
                    restraint=float(np.clip(restraint, 0.0, 1.0)),
                    breath_phase=self._breath_phase,
                    breath_hz=breath.hz,
                    breath_volume=breath.volume,
                    nasal_inhale=breath.nasal,
                    vasodilation=float(np.clip(ans.vasodilation, -1.0, 1.0)),
                    sweat=float(np.clip(self._sweat, 0.0, 1.0)),
                    tear_wetness=tear_wetness,
                ),
                l1_body=l1_body,
                l2_face=l2_face,
                l3_organs=BioFrameOrgans(
                    gaze_target_mm=oc_state["gaze_target_mm"],
                    gaze_target_world=oc_state["gaze_target_world"],
                    left_eye_dir=oc_state["left_eye_dir"],
                    right_eye_dir=oc_state["right_eye_dir"],
                    pupil_mm=oc_state["pupil_mm"],
                    upper_lid_l=oc_state["upper_lid_l"],
                    upper_lid_r=oc_state["upper_lid_r"],
                    lower_lid_l=oc_state["lower_lid_l"],
                    lower_lid_r=oc_state["lower_lid_r"],
                    blink_pulse=oc_state["blink_pulse"],
                    tear_film=oc_state["tear_film"],
                    tongue=BioFrameTongue(**tongue_dict_from_array(tongue4)),
                    bilabial_seal=float(np.clip(bilabial, 0.0, 1.0)),
                    upper_lip_forward=float(lip_forward[0]),
                    lower_lip_forward=float(lip_forward[1]),
                    tongue_lateral_aperture=float(lateral),
                    tongue_tip_height_mm=height,
                ),
            )
            self._seq += 1
            return frame

    def publish_frame(self, frame: BioFrame) -> bytes:
        payload_bytes = frame.to_json_bytes(max_bytes=UDP_MAX_BYTES)
        sock = self._ensure_udp_socket()
        if sock is not None:
            try:
                sock.sendto(payload_bytes, (self.udp_host, self.udp_port))
            except OSError:
                pass
        if self._clients:
            text = payload_bytes.decode("utf-8")
            with self._lock:
                base_fps = float(max(1, self.fps))
                deliver_to: list[asyncio.Queue[str]] = []
                for q in list(self._clients):
                    pacing = self._client_pacing.get(q)
                    if pacing is not None:
                        ratio = min(1.0, pacing[0] / base_fps)
                        pacing[1] += ratio
                        if pacing[1] + 1e-9 < 1.0:
                            continue
                        pacing[1] = max(0.0, pacing[1] - 1.0)
                    deliver_to.append(q)
            for q in deliver_to:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(text)
                except asyncio.QueueFull:
                    pass
        return payload_bytes

    def register_client(self, maxsize: int = 16, target_fps: int | None = None) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._clients.add(q)
            if target_fps is not None:
                clamped = int(np.clip(int(target_fps), 30, 60))
                ratio = min(1.0, float(clamped) / float(max(1, self.fps)))
                self._client_pacing[q] = [float(clamped), 1.0 - ratio]
        return q

    def unregister_client(self, q: asyncio.Queue[str]) -> None:
        with self._lock:
            self._clients.discard(q)
            self._client_pacing.pop(q, None)

    def _take_input(self, performance_session, dialogue_profile=None, seed=23):
        self.interrupt()
        self._claim_stage(performance_session, dialogue_profile, seed)
        if self._turns is not None:
            # During an input outage never revive the last vowel or a queued pose.
            # Continuity is applied once, after the spatial attention wrapper.
            self._idle_base_motion = self._neutral_frame.copy()
            self._current_motion = self._neutral_frame.copy()
            self._listening_motion = None

    def start_recording(self, token, frames, *, performance_session=None, dialogue_profile=None):
        if not frames:
            raise ValueError("Recording has no frames")
        with self._lock:
            self._take_input(performance_session, dialogue_profile)
            self._recording = (token, frames, time.perf_counter())

    def stop_recording(self, token):
        with self._lock:
            if self._recording is not None and self._recording[0] == token:
                self._recording = None

    def open_listener(self, token, *, performance_session=None, dialogue_profile=None, seed=23):
        with self._lock:
            self._take_input(performance_session, dialogue_profile, seed)
            self._recording = (token, LiveFrameBuffer(), time.perf_counter())

    def awaiting_playout(self, token, utterance_id):
        """The browser may still be preparing the request or buffering its first word."""
        with self._lock:
            if self._recording is not None:
                return self._recording[0] == token and self._utterance_id is None
            clock = self._audio_playout
            return (self._utterance_id == utterance_id and clock is not None
                    and not clock.started and not clock.finished)

    def resume_listener(self, token, utterance_id, *, performance_session, dialogue_profile, seed):
        """A late playout acknowledgement must never interrupt a different performance."""
        with self._lock:
            if (self._turns is None or self._turns.session != performance_session
                    or self._utterance_id not in (None, utterance_id)
                    or (self._recording is not None and self._recording[0] != token)):
                return False
            self.open_listener(token, performance_session=performance_session,
                               dialogue_profile=dialogue_profile, seed=seed)
            return True

    def append_listener(self, token, frames):
        with self._lock:
            if self._recording is None or self._recording[0] != token:
                return False
            buffer = self._recording[1]
            if not isinstance(buffer, LiveFrameBuffer):
                return False
            buffer.append(frames, time.perf_counter())
            return True

    def playback_frame(self, now):
        with self._lock:
            if self._recording is None:
                return None
            token, frames, epoch = self._recording
            if isinstance(frames, LiveFrameBuffer):
                source = frames.at(now,self.fps)
                if source is None:
                    return None
            else:
                index = max(0, int((now-epoch)*60))
                if index >= len(frames):
                    self._recording = None
                    return None
                source = frames[index]
            frame = replace(source, seq=self._seq, timestamp_ms=(now-self._stream_start_mono)*1000,
                            clock=replace(source.clock, utterance_id=token))
            self._seq += 1
            return frame

    def _listener_organs(self, frame, dt, now):
        # The microphone mixer can run ahead of the published frame. Keep one
        # blink and respiratory clock through live listening, waiting and speech.
        a = frame.l0_affect
        breath = self._respiration.step(dt, 0., 0., a.breath_hz)
        body = frame.l1_body.copy()
        baseline = a.breath_volume if a.breath_volume is not None else .5
        for name, offset in thoracic_offsets(breath.volume, baseline).items():
            body[name] = _compose_joint_rotvec(np.asarray(body[name]), offset[0]).tolist()
        # Live microphone frames bypass wrapped_step_frame. Respect direct
        # controller commands as well as broadcaster.set_attention(), including
        # their expiry. Labels are caller-supplied and confer no priority.
        ctrl = getattr(self, "_attention_controller", None)
        target, head = self._attention_world, DEFAULT_HEAD_WORLD_M
        dialogue = self._turns.dialogue
        manual = self._external_target
        if dialogue and dialogue.contextual:
            if ctrl is not None:
                state = ctrl.get_state(now)
                target, head = state["target_world"], state["head_pos_world"]
                manual = state["mode"] not in ("interlocutor", "preempted")
                if not manual:
                    target = ctrl.portrait_partner()
            elif self._attention_expires_at is not None and now >= self._attention_expires_at:
                self._attention_world = target = list(DEFAULT_GAZE_TARGET_WORLD_M)
                self._attention_expires_at = None
                self._attention_label = "camera"
                self._external_target = manual = False
        if dialogue:
            point = frame.listener_focus_mm if dialogue.contextual and not manual else None
            observation = frame.listener_observation if dialogue.contextual and not manual else None
            body = dialogue.prepare_body(body, dt, "listening", focus=point, observation=observation)
            if point is not None:
                target = partner_feature_world(target, head, point)
        eye_head = body["Head"]
        if dialogue and dialogue.contextual and manual and ctrl is not None:
            pose = ctrl.step(dt, stage="listening", head_base_quat_xyzw=eye_head,
                             spine2_base_quat_xyzw=body["Spine2"], now=now)
            body["Head"], body["Spine2"] = pose["head_quat_xyzw"], pose["spine2_quat_xyzw"]
            target, eye_head = pose["target_world"], pose["head_world_quat_xyzw"]
        eye = self.ocular.step_stage(dt, stage="listening", arousal=a.arousal, restraint=a.restraint,
                                     head_pos_world_m=head, head_quat_xyzw=eye_head, target_world_m=target)
        organs = replace(frame.l3_organs, **{k: v for k, v in eye.items()
                         if hasattr(frame.l3_organs, k)})
        affect = replace(a, breath_phase=breath.phase, breath_volume=breath.volume,
                         nasal_inhale=breath.nasal, tear_wetness=eye["meniscus_wetness"])
        return replace(frame, l1_body=body, l0_affect=affect, l3_organs=organs,
                       listener_focus_mm=None if manual else frame.listener_focus_mm)

    def emit_tick(self, dt, now):
        """Select and publish under one ownership lock. Queue arrival never moves the tail."""
        with self._lock:
            frame = self.playback_frame(now)
            playback = frame is not None
            if not playback:
                frame = self.step_frame(dt, timestamp_now=now)
            turns = self._turns
            if turns is not None:
                live = playback and isinstance(self._recording[1], LiveFrameBuffer)
                if live:
                    frame = self._listener_organs(frame, min(.25, max(.0001, dt)), now)
                observed = frame
                frame = turns.compose(frame, (self._source_generation, playback))
                articulation = None
                # Recorded packets already contain their own eye and body solution.
                if turns.dialogue is not None and (live or not playback):
                    if frame.clock.stage == "listening":
                        articulation = frame
                    frame = turns.dialogue.compose(frame)
            self.publish_frame(frame)
            if turns is not None:
                turns.commit(frame, observed=observed, articulation=articulation)
                if turns.dialogue is not None:
                    turns.dialogue.commit(frame, observed, live=live, recorded=playback and not live)
            return frame

    async def _run_loop(self) -> None:
        timer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bioframe-clock") if _COARSE_CLOCK else None
        try:
            await self._tick_loop(timer)
        finally:
            if timer is not None:
                timer.shutdown(wait=False, cancel_futures=True)

    async def _tick_loop(self, timer) -> None:
        loop = asyncio.get_running_loop()
        prev_t = time.perf_counter()
        next_t = prev_t
        while self._running:
            period = 1.0 / float(self.fps)
            now_t = time.perf_counter()
            actual_dt = max(1e-4, now_t - prev_t) if self._seq > 0 else period
            prev_t = now_t
            try:
                self.emit_tick(actual_dt, now_t)
            except asyncio.CancelledError:
                raise
            except Exception:
                with self._lock:
                    self._frame_error_count += 1
                    err_count = self._frame_error_count
                _LOGGER.exception("BioFrame tick/publish failed (count=%d)", err_count)
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0.0 and timer is not None:
                await loop.run_in_executor(timer, _wait_for_display, next_t)
            elif delay > 0.0:
                await asyncio.sleep(delay)
            else:
                if delay < -0.25:
                    next_t = time.perf_counter()
                await asyncio.sleep(0.0)

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        if self._running:
            return
        self._loop = loop or asyncio.get_running_loop()
        self._running = True
        self._stream_start_mono = time.perf_counter()
        self._task = self._loop.create_task(self._run_loop())

    async def stop(self) -> None:
        self._running = False
        with self._lock:
            for ev in list(self._launch_events.values()):
                ev.set()
            if self._perform_stop_event is not None:
                self._perform_stop_event.set()
            self._active_utterance_stop_event = None
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except OSError:
                pass
            self._udp_sock = None


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else min(x, hi)


def _require_finite_number(name: str, val: Any) -> float:
    try:
        is_bad_type = isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number))
        fval = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if is_bad_type or not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite number")
    return fval
