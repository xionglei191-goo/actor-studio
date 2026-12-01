"""Phase 1: Affective Psychophysiology & Dual-Pathway Autonomic/Somatic Neuromuscular Engine.

Implements the first-principles psychological -> biological causal chain:
  1. Scherer CPM 5D Cognitive Appraisal:
     [novelty, goal_congruence, coping_control, social_restraint, intimacy]
     + subtext_conflict = max(0, social_restraint * |valence|)
  2. Autonomic Nervous System (ANS) ODE (30-60 Hz):
     - Sympathetic S(t) (fast rise ~0.35s, slow decay ~3.8s)
     - Parasympathetic P(t)
     - Facial Arteriolar Vasodilation h_vaso(t) (tau ~ 2.6s -> blush vs pallor)
     - Autonomic pupil drive, respiration Hz, blink rate Hz, tear secretion
  3. Somatic Neuromuscular 43-Muscle Motor Unit ODE (60 Hz):
     - Separates voluntary social display u_voluntary from involuntary limbic leakage u_limbic
       (e.g., polite non-Duchenne smile vs concealed hurt: zygomaticus/risorius vs DAO/corrugator!)
     - Projects emotional/limbic muscle targets into the null-space of active Mandarin phoneme
       articulatory muscles (lip/jaw speech stiffness), preventing speech-emotion interference.
     - Integrates per-muscle asymmetric calcium activation/relaxation ODEs (tau_act, tau_rel)
       plus physiological micro-tremor under high antagonistic co-contraction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from physics.muscle_atlas import MUSCLE_COUNT, MUSCLE_INDEX, MUSCLE_NAMES, MUSCLES

if TYPE_CHECKING:
    from runtime.action_director import ActionDirector, ActionPlan


@dataclass
class AppraisalState:
    novelty: float           # [-1, 1]: expected vs sudden surprise
    goal_congruence: float   # [-1, 1]: thwarting/hurt vs warm fulfillment
    coping_control: float    # [-1, 1]: helpless/overwhelmed vs confident agency
    social_restraint: float  # [ 0, 1]: spontaneous openness vs social masking/suppression
    intimacy: float          # [ 0, 1]: distant formal vs close personal warmth
    subtext_conflict: float  # [ 0, 1]: voluntary display vs involuntary affect tension
    archetype: str = "calm_routine"
    objective: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AutonomicState:
    sympathetic: float       # [0, 1] S(t)
    parasympathetic: float   # [0, 1] P(t)
    vasodilation: float      # [-1, 1] <0 pallor/vasoconstriction, >0 cheek/ear blush
    pupil_drive_mm: float    # delta pupil diameter from sympathetic arousal (mm)
    breathing_hz: float      # respiratory rate (Hz)
    blink_rate_hz: float     # spontaneous blink frequency (Hz)
    tear_secretion: float    # [0, 1] lacrimal gland wet meniscus boost

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pair(base: str) -> tuple[int, int]:
    return MUSCLE_INDEX[f"{base}_L"], MUSCLE_INDEX[f"{base}_R"]


def _set_pair(vec: np.ndarray, base: str, val: float, asym: float = 0.0):
    i_l, i_r = _pair(base)
    vec[i_l] = max(vec[i_l], float(np.clip(val * (1.0 + asym), 0.0, 1.0)))
    vec[i_r] = max(vec[i_r], float(np.clip(val * (1.0 - asym), 0.0, 1.0)))


def appraisal_from_plan(plan: ActionPlan) -> AppraisalState:
    """Derive 5D Scherer CPM Cognitive Appraisal from an L0 Stanislavski ActionPlan."""
    if plan.affect is not None:
        novelty, valence, coping, restraint, intimacy, conflict = plan.affect[8:]
        return AppraisalState(novelty, 2 * valence - 1, 2 * coping - 1, restraint,
                              intimacy, conflict, plan.archetype, plan.objective)
    arch = plan.archetype
    val = float(np.clip(plan.valence, -1.0, 1.0))
    aro = float(np.clip(plan.arousal, 0.05, 1.0))
    res = float(np.clip(plan.restraint, 0.0, 1.0))
    cues = plan.discourse_cues or {}

    novelty = 0.0
    if arch in ("joyful_surprise", "puzzled_inquiry"):
        novelty = 0.72 if arch == "joyful_surprise" else 0.55
    elif cues.get("exclamation"):
        novelty = 0.58
    elif cues.get("question"):
        novelty = 0.34
    else:
        novelty = max(-0.2, (aro - 0.38) * 0.85)

    coping = 0.35
    if arch in ("firm_clarify", "skeptical_probe", "calm_routine"):
        coping = 0.70 if arch == "firm_clarify" else 0.52
    elif arch in ("concealed_hurt", "disappointed_accept"):
        coping = -0.45
    elif arch == "restrained_conflict":
        coping = -0.10
    elif arch in ("reassure_relief", "empathetic_listen", "joyful_surprise"):
        coping = 0.58

    intimacy = float(np.clip(0.45 + 0.40 * max(0.0, val) + (0.18 if arch in ("reassure_relief", "empathetic_listen", "concealed_hurt") else 0.0), 0.1, 0.95))
    conflict = float(np.clip(res * max(abs(val), 0.55 if cues.get("subtext_conflict") else 0.0), 0.0, 1.0))

    return AppraisalState(
        novelty=float(np.clip(novelty, -1.0, 1.0)),
        goal_congruence=val,
        coping_control=float(np.clip(coping, -1.0, 1.0)),
        social_restraint=res,
        intimacy=intimacy,
        subtext_conflict=conflict,
        archetype=arch,
        objective=plan.objective,
    )


def phoneme_to_muscle_targets(
    bilabial_close: float = 0.0,
    labiodental: float = 0.0,
    lip_round: float = 0.0,
    lip_spread: float = 0.0,
    jaw_open: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map Mandarin articulatory tract variables into 43-muscle speech targets, speech stiffness, and TMJ pose.

    Returns:
        u_speech:  (43,) target muscle activation for speech articulation
        stiffness: (43,) articulatory priority in [0, 1] (high on orbicularis oris for b/p/m, low on upper face)
        tmj_pose:  (3,) [theta_open_rad, protrude_mm, lateral_mm]
    """
    u = np.zeros(MUSCLE_COUNT, dtype=np.float32)
    k = np.zeros(MUSCLE_COUNT, dtype=np.float32)

    # Bilabial closure (b/p/m): strong orbicularis oris + subtle mentalis support, low jaw
    if bilabial_close > 0.01:
        for base in ("orbicularis_oris_upper", "orbicularis_oris_lower"):
            _set_pair(u, base, 0.78 * bilabial_close)
            _set_pair(k, base, 0.94 * bilabial_close)
        _set_pair(u, "mentalis", 0.24 * bilabial_close)
        _set_pair(k, "mentalis", 0.45 * bilabial_close)

    # Labiodental (f): lower lip tucked against upper incisors
    if labiodental > 0.01:
        _set_pair(u, "orbicularis_oris_lower", 0.62 * labiodental)
        _set_pair(k, "orbicularis_oris_lower", 0.88 * labiodental)
        _set_pair(u, "mentalis", 0.42 * labiodental)
        _set_pair(k, "mentalis", 0.72 * labiodental)
        _set_pair(u, "levator_labii_superioris", 0.22 * labiodental)

    # Lip rounding / protrusion (u/o/ü/zh/ch/sh): orbicularis oris + buccinator funnel
    if lip_round > 0.01:
        for base in ("orbicularis_oris_upper", "orbicularis_oris_lower"):
            _set_pair(u, base, 0.72 * lip_round)
            _set_pair(k, base, 0.82 * lip_round)
        _set_pair(u, "buccinator", 0.32 * lip_round)
        _set_pair(k, "buccinator", 0.45 * lip_round)

    # Lip spreading (i/e/j/q/x): risorius + mild buccinator retraction
    if lip_spread > 0.01:
        _set_pair(u, "risorius", 0.46 * lip_spread)
        _set_pair(k, "risorius", 0.60 * lip_spread)
        _set_pair(u, "buccinator", 0.28 * lip_spread)
        _set_pair(k, "buccinator", 0.40 * lip_spread)

    # Jaw opening (a/e/o): digastric + depressor labii inferioris clearing lower teeth
    jaw_eff = float(np.clip(jaw_open * (1.0 - 0.85 * bilabial_close), 0.0, 1.0))
    u[MUSCLE_INDEX["digastric_jaw_open"]] = 0.85 * jaw_eff
    k[MUSCLE_INDEX["digastric_jaw_open"]] = 0.90 * max(jaw_eff, bilabial_close)
    if jaw_eff > 0.08:
        _set_pair(u, "depressor_labii_inferioris", 0.30 * jaw_eff)
        _set_pair(k, "depressor_labii_inferioris", 0.45 * jaw_eff)

    theta_open = 0.36 * jaw_eff  # up to ~20.6 deg natural Mandarin speech jaw opening
    protrude_mm = 1.6 * lip_round - 0.4 * bilabial_close
    tmj_pose = np.array([theta_open, protrude_mm, 0.0], dtype=np.float32)
    return u, k, tmj_pose


class AffectiveNeuromuscularEngine:
    """Dual-pathway (ANS + 43-Muscle Somatic) affective psychophysiology simulator."""

    def __init__(self, director: ActionDirector | None = None, seed: int = 42):
        self.director = director
        self.rng = np.random.default_rng(seed)
        self.tau_act = np.array([m.tau_act_s for m in MUSCLES], dtype=np.float32)
        self.tau_rel = np.array([m.tau_rel_s for m in MUSCLES], dtype=np.float32)
        self.reset()

    def reset(self):
        self.time_s = 0.0
        self.sympathetic = 0.22
        self.parasympathetic = 0.65
        self.vasodilation = 0.02
        self.tear_secretion = 0.15
        self.activation = np.zeros(MUSCLE_COUNT, dtype=np.float32)
        self.prev_activation = np.zeros(MUSCLE_COUNT, dtype=np.float32)
        self.tmj = np.zeros(3, dtype=np.float32)
        self.prev_tmj = np.zeros(3, dtype=np.float32)

    def appraise(self, text: str, history: str = "") -> tuple["ActionPlan", AppraisalState]:
        from runtime.action_director import ActionDirector

        director = self.director or ActionDirector.default()
        plan = director.direct(text, history)
        return plan, appraisal_from_plan(plan)

    def decompose_dual_pathways(
        self, app: AppraisalState
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Decompose 5D cognitive appraisal into voluntary social display vs involuntary limbic muscles.

        Explicitly distinguishes:
        - Genuine joy (Duchenne): zygomaticus_major + orbicularis_oculi_orbital (crow's feet / cheek lift)
        - Polite/forced smile under hurt or restraint (Non-Duchenne): voluntary zygomaticus/risorius
          antagonized by involuntary corrugator + medial frontalis + depressor_anguli_oris + mentalis!
        - Sudden surprise: novelty -> frontalis_medial/lateral + digastric jaw drop + pallor/pupil spike.
        """
        u_vol = np.zeros(MUSCLE_COUNT, dtype=np.float32)
        u_lim = np.zeros(MUSCLE_COUNT, dtype=np.float32)

        pos = max(0.0, app.goal_congruence)
        neg = max(0.0, -app.goal_congruence)
        nov = max(0.0, app.novelty)
        res = app.social_restraint
        conf = app.subtext_conflict
        helpless = max(0.0, -app.coping_control)
        agency = max(0.0, app.coping_control)

        # --- 1. Voluntary socially regulated display (cortical motor strip) ---
        if pos > 0.05:
            # Genuine warm smile: both zygomaticus major and Duchenne orbicularis oculi orbitalis
            smile_gain = pos * (1.0 - 0.45 * res)
            _set_pair(u_vol, "zygomaticus_major", 0.68 * smile_gain, asym=0.04)
            _set_pair(u_vol, "zygomaticus_minor", 0.28 * smile_gain)
            _set_pair(u_vol, "orbicularis_oculi_orbital", 0.56 * smile_gain * (1.0 - 0.6 * res))
            _set_pair(u_vol, "risorius", 0.22 * smile_gain)
        elif conf > 0.28:
            # Masked/forced social composure ("强颜欢笑 / 忍着说没事"):
            # Voluntary cortical smile pulls risorius + weak zygomaticus WITHOUT Duchenne orbicularis oculi,
            # plus lip-press composure (orbicularis oris) while hiding hurt.
            mask_smile = 0.42 * conf * (0.6 + 0.4 * app.intimacy)
            _set_pair(u_vol, "zygomaticus_major", 0.48 * mask_smile, asym=0.09)
            _set_pair(u_vol, "risorius", 0.54 * mask_smile, asym=0.06)
            _set_pair(u_vol, "orbicularis_oris_upper", 0.26 * res)
            _set_pair(u_vol, "orbicularis_oris_lower", 0.30 * res)
        elif neg > 0.15 and agency > 0.35 and res < 0.45:
            # Firm assertive stance (anger / urgent clarification)
            _set_pair(u_vol, "corrugator_supercilii", 0.55 * neg * agency)
            u_vol[MUSCLE_INDEX["procerus"]] = 0.32 * neg * agency
            _set_pair(u_vol, "masseter", 0.42 * neg * agency)
            _set_pair(u_vol, "orbicularis_oculi_palpebral", 0.28 * neg * agency)
            _set_pair(u_vol, "nasalis", 0.24 * neg * agency)

        # --- 2. Involuntary limbic / subcortical leakage (amygdala / cingulate / brainstem) ---
        # Concealed sorrow / hurt / helpless distress -> AU1 (inner brow) + AU4 (corrugator) + AU15 (DAO) + AU17 (mentalis)
        distress = neg * (0.55 + 0.45 * helpless)
        if distress > 0.08:
            leak_scale = 0.48 + 0.52 * (1.0 - 0.35 * res)  # Hard to suppress inner brow & DAO!
            _set_pair(u_lim, "frontalis_medial", 0.54 * distress * leak_scale)
            _set_pair(u_lim, "corrugator_supercilii", 0.62 * distress * leak_scale)
            _set_pair(u_lim, "depressor_anguli_oris", 0.52 * distress * leak_scale)
            _set_pair(u_lim, "mentalis", 0.44 * distress * (0.4 + 0.6 * res))
            _set_pair(u_lim, "platysma", 0.18 * distress * res)

        # Tense conflict / skepticism -> subtle corrugator + masseter clench + unilateral levator/buccinator
        if neg > 0.10 and conf > 0.30:
            _set_pair(u_lim, "masseter", 0.34 * conf)
            _set_pair(u_lim, "buccinator", 0.24 * conf)
            _set_pair(u_lim, "orbicularis_oculi_palpebral", 0.22 * conf)

        # Surprise / high novelty -> rapid bilateral frontalis elevation + mild jaw slack
        if nov > 0.18:
            _set_pair(u_lim, "frontalis_medial", 0.72 * nov)
            _set_pair(u_lim, "frontalis_lateral", 0.68 * nov)
            u_lim[MUSCLE_INDEX["digastric_jaw_open"]] = max(
                u_lim[MUSCLE_INDEX["digastric_jaw_open"]], 0.38 * nov * (1.0 - 0.6 * res)
            )
            _set_pair(u_lim, "nasalis", 0.16 * nov)

        # Target Autonomic Nervous System drives
        target_symp = float(
            np.clip(
                0.18 + 0.52 * max(nov, neg, 0.65 * pos) + 0.24 * nov * (neg + 0.6 * helpless) + 0.28 * conf,
                0.08,
                0.96,
            )
        )
        target_para = float(np.clip(0.75 - 0.55 * target_symp + 0.20 * pos * (1.0 - nov), 0.10, 0.92))
        # Vasodilation: positive (blush) during warm joy/intimacy/anger/embarrassment;
        # negative (pallor) during sudden startled shock or cold helpless dread
        blush_drive = 0.55 * pos * app.intimacy + 0.48 * neg * agency + 0.35 * conf * app.intimacy
        pallor_drive = 0.62 * nov * (neg + 0.35 * helpless) + 0.35 * neg * helpless * (1.0 - app.intimacy)
        target_vaso = float(np.clip(blush_drive - pallor_drive, -0.85, 0.92))
        target_tear = float(np.clip(0.14 + 0.68 * distress + 0.22 * pos * nov, 0.10, 0.95))

        return u_vol, u_lim, {
            "sympathetic": target_symp,
            "parasympathetic": target_para,
            "vasodilation": target_vaso,
            "tear_secretion": target_tear,
        }

    def step(
        self,
        dt: float,
        appraisal: AppraisalState,
        speech_muscles: np.ndarray | None = None,
        speech_stiffness: np.ndarray | None = None,
        speech_tmj: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Advance ANS and 43-muscle neuromuscular ODEs by dt seconds."""
        dt = float(np.clip(dt, 1e-4, 0.08))
        self.time_s += dt
        self.prev_activation = self.activation.copy()
        self.prev_tmj = self.tmj.copy()

        u_vol, u_lim, ans_tgt = self.decompose_dual_pathways(appraisal)

        # 1. Integrate ANS with asymmetric sympathetic rise (fast) vs decay (slow)
        tau_s = 0.35 if ans_tgt["sympathetic"] > self.sympathetic else 3.80
        self.sympathetic += (ans_tgt["sympathetic"] - self.sympathetic) * (1.0 - math.exp(-dt / tau_s))
        self.parasympathetic += (ans_tgt["parasympathetic"] - self.parasympathetic) * (1.0 - math.exp(-dt / 1.80))
        self.vasodilation += (ans_tgt["vasodilation"] - self.vasodilation) * (1.0 - math.exp(-dt / 2.60))
        self.tear_secretion += (ans_tgt["tear_secretion"] - self.tear_secretion) * (1.0 - math.exp(-dt / 3.20))

        # 2. Null-space composition of speech articulation + voluntary display + limbic leakage
        # Notice: voluntary and limbic muscles co-activate simultaneously (creating real physical antagonism
        # in the soft-tissue continuum instead of linear visual averaging!)
        u_affect = np.clip(u_vol + u_lim, 0.0, 1.0)
        if speech_muscles is not None and speech_stiffness is not None:
            null_proj = 1.0 - np.clip(speech_stiffness, 0.0, 1.0)
            u_cmd = np.clip(speech_muscles + null_proj * u_affect, 0.0, 1.0)
        else:
            u_cmd = u_affect

        # 3. Physiological 8-12 Hz motor-unit micro-tremor under high antagonistic co-contraction
        antagonism = float(
            min(
                u_vol[MUSCLE_INDEX["zygomaticus_major_L"]] + u_vol[MUSCLE_INDEX["risorius_L"]],
                u_lim[MUSCLE_INDEX["depressor_anguli_oris_L"]] + u_lim[MUSCLE_INDEX["mentalis_L"]],
            )
        )
        if antagonism > 0.08:
            tremor = 0.018 * antagonism * math.sin(2.0 * math.pi * 9.5 * self.time_s)
            for b in ("depressor_anguli_oris", "mentalis", "orbicularis_oris_lower"):
                i_l, i_r = _pair(b)
                u_cmd[i_l] = np.clip(u_cmd[i_l] + tremor, 0.0, 1.0)
                u_cmd[i_r] = np.clip(u_cmd[i_r] + tremor, 0.0, 1.0)

        # 4. Asymmetric per-muscle calcium activation / relaxation ODE
        tau = np.where(u_cmd >= self.activation, self.tau_act, self.tau_rel)
        alpha = 1.0 - np.exp(-dt / np.maximum(tau, 1e-3))
        self.activation = np.clip(self.activation + (u_cmd - self.activation) * alpha, 0.0, 1.0).astype(np.float32)

        # 5. TMJ rigid mandible pose driven by speech + digastric/surprise minus masseter clench
        if speech_tmj is not None:
            tmj_tgt = speech_tmj.astype(np.float32).copy()
        else:
            dig = float(self.activation[MUSCLE_INDEX["digastric_jaw_open"]])
            mass = 0.5 * float(self.activation[MUSCLE_INDEX["masseter_L"]] + self.activation[MUSCLE_INDEX["masseter_R"]])
            tmj_tgt = np.array([max(0.0, 0.34 * dig - 0.12 * mass), 0.0, 0.0], dtype=np.float32)
        tmj_alpha = 1.0 - math.exp(-dt / 0.052)
        self.tmj = self.tmj + (tmj_tgt - self.tmj) * tmj_alpha

        ans = AutonomicState(
            sympathetic=round(self.sympathetic, 4),
            parasympathetic=round(self.parasympathetic, 4),
            vasodilation=round(self.vasodilation, 4),
            pupil_drive_mm=round(0.85 * (self.sympathetic - 0.22), 4),
            breathing_hz=round(0.20 + 0.14 * self.sympathetic, 4),
            blink_rate_hz=round(0.24 + 0.18 * self.sympathetic - 0.08 * max(0.0, appraisal.novelty), 4),
            tear_secretion=round(self.tear_secretion, 4),
        )
        return {
            "time_s": round(self.time_s, 4),
            "autonomic": ans,
            "muscles": self.activation.copy(),
            "muscle_vel": ((self.activation - self.prev_activation) / dt).astype(np.float32),
            "tmj": self.tmj.copy(),
            "tmj_vel": ((self.tmj - self.prev_tmj) / dt).astype(np.float32),
            "voluntary_cmd": u_vol,
            "limbic_cmd": u_lim,
            "antagonism_index": round(antagonism, 4),
        }
