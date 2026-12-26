"""29-channel Mandarin oral coarticulation refiner with 4-DOF tongue & Null-Space Emotional Modulation."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import onnxruntime as ort

from runtime.action_director import QUESTION_RE
from runtime.features import AUDIO_DIM
from runtime.lip_support import predict_support
from runtime.mandarin_tongue import tongue_model
from runtime.oral_timing import subframe_slope
from runtime.lingual_lateral import lateral_gesture
from runtime.phonetics import (
    OFFSETS,
    ORAL_DIM,
    ORAL_INDEX,
    ORAL_SLICE,
    TONGUE_DIM,
    _hydrostat_constrain,
    PhoneticCoarticulator,
)
from runtime.rig import FACE, ROOT
from runtime.phrase_expression_timing import PhraseExpressionTiming
from runtime.speaking_brows import SpeakingBrows
from runtime.speaking_expression import SpeakingExpression
from runtime.speaking_smile import SpeakingSmile
from runtime.spoken_lip_dynamics import SpokenLipDynamics
from runtime import lip_projection

CHANNEL = FACE.index("jawOpen")

_JAW = ORAL_INDEX["jawOpen"]
_CLOSE = ORAL_INDEX["mouthClose"]
_FUNNEL = ORAL_INDEX["mouthFunnel"]
_PUCKER = ORAL_INDEX["mouthPucker"]
_ROLL_L = ORAL_INDEX["mouthRollLower"]
_ROLL_U = ORAL_INDEX["mouthRollUpper"]
_SHRUG_L = ORAL_INDEX["mouthShrugLower"]
_SHRUG_U = ORAL_INDEX["mouthShrugUpper"]
_DIMPLE = [ORAL_INDEX["mouthDimpleLeft"], ORAL_INDEX["mouthDimpleRight"]]
_FROWN = [ORAL_INDEX["mouthFrownLeft"], ORAL_INDEX["mouthFrownRight"]]
_SMILE = [ORAL_INDEX["mouthSmileLeft"], ORAL_INDEX["mouthSmileRight"]]
_STRETCH = [ORAL_INDEX["mouthStretchLeft"], ORAL_INDEX["mouthStretchRight"]]
_PRESS = [ORAL_INDEX["mouthPressLeft"], ORAL_INDEX["mouthPressRight"]]
_LOWER_D = [ORAL_INDEX["mouthLowerDownLeft"], ORAL_INDEX["mouthLowerDownRight"]]
_UPPER_U = [ORAL_INDEX["mouthUpperUpLeft"], ORAL_INDEX["mouthUpperUpRight"]]
_SNEER = [ORAL_INDEX["noseSneerLeft"], ORAL_INDEX["noseSneerRight"]]


@lru_cache(maxsize=1)
def jaw_session():
    weights = ROOT / "assets/articulation.onnx"
    report = ROOT / "assets/articulation.json"
    if not weights.is_file() or not report.is_file():
        return None
    settings = json.loads(report.read_text(encoding="utf8"))
    if not settings.get("enabled"):
        return None
    if settings.get("offsets") != OFFSETS.tolist():
        raise ValueError("Articulation model expects a different analysis window")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])


oral_session = jaw_session


class JawRefiner:
    """Streaming 29-channel oral coarticulation refiner with 4-frame lookahead & null-space emotion.

    Supports the streaming interface used by serving and training, Mandarin phonetic scheduling,
    4-DOF muscular-hydrostat tongue trajectories, and null-space emotional modulation.
    """

    def __init__(self, text: str = "", valence: float = 0.0, arousal: float = 0.0, restraint: float = 0.0,
                 *, question: bool | None = None, affect=None, prepared=False):
        self.session = jaw_session()
        self.output_name = self.session.get_outputs()[0].name if self.session is not None else "oral"
        self.text = text or ""
        self.valence = float(np.clip(valence, -1.0, 1.0))
        self.arousal = float(np.clip(arousal, -1.0, 1.0))
        self.restraint = float(np.clip(restraint, 0.0, 1.0))
        self.previous_oral = None
        self.recruitment = np.zeros(3, dtype=np.float32)
        self.coarticulator = PhoneticCoarticulator(self.text)
        self.tongue_model = tongue_model()
        self.last_apical = np.empty(0, dtype=np.float32)
        self.last_lateral = self.last_apical
        self.last_tip_height_mm = None
        self.oral_detail = None
        self.use_lip_support = False
        self.spoken_lips = SpokenLipDynamics() if self.coarticulator.syllables else None
        # The single-syllable poses were calibrated on their own. Apply the learned
        # travel between successive syllables only when there is a following syllable.
        model = lip_projection.calibration() if len(self.coarticulator.syllables) > 1 else None
        self.lip_projection = lip_projection.LipProjection(model) if model is not None else None
        self.projection_targets = None
        if question is None:
            question = bool(QUESTION_RE.search(self.text))
        local_questions = [bool(QUESTION_RE.search(c)) for c in self.coarticulator.clauses]
        self.brows = SpeakingBrows(question, local_questions)
        self.smile = SpeakingSmile()
        self.expression = SpeakingExpression(affect, prepared=prepared) if affect is not None else None
        from runtime.phrase_expression_timing import _is_real_semantics_warm

        self.phrase_timing = (
            PhraseExpressionTiming(
                self.coarticulator.syllables,
                self.coarticulator.pause_after,
                self.coarticulator._clause_by_syllable,
                use_bge=_is_real_semantics_warm(),
            )
            if len(self.coarticulator.syllables) >= 2
            else None
        )

        self.audio = np.empty((0, AUDIO_DIM), dtype=np.float32)
        self.past = 0
        self.pending = None
        self.last_tongue = np.empty((0, TONGUE_DIM), dtype=np.float32)
        self.last_bilabial = np.empty(0, dtype=np.float32)
        self._last_s_bi = np.empty(0, dtype=np.float32)

    def set_emotion(self, valence: float, arousal: float = 0.0, restraint: float = 0.0) -> None:
        self.restraint = float(np.clip(restraint, 0, 1))
        self.valence = float(np.clip(valence, -1.0, 1.0))
        self.arousal = float(np.clip(arousal, -1.0, 1.0))

    def _refine_oral(self, windows: np.ndarray, l2_oral: np.ndarray, phon=None) -> tuple[np.ndarray, np.ndarray]:
        """Fuse neural 29-ch coarticulation, Mandarin phonetic tract schedule, and L2 null-space emotion."""
        if phon is None:
            phon = self.coarticulator.step_windows(windows)
        if self.lip_projection is not None:
            self.projection_targets = self.lip_projection.targets(windows, phon, ORAL_INDEX)
        if self.tongue_model is not None:
            tongue4, self.last_apical = self.tongue_model.estimate(windows, phon)
            self.last_tip_height_mm = self.tongue_model.tip_height_mm(windows)
            self.last_lateral = lateral_gesture(windows,phon,self.last_apical,self.tongue_model.weights)
        else:
            tongue4, self.last_apical = phon["tongue4"], np.zeros(len(windows), dtype="f")
            self.last_lateral = self.last_apical
        gate = phon["speech_gate"]  # [N]

        if self.session is not None:
            raw_net = self.session.run([self.output_name], {"windows": windows.astype(np.float32)})[0]
            if raw_net.shape[1] == ORAL_DIM:
                u_net = raw_net.astype(np.float32)
            else:
                u_net = l2_oral.copy()
                u_net[:, _JAW] = raw_net[:, 0]
        else:
            u_net = l2_oral.copy()

        # Blend neural oral prediction with calm L2 baseline during deep silence
        active_w = (0.30 + 0.70 * gate)[:, None]
        u_art = active_w * u_net + (1.0 - active_w) * l2_oral

        # When Mandarin text is provided, fuse biomechanical phonetic targets proportionally to tract stiffness
        if self.coarticulator.syllables:
            p_stiff = phon["oral_stiffness"]
            high_c = np.maximum(phon["bilabial_stiffness"], np.maximum(phon["labiodental_stiffness"], phon["rounding_stiffness"]))[:, None]
            w_phon = np.clip(p_stiff * (0.56 + 0.36 * high_c), 0.0, 0.88) * gate[:, None]
            u_art = (1.0 - w_phon) * u_art + w_phon * phon["oral_target"]

        # Detect neural bilabial closure in audio-only mode (when text is absent)
        net_jaw = u_net[:, _JAW]
        net_mc = u_net[:, _CLOSE]
        net_bi_ratio = np.clip((net_mc / np.maximum(net_jaw, 0.08) - 0.80) / 0.25, 0.0, 1.0)
        net_bi_stiff = net_bi_ratio * np.clip((net_mc - 0.10) / 0.08, 0.0, 1.0) * gate
        if self.coarticulator.syllables:
            s_bi = np.clip(phon["bilabial_stiffness"], 0.0, 1.0)
        else:
            s_bi = np.clip(np.maximum(phon["bilabial_stiffness"], 0.85 * net_bi_stiff), 0.0, 1.0)
        s_ld = np.clip(phon["labiodental_stiffness"], 0.0, 1.0)
        s_close = np.maximum(s_bi, s_ld)
        s_round = np.clip(
            np.maximum(phon["rounding_stiffness"], np.maximum(u_art[:, _PUCKER], 0.85 * u_art[:, _FUNNEL])),
            0.0,
            1.0,
        )

        u_out = u_art.copy()

        # Recruitment follows phrase-level drive. Restraint reduces visible corner excursion
        # while leaving small cheek and brow responses; closure remains articulatory.
        efforts = np.empty((len(gate), 3), dtype=np.float32)
        # Match each audio center to the same intent as the face and posture.
        curve = self.expression.curve if self.expression is not None else None
        if curve is None:
            axes_by_frame = np.broadcast_to([self.arousal, self.valence, self.restraint], (len(gate), 3))
        else:
            from runtime.performance_motion import axes
            if len(curve) != len(gate):
                raise ValueError("Affect must have one row per acoustic center")
            axes_by_frame = np.array([axes(frame) for frame in curve])
        self.frame_axes = axes_by_frame
        arousal, valence, restraint = axes_by_frame.T
        for i, activity in enumerate(gate):
            v, r = valence[i], restraint[i]
            emphasis = abs(v) * (0.72 + 0.28 * activity)
            targets = np.array([max(v, 0), max(-v, 0), r * emphasis])
            targets[:2] *= (0.63 + 0.37 * activity) * (1 - 0.66 * r)
            tau = np.where(targets > self.recruitment, [0.23, 0.35, 0.18], [0.52, 0.65, 0.42])
            self.recruitment += (targets - self.recruitment) * -np.expm1(-1 / (30 * tau))
            efforts[i] = self.recruitment
        pos, neg, held = efforts.T
        self._upper_efforts = np.column_stack((.12 * neg + .072 * held * (valence < 0),
                                               .045 * held * (valence < 0)))
        pos_v, neg_v = pos[:, None], neg[:, None]
        arousal_gain = np.clip(1 + 0.12 * arousal, 0.88, 1.12)
        base_smile = np.maximum(l2_oral[:, _SMILE], 0.45 * u_art[:, _SMILE])
        e_smile = base_smile * (1 - .68 * neg_v)
        base_dimple = np.maximum(l2_oral[:, _DIMPLE], 0.5 * u_art[:, _DIMPLE])
        e_dimple = base_dimple * (1 - .55 * neg_v)
        base_frown = np.maximum(l2_oral[:, _FROWN], 0.45 * u_art[:, _FROWN])
        e_frown = base_frown * (1 - .7 * pos_v) + .27 * neg_v * (1 - base_frown)
        e_sneer = np.maximum(l2_oral[:, _SNEER], u_art[:, _SNEER])

        # A rounded opening brings the corners in. Keep smile activity in the
        # cheeks and eyes while temporarily reducing sideways excursion at the lips.
        smile_keep = np.clip(1.0 - 0.14 * s_bi - 0.36 * np.maximum(0.0, s_round - 0.42), 0.35, 1.0)
        rounded = np.zeros_like(s_round)
        if self.coarticulator.syllables:
            rounded = phon["oral_stiffness"][:, _PUCKER] * np.maximum(
                phon["oral_target"][:, _PUCKER], .70 * phon["oral_target"][:, _FUNNEL])
            smile_keep *= 1. - .78 * rounded
            # Both spread and rounded vowels require a patent central opening.
            target = phon["oral_target"]
            stiffness = phon["oral_stiffness"]
            open_vowel = stiffness[:, _JAW] * np.clip((target[:, _JAW] - target[:, _CLOSE]) / .25, 0., 1.)
            open_weight = np.maximum(open_vowel, np.minimum(1., 2. * rounded)) * np.clip(1. - s_close / .35, 0., 1.)
            excess_close = np.maximum(0., u_out[:, _CLOSE] - phon["oral_target"][:, _CLOSE])
            u_out[:, _CLOSE] -= open_weight * excess_close
            spread = stiffness[:, _STRETCH[0]] * np.clip(
                (target[:, _STRETCH[0]] - np.maximum(target[:, _PUCKER], target[:, _FUNNEL])) / .30, 0., 1.)
            for slot in (_PUCKER, _FUNNEL):
                u_out[:, slot] -= spread * np.maximum(0., u_out[:, slot] - target[:, slot])
        self._corner_room = smile_keep
        u_out[:, _SMILE] = np.clip(e_smile * smile_keep[:, None], 0.0, 1.0)
        u_out[:, _DIMPLE] = np.clip(e_dimple * ((1.0 - 0.10 * s_bi) * (1. - .55 * rounded))[:, None], 0.0, 1.0)
        u_out[:, _FROWN] = np.clip(e_frown * (1.0 - 0.22 * s_round)[:, None], 0.0, 1.0)
        u_out[:, _SNEER] = np.clip(e_sneer, 0.0, 1.0)

        # 2. During vowels & pauses (s_close < 0.35): blend arousal excursion & affective lip tint smoothly
        open_null = np.clip(1.0 - s_close / 0.38, 0.0, 1.0)
        vowel_gain = 1.0 + (arousal_gain - 1.0) * open_null
        u_out[:, _JAW] = np.clip(u_out[:, _JAW] * vowel_gain, 0.0, 1.0)
        u_out[:, _LOWER_D] = np.clip(u_out[:, _LOWER_D] * vowel_gain[:, None], 0.0, 1.0)

        smile_level = 0.5 * (u_out[:, _SMILE[0]] + u_out[:, _SMILE[1]])
        frown_level = 0.5 * (u_out[:, _FROWN[0]] + u_out[:, _FROWN[1]])
        unrounded_open = open_null * (1.0 - 0.72 * s_round)

        u_out[:, _UPPER_U] = np.clip(
            u_out[:, _UPPER_U] * (1.0 - 0.22 * frown_level * open_null)[:, None]
            + (0.10 * smile_level * unrounded_open)[:, None],
            0.0,
            1.0,
        )
        u_out[:, _STRETCH] = np.clip(
            u_out[:, _STRETCH] * (1.0 - 0.55 * np.maximum(0.0, s_round - 0.35))[:, None]
            * (1.0 - 0.38 * smile_level)[:, None],
            0.0,
            1.0,
        )
        u_out[:, _SHRUG_L] = np.clip(u_out[:, _SHRUG_L] + 0.10 * frown_level * open_null, 0.0, 1.0)

        mandible = (self.spoken_lips.apply(u_out, windows, phon["oral_target"], gate, s_close, s_round)
                    if self.spoken_lips is not None else None)
        affect_jaw = 0.

        if self.expression is not None:
            (upper, lower, lateral, jaw), corner_tension = self.expression.oral_display(gate)
            self._release_room = np.clip(1. - np.maximum(s_close, s_round * gate) / .38, 0., 1.)
            # The phoneme sets how much the lips may part. Narrow vowels retain
            # their smaller opening, and contact or protrusion can use all of it.
            vowel_pose = phon["oral_target"] if self.coarticulator.syllables else u_art
            aperture = vowel_pose[:, _JAW] - vowel_pose[:, _CLOSE]
            room = gate * open_null * np.clip((aperture - .03) / .25, 0., 1.)
            protrusion = np.maximum(vowel_pose[:, _PUCKER], vowel_pose[:, _FUNNEL])
            room *= np.clip(1. - np.maximum(s_round, protrusion) / .66, 0., 1.)
            for slots, effort in ((_UPPER_U, upper), (_LOWER_D, lower), (_STRETCH, lateral)):
                u_out[:, slots] += (1. - u_out[:, slots]) * (room * effort)[:, None]
            affect_jaw = (1. - u_out[:, _JAW]) * room * jaw
            u_out[:, _JAW] += affect_jaw
            # The risorius pulls sideways even with a small central aperture.
            # Reserve both corners for an approaching seal, /f/, or rounded glide.
            round_lock = np.clip((np.maximum(s_round, protrusion) - .12) / .50, 0., 1.)
            corner_room = open_null * (1. - round_lock * round_lock * (3. - 2. * round_lock))
            stretch = u_out[:, _STRETCH]
            u_out[:, _STRETCH] = stretch + (1. - stretch) * (corner_room * corner_tension)[:, None]

        # The lip seal can form faster than the jaw or the surrounding tissue can spring open.
        # The acoustic lookahead is already in each input window. Carry mechanical state across chunks.
        moving = [_JAW, _CLOSE, _PUCKER, _FUNNEL, *_LOWER_D, *_UPPER_U, *_STRETCH]
        scheduled = bool(self.coarticulator.syllables)
        for i in range(len(u_out)):
            target = u_out[i, moving].copy()
            sb = s_bi[i]
            closure = min(1.0, sb / .50)
            closure = closure * closure * (3 - 2 * closure)
            softer_jaw = .15 * np.tanh(target[0] / .20)
            if scheduled:
                target[0] += closure * (softer_jaw - target[0])
            if self.previous_oral is None:
                self.previous_oral = target.copy()
            alpha = .60 + .20 * max(sb, s_ld[i])
            self.previous_oral += alpha * (target - self.previous_oral)
            if not scheduled:
                # With causal audio only, the trained jaw already carries the observed syllable timing.
                jaw = target[0]
                self.previous_oral[0] = jaw if sb <= .20 else jaw + .68 * sb * (min(jaw, .15) - jaw)
            if sb > .5:
                self.previous_oral[0] = min(.15, self.previous_oral[0])
                self.previous_oral[1] = max(self.previous_oral[0], self.previous_oral[1])
            u_out[i, moving] = self.previous_oral

        # 3. High-stiffness consonant contact projection (b/p/m bilabials & f labiodentals):
        # Project out central-lip-parting components while preserving corner smile/frown!
        bi_mask = s_bi > 0.20
        if np.any(bi_mask):
            sb = s_bi[bi_mask]
            sm = smile_level[bi_mask]
            # Suppress lip-parting retractors at central vermilion
            u_out[bi_mask, _LOWER_D[0]] *= (1.0 - 0.88 * sb)
            u_out[bi_mask, _LOWER_D[1]] *= (1.0 - 0.88 * sb)
            u_out[bi_mask, _UPPER_U[0]] *= (1.0 - 0.85 * sb)
            u_out[bi_mask, _UPPER_U[1]] *= (1.0 - 0.85 * sb)
            # Enforce physical central lip seal (mouthClose >= jawOpen when bilabial stiffness is high!)
            seal_target = u_out[bi_mask, _JAW] * (0.94 + 0.14 * sb) + 0.025 * sb
            u_out[bi_mask, _CLOSE] = np.maximum(u_out[bi_mask, _CLOSE], seal_target)
            press_boost = (0.18 + 0.10 * sm) * sb
            u_out[bi_mask, _PRESS[0]] = np.maximum(u_out[bi_mask, _PRESS[0]], press_boost)
            u_out[bi_mask, _PRESS[1]] = np.maximum(u_out[bi_mask, _PRESS[1]], press_boost)
            u_out[bi_mask, _ROLL_L] = np.maximum(u_out[bi_mask, _ROLL_L], 0.12 * sb)
            u_out[bi_mask, _ROLL_U] = np.maximum(u_out[bi_mask, _ROLL_U], 0.11 * sb)

        # Lip contact and the amount of tissue rolled into the mouth are independent.
        # A quiet stop must seal too. Effort changes the pressure and visible vermilion.
        contact = np.clip((s_bi - .35) / .48, 0., 1.)
        contact = contact * (contact * (3. - 2. * contact))
        effort = np.clip(.85 * arousal + .20 * abs(valence) * restraint
                         + .13 * phon["focus"], 0., 1.)
        if scheduled:
            jaw_limit = .025 + .975 * (1. - contact)
            u_out[:, _JAW] = np.minimum(u_out[:, _JAW], jaw_limit)
            u_out[:, _CLOSE] = np.maximum(u_out[:, _CLOSE], .86 * contact)
        else:
            # Without a known phone, keep the measured jaw timing and require two
            # independent cues before adding compression to the lips.
            agreement = np.minimum(net_bi_stiff, phon["bilabial_stiffness"])
            contact *= np.clip((agreement - .55) / .25, 0., 1.)
        for slot, target in ((_ROLL_U, .22 + .61 * effort), (_ROLL_L, .18 + .50 * effort),
                             (_SHRUG_L, .19 + .21 * effort)):
            u_out[:, slot] = np.maximum(u_out[:, slot], contact * target)
        press = contact * (.44 + .48 * effort)
        u_out[:, _PRESS] = np.maximum(u_out[:, _PRESS], press[:, None])
        for slots in (_UPPER_U, _LOWER_D):
            u_out[:, slots] *= (1. - contact[:, None])
        u_out[:, _SHRUG_U] *= 1. - contact
        u_out[:, [_FUNNEL, _PUCKER]] *= (1. - .92 * contact[:, None])

        if mandible is not None:
            position, evidence = mandible
            # The lips can seal while the lower incisor is still travelling.
            # Keep native contact bounds and yield to the lower lip at /f/.
            lock = np.clip((s_bi - .20) / .30, 0., 1.)
            lock = lock * lock * (3. - 2. * lock)
            # A scheduled vowel also needs space between the incisors. Its
            # stiffness sets the minimum, fading as either lip contact approaches.
            vowel = phon["oral_target"]
            open_room = np.clip((vowel[:, _JAW] - vowel[:, _CLOSE] - .025) / .12, 0., 1.)
            floor = vowel[:, _JAW] * phon["oral_stiffness"][:, _JAW] * open_room * open_null
            target = np.minimum(np.maximum(position, floor) + affect_jaw, 1. - .85 * lock)
            # A clearly rounded glide sets the order of protrusion and opening.
            # Hand the jaw back to the incisor track as the next lip contact forms.
            ring = np.clip((rounded - .18) / .42, 0., 1.) * (1. - contact)
            u_out[:, _JAW] += .90 * evidence * (1. - s_ld) * (1. - ring) * (target - u_out[:, _JAW])
            tight = s_bi > .5
            u_out[tight, _CLOSE] = np.maximum(u_out[tight, _CLOSE], u_out[tight, _JAW])

        # On a quiet inhalation leave an air gap between the teeth while
        # letting the lower lip cover the incisors. Yield to any lip contact.
        if "breath" in phon and phon["breath"].any():
            air = phon["breath"] * np.clip(1. - 5. * s_close, 0., 1.)
            u_out[:, _JAW] += air * np.clip(.33 - u_out[:, _JAW], 0., .095)
            u_out[:, _LOWER_D] *= 1. - .85 * air[:, None]
            u_out[:, _SHRUG_L] += air * np.clip(.31 - u_out[:, _SHRUG_L], 0., .24)

        # The lower lip meets the upper incisors. At the same jaw angle a
        # roll changes depth, whereas chin raise covers the lower incisors.
        # Project both together, without applying a two-lip seal or forcing
        # the tongue tip upward. Leave space for a concurrent vowel glide.
        sf = np.clip((s_ld * (1. - contact) - .08) / .78, 0., 1.)
        if sf.any():
            sf = sf * sf * (3. - 2. * sf)
            for slot, goal in (
                (_JAW, .088), (_CLOSE, .042), (_ROLL_L, .63), (_ROLL_U, .01),
                (_SHRUG_L, .50), (_SHRUG_U, .025),
                *[(slot, .02) for slot in _LOWER_D],
                *[(slot, .48) for slot in _UPPER_U],
                *[(slot, .065) for slot in _PRESS],
            ):
                u_out[:, slot] += sf * (goal - u_out[:, slot])
            room = sf * (1. - np.clip(phon["rounding_stiffness"], 0., 1.))
            for slot in (_PUCKER, _FUNNEL):
                u_out[:, slot] -= room * np.maximum(0., u_out[:, slot] - .055)

        self._last_s_bi = s_bi.astype(np.float32)
        return np.clip(u_out, 0.0, 1.0).astype(np.float32), tongue4

    def _apply_upper(self, rows, windows):
        for j, prefix in enumerate(("browDown", "eyeSquint")):
            for side in ("Left", "Right"):
                slot = FACE.index(prefix + side)
                rows[:, slot] += (1 - rows[:, slot]) * self._upper_efforts[:, j]
        arousal, valence, restraint = self.frame_axes.T
        curve = self.expression.curve if self.expression is not None else None
        if curve is not None:
            warmth = np.maximum(curve[:, 0], .32 * curve[:, 1])
        else:
            warmth = self.expression.warmth if self.expression is not None else valence
        self.smile.apply(rows, windows, warmth, arousal, restraint,
                         self.coarticulator.last_clause_indices, self._corner_room)
        self.brows.apply(rows, windows, valence, arousal, restraint,
                         self.coarticulator.last_clause_indices)
        if self.expression is not None:
            self.expression.apply(rows, windows, self._corner_room, self._release_room)
        if self.phrase_timing is not None and len(rows):
            from runtime.phrase_expression_timing import load_phrase_timing_model

            corner_c, brow_c = self.phrase_timing.step(
                windows,
                self.coarticulator.last_syllable_indices,
                self.coarticulator.last_syllable_phases,
            )
            cfg = load_phrase_timing_model()
            mono_gain = float(cfg.get("monologue_gain", 0.48))
            # A warm ending must not recruit a smile in the preceding clause.
            warm_signal = np.maximum(warmth, valence)
            if curve is not None:
                opposing = np.maximum(0., curve[:, [2, 4, 5, 6]].max(axis=1) - curve[:, 0])
                neg_opposition = (opposing * (1. - curve[:, 13])) ** 2
            else:
                neg_opposition = self.expression.targets[-1] if self.expression is not None else 0.
                lexical = self.phrase_timing.lexical["warmth"]
                warm_signal = np.maximum(warm_signal, max(max(self.smile.clause_valences, default=0.),
                                                         .45 * np.max(lexical, initial=0.)))
            warm_gate = np.clip((warm_signal - .14) / .14, 0., 1.)
            enabled = (valence >= -.05) & (neg_opposition < .04) & (warm_gate > .02)
            if np.any(enabled):
                c_scale = mono_gain * enabled * warm_gate * (1. + .45 * warm_signal) * (1. - .72 * restraint)
                sm_slots = [FACE.index("mouthSmileLeft"), FACE.index("mouthSmileRight")]
                ck_slots = [FACE.index("cheekSquintLeft"), FACE.index("cheekSquintRight")]
                sq_slots = [FACE.index("eyeSquintLeft"), FACE.index("eyeSquintRight")]
                bl_slots = [FACE.index("eyeBlinkLeft"), FACE.index("eyeBlinkRight")]
                for i, row in enumerate(rows):
                    cd = float(corner_c[i]) * c_scale[i]
                    pos_c = min(0.85, max(0.0, cd) * 1.25) * float(self._corner_room[i])
                    neg_c = min(0.90, max(0.0, -cd) * 3.10)
                    sm_b = row[sm_slots]
                    sm_rel = sm_b - neg_c * float(min(sm_b[0], sm_b[1]))
                    row[sm_slots] = np.clip(sm_rel + (1.0 - sm_rel) * pos_c, 0.0, 1.0)

                    ck_pos = 0.48 * max(0.0, cd)
                    ck_b = row[ck_slots]
                    ck_rel = ck_b - 0.65 * neg_c * float(min(ck_b[0], ck_b[1]))
                    row[ck_slots] = np.clip(ck_rel + (1.0 - ck_rel) * ck_pos, 0.0, 1.0)

                    lid_shift = 0.18 * max(0.0, cd) * (1.0 - row[bl_slots])
                    row[sq_slots] = np.clip(row[sq_slots] + lid_shift, 0.0, 1.0)

            b_scale = 0.24 * (0.75 + 0.35 * np.maximum(0.0, arousal)) * (1.0 - 0.45 * restraint)
            bi_slot = FACE.index("browInnerUp")
            bo_slots = [FACE.index("browOuterUpLeft"), FACE.index("browOuterUpRight")]
            bd_slots = [FACE.index("browDownLeft"), FACE.index("browDownRight")]
            for i, row in enumerate(rows):
                bd = float(brow_c[i]) * b_scale[i]
                pos_b = max(0.0, bd)
                neg_b = min(0.45, max(0.0, -bd))
                if valence[i] < -0.18:
                    row[bd_slots] = np.clip(row[bd_slots] * (1.0 - 0.4 * neg_b) + (1.0 - row[bd_slots]) * (0.75 * pos_b), 0.0, 1.0)
                else:
                    row[bi_slot] = float(np.clip(row[bi_slot] * (1.0 - 0.35 * neg_b) + (1.0 - row[bi_slot]) * pos_b, 0.0, 1.0))
                    row[bo_slots] = np.clip(row[bo_slots] * (1.0 - 0.30 * neg_b) + (1.0 - row[bo_slots]) * (0.68 * pos_b), 0.0, 1.0)
            return corner_c
        return None

    def observed_frame(self, past_audio: np.ndarray, face: np.ndarray):
        """Refine the latest observed frame. Hold the last sample in future context slots."""
        last = len(past_audio) - 1
        if last < 0:
            raise ValueError("At least one observed audio frame is required")
        indices = (last + OFFSETS).clip(0, last)
        refined, tongue = self._refine_oral(past_audio[indices].reshape(1, -1), face[None, ORAL_SLICE])
        result = face.copy()
        result[ORAL_SLICE] = refined[0]
        self._apply_upper(result[None], past_audio[indices][None])
        return result, tongue[0], float(self._last_s_bi[0])

    def push_driven(self, audio, drive, *, final=False):
        """Advance the phonetic clock once, then condition H and V10 on those same centers."""
        return self.push_with_tongue(audio, np.empty((len(audio),0),dtype='f'), final, drive=drive)

    def push_with_tongue(self, audio: np.ndarray, track: np.ndarray, final: bool = False, *, drive=None) -> tuple[np.ndarray, np.ndarray]:
        audio = np.asarray(audio, dtype=np.float32)
        track = np.asarray(track, dtype=np.float32)
        if len(audio) != len(track):
            raise ValueError("Articulation requires one feature vector per motion frame")

        if (drive is None and self.session is None and self.tongue_model is None and not self.coarticulator.syllables and self.expression is None
                and self.valence == 0.0 and self.arousal == 0.0):
            # Pure passthrough fallback if ONNX model is disabled and no phonetic/emotion overrides are active
            if len(audio) == 0:
                empty_t = np.empty((0, TONGUE_DIM), dtype=np.float32)
                self.last_tongue = empty_t
                self.last_bilabial = np.empty(0, dtype=np.float32)
                self.last_apical = np.empty(0, dtype=np.float32)
                self.last_lateral = self.last_apical
                return track, empty_t
            indices = (np.arange(len(audio))[:, None] + OFFSETS[None, :]).clip(0, len(audio) - 1)
            phon = self.coarticulator.step_windows(audio[indices].reshape(len(audio), -1))
            t4 = phon["tongue4"]
            self.last_apical = np.zeros(len(t4), dtype=np.float32)
            self.last_lateral = self.last_apical
            self.last_tongue = t4
            self.last_bilabial = np.clip(phon["bilabial_stiffness"], 0.0, 1.0).astype(np.float32)
            return track, t4

        if len(audio):
            self.audio = np.concatenate((self.audio, audio))
            self.pending = track.copy() if self.pending is None else np.concatenate((self.pending, track))
        elif self.pending is None:
            empty_t = np.empty((0, TONGUE_DIM), dtype=np.float32)
            self.last_tongue = empty_t
            self.last_bilabial = np.empty(0, dtype=np.float32)
            self.last_apical = np.empty(0, dtype=np.float32)
            self.last_lateral = self.last_apical
            return track[:0], empty_t

        count = len(self.pending) if final else max(0, len(self.pending) - int(OFFSETS[-1]))
        if not count:
            empty_t = np.empty((0, TONGUE_DIM), dtype=np.float32)
            self.last_tongue = empty_t
            self.last_bilabial = np.empty(0, dtype=np.float32)
            self.last_apical = np.empty(0, dtype=np.float32)
            self.last_lateral = self.last_apical
            return self.pending[:0], empty_t

        centers = self.past + np.arange(count)
        indices = (centers[:, None] + OFFSETS[None, :]).clip(0, len(self.audio) - 1)
        windows = self.audio[indices].reshape(count, -1)

        phon = self.coarticulator.step_windows(windows)
        if drive is not None:
            from runtime.visible_speech import predict_travel
            phon["visible_travel"] = predict_travel(windows)
            if self.use_lip_support:
                phon["lip_support"] = predict_support(windows)
            ready = drive(self.audio[centers], phon)
        else:
            ready = self.pending[:count].copy()
        oral_refined, tongue4 = self._refine_oral(windows, ready[:, ORAL_SLICE], phon)
        if drive is not None and self.spoken_lips is not None and len(self.coarticulator.syllables) > 1:
            # Carry the acoustic prediction through the independent incisor pass.
            phon["lip_coverage"] = self.spoken_lips.coverage
        ready[:, ORAL_SLICE] = oral_refined
        phon["phrase_corners"] = self._apply_upper(ready, windows)
        if self.oral_detail is not None:
            self.oral_detail.apply(ready[:, :51], windows, phon, tongue4, self.last_apical,
                                   self.last_lateral, self.last_tip_height_mm)

        self.pending = self.pending[count:]
        self.past += count
        discard = max(0, self.past + int(OFFSETS[0]))
        if discard:
            self.audio = self.audio[discard:]
            self.past -= discard

        self.last_tongue = tongue4
        self.last_bilabial = self._last_s_bi
        return ready, tongue4

    def lip_offsets(self, face, seal, *, projection=None):
        if self.lip_projection is None:
            return None
        # A delayed release can span two analysis chunks. Use the targets
        # belonging to the actual face rows, never the last chunk by default.
        if projection is None:
            targets = self.projection_targets
            forward = self.oral_detail.lower_forward if self.oral_detail is not None else None
        else:
            targets, forward = projection
        depth = self.lip_projection.corrections(face, seal, targets)
        if forward is not None:
            # Preserve the projection model's range, contact and rounding priority.
            limit = self.lip_projection.model["max_control"]
            free = 1. - np.clip(np.maximum(seal, targets[:, 2]) / .42, 0., 1.)
            depth[:, 1] += np.minimum(forward * free, np.maximum(0., limit - depth[:, 1]))
        return depth

    def push(self, audio: np.ndarray, track: np.ndarray, final: bool = False) -> np.ndarray:
        ready, _ = self.push_with_tongue(audio, track, final=final)
        return ready


OralRefiner = JawRefiner


class NativeFaceAnchor:
    """Join adjacent 30 Hz targets while retaining bounded high-rate articulatory detail."""
    articulators = [i for i in range(ORAL_SLICE.start, ORAL_SLICE.stop) if not FACE[i].startswith(
        ("mouthSmile", "mouthFrown", "mouthDimple", "noseSneer"))]

    vertical = [FACE.index(name) for name in (
        "jawOpen", "mouthClose", "mouthLowerDownLeft", "mouthLowerDownRight",
        "mouthShrugLower", "mouthShrugUpper", "mouthUpperUpLeft", "mouthUpperUpRight")]

    def __init__(self):
        self.previous = None
        self.previous_vertical = None
        self.previous_free = 1.
        self.previous_tongue = None
        self.previous_apical = None
        self.previous_lateral = None
        self.previous_tip_height = None
        self.previous_depth = None
        self.depth_free = 1.
        # None selects causal reconstruction. An empty preview ends an utterance.
        self.preview = None

    def _following(self, key, centers, divisor=1.):
        if self.preview is None:
            return None
        rows = self.preview.get(key)
        if rows is None or not len(rows):
            return centers[-1]
        return np.asarray(rows[0], dtype=np.float32) / np.float32(divisor)

    def lip_forward(self, depth, seal, dental):
        """Use both 60 Hz ticks for travel while preserving the contact endpoint."""
        if depth is None:
            self.previous_depth = None
            return None
        centers = np.asarray(depth, dtype=np.float32)
        result = np.repeat(centers, 2, axis=0)
        if self.preview is None or not len(centers):
            return result
        prev = centers[0] if self.previous_depth is None else self.previous_depth
        prior = np.concatenate((prev[None], centers[:-1]))
        free = np.clip((.35 - np.maximum(seal, dental)) / .22, 0., 1.)
        weight = np.minimum(free, np.r_[self.depth_free, free[:-1]])
        result[::2] += .5 * weight[:, None] * (prior - centers)
        self.previous_depth = centers[-1].copy()
        self.depth_free = float(free[-1])
        return result

    def apical(self, target):
        frames, self.previous_apical = self._scalar_subframes(target, self.previous_apical, 0., "apical")
        return frames

    def tip_height_mm(self, target):
        if target is None:
            self.previous_tip_height = None
            return None
        frames, self.previous_tip_height = self._scalar_subframes(target, self.previous_tip_height, -1., "height", 8.)
        return 8. * frames

    def lateral(self, target):
        frames, self.previous_lateral = self._scalar_subframes(target, self.previous_lateral, -1., "lateral")
        return frames

    def _scalar_subframes(self, target, previous, lower, key, divisor=1.):
        centers = (np.asarray(target, dtype=np.float32).reshape(-1) / divisor).clip(lower, 1.)
        if not len(centers):
            return centers,previous
        prev = centers[0] if previous is None else previous
        room = np.minimum(abs(centers), 1.-abs(centers))
        following = self._following(key, centers, divisor)
        if following is not None:
            following = following.clip(lower, 1.)
        delta = subframe_slope(centers, prev, following).clip(-room, room)
        return np.column_stack((centers-delta, centers+delta)).ravel(),centers[-1]

    def tongue(self, native, refined):
        """Keep each 60 Hz pair centered on its measured/phonetic 30 Hz pose."""
        pairs = np.asarray(native, dtype=np.float32).reshape(-1, 2, TONGUE_DIM)
        center = np.asarray(refined, dtype=np.float32).reshape(-1, TONGUE_DIM)
        if len(pairs) != len(center):
            raise ValueError("Native tongue pairs must match the refined tongue frames")
        if not len(center):
            return center.copy()
        center = _hydrostat_constrain(center)
        previous = self.previous_tongue if self.previous_tongue is not None else center[0]
        following = self._following("tongue", center)
        if following is not None:
            following = _hydrostat_constrain(following[None])[0]
        slope = subframe_slope(center, previous, following)
        self.previous_tongue = center[-1].copy()
        native_delta = .5 * (pairs[:, 1] - pairs[:, 0])
        delta = slope + .25 * np.clip(native_delta - slope, -.025, .025)
        room = np.minimum(center, 1. - center)
        delta = delta.clip(-room, room)
        # Shrink the symmetric excursion at the joint elevation/drop and arch/retraction limits.
        # Both subframes and their mean then obey the same limits as the 30 Hz target.
        scale = np.ones(len(center), dtype=np.float32)
        for a, b, coeff, bound in ((3, 0, .72, 1.05), (3, 1, .72, 1.05), (1, 2, 1., 1.15)):
            margin = (bound - center[:, a] - coeff * center[:, b]).clip(min=0.)
            excursion = np.abs(delta[:, a] + coeff * delta[:, b])
            limit = np.divide(margin, excursion, out=np.ones_like(scale), where=excursion > 1.e-8)
            scale = np.minimum(scale, limit)
        delta *= scale[:, None]
        return np.stack((center - delta, center + delta), axis=1).reshape(-1, TONGUE_DIM)

    def apply(self, native, refined, seals):
        native = np.asarray(native, dtype=np.float32).reshape(-1, 2, len(FACE))
        center = np.asarray(refined, dtype=np.float32).reshape(-1, len(FACE)).clip(0, 1)
        if len(center) != len(native) or len(seals) != len(center):
            raise ValueError("Native 60 Hz face pairs must match the 30 Hz refinement")
        if not len(center):
            return native.reshape(0, len(FACE))
        residual = (native[:, 1] - native[:, 0]) * 0.5
        slots = self.articulators
        midpoints = center[:, slots]
        prior = self.previous if self.previous is not None else midpoints[0]
        slope = np.diff(midpoints, axis=0, prepend=prior[None]) * .25
        # Native expression and blink timing survive. Phonetic excursions must fit the refined trajectory.
        allowance = .008 + .30 * np.abs(slope)
        residual[:, slots] = slope + .65 * np.clip(residual[:, slots] - slope, -allowance, allowance)
        self.previous = midpoints[-1].copy()
        room = np.minimum(center, 1 - center)
        residual = np.clip(residual, -room, room)
        result = np.stack((center - residual, center + residual), axis=1)
        # The two halves of a 30 Hz step should share the travel. Centering
        # two samples around the new endpoint overshoots at reversals.
        # Reach the current target on the second tick, without extra lookahead.
        vertical = self.vertical
        end = center[:, vertical]
        last = self.previous_vertical if self.previous_vertical is not None else end[0]
        start = np.concatenate((last[None], end[:-1]))
        self.previous_vertical = end[-1].copy()
        free = np.clip((.35-np.asarray(seals))/.22, 0., 1.).astype('f')
        # A measured lip seal has its own boundary timing. Never average the
        # previous compression into the following release.
        weight = np.minimum(free, np.r_[self.previous_free, free[:-1]])[:, None]
        self.previous_free = float(free[-1])
        result[:, 0, vertical] += weight * (.5*(start+end)-result[:, 0, vertical])
        result[:, 1, vertical] += weight * (end-result[:, 1, vertical])
        contact = np.asarray(seals) > 0.5
        jaw, close = CHANNEL, FACE.index("mouthClose")
        result[contact, :, jaw] = np.minimum(result[contact, :, jaw], .15)
        result[contact, :, close] = np.maximum(result[contact, :, close], result[contact, :, jaw])
        return result.reshape(-1, len(FACE))
