"""Local contact constraints for the studio portrait after expression composition."""

import numpy as np

from runtime.rig import FACE
from runtime.visible_speech import smoothstep

# Least-squares response of this portrait in mm. 1,856 independent rig poses,
# minimum signed separation in 17 transverse sections of the upper incisor span.
# Column 0: lower lip to enamel. Column 1: lower lip to upper lip.
# Positive means clearance. Paired controls contribute their average.
_RESPONSE = {
    "cheekPuff": (-0.595, -0.228),
    "jawForward": (1.931, -0.626),
    "jaw": (1.915, -0.130),
    "jawOpen": (2.178, 10.434),
    "mouthClose": (-0.332, -2.319),
    "mouthFunnel": (8.904, 12.081),
    "mouthPucker": (6.171, -1.936),
    "mouthRollLower": (-1.065, 0.798),
    "mouthRollUpper": (0.146, 0.672),
    "mouthShrugLower": (-1.865, -4.294),
    "mouthShrugUpper": (-0.142, 3.575),
    "mouthDimple": (-0.568, -0.274),
    "mouthFrown": (0.379, -0.143),
    "mouthLowerDown": (1.520, 3.629),
    "mouthPress": (1.026, -0.361),
    "mouthSmile": (-1.527, -0.120),
    "mouthStretch": (-0.005, 0.976),
    "mouthUpperUp": (-0.039, 1.340),
    "mouthLeft": (1.270, -0.129),
    "mouthRight": (0.596, 0.141),
}


def _linear_weights():
    weights = np.zeros((len(FACE), 2), dtype=np.float32)
    for channel, response in _RESPONSE.items():
        if channel in FACE:
            weights[FACE.index(channel)] = response
        else:
            for side in ("Left", "Right"):
                weights[FACE.index(channel + side)] = np.asarray(response) * 0.5
    return weights


_LINEAR = _linear_weights()
_JAW = FACE.index("jawOpen")
_SMILE = [FACE.index("mouthSmile" + s) for s in ("Left", "Right")]
_ROLL, _RAISE, _FUNNEL, _PUCKER = _SLOTS = [
    FACE.index("mouth" + name) for name in ("RollLower", "ShrugLower", "Funnel", "Pucker")
]
_QUADRATIC = np.array(
    [
        [33.170, 27.691],
        [-8.014, -0.857],
        [1.228, -0.163],
        [-11.681, 1.651],
        [-4.577, -4.188],
    ],
    dtype=np.float32,
)


# Per-pose limits in the same order as _SLOTS. These are alternative
# directions within one budget even if both constraints become active.
_APPROACH = np.array([0.105, 0.080, -0.026, -0.018], dtype=np.float32)
_RELEASE = np.array([-0.105, -0.100, 0.073, 0.064], dtype=np.float32)
_LOOSEN = np.array([0.035, -0.100, 0.035, -0.048], dtype=np.float32)
_MIN_STEP = np.minimum.reduce([_APPROACH, _RELEASE, _LOOSEN])
_MAX_STEP = np.maximum.reduce([_APPROACH, _RELEASE, _LOOSEN])
_LIP_ROOM_MM = 0.26


def contact_clearance_mm(face):
    """Estimate both clearances only near the labiodental pose of this rig."""
    jaw, pucker = face[:, _JAW], face[:, _PUCKER]
    smile = face[:, _SMILE].mean(1)
    terms = np.column_stack(
        (jaw * jaw, pucker * pucker, smile * smile, jaw * smile, face[:, _FUNNEL] * smile)
    )
    return (face @ _LINEAR + terms @ _QUADRATIC + np.array([0.831, 0.120], dtype=np.float32)).T


def fit_labiodental_contact(face, phonetics, seal, *, subframes=1):
    """Adjust a finished face track in place. No state, lookahead or new contacts."""
    effort = phonetics.get("labiodental_stiffness")
    if effort is None or not np.any(effort > 0.38):
        return
    # The phonetic clock owns onset and release. Give priority to a seal or
    # a rounding glide even if the frication detector still has support.
    closure = np.maximum(seal, phonetics["bilabial_stiffness"])
    weight = (
        smoothstep((effort - 0.38) / 0.38)
        * smoothstep(phonetics["speech_gate"] / 0.55)
        * (1.0 - smoothstep(closure / 0.25))
        * (1.0 - smoothstep((phonetics["rounding_stiffness"] - 0.20) / 0.36))
    )
    weight = np.repeat(weight, subframes)
    weight *= (
        smoothstep((face[:, _ROLL] - 0.35) / 0.10)
        * smoothstep((face[:, _RAISE] - 0.25) / 0.10)
        * (1.0 - smoothstep((face[:, _JAW] - 0.13) / 0.035))
        * (1.0 - smoothstep((np.maximum(face[:, _PUCKER], face[:, _FUNNEL]) - 0.145) / 0.035))
    )
    active = weight > 0
    if not active.any():
        return

    pose = face[active]
    gap, opening = contact_clearance_mm(pose)
    # The high tail of the fitted gap error grows by about 0.09 mm for
    # broad smiles and at the ends of the jaw range. Widen the safety
    # margin without increasing the budget for the lower lip.
    spread = smoothstep((pose[:, _SMILE].mean(1) - 0.10) / 0.20)
    travel = smoothstep((np.abs(pose[:, _JAW] - 0.09) - 0.015) / 0.03)
    margin = 0.09 * np.maximum(spread, travel)
    error = gap - np.clip(gap, 0.16 + margin, 0.20 + margin)
    trial = pose.copy()
    step = np.where(error[:, None] > 0.0, _APPROACH, _RELEASE)
    trial[:, _SLOTS] = np.clip(pose[:, _SLOTS] + step, 0.0, 1.0)
    proposed, remaining = contact_clearance_mm(trial)
    amount = np.minimum(1.0, np.abs(error) / np.maximum(1e-6, np.abs(gap - proposed)))

    # Limit approach by the independent lip margin. If the expression has
    # already squeezed the lips shut, ease the chin and relax pursing while
    # retaining the lower roll. This is separate from moving away from enamel.
    tightening = opening - remaining
    room = np.maximum(0.0, opening - _LIP_ROOM_MM)
    amount = np.where(tightening > 0.0, np.minimum(amount, room / np.maximum(tightening, 1e-6)), amount)
    delta = amount[:, None] * (trial[:, _SLOTS] - pose[:, _SLOTS])
    cramped = opening < _LIP_ROOM_MM
    if cramped.any():
        loose = pose[cramped].copy()
        loose[:, _SLOTS] = np.clip(loose[:, _SLOTS] + _LOOSEN, 0.0, 1.0)
        _, available = contact_clearance_mm(loose)
        need = _LIP_ROOM_MM - opening[cramped] + amount[cramped] * tightening[cramped]
        fraction = np.clip(need / np.maximum(available - opening[cramped], 1e-6), 0.0, 1.0)
        delta[cramped] += fraction[:, None] * (loose[:, _SLOTS] - pose[cramped][:, _SLOTS])
    delta = np.clip(delta, _MIN_STEP, _MAX_STEP)
    pose[:, _SLOTS] = np.clip(pose[:, _SLOTS] + weight[active, None] * delta, 0.0, 1.0)
    face[active] = pose
