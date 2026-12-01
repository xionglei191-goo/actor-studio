"""Calibrated bilateral transfer from V9/V10 muscles to smile and cheek controls."""

import numpy as np

from physics.muscle_atlas import MUSCLE_INDEX
from runtime.rig import FACE


# Residual weights fitted to the recorded face and native speech outputs. The first
# two rows use the existing projected curves; the others use same-side muscles.
# Both sides share this fit. A zero intercept preserves the neutral face.
_COEFFICIENTS = (
    ("mouthSmile",                  -0.60581463,  0.04232210),
    ("cheekSquint",                  0.20884858, -0.18603097),
    ("zygomaticus_major",            0.34520869,  0.13784726),
    ("zygomaticus_minor",            0.08362016, -0.79369133),
    ("levator_anguli_oris",          0.24574250, -0.16959168),
    ("depressor_anguli_oris",       -0.12210203,  0.04003030),
    ("buccinator",                   0.14199085,  0.18176813),
    ("risorius",                     0.21716990,  0.03504174),
    ("orbicularis_oculi_orbital",   -0.35622231,  0.10250582),
    ("orbicularis_oculi_palpebral",  0.38524332,  0.30842813),
    ("levator_labii_superioris",     0.11260401,  0.25282763),
    ("orbicularis_oris_upper",       0.00072820, -0.09594629),
    ("orbicularis_oris_lower",      -0.07214000,  0.01904708),
)
_WEIGHTS = np.asarray([row[1:] for row in _COEFFICIENTS], dtype=np.float32)
EXPRESSION_CHANNELS = np.asarray([[FACE.index(name + side) for name, *_ in _COEFFICIENTS[:2]]
                                  for side in ("Left", "Right")])
_MUSCLE_COLUMNS = np.asarray([[MUSCLE_INDEX[name + "_" + side] for name, *_ in _COEFFICIENTS[2:]]
                              for side in ("L", "R")])


def expression_features(face: np.ndarray, muscles: np.ndarray) -> np.ndarray:
    """Gather the same 13 features per side for offline fitting and streaming."""
    return np.concatenate((face[:, EXPRESSION_CHANNELS], muscles[:, _MUSCLE_COLUMNS]), axis=-1)


def calibrate_expression_curves(face: np.ndarray, muscles: np.ndarray) -> None:
    """Update the four calibrated columns in a freshly projected sequence."""
    features = expression_features(face, muscles)
    face[:, EXPRESSION_CHANNELS] = np.clip(features[..., :2] + features @ _WEIGHTS, 0.0, 1.0)
