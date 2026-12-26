"""Short-range coordination of jaw release, lip support and native tongue travel."""

import numpy as np

from runtime.rig import FACE
from runtime.visible_speech import portrait_aperture, shift_pair, smoothstep


_JAW = FACE.index("jawOpen")
_CLOSE = FACE.index("mouthClose")
_CHIN = FACE.index("mouthShrugLower")
_ROLL = FACE.index("mouthRollLower")
_DEPRESS = FACE.index("mouthLowerDownLeft")
_LIFT = FACE.index("mouthUpperUpLeft")
_PRESS = FACE.index("mouthPressLeft")
_ROUND = [FACE.index("mouthFunnel"), FACE.index("mouthPucker")]


def coordinate_release(face, rows, count, samples):
    """Use the existing preview, never borrowing motion across a lip contact.

    Only the emitted prefix may be written. Durations are in 30 Hz analysis
    intervals, including on the path with two face samples per interval.
    """
    n = count * samples
    if not n:
        return

    def expand(key):
        return np.repeat(rows[key], samples)

    pressure = np.maximum.reduce((expand("seal"), expand("bilabial_stiffness"),
                                  face[:, _PRESS:_PRESS + 2].max(axis=1)))
    dental = np.maximum(expand("labiodental_stiffness"), face[:, _ROLL])
    gate = smoothstep((expand("speech_gate") - .05) / .50)
    gate *= 1. - smoothstep((pressure - .17) / .18)
    gate *= 1. - smoothstep((dental - .09) / .25)
    gate *= 1. - smoothstep((face[:, _CLOSE] - .20) / .21)
    gate *= smoothstep((face[:, _JAW] - .025) / .08)

    # Each reach is limited by the weakest intervening sample. Clamping the
    # endpoint locally is important at the final flush and after cancellations.
    idx = np.arange(n)
    reach = gate[:n].copy()
    prediction = np.zeros((n, 5), dtype=np.float32)
    current = face[:n]
    group = np.column_stack((face[:, _JAW], face[:, _CHIN],
                             face[:, _DEPRESS:_DEPRESS + 2].mean(axis=1),
                             face[:, _LIFT:_LIFT + 2].mean(axis=1),
                             face[:, _ROUND].max(axis=1)))
    for step in range(1, 2 * samples + 1):
        ahead = np.minimum(idx + step, len(face) - 1)
        reach = np.minimum(reach, gate[ahead])
        if step % samples == 0:
            w = .59 if step == samples else .16
            prediction += (w * reach[:, None]) * (group[ahead] - group[:n])

    jaw, chin, depress, lift, rounding = prediction.T
    # Let the mandible prepare first. The lip stays supported when rounding
    # starts while the blade is still raised. No change at a sustained pose.
    rounding_now = group[:n, 4]
    ring = smoothstep((rounding_now + .8 * np.maximum(rounding, 0.) - .15) / .33)
    blade = np.repeat(rows["tongue"][:, 1], samples)[:n]
    tip = np.repeat(rows["apical"], samples)[:n]
    # Let the rig's existing rounded-mouth response take over as the jaw
    # opens or the lip is already supported. Do not stack two full lifts.
    near = 1. - smoothstep((current[:, _JAW] - .15) / .11)
    low = 1. - smoothstep((current[:, _CHIN] - .12) / .14)
    room = near * low
    free = 1. - smoothstep((tip - .06) / .27)
    travel = 1. - .90 * ring * (1. - room)
    release = ring * room * free * gate[:n] * smoothstep(jaw / .035)
    support = release * (.13 + .092 * smoothstep((blade - .04) / .24))
    support *= smoothstep((portrait_aperture(current) - .022) / .034)

    current[:, _JAW] += np.clip(travel * jaw + .087 * release, -.042, .11)
    current[:, _CHIN] = np.clip(current[:, _CHIN] + np.clip(.62 * travel * chin, -.042, .070) + support, 0., 1.)
    shift_pair(current, _DEPRESS, np.clip(.60 * travel * depress, -.060, .038) - .40 * support)
    shift_pair(current, _LIFT, np.clip(.58 * travel * lift, -.055, .070) + .5 * support)


def subframe_slope(center, previous, following):
    """Symmetric subframe travel about each measured 30 Hz target.

    A centered difference lets us brake before a reversal. Both samples
    keep their measured mean. Without preview use the legacy one-sided slope.
    """
    incoming = np.diff(center, axis=0, prepend=np.asarray(previous)[None])
    if following is None:
        return .25 * incoming
    outgoing = np.diff(center, axis=0, append=np.asarray(following)[None])
    return (incoming + outgoing) / 6.
