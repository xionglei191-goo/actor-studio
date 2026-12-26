"""Offline calibration of recorded motion for the studio portrait.

fit_response accepts pairs of 60 Hz drive features and 30 Hz measured lip gaps
on odd ticks. solve uses the complete sequence and must stay out of streaming.
Inputs to retarget are same-actor tracks, never the name of a target emotion.
The calibration belongs to the measured face, camera and smoothing settings.
"""

import numpy as np
from scipy.optimize import lsq_linear


def features(f, seal):
    x = np.asarray(f)
    return np.column_stack(
        [
            x[:, 24],
            x[:, 26],
            x[:, [43, 44]].mean(1),
            x[:, [33, 34]].mean(1),
            x[:, [47, 48]].mean(1),
            x[:, 37],
            np.clip(seal, 0, 1) * x[:, 24],
            np.ones(len(x)),
        ]
    )


def response(x, lag, alpha):
    ix = np.maximum(0, np.arange(len(x)) - lag)
    y = np.asarray(x, dtype=float)[ix]
    for i in range(1, len(x)):
        y[i] += alpha * (y[i - 1] - y[i])
    return y


def fit_response(pairs):
    """Fit a single nonnegative smoothing coefficient and delay across short clips."""
    X, Y = zip(*pairs, strict=True)
    for x, y in zip(X, Y, strict=True):
        if (
            y.ndim != 1
            or x.shape != (len(y) * 2, 8)
            or not len(y)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Each 30 Hz lip measurement requires two finite 60 Hz samples")
    best = None
    for lag in range(5):
        for alpha in np.arange(0, 0.91, 0.05):
            D = np.vstack([response(u, lag, alpha)[1::2] for u in X])
            y = np.concatenate(Y)
            lo = [0.2, -0.45, -0.06, -0.05, -0.05, -0.11, -0.65, -0.05]
            hi = [0.85, 0, 0.06, 0.24, 0.24, 0.08, 0, 0.04]
            theta = lsq_linear(D, y, bounds=(lo, hi)).x
            err = float(np.mean((D @ theta - y) ** 2) ** 0.5)
            if best is None or err < best[0]:
                best = (err, lag, float(alpha), theta)
    err, lag, a, b = best
    return dict(samples=len(y), rmse=err, lag_60hz=lag, feedback=a, weights=b)


def solve(m, g, face, seal):
    """Recover jaw motion for a short offline clip. The dense fit uses quadratic memory."""
    # Invert the fitted filter over the full track. Future frames are available only for replay.
    if len(g) < 3 or face.shape != (len(g), 51) or g.shape != (len(g), 7) or seal.shape != (len(g),):
        raise ValueError("Expected aligned face, geometry and seal tracks with at least three frames")
    if not (np.isfinite(g).all() and np.isfinite(face).all() and ((0 <= seal) & (seal <= 1)).all()):
        raise ValueError("Non-finite motion or out-of-range closure")
    n = len(g)
    v = np.array(m["weights"])
    A = response(np.eye(n), m["lag_60hz"], m["feedback"])
    x = features(face, seal)
    jaw = face[:, 24].copy()
    x[:, [0, 6]] = 0.0
    E = A * (v[0] + seal * v[6])
    u = A @ (x @ v)
    goal = np.clip(g[:, 5], 0, 0.34)
    slope = np.diff(np.eye(n), axis=0)
    bend = np.diff(slope, axis=0)
    D = np.vstack((E, 0.19 * np.eye(n), 0.14 * slope, 0.25 * bend))
    y = np.r_[goal - u, 0.19 * jaw, np.zeros(2 * n - 3)]
    # Contact and release are synchronized with the filtered movement.
    limit = 0.71 - 0.64 * seal
    return lsq_linear(D, y, bounds=(0.0, limit), method="bvls", tol=1e-8).x


def unit(v):
    return np.clip(v, 0.0, 1.0)


def correct(data, a, base):
    r = {k: v.copy() for k, v in data.items()}
    f = r["face"]
    g = r["geom"]
    knit = unit((a[4] - 0.18) / 2.55)
    inner = unit((a[1] - 0.38) / 2.45)
    f[:, 2] = 0.83 * inner * (0.50 + 0.50 * knit) + 0.20 * knit
    f[:, :2] = 0.16 * f[:, :2] + 0.39 * knit[:, None]
    f[:, 3:5] = 0.26 * f[:, 3:5] + 0.12 * a[2][:, None]
    f[:, 6:8] = 0.40 * unit(a[6] / 1.85)[:, None]
    f[:, 18:20] = 0.16 * f[:, 18:20] + 0.16 * unit(a[7] / 4)[:, None]
    ref = np.median(base["geom"][:30], 0)
    if len(g) < 30 or ref[3] <= 0 or ref[4] <= 0 or not np.isfinite(ref).all():
        raise ValueError("Missing neutral eye aperture or lip width")
    opening = g[:, 3] / ref[3]
    closed = unit((0.63 - opening) / 0.49)
    f[:, 8:10] = np.maximum(closed[:, None], 0.65 * unit(f[:, 8:10] - 0.16))
    f[:, 20:22] += 0.12 * unit((opening - 0.65) / 0.38)[:, None]
    # Measured interocular distance is the unit of lip displacement.
    width = g[:, 4] / ref[4]
    gap = g[:, 5]
    purse = unit((1.0 - width) / 0.20)
    f[:, 37] *= 0.10 + 0.64 * purse
    f[:, 31] *= 0.32 + 0.68 * purse
    f[:, 24] = np.clip(0.58 * f[:, 24] + 1.31 * gap - 0.012, 0, 0.69)
    f[:, 26] = np.minimum(f[:, 26], 0.5 * f[:, 24])
    f[:, 43:45] = (0.93 * f[:, 43:45] + 0.14 * unit(a[12] / 3)[:, None]) * (1.0 - 0.75 * knit[:, None])
    f[:, 29:31] = 0.50 * f[:, 29:31] + 0.40 * unit(a[15] / 2.15)[:, None]
    r["face"] = unit(f)
    r["head"] = np.clip(r["head"] * np.array([1.65, 1.6, 1.5]), -0.50, 0.50)
    return r


def retarget(m, source, units, base):
    """Map a recording to the portrait, with a separate neutral reference.

    Input arrays are sampled at 60 Hz. The 51 face coefficients are in rig
    order, geom follows tools.measure_emotional_speech.face_geometry, and head
    contains rotation vectors in rig axes. units maps OpenFace AU numbers to
    intensity vectors. The first half second of base must be a neutral rest.
    """
    n = len(source["face"])
    for k in (1, 2, 4, 6, 7, 12, 15):
        if (
            k not in units
            or np.shape(units[k]) != (n,)
            or not np.all(np.isfinite(units[k]) & (units[k] >= 0))
        ):
            raise ValueError(f"Expected aligned nonnegative AU{k:02d} intensities")
    if source["head"].shape != (n, 3) or not np.isfinite(source["head"]).all():
        raise ValueError("Expected a finite head rotation vector per sample")
    r = correct(source, units, base)
    a = units
    f = r["face"]
    # Rig browDown contains two controls. Its vertical component is
    # cancelled at 0.55 per unit of browInnerUp. Use the joint AU evidence.
    co = unit(np.sqrt(a[1] * a[4]) / 1.96)
    f[:, 2] = np.maximum(f[:, 2], co)
    f[:, :2] = np.maximum(f[:, :2], (0.71 * co)[:, None])
    f[:, 3:5] *= 1.0 - co[:, None]
    # Depressor and corner pull often co-fire in open speech. Require
    # support from the cheek/low corrugator before treating it as a smile.
    support = unit(a[6] / 1.35)
    f[:, 43:45] *= (1.0 - co * (1.0 - 0.25 * support))[:, None]
    f[:, 29:31] = np.maximum(f[:, 29:31], (0.64 * unit((a[15] - 0.08) / 0.8) * co)[:, None])
    g = r["geom"]
    seal = unit((0.023 - g[:, 5]) / 0.016)
    f[:, 24] = solve(m, g, f, seal)
    return r
