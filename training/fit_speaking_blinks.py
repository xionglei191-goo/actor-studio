"""Fit a delivery readout to frozen sentence vectors and calibrate it to measured blink rates."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


def fit(samples, embeddings, rates):
    # A participant with many lines must not determine what an entire speaking task looks like.
    groups = [(row['delivery'], row['speaker']) for row in samples]
    if {role for role, _ in groups} != {'presentation', 'conversation'}:
        raise ValueError('Expected presentation and conversation samples')
    speaker_lines = Counter(groups)
    speakers = Counter(role for role, _ in speaker_lines)
    weights = [len(groups) / (2 * speakers[role] * speaker_lines[role, person]) for role, person in groups]
    x = np.stack([embeddings[row['id']] for row in samples]).astype(np.float64)
    if x.shape[1:] != (512,) or not np.isfinite(x).all():
        raise ValueError('Expected 512 finite frozen sentence features')
    y = [int(role == 'presentation') for role, _ in groups]
    model = LogisticRegression(C=5., max_iter=200, random_state=6011).fit(x, y, sample_weight=weights)

    # Measure the mean rate per speaker at each candidate scale using common random seeds.
    # Tiny reversals can occur when a finite recording ends during a blink.
    curve = np.asarray(rates['grid'], dtype=float)
    observed = float(rates['real_rate'])
    if (curve.ndim != 2 or curve.shape[1] != 2 or len(curve) < 2 or not np.isfinite(curve).all()
            or not np.isfinite(observed) or observed < 0 or (curve[:, 1] < 0).any()
            or not 0 < curve[0, 0] < curve[-1, 0] <= 1 or (np.diff(curve[:, 0]) <= 0).any()):
        raise ValueError('Invalid measured presentation rate or scale sweep')
    anchor = np.interp(observed, np.maximum.accumulate(curve[:, 1]), curve[:, 0])
    return dict(weight=model.coef_[0].astype(np.float32), intercept=np.float32(model.intercept_[0]),
                presentation_scale=np.float32(anchor))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path, help='JSON rows with id, speaker and delivery')
    parser.add_argument('embeddings', type=Path, help='NPZ mapping sample ID to a unit sentence vector')
    parser.add_argument('rates', type=Path, help='JSON with real_rate and grid of [scale, simulated rate]')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with np.load(args.embeddings, allow_pickle=False) as vectors:
        result = fit(json.loads(args.samples.read_bytes()), vectors, json.loads(args.rates.read_bytes()))
    np.savez_compressed(args.output, **result)
