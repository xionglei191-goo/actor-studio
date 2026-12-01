"""Refit the Mandarin dental-display probability from the synchronized optical feature table."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit(x, y, raw_weights, speakers, regularization=.18):
    w = raw_weights.copy()
    for person in np.unique(speakers):
        mask = speakers == person
        w[mask] /= w[mask].sum()
    w /= w.sum()
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x-mean)**2, axis=0, weights=w)).clip(.065)
    z = np.column_stack((((x-mean)/scale).clip(-4., 4.), np.ones(len(x))))

    def cost(v):
        score = z @ v
        grad = z.T @ ((expit(score)-y)*w)
        grad[:-1] += regularization*v[:-1]
        value = w @ (np.logaddexp(0., score)-y*score) + .5*regularization*(v[:-1]@v[:-1])
        return value, grad

    result = minimize(cost, np.zeros(z.shape[1]), method='L-BFGS-B', jac=True,
                      options={'ftol': 1.e-12, 'maxiter': 150})
    if not result.success:
        raise RuntimeError(result.message)
    return dict(mean=mean.astype('f'), scale=scale.astype('f'),
                w=result.x[:-1].astype('f'), b=np.float32(result.x[-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training_features', type=Path)
    parser.add_argument('dose', type=Path, help='Frozen actuator onset, width and gain in JSON')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    import json
    dose = json.loads(args.dose.read_text(encoding='utf8'))
    with np.load(args.training_features, allow_pickle=False) as d:
        fit_params = fit(d['x'], d['y'].astype(float), d['weight'], d['speaker'])
    thresholds = {k: np.array(dose[k], dtype='f') for k in ('onset','width','gain')}
    np.savez_compressed(args.output, version=np.array(1), **fit_params, **thresholds)


if __name__ == '__main__':
    main()
