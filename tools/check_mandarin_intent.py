"""Evaluate the deployed text router, including prototype and abstention decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from runtime.action_director import ActionDirector
from runtime.phrase_intent import route_keys
from runtime.semantics import Semantics
from runtime.v9_performance import PLUTCHIK_NAMES, affect_vector_from_plan
from training.fit_mandarin_intent import NAMES, ROLES, corpus, encode


LABELS = tuple(PLUTCHIK_NAMES) + ('neutral',)


class EvaluationEncoder:
    """Batch only the transcript embeddings. Fall back to live BGE for other prompts."""
    def __init__(self, lines, vectors):
        self.mapping = dict(zip(lines, vectors, strict=True))
        self.encoder = Semantics()

    def encode(self, text, history=''):
        if not history and text in self.mapping:
            return self.mapping[text]
        return self.encoder.encode(text, history)


def evaluate(encoder, rows):
    director = ActionDirector(encoder)
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for text, expected in rows:
        plan = director.direct(text, '', embedding=encoder.encode(text, ''))
        baseline = affect_vector_from_plan(plan)
        vector = route_keys(encoder, text, baseline, plan.confidence)[0][1]
        predicted = int(np.argmax(vector[:8])) if vector[:8].any() else LABELS.index('neutral')
        matrix[LABELS.index(expected), predicted] += 1
    present = matrix.sum(1) > 0
    f1 = 2 * matrix.diagonal() / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
    return dict(count=int(matrix.sum()), accuracy=float(matrix.trace()/matrix.sum()),
                macro_f1=float(f1[present].mean()), confusion=matrix.tolist())


def check():
    groups = {'dev': [], 'test': []}
    for role, line, label in corpus():
        if role != ROLES[0]:
            groups['dev' if role == ROLES[1] else 'test'].append((line, NAMES[label]))
    lines = [text for group in groups.values() for text, _ in group]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder = EvaluationEncoder(lines, encode(lines, device))
    return dict(labels=LABELS, **{name: evaluate(encoder, rows) for name, rows in groups.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = check()
    args.output.write_text(json.dumps(result, indent=2), encoding='utf8')
    for subset in ('dev', 'test'):
        print(subset, result[subset]['accuracy'], result[subset]['macro_f1'])
