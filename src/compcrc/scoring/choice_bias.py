"""HellaSwag L1 intercept calibration, fitted only on D_alloc.

Ridge .01 was fixed in development. Raw model outputs remain in the shared
cache; the prepared offline export contains the corrected policy inputs.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from compcrc.runtime.answer_protocols import restricted_probabilities


def correct_hellaswag_l1(*, manifest, samples, records, logits):
    letters = 'ABCD'
    ids = manifest.splits['D_alloc']
    x = np.array([[logits[sid][k] for k in letters] for sid in ids])
    y = np.array([letters.index(samples[sid].gold) for sid in ids])

    def objective(b):
        z = x + b
        probs = np.exp(z - logsumexp(z, axis=1, keepdims=True))
        probs[np.arange(len(y)), y] -= 1
        loss = np.mean(logsumexp(z, axis=1) - z[np.arange(len(y)), y])
        return loss + .01 * np.dot(b, b), probs.mean(axis=0) + .02 * b

    result = minimize(objective, np.zeros(4), jac=True, method='BFGS',
                      options={'gtol': 1e-8, 'maxiter': 1000})
    if not result.success:
        raise RuntimeError(f'HellaSwag L1 intercept fit failed: {result.message}')
    offsets = result.x - result.x.mean()
    for sid, rows in records.items():
        probabilities = restricted_probabilities(
            {k: float(logits[sid][k] + offsets[i]) for i, k in enumerate(letters)}, letters)
        answer = max(probabilities, key=probabilities.get)
        rows[0] = dict(raw_output=answer, answer=answer,
                       confidence=probabilities[answer], error=answer != samples[sid].gold)
    return tuple(float(v) for v in offsets)
