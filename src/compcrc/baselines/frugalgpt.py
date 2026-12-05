"""Fixed L1/L2/L3 FrugalGPT-style cascade with native, untrained scores.

Conditional quantile grid plus Nelder-Mead follows the official FrugalGPT
optimizer. Fixed order and native confidence are the project's adaptations.
"""

from dataclasses import asdict

import numpy as np
from scipy.optimize import brute, fmin

from compcrc.datasets import stable_hash
from compcrc.execution.ordered_cascade import validate_inputs, simulate_ordered


def conditional_thresholds(scores, quantiles):
    """Threshold each nonterminal on samples that actually reach that stage."""
    remaining = np.ones(scores.shape[1], dtype=bool)
    thresholds = []
    for k, q in enumerate(np.clip(quantiles, 0., 1.)):
        # With strict acceptance, the minimum-score samples always continue,
        # even for q=0, so the conditional subset stays nonempty.
        threshold = float(np.quantile(scores[k, remaining], q))
        thresholds.append(threshold)
        remaining &= scores[k] <= threshold
    return tuple(thresholds)


def fit_frugal(outputs, costs, *, sample_ids, reference_cost, cost_ratio_cap):
    stages, ids = validate_inputs(outputs, sample_ids)
    scores = np.array([[v.confidence for v in stage] for stage in stages])
    correct = np.array([[not v.error for v in stage] for stage in stages])
    budget = reference_cost * cost_ratio_cap
    best = None
    count = feasible_count = 0

    def objective(quantiles):
        nonlocal best, count, feasible_count
        count += 1
        # Match the upstream optimizer's ordered quantile search space.
        if np.any(np.diff(quantiles) < 0):
            return 10000.
        thresholds = conditional_thresholds(scores, quantiles)
        first = scores[0] > thresholds[0]
        second = ~first & (scores[1] > thresholds[1])
        last = ~first & ~second
        # Always return the last answer, including confidence zero. This also
        # charges every call, consistently with deployment (upstream predict).
        total_correct = int(correct[0, first].sum() + correct[1, second].sum() + correct[2, last].sum())
        average_cost = (costs.weights[0] + (~first).sum() * costs.weights[1] / len(ids)
                        + last.sum() * costs.weights[2] / len(ids))
        if average_cost > budget:
            return 10000.
        feasible_count += 1
        candidate = (-total_correct, float(average_cost), thresholds, tuple(map(float, np.clip(quantiles, 0., 1.))))
        if best is None or candidate < best:
            best = candidate
        return -float(total_correct)

    if costs.weights[0] <= budget:
        brute(objective, [(1e-5, 1-1e-5)] * 2, Ns=40,
              finish=fmin, full_output=True)
    search = {'candidate_count': count, 'feasible_count': feasible_count,
              'optimizer': 'conditional_quantile_brute_nelder_mead', 'quantile_grid_size': 40,
              'quantile_constraint': 'q1_le_q2', 'budget': budget}
    if best is None:
        return None, search
    _, _, thresholds, quantiles = best
    result = simulate_ordered(stages, costs, sample_ids=ids, order=(0, 1, 2),
                              thresholds=thresholds, strict=True)
    policy = {'order': (0, 1, 2), 'thresholds': thresholds, 'quantiles': quantiles,
              'design_accuracy': result.accuracy, 'design_average_cost': result.average_cost,
              'selection': 'max_accuracy_under_budget_then_min_cost_then_thresholds',
              'version': 'frugalgpt-style-no-training-v4', 'scorer': 'compcrc_native_confidence',
              'reference_cost': reference_cost, 'cost_ratio_cap': cost_ratio_cap,
              'cascade_depth': 3, 'accept_boundary': 'strict_gt',
              'optimizer': search['optimizer'], 'quantile_grid_size': 40,
              'design_hash': stable_hash({'ids': ids, 'outputs': [[asdict(v) for v in s] for s in stages]})}
    return policy, search


def simulate_frugal(policy, outputs, costs, *, sample_ids):
    return simulate_ordered(outputs, costs, sample_ids=sample_ids, order=policy['order'],
                            thresholds=policy['thresholds'], strict=True)
