"""FrugalGPT-style budgeted cascade search using CompCRC's native confidence.

No model or scorer training. Based on Chen et al., arXiv:2305.05176 and
legacy LLMChain's ordered budgeted cascade, with the user's explicit no-training
adaptation. This is not the paper's trained text-scorer reproduction.
"""

from dataclasses import asdict
from itertools import permutations, product

from compcrc.core.threshold_grid import threshold_grid
from compcrc.datasets import stable_hash
from compcrc.execution.ordered_cascade import validate_inputs, simulate_ordered


def fit_frugal(outputs, costs, *, sample_ids, reference_cost, cost_ratio_cap, grid_size, max_depth):
    # Vectorized exhaustive search on the configured compact grid; correctness
    # and cost are accessed only on design, never on certification or Test.
    import numpy as np
    stages, ids = validate_inputs(outputs, sample_ids)
    if type(max_depth) is not int or max_depth not in (1, 2, 3):
        raise ValueError('max_depth must be 1, 2 or 3')
    scores = tuple(tuple(v.confidence for v in stage) for stage in stages)
    grids = [tuple(sorted({-1e-12, *threshold_grid(s, grid_size=grid_size)})) for s in scores]
    correct = np.array([[not v.error for v in stage] for stage in stages])
    accept = [{t: np.array(s) > t for t in grid} for s, grid in zip(scores, grids)]
    best, best_key = None, None
    count = feasible_count = 0
    for depth in range(1, max_depth + 1):
        for order in permutations(range(3), depth):
            for thresholds in product(*(grids[k] for k in order[:-1])):
                count += 1
                remaining = np.ones(len(ids), dtype=bool)
                total_correct, total_cost = 0, 0.
                for position, k in enumerate(order):
                    total_cost += int(remaining.sum()) * costs.weights[k]
                    stopped = remaining if position == depth - 1 else remaining & accept[k][thresholds[position]]
                    total_correct += int((stopped & correct[k]).sum())
                    remaining = remaining & ~stopped
                average_cost = total_cost / len(ids)
                if average_cost > reference_cost * cost_ratio_cap:
                    continue
                feasible_count += 1
                key = (-total_correct, average_cost, order, thresholds)
                if best_key is None or key < best_key:
                    best_key = key
                    best = {'order': order, 'thresholds': thresholds,
                            'design_accuracy': total_correct / len(ids), 'design_average_cost': average_cost}
    if best is None:
        return None, {'candidate_count': count, 'feasible_count': feasible_count}
    policy = {**best, 'version': 'frugalgpt-style-no-training-v1', 'scorer': 'compcrc_native_confidence',
              'reference_cost': reference_cost, 'cost_ratio_cap': cost_ratio_cap,
              'max_depth': max_depth, 'grid_size': grid_size, 'accept_boundary': 'strict_gt',
              'design_hash': stable_hash({'ids': ids, 'outputs': [[asdict(v) for v in s] for s in stages]})}
    return policy, {'candidate_count': count, 'feasible_count': feasible_count}


def simulate_frugal(policy, outputs, costs, *, sample_ids):
    return simulate_ordered(outputs, costs, sample_ids=sample_ids, order=policy['order'],
                            thresholds=policy['thresholds'], strict=True)
