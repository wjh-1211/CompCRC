"""Exhaustive three-stage search at fixed budgets on D_alloc."""

from collections import Counter
from dataclasses import dataclass
from math import fsum

from compcrc.core.routing import _three
from compcrc.core.screening import validate_budgets
from compcrc.core.stage import _threshold, _vector
from compcrc.execution.simulation import SimulationResult, simulate_cascade


@dataclass(frozen=True)
class JointSearchResult:
    thresholds: tuple[float, ...] | None
    selected: SimulationResult | None
    enumerated_count: int
    feasible_count: int
    rejection_counts: tuple[tuple[str, int], ...]


def joint_search(outputs, grids, costs, *, sample_ids, local_budgets,
                 global_budget, reference, rho_max, objective='min_cost') -> JointSearchResult:
    if objective not in {'min_cost', 'max_accuracy'}:
        raise ValueError('Unknown joint search objective')
    budgets, alpha = validate_budgets(local_budgets, global_budget)
    grids = tuple(tuple(sorted(set(_threshold(v, "grid threshold")
                                  for v in _vector(grid, "grid"))))
                  for grid in _three(grids, "grids"))
    outputs = tuple(tuple(stage) for stage in _three(outputs, "outputs"))
    sample_ids = tuple(sample_ids)
    # Validate once through the public simulator, then evaluate the exhaustive
    # grid with array masks. No per-combination dataclass/trace construction.
    # The winning policy is materialized by the same public simulator below.
    import numpy as np
    from compcrc.execution.costs import _price
    _price(rho_max, 'rho_max', positive=True)
    _price(reference.average_cost, 'reference.average_cost', positive=True)
    baseline = simulate_cascade(outputs, tuple(grid[0] for grid in grids), costs, sample_ids=sample_ids)
    baseline.cost_ratio(reference)  # identical samples, order and cost units
    n = len(sample_ids)
    scores = np.array([[v.confidence for v in stage] for stage in outputs])
    errors = np.array([[v.error for v in stage] for stage in outputs])
    fallback_error = errors[np.argmax(scores, axis=0), np.arange(n)]
    last_gates = scores[2][None, :] >= np.array(grids[2])[:, None]
    call_cost = (costs.weights[0], fsum(costs.weights[:2]), fsum(costs.weights))
    thresholds, key = None, None
    rejected = Counter()
    enumerated = feasible = 0
    for t1 in grids[0]:
        a1 = scores[0] >= t1
        r2 = ~a1
        for t2 in grids[1]:
            a2 = r2 & (scores[1] >= t2)
            r3 = r2 & ~a2
            a3 = last_gates & r3[None, :]
            counts = (int(a1.sum()), int(a2.sum()), a3.sum(axis=1))
            m1, m2 = int((a1 & errors[0]).sum()), int((a2 & errors[1]).sum())
            m3 = (a3 & errors[2]).sum(axis=1)
            # Match CostModel.query_costs + simulator fsum exactly, including
            # rounded API weights; no budget epsilon or changed tie ordering.
            average_cost = fsum(call_cost[0] if first else call_cost[1] if second else call_cost[2]
                                for first, second in zip(a1, a2)) / n
            ratio = average_cost / reference.average_cost
            final_error = ((a1 & errors[0]) | (a2 & errors[1]))[None, :] | (a3 & errors[2]) | ((r3[None, :] & ~a3) & fallback_error)
            accuracies = (n - final_error.sum(axis=1)) / n
            for j, t3 in enumerate(grids[2]):
                contributions = (m1 / n, m2 / n, int(m3[j]) / n)
                reasons = []
                for k, (count, risk, budget) in enumerate(zip((counts[0], counts[1], int(counts[2][j])), contributions, budgets), 1):
                    if not count:
                        reasons.append(f'zero_accept:L{k}')
                    if risk > budget:
                        reasons.append(f'local_risk:L{k}')
                if fsum(contributions) > alpha:
                    reasons.append('global_risk')
                if accuracies[j] < reference.accuracy:
                    reasons.append('accuracy')
                if ratio > rho_max:
                    reasons.append('cost_ratio')
                enumerated += 1
                if reasons:
                    rejected.update(reasons)
                    continue
                feasible += 1
                ts = (t1, t2, t3)
                candidate_key = ((average_cost, ts) if objective == 'min_cost'
                                 else (-float(accuracies[j]), average_cost, ts))
                if key is None or candidate_key < key:
                    key, thresholds = candidate_key, ts
    selected = (simulate_cascade(outputs, thresholds, costs, sample_ids=sample_ids)
                if thresholds is not None else None)
    return JointSearchResult(thresholds, selected, enumerated, feasible, tuple(sorted(rejected.items())))
