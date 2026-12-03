"""Exhaustive three-stage search at fixed budgets on D_alloc."""

from collections import Counter
from dataclasses import dataclass
from itertools import product

from compcrc.core.routing import _three
from compcrc.core.screening import screen_candidate, validate_budgets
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
                 global_budget, reference, rho_max) -> JointSearchResult:
    budgets, alpha = validate_budgets(local_budgets, global_budget)
    grids = tuple(tuple(sorted(set(_threshold(v, "grid threshold")
                                  for v in _vector(grid, "grid"))))
                  for grid in _three(grids, "grids"))
    outputs = tuple(tuple(stage) for stage in _three(outputs, "outputs"))
    sample_ids = tuple(sample_ids)
    selected, thresholds, key = None, None, None
    rejected = Counter()
    enumerated = feasible = 0
    for ts in product(*grids):
        result = simulate_cascade(outputs, ts, costs, sample_ids=sample_ids)
        screening = screen_candidate(result, reference, budgets, alpha, rho_max=rho_max)
        enumerated += 1
        if not screening.feasible:
            rejected.update(screening.reasons)
            continue
        feasible += 1
        candidate_key = (result.average_cost, ts)
        if key is None or candidate_key < key:
            key, selected, thresholds = candidate_key, result, ts
    return JointSearchResult(thresholds, selected, enumerated, feasible, tuple(sorted(rejected.items())))
