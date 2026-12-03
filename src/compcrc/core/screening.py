"""D_alloc-only empirical feasibility checks, with no CRC correction."""

from dataclasses import dataclass
from math import fsum, ulp

from compcrc.core.crc import _unit_interval
from compcrc.core.routing import _three
from compcrc.execution.costs import _price
from compcrc.execution.simulation import SimulationResult


def validate_budgets(local_budgets, global_budget):
    budgets = tuple(_unit_interval(v, "local_budgets")
                    for v in _three(local_budgets, "local_budgets"))
    alpha = _unit_interval(global_budget, "global_budget")
    if abs(fsum(budgets) - alpha) > ulp(alpha):
        raise ValueError("sum of local_budgets must equal global_budget (one ULP)")
    return budgets, alpha


@dataclass(frozen=True)
class ScreeningResult:
    reasons: tuple[str, ...]
    cost_ratio: float

    @property
    def feasible(self):
        return not self.reasons


def screen_candidate(result: SimulationResult, reference: SimulationResult,
                     local_budgets, global_budget, *, rho_max) -> ScreeningResult:
    budgets, alpha = validate_budgets(local_budgets, global_budget)
    rho_max = _price(rho_max, "rho_max", positive=True)
    _price(reference.average_cost, "reference.average_cost", positive=True)
    ratio = result.cost_ratio(reference)
    reasons = []
    for k, (stage, budget) in enumerate(zip(result.stages, budgets), 1):
        if not stage.accepted_count:
            reasons.append(f"zero_accept:L{k}")
        if stage.risk_contribution > budget:
            reasons.append(f"local_risk:L{k}")
    if fsum(s.risk_contribution for s in result.stages) > alpha:
        reasons.append("global_risk")
    if result.accuracy < reference.accuracy:
        reasons.append("accuracy")
    if ratio > rho_max:
        reasons.append("cost_ratio")
    return ScreeningResult(tuple(reasons), ratio)
