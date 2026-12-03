"""The eight contribution-budget rules, without legacy caps or mixtures."""

from dataclasses import dataclass
from math import exp, fsum, log, ulp

from compcrc.core.crc import _unit_interval
from compcrc.core.routing import _three
from compcrc.execution.costs import _price

RULES = ("uniform", "cost_only", "flow_only", "error_only", "cost_flow",
         "cost_error", "flow_error", "cost_flow_error")
_FACTORS = dict(zip(RULES, ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                          (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))))


@dataclass(frozen=True)
class Allocation:
    rule: str
    global_budget: float
    local_budgets: tuple[float, ...]
    normalized_weights: tuple[float, ...]
    log_weights: tuple[float, ...]


def allocate_local_budgets(global_alpha, arrival_rates, accepted_error_rates,
                           stage_costs, eta, rule, p_floor) -> Allocation:
    if rule not in _FACTORS:
        raise ValueError(f"rule must be one of {RULES}")
    alpha = _unit_interval(global_alpha, "global_alpha")
    p = tuple(_unit_interval(v, "arrival_rates") for v in _three(arrival_rates, "arrival_rates"))
    e = tuple(_unit_interval(v, "accepted_error_rates")
              for v in _three(accepted_error_rates, "accepted_error_rates"))
    d = tuple(_price(v, "stage_costs", positive=True) for v in _three(stage_costs, "stage_costs"))
    eta = tuple(_price(v, "eta", positive=True) for v in _three(eta, "eta"))
    floor = _unit_interval(p_floor, "p_floor")
    if floor == 0:
        raise ValueError("p_floor must be positive")
    bc, bf, be = _FACTORS[rule]
    # Log normalization preserves the formula for extreme positive costs/eta.
    weights = tuple(bc * (log(h) - log(c)) - bf * log(max(flow, floor)) / 2
                    + be * log(1 + err) for h, c, flow, err in zip(eta, d, p, e))
    scaled = tuple(exp(w - max(weights)) for w in weights)
    norm = tuple(w / fsum(scaled) for w in scaled)
    budgets = [alpha * w for w in norm]
    # Only repair summation rounding, never relax a risk comparison.
    if abs(fsum(budgets) - alpha) > ulp(alpha):
        largest = max(range(3), key=budgets.__getitem__)
        budgets[largest] += alpha - fsum(budgets)
    if abs(fsum(budgets) - alpha) > ulp(alpha):
        raise ValueError("Budget sum differs by more than one ULP")
    return Allocation(rule, alpha, tuple(budgets), norm, weights)
