"""Independent stage-set evaluation for a fixed three-stage candidate."""

from dataclasses import dataclass
from math import fsum, ulp
from typing import Sequence

from .crc import _unit_interval
from .routing import _three, _thresholds, route_cascade
from .stage import StageResult, evaluate_stage


@dataclass(frozen=True)
class FrozenPolicy:
    """Snapshot of thresholds and budgets fixed before certification.

    Immutability does not prove data isolation or when this policy was chosen.
    """

    route_thresholds: tuple[float, ...]
    thresholds: tuple[float, ...]
    local_budgets: tuple[float, ...]
    global_budget: float

    def __post_init__(self):
        object.__setattr__(self, "route_thresholds",
                           _thresholds(self.route_thresholds, "route_thresholds"))
        object.__setattr__(self, "thresholds", _thresholds(self.thresholds, "thresholds"))
        budgets = tuple(_unit_interval(b, f"local_budgets[{k}]") for k, b in
                        enumerate(_three(self.local_budgets, "local_budgets")))
        global_budget = _unit_interval(self.global_budget, "global_budget")
        # Allow one representable step for the SUM only (e.g. 0.1 + 0.2).
        # No stage risk comparison receives this allowance.
        total = fsum(budgets)
        if total > global_budget and total - global_budget > ulp(global_budget):
            raise ValueError("sum of local_budgets must not exceed global_budget")
        object.__setattr__(self, "local_budgets", budgets)
        object.__setattr__(self, "global_budget", global_budget)


@dataclass(frozen=True)
class StageData:
    """Complete D_k: all stages' confidences, and stage k's binary errors."""

    raw_confidences: Sequence[Sequence[float]]
    crc_confidences: Sequence[Sequence[float]]
    errors: Sequence[int]


@dataclass(frozen=True)
class CertificationResult:
    policy: FrozenPolicy
    stages: tuple[StageResult, ...]
    corrected_risk_sum: float
    all_certified: bool


def certify_cascade(
    policy: FrozenPolicy, *, d1: StageData, d2: StageData, d3: StageData,
) -> CertificationResult:
    """Evaluate each D_k separately, without search or budget reallocation.

    Callers must supply disjoint certification data independent of construction
    and selection. Each D_k may have a different sample count.
    """
    stages = []
    for k, data in enumerate((d1, d2, d3)):
        masks = route_cascade(data.raw_confidences, data.crc_confidences,
                              policy.route_thresholds, policy.thresholds)
        stages.append(evaluate_stage(
            data.crc_confidences[k], data.errors, masks.eligible[k],
            policy.thresholds[k], policy.local_budgets[k],
        ))
    return CertificationResult(
        policy, tuple(stages), fsum(s.crc.corrected_risk for s in stages),
        all(s.crc.certified for s in stages),
    )
