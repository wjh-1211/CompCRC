"""D_alloc trajectory statistics; empirical contributions are not certification."""

from dataclasses import dataclass
from math import fsum

from compcrc.core.stage import StageResult
from compcrc.execution.simulation import SimulationResult


@dataclass(frozen=True)
class AllocationStats:
    sample_ids: tuple[str, ...]
    stages: tuple[StageResult, ...]
    arrival_rates: tuple[float, ...]
    accepted_error_rates: tuple[float | None, ...]
    risk_contributions: tuple[float, ...]
    accuracy: float
    average_cost: float
    fallback_rate: float

    @property
    def valid(self):
        return all(stage.reach_count > 0 and stage.accepted_count > 0 for stage in self.stages)


def allocation_stats(result: SimulationResult) -> AllocationStats:
    n = len(result.sample_ids)
    stats = AllocationStats(
        result.sample_ids, result.stages,
        tuple(stage.reach_count / n for stage in result.stages),
        tuple(stage.conditional_error_rate for stage in result.stages),
        tuple(stage.risk_contribution for stage in result.stages),
        result.accuracy, result.average_cost, result.fallback_rate,
    )
    if abs(fsum(stats.risk_contributions) - result.accepted_error_risk) > 1e-15:
        raise ValueError("Stage contributions must decompose accepted-error risk")
    return stats
