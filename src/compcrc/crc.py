"""Standard CRC statistics for a complete sequence of bounded losses."""

from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real
from typing import Sequence


@dataclass(frozen=True)
class CRCResult:
    """Statistics and budget comparison for the supplied certification losses."""

    sample_count: int
    loss_sum: float
    empirical_risk: float
    corrected_risk: float
    risk_budget: float
    certified: bool


def _unit_interval(value: Real, name: str) -> float:
    if not isinstance(value, Real) or not 0 <= value <= 1 or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number in [0, 1]")
    return float(value)


def certify(losses: Sequence[float], alpha: float) -> CRCResult:
    """Compute (sum(losses) + 1) / (n + 1) and compare it with alpha.

    All samples, including zero losses, contribute to n. Invalid, empty,
    or non-vector loss inputs and invalid budgets raise ValueError.
    Candidate freezing and independent certification data are caller duties.
    """
    risk_budget = _unit_interval(alpha, "alpha")
    try:
        values = tuple(losses)
    except TypeError as exc:
        raise ValueError("losses must be a non-empty one-dimensional sequence") from exc
    if not values:
        raise ValueError("losses must be non-empty")

    loss_sum = fsum(
        _unit_interval(loss, f"losses[{index}]")
        for index, loss in enumerate(values)
    )
    sample_count = len(values)
    empirical_risk = loss_sum / sample_count
    corrected_risk = (loss_sum + 1) / (sample_count + 1)
    return CRCResult(
        sample_count=sample_count,
        loss_sum=loss_sum,
        empirical_risk=empirical_risk,
        corrected_risk=corrected_risk,
        risk_budget=risk_budget,
        certified=corrected_risk <= risk_budget,
    )
