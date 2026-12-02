"""Threshold construction on construction data, not final certification data."""

from dataclasses import dataclass
from math import sqrt
from typing import Optional, Sequence

from .stage import StageResult, _confidences, _threshold, _vector, evaluate_stage


@dataclass(frozen=True)
class SearchResult:
    selected: Optional[StageResult]
    evaluations: tuple[StageResult, ...]


def search_threshold(
    confidences: Sequence[float], errors: Sequence[int],
    reach_mask: Sequence[bool], alpha: float,
    prefer: str = "max_coverage", grid: Optional[Sequence[float]] = None,
) -> SearchResult:
    """Enumerate thresholds and select a feasible construction candidate.

    Selection does not certify the chosen threshold on independent data.
    Complete ties preserve the input grid order.
    """
    keys = {
        "max_coverage": lambda e: (-e.coverage, -e.threshold),
        "min_threshold": lambda e: e.threshold,
        "max_threshold": lambda e: -e.threshold,
        "balanced": lambda e: sqrt((1 - e.coverage) ** 2 + e.unnecessary_rate ** 2),
        "cost_sensitive": lambda e: (
            e.unnecessary_rate, -e.coverage, e.crc.corrected_risk, e.threshold),
    }
    if not isinstance(prefer, str) or prefer not in keys:
        raise ValueError(f"prefer must be one of: {'|'.join(keys)}")
    confs = _confidences(confidences, "confidences")
    thresholds = ([0.0] + sorted(set(confs)) + [1.0] if grid is None
                  else _vector(grid, "grid"))
    thresholds = tuple(_threshold(t, "grid threshold") for t in thresholds)
    evaluations = tuple(evaluate_stage(confs, errors, reach_mask, t, alpha)
                        for t in thresholds)
    feasible = [e for e in evaluations if e.crc.certified]
    selected = min(feasible, key=keys[prefer]) if feasible else None
    return SearchResult(selected, evaluations)
