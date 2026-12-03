"""Threshold construction on construction data, not final certification data."""

from dataclasses import dataclass
from math import sqrt
from typing import Optional, Sequence

from compcrc.core.crc import CRCResult, certify
from compcrc.core.stage import StageResult, _binary, _confidences, _threshold, _vector, evaluate_stage


@dataclass(frozen=True)
class SearchEvaluation:
    stage: StageResult
    crc: CRCResult


@dataclass(frozen=True)
class SearchResult:
    selected: Optional[SearchEvaluation]
    evaluations: tuple[SearchEvaluation, ...]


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
        "max_coverage": lambda e: (-e.stage.coverage, -e.stage.threshold),
        "min_threshold": lambda e: e.stage.threshold,
        "max_threshold": lambda e: -e.stage.threshold,
        "balanced": lambda e: sqrt((1 - e.stage.coverage) ** 2 + e.stage.unnecessary_rate ** 2),
        "cost_sensitive": lambda e: (
            e.stage.unnecessary_rate, -e.stage.coverage,
            e.crc.corrected_risk, e.stage.threshold),
    }
    if not isinstance(prefer, str) or prefer not in keys:
        raise ValueError(f"prefer must be one of: {'|'.join(keys)}")
    confs = _confidences(confidences, "confidences")
    thresholds = ([0.0] + sorted(set(confs)) + [1.0] if grid is None
                  else _vector(grid, "grid"))
    thresholds = tuple(_threshold(t, "grid threshold") for t in thresholds)
    # This helper screens a single-layer candidate with CRC on the supplied
    # vector. It is not the D_alloc empirical feasibility procedure.
    wrong = _binary(errors, "errors")
    reaches = _binary(reach_mask, "reach_mask")
    evaluations = tuple(
        SearchEvaluation(
            evaluate_stage(confs, wrong, reaches, t),
            certify(tuple((r and c >= t and error)
                          for r, c, error in zip(reaches, confs, wrong)), alpha),
        )
        for t in thresholds
    )
    feasible = [e for e in evaluations if e.crc.certified]
    selected = min(feasible, key=keys[prefer]) if feasible else None
    return SearchResult(selected, evaluations)
