"""Threshold decisions and stage contributions on a complete data set."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Optional, Sequence

from .crc import CRCResult, _unit_interval, certify


def _vector(values, name):
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a non-empty sequence") from exc
    if not result:
        raise ValueError(f"{name} must be non-empty")
    return result


def _confidences(values, name):
    return tuple(_unit_interval(v, f"{name}[{i}]")
                 for i, v in enumerate(_vector(values, name)))


def _binary(values, name):
    result = _vector(values, name)
    for i, value in enumerate(result):
        if not isinstance(value, Real) or value not in (0, 1):
            raise ValueError(f"{name}[{i}] must be bool or numeric 0/1")
    return tuple(bool(v) for v in result)


def _threshold(value, name):
    if not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


@dataclass(frozen=True)
class StageResult:
    threshold: float
    reach_count: int
    accepted_count: int
    accepted_error_count: int
    coverage: float
    unnecessary_rate: float
    conditional_error_rate: Optional[float]
    crc: CRCResult


def evaluate_stage(
    confidences: Sequence[float], errors: Sequence[int],
    reach_mask: Sequence[bool], threshold: float, alpha: float,
) -> StageResult:
    """Evaluate reach AND confidence >= threshold; keep every input sample."""
    confs = _confidences(confidences, "confidences")
    wrong = _binary(errors, "errors")
    reach = _binary(reach_mask, "reach_mask")
    if not len(confs) == len(wrong) == len(reach):
        raise ValueError("confidences, errors and reach_mask must have equal lengths")
    threshold = _threshold(threshold, "threshold")
    accepted = tuple(r and c >= threshold for r, c in zip(reach, confs))
    losses = tuple(a and e for a, e in zip(accepted, wrong))
    crc = certify(losses, alpha)
    accepted_count = sum(accepted)
    error_count = sum(losses)
    unnecessary = sum(r and not a and not e
                      for r, a, e in zip(reach, accepted, wrong))
    return StageResult(
        threshold=threshold,
        reach_count=sum(reach),
        accepted_count=accepted_count,
        accepted_error_count=error_count,
        coverage=accepted_count / len(confs),
        unnecessary_rate=unnecessary / len(confs),
        conditional_error_rate=error_count / accepted_count if accepted_count else None,
        crc=crc,
    )
