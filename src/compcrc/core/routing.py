"""Mutually exclusive routing for standard and Route-Gated cascades."""

from dataclasses import dataclass
from typing import Sequence

from compcrc.core.stage import _confidences, _threshold, _vector


def _three(values, name):
    result = _vector(values, name)
    if len(result) != 3:
        raise ValueError(f"{name} must contain exactly three stages")
    return result


def _thresholds(values, name):
    return tuple(_threshold(v, f"{name}[{i}]")
                 for i, v in enumerate(_three(values, name)))


def _confidence_stages(values, name):
    return tuple(_confidences(xs, f"{name}[{k}]")
                 for k, xs in enumerate(_three(values, name)))


def _scan(confidences, thresholds, gates, variant):
    lengths = {len(stage) for stage in confidences + gates}
    if len(lengths) != 1:
        raise ValueError("all confidence arrays must have equal lengths")

    remaining = (True,) * len(confidences[0])
    arrivals, eligibilities, acceptances = [], [], []
    for confidence, threshold, gate in zip(confidences, thresholds, gates):
        eligible = tuple(arrived and passes_gate
                         for arrived, passes_gate in zip(remaining, gate))
        accepted = tuple(can_accept and score >= threshold
                         for can_accept, score in zip(eligible, confidence))
        arrivals.append(remaining)
        eligibilities.append(eligible)
        acceptances.append(accepted)
        remaining = tuple(arrived and not accepted_sample
                          for arrived, accepted_sample in zip(remaining, accepted))
    return RoutingResult(variant, tuple(arrivals), tuple(eligibilities),
                         tuple(acceptances), remaining)


@dataclass(frozen=True)
class RoutingResult:
    variant: str
    arrive: tuple[tuple[bool, ...], ...]
    eligible: tuple[tuple[bool, ...], ...]
    accept: tuple[tuple[bool, ...], ...]
    terminal: tuple[bool, ...]


def route_cascade(
    confidences: Sequence[Sequence[float]], thresholds: Sequence[float],
) -> RoutingResult:
    """Apply the standard cascade: arrive AND confidence >= threshold."""
    scores = _confidence_stages(confidences, "confidences")
    ts = _thresholds(thresholds, "thresholds")
    all_samples = tuple((True,) * len(scores[0]) for _ in range(3))
    return _scan(scores, ts, all_samples, "standard")


def route_gated_cascade(
    raw_confidences: Sequence[Sequence[float]],
    crc_confidences: Sequence[Sequence[float]],
    route_thresholds: Sequence[float], thresholds: Sequence[float],
) -> RoutingResult:
    """Apply the explicitly experimental raw-route plus CRC-confidence gates."""
    raw = _confidence_stages(raw_confidences, "raw_confidences")
    crc = _confidence_stages(crc_confidences, "crc_confidences")
    route_ts = _thresholds(route_thresholds, "route_thresholds")
    ts = _thresholds(thresholds, "thresholds")
    gates = tuple(tuple(score >= threshold for score in stage)
                  for stage, threshold in zip(raw, route_ts))
    return _scan(crc, ts, gates, "route_gated_experimental")
