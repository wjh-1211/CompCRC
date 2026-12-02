"""Three-stage raw/CRC gates, with arrival distinct from eligibility."""

from dataclasses import dataclass
from typing import Sequence

from .stage import _confidences, _threshold, _vector


def _three(values, name):
    result = _vector(values, name)
    if len(result) != 3:
        raise ValueError(f"{name} must contain exactly three stages")
    return result


def _thresholds(values, name):
    return tuple(_threshold(v, f"{name}[{i}]")
                 for i, v in enumerate(_three(values, name)))


@dataclass(frozen=True)
class RoutingResult:
    arrive: tuple[tuple[bool, ...], ...]
    eligible: tuple[tuple[bool, ...], ...]
    accept: tuple[tuple[bool, ...], ...]
    terminal: tuple[bool, ...]


def route_cascade(
    raw_confidences: Sequence[Sequence[float]],
    crc_confidences: Sequence[Sequence[float]],
    route_thresholds: Sequence[float], thresholds: Sequence[float],
) -> RoutingResult:
    """Apply the same fixed three-stage policy to every sample.

    terminal marks samples accepted by no stage; it does not execute fallback.
    """
    raw = tuple(_confidences(xs, f"raw_confidences[{k}]")
                for k, xs in enumerate(_three(raw_confidences, "raw_confidences")))
    crc = tuple(_confidences(xs, f"crc_confidences[{k}]")
                for k, xs in enumerate(_three(crc_confidences, "crc_confidences")))
    if len({len(xs) for xs in raw + crc}) != 1:
        raise ValueError("all confidence arrays must have equal lengths")
    taus = _thresholds(route_thresholds, "route_thresholds")
    ts = _thresholds(thresholds, "thresholds")
    remaining = (True,) * len(raw[0])
    arrivals, eligibilities, acceptances = [], [], []
    for raw_stage, crc_stage, tau, threshold in zip(raw, crc, taus, ts):
        eligible = tuple(r and c >= tau for r, c in zip(remaining, raw_stage))
        accepted = tuple(e and c >= threshold for e, c in zip(eligible, crc_stage))
        arrivals.append(remaining)
        eligibilities.append(eligible)
        acceptances.append(accepted)
        remaining = tuple(r and not a for r, a in zip(remaining, accepted))
    return RoutingResult(tuple(arrivals), tuple(eligibilities), tuple(acceptances), remaining)
