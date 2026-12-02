from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


PROFILE_NAMES = {
    "constraint_stress",
    "quality_stress",
    "cost_stress",
    "certified_low_accuracy",
    "certified_high_cost",
    "certified_high_usage",
    "certified_max_accuracy",
    "certified_min_cost",
    "certified_min_usage",
    "certified_min_cei",
    "certified_pareto_cei",
}
CERTIFICATE_FIRST_PROFILES = {
    "certified_low_accuracy",
    "certified_high_cost",
    "certified_high_usage",
    "certified_max_accuracy",
    "certified_min_cost",
    "certified_min_usage",
    "certified_min_cei",
    "certified_pareto_cei",
}


@dataclass(frozen=True)
class ProfileSelection:
    index: int
    profile: str
    candidate_count: int
    eligible_count: int
    violations: dict[str, float]
    sort_key: tuple[float | int, ...]
    selection_status: str


def profile_enabled(name: str) -> bool:
    return str(name).strip().lower() in PROFILE_NAMES


def select_threshold_profile(
    candidates: Sequence[Mapping[str, float]],
    *,
    profile: str,
    alphas: Mapping[str, float],
    route_accuracy: float,
    route_cost: float,
    cost_cap_ratio: float | None = None,
    cost_cap_units: float | None = None,
) -> ProfileSelection | None:
    profile = str(profile).strip().lower()
    if profile not in PROFILE_NAMES:
        raise ValueError(f"unknown threshold diagnostic profile: {profile}")
    if cost_cap_units is None and cost_cap_ratio is None:
        raise ValueError("one cost cap must be supplied")
    cap = float(cost_cap_units) if cost_cap_units is not None else float(route_cost) * float(cost_cap_ratio)
    total_alpha = sum(float(alphas.get(layer, 0.0)) for layer in ("L1", "L2", "L3"))
    if cap <= 0.0 or total_alpha <= 0.0:
        return None

    certificate_first = profile in CERTIFICATE_FIRST_PROFILES
    scored: list[tuple[tuple[float | int, ...], int, dict[str, float], bool]] = []
    for index, candidate in enumerate(candidates):
        accuracy = float(candidate.get("accuracy", 0.0))
        avg_cost = float(candidate.get("avg_cost", 0.0))
        usages = [
            float(candidate.get(f"z_alloc_{layer.lower()}", 1.0)) / max(float(alphas.get(layer, 0.0)), 1e-12)
            for layer in ("L1", "L2", "L3")
        ]
        max_usage = max(usages)
        violations = {
            "quality": max(0.0, (float(route_accuracy) - accuracy) / max(abs(float(route_accuracy)), 1e-12)),
            "cost": max(0.0, (avg_cost - cap) / cap),
            "layer_risk": max(0.0, max_usage - 1.0),
            "global_risk": max(0.0, float(candidate.get("sum_z_alloc", 0.0)) / total_alpha - 1.0),
        }
        certificate_max_usage = float(candidate.get("certificate_max_usage", max_usage))
        certificate_max_violation = max(0.0, float(candidate.get("certificate_max_violation", 0.0)))
        certificate_total_violation = max(0.0, float(candidate.get("certificate_total_violation", certificate_max_violation)))
        certificate_ok = bool(candidate.get("certificate_ok", False))
        thresholds = (float(candidate.get("t1", 0.0)), float(candidate.get("t2", 0.0)), float(candidate.get("t3", 0.0)))
        metadata = {
            **violations,
            "accuracy": accuracy,
            "avg_cost": avg_cost,
            "max_usage": max_usage,
            "cei": (avg_cost * certificate_max_usage / accuracy) if accuracy > 0.0 else float("inf"),
            "cost_cap": cap,
            "certificate_max_usage": certificate_max_usage,
            "certificate_max_violation": certificate_max_violation,
            "certificate_total_violation": certificate_total_violation,
        }
        if profile == "constraint_stress":
            key = (-max(violations.values()), -sum(violations.values()), -sum(value > 1e-12 for value in violations.values()), accuracy, -avg_cost, -max_usage, *thresholds)
            eligible = True
        elif profile == "quality_stress":
            key = (accuracy, -avg_cost, -max_usage, *thresholds)
            eligible = avg_cost <= cap + 1e-12
        elif profile == "cost_stress":
            key = (-avg_cost, accuracy, -max_usage, *thresholds)
            eligible = accuracy + 1e-12 >= float(route_accuracy) and avg_cost <= cap + 1e-12
        elif profile == "certified_low_accuracy":
            key = (accuracy, -avg_cost, -certificate_max_usage, *thresholds)
            eligible = certificate_ok
        elif profile == "certified_high_cost":
            key = (-avg_cost, accuracy, -certificate_max_usage, *thresholds)
            eligible = certificate_ok
        elif profile == "certified_high_usage":
            key = (-certificate_max_usage, accuracy, -avg_cost, *thresholds)
            eligible = certificate_ok
        elif profile == "certified_max_accuracy":
            key = (-accuracy, avg_cost, certificate_max_usage, *thresholds)
            eligible = certificate_ok
        elif profile == "certified_min_cost":
            key = (avg_cost, -accuracy, certificate_max_usage, *thresholds)
            eligible = certificate_ok
        elif profile == "certified_min_usage":
            key = (certificate_max_usage, -accuracy, avg_cost, *thresholds)
            eligible = certificate_ok
        else:
            key = (metadata["cei"], -accuracy, avg_cost, certificate_max_usage, *thresholds)
            eligible = certificate_ok
        scored.append((key, index, metadata, eligible))

    eligible_rows = [row for row in scored if row[3]]
    if eligible_rows:
        if profile == "certified_pareto_cei":
            def _dominates(left, right) -> bool:
                left_meta = left[2]
                right_meta = right[2]
                no_worse = (
                    left_meta["accuracy"] >= right_meta["accuracy"]
                    and left_meta["avg_cost"] <= right_meta["avg_cost"]
                    and left_meta["max_usage"] <= right_meta["max_usage"]
                )
                strictly_better = (
                    left_meta["accuracy"] > right_meta["accuracy"]
                    or left_meta["avg_cost"] < right_meta["avg_cost"]
                    or left_meta["max_usage"] < right_meta["max_usage"]
                )
                return no_worse and strictly_better

            pareto_rows = [
                row for row in eligible_rows
                if not any(_dominates(other, row) for other in eligible_rows)
            ]
            key, index, metadata, _ = min(pareto_rows, key=lambda row: row[0])
        else:
            key, index, metadata, _ = min(eligible_rows, key=lambda row: row[0])
        status = "certified" if certificate_first else "selected"
    elif certificate_first and scored:
        key, index, metadata, _ = min(
            scored,
            key=lambda row: (
                row[2]["certificate_max_violation"],
                row[2]["certificate_total_violation"],
                *row[0],
            ),
        )
        status = "least_certificate_violation"
    else:
        return None
    return ProfileSelection(index, profile, len(scored), len(eligible_rows), metadata, key, status)
