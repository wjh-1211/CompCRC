"""D_route calibration by quantiles or accuracy-constrained cost selection."""

from dataclasses import dataclass, replace
from math import ceil

from compcrc.config import ConfigError
from compcrc.datasets import stable_hash
from compcrc.core.routing import _confidence_stages, _three
from compcrc.execution.costs import CostModel
from compcrc.execution.simulation import simulate_cascade

METHOD = "independent_quantile_v1"


@dataclass(frozen=True)
class RoutePolicy:
    dataset: str
    route_split_hash: str
    calibration_hash: str
    thresholds: tuple[float, float, float]
    target_coverage: tuple[float, float, float]
    achieved_coverage: tuple[float, float, float]
    subset_ids: tuple[tuple[str, ...], ...]
    subset_fractions: tuple[float, float, float]
    failure_fallback: str
    method: str = METHOD

    def to_dict(self):
        return {
            "dataset": self.dataset, "route_split_hash": self.route_split_hash,
            "calibration_hash": self.calibration_hash, "method": self.method,
            "thresholds": list(self.thresholds), "target_coverage": list(self.target_coverage),
            "achieved_coverage": list(self.achieved_coverage),
            "subset_ids": [list(ids) for ids in self.subset_ids],
            "subset_fractions": list(self.subset_fractions),
            "failure_fallback": self.failure_fallback,
            "threshold_boundary": ">=; all equal scores accepted",
            "fallback_tie_break": "earliest_stage", "crc_guarantee": False,
        }

    @property
    def policy_hash(self):
        return stable_hash(self.to_dict())

    def simulate(self, outputs, costs, *, sample_ids):
        return simulate_cascade(outputs, self.thresholds, costs, sample_ids=sample_ids)


def calibrate_route_reference(*, manifest, sample_ids, confidences, config) -> RoutePolicy:
    """Calibrate the fixed quantile reference used to construct CRC policies.

    Independent subsets follow the shuffled D_route manifest order. Baseline
    accuracy tolerance and labels do not enter this internal reference.
    """
    settings = config.values["route_only"]
    if config.dataset != manifest.dataset:
        raise ValueError("Calibration config and manifest datasets must match")
    if any(value is None for value in settings.values()):
        raise ConfigError("Route-only calibration requires an explicit complete protocol")
    if settings["calibration_method"] != (
            "l1_accuracy_retention_min_cost_v1" if config.dataset == "gsm8k" else METHOD):
        raise ConfigError(f"Unsupported Route-only calibration protocol for {config.dataset}")
    ids = tuple(sample_ids)
    route_ids = tuple(manifest.splits["D_route"])
    if len(set(ids)) != len(ids) or len(ids) != len(route_ids) or set(ids) != set(route_ids):
        raise ValueError("Calibration inputs must contain exactly the manifest D_route IDs")
    scores = _confidence_stages(confidences, "confidences")
    if any(len(stage) != len(ids) for stage in scores):
        raise ValueError("Each stage confidence vector must match the D_route IDs")
    index = {sample_id: i for i, sample_id in enumerate(ids)}
    ordered = tuple(tuple(stage[index[sample_id]] for sample_id in route_ids) for stage in scores)
    fractions = tuple(settings["subset_fractions"])
    n = len(route_ids)
    first, second = int(n * fractions[0]), int(n * fractions[1])
    boundaries = (0, first, first + second, n)
    if any(end <= start for start, end in zip(boundaries, boundaries[1:])):
        raise ValueError("Each independent Route-only calibration subset must be non-empty")
    thresholds, achieved, subsets, used_scores = [], [], [], []
    for k, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        stage_scores = ordered[k][start:end]
        target = settings["target_coverage"][k]
        count = ceil(target * len(stage_scores))
        threshold = sorted(stage_scores)[len(stage_scores) - count]
        thresholds.append(threshold)
        achieved.append(sum(score >= threshold for score in stage_scores) / len(stage_scores))
        subsets.append(route_ids[start:end])
        used_scores.append(stage_scores)
    reference_settings = {key: value for key, value in settings.items() if key != "accuracy_tolerance"}
    reference_settings["calibration_method"] = METHOD
    identity = {"method": METHOD, "subsets": subsets, "confidences": used_scores,
                "settings": reference_settings}
    return RoutePolicy(
        manifest.dataset, manifest.split_hash("D_route"), stable_hash(identity),
        tuple(thresholds), tuple(settings["target_coverage"]), tuple(achieved),
        tuple(subsets), fractions, settings["failure_fallback"],
    )


def calibrate_route_only(*, manifest, sample_ids, confidences, config, outputs=None) -> RoutePolicy:
    """Select the comparison baseline on D_route without changing CRC references."""
    ids = tuple(sample_ids)
    scores = _confidence_stages(confidences, "confidences")
    policy = calibrate_route_reference(manifest=manifest, sample_ids=ids,
                                       confidences=scores, config=config)
    settings = config.values["route_only"]
    if settings["calibration_method"] == METHOD:
        return policy
    if outputs is None:
        raise ValueError("Accuracy-constrained calibration requires evaluated D_route outputs")
    stages = tuple(tuple(stage) for stage in _three(outputs, "outputs"))
    if (any(len(stage) != len(ids) for stage in stages)
            or any(tuple(v.confidence for v in stage) != score
                   for stage, score in zip(stages, scores))):
        raise ValueError("D_route outputs must match calibration IDs and confidences")
    route_ids = tuple(manifest.splits["D_route"])
    index = {sample_id: i for i, sample_id in enumerate(ids)}
    stages = tuple(tuple(stage[index[sid]] for sid in route_ids) for stage in stages)
    ordered = tuple(tuple(v.confidence for v in stage) for stage in stages)
    costs = CostModel.from_config(config)
    reference = policy.simulate(stages, costs, sample_ids=route_ids)
    minimum_accuracy = reference.accuracy - settings["accuracy_tolerance"]
    thresholds = policy.thresholds
    best_key = None
    for threshold in sorted({0., thresholds[0]} | {v for v in ordered[0] if v <= thresholds[0]}):
        result = simulate_cascade(stages, (threshold, *thresholds[1:]), costs, sample_ids=route_ids)
        if result.accuracy < minimum_accuracy:
            continue
        key = (result.average_cost, -result.accuracy, threshold)
        if best_key is None or key < best_key:
            best_key = key
    threshold = best_key[2]
    first = len(policy.subset_ids[0])
    coverage = sum(v >= threshold for v in ordered[0][:first]) / first
    identity = {"method": settings["calibration_method"], "reference": policy.calibration_hash,
                "confidences": ordered, "settings": settings,
                "errors": tuple(tuple(v.error for v in stage) for stage in stages),
                "costs": costs.weights}
    return replace(policy, thresholds=(threshold, *thresholds[1:]),
                   achieved_coverage=(coverage, *policy.achieved_coverage[1:]),
                   calibration_hash=stable_hash(identity), method=settings["calibration_method"])
