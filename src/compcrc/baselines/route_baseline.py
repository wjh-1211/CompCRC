"""Label-free, independent-subset quantile calibration on D_route only."""

from dataclasses import dataclass
from math import ceil

from compcrc.config import ConfigError
from compcrc.datasets import stable_hash
from compcrc.core.routing import _confidence_stages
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


def calibrate_route_only(*, manifest, sample_ids, confidences, config) -> RoutePolicy:
    """The API accepts no errors/gold and requires exactly the D_route IDs.

    D_route's existing shuffled manifest order defines the three independent
    subsets. They are NOT filtered by earlier layers' decisions. Coverage is
    measured on each calibration subset, not on later deployment arrivals.
    """
    settings = config.values["route_only"]
    if config.dataset != manifest.dataset:
        raise ValueError("Calibration config and manifest datasets must match")
    if any(value is None for value in settings.values()):
        raise ConfigError("Route-only calibration requires an explicit complete protocol")
    if settings["calibration_method"] != METHOD:
        raise ConfigError(f"Only the documented {METHOD} protocol is implemented")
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
    identity = {"method": METHOD, "subsets": subsets, "confidences": used_scores,
                "settings": settings}
    return RoutePolicy(
        manifest.dataset, manifest.split_hash("D_route"), stable_hash(identity),
        tuple(thresholds), tuple(settings["target_coverage"]), tuple(achieved),
        tuple(subsets), fractions, settings["failure_fallback"],
    )
