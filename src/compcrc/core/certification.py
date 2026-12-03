"""Independent stage certification for one frozen standard cascade."""

from dataclasses import dataclass
from math import fsum, ulp
from typing import Sequence

from compcrc.core.crc import _unit_interval, certify
from compcrc.core.routing import _three, _thresholds, route_cascade
from compcrc.core.stage import _binary, evaluate_stage


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class FrozenPolicy:
    """Candidate snapshot and expected independent certification splits."""

    candidate_id: str
    candidate_hash: str
    split_hashes: tuple[str, ...]
    thresholds: tuple[float, ...]
    local_budgets: tuple[float, ...]
    global_budget: float

    def __post_init__(self):
        object.__setattr__(self, "candidate_id", _identifier(self.candidate_id, "candidate_id"))
        object.__setattr__(self, "candidate_hash", _identifier(self.candidate_hash, "candidate_hash"))
        hashes = tuple(_identifier(value, f"split_hashes[{i}]")
                       for i, value in enumerate(_three(self.split_hashes, "split_hashes")))
        if len(set(hashes)) != 3:
            raise ValueError("split_hashes must identify three distinct certification sets")
        object.__setattr__(self, "split_hashes", hashes)
        object.__setattr__(self, "thresholds", _thresholds(self.thresholds, "thresholds"))
        budgets = tuple(_unit_interval(value, f"local_budgets[{i}]")
                        for i, value in enumerate(_three(self.local_budgets, "local_budgets")))
        global_budget = _unit_interval(self.global_budget, "global_budget")
        total = fsum(budgets)
        if abs(total - global_budget) > ulp(global_budget):
            raise ValueError("sum of local_budgets must equal global_budget")
        object.__setattr__(self, "local_budgets", budgets)
        object.__setattr__(self, "global_budget", global_budget)


@dataclass(frozen=True)
class StageData:
    """One complete D_k with every model confidence and stage-k errors."""

    candidate_hash: str
    split_hash: str
    confidences: Sequence[Sequence[float]]
    errors: Sequence[int]


@dataclass(frozen=True)
class StageCertification:
    stage_index: int
    split_hash: str
    sample_count: int
    reach_count: int
    accepted_count: int
    accepted_error_count: int
    risk_contribution: float
    corrected_risk: float
    alpha_k: float
    margin: float
    certified: bool


@dataclass(frozen=True)
class CertificationResult:
    policy: FrozenPolicy
    stages: tuple[StageCertification, ...]
    corrected_risk_sum: float
    all_certified: bool


def certify_cascade(
    policy: FrozenPolicy, *, d1: StageData, d2: StageData, d3: StageData,
) -> CertificationResult:
    """Certify a frozen candidate on its three preassigned independent sets.

    No threshold search, candidate selection, or budget update occurs here.
    Each stage contribution uses all samples in its own complete D_k.
    """
    stages = []
    for k, data in enumerate((d1, d2, d3)):
        candidate_hash = _identifier(data.candidate_hash, f"d{k + 1}.candidate_hash")
        if candidate_hash != policy.candidate_hash:
            raise ValueError(f"D{k + 1} candidate_hash does not match the frozen policy")
        split_hash = _identifier(data.split_hash, f"d{k + 1}.split_hash")
        if split_hash != policy.split_hashes[k]:
            raise ValueError(f"D{k + 1} split_hash does not match the frozen policy")
        masks = route_cascade(data.confidences, policy.thresholds)
        stats = evaluate_stage(data.confidences[k], data.errors,
                               masks.eligible[k], policy.thresholds[k])
        wrong = _binary(data.errors, f"d{k + 1}.errors")
        losses = tuple(accepted and error for accepted, error in
                       zip(masks.accept[k], wrong))
        crc = certify(losses, policy.local_budgets[k])
        stages.append(StageCertification(
            stage_index=k + 1,
            split_hash=split_hash,
            sample_count=stats.sample_count,
            reach_count=stats.reach_count,
            accepted_count=stats.accepted_count,
            accepted_error_count=stats.accepted_error_count,
            risk_contribution=stats.risk_contribution,
            corrected_risk=crc.corrected_risk,
            alpha_k=crc.risk_budget,
            margin=policy.local_budgets[k] - crc.corrected_risk,
            certified=crc.certified,
        ))
    stage_results = tuple(stages)
    return CertificationResult(
        policy, stage_results, fsum(stage.corrected_risk for stage in stage_results),
        all(stage.certified for stage in stage_results),
    )
