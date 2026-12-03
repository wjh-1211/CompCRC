"""Deployment gating; failed certification never triggers another selection."""

from dataclasses import dataclass

from compcrc.execution.fallback import certification_failure_answer
from compcrc.execution.cascade import QueryRoute
from compcrc.execution.simulation import QueryResult, SimulationResult, simulate_cascade
from compcrc.core.stage import StageResult


@dataclass(frozen=True)
class DeploymentDecision:
    state: str
    reason: str
    candidate_id: str | None
    candidate_hash: str | None
    deployed_crc_thresholds: tuple[float, float, float] | None = None


def decide_deployment(candidate, certification):
    if candidate is None:
        if certification is not None:
            raise ValueError('No candidate cannot have certification')
        return DeploymentDecision('no_candidate', 'empty_frozen_pool', None, None)
    if certification is None or certification.policy != candidate.certification_policy(certification.policy.split_hashes):
        raise ValueError('Certification does not bind this frozen candidate')
    passed = certification.all_certified
    return DeploymentDecision('cascade_enabled' if passed else 'certification_failed',
                              'all_stages_passed' if passed else 'stage_certification_failed',
                              candidate.candidate_id, candidate.candidate_hash, candidate.thresholds if passed else None)


def simulate_deployment(decision, candidate, outputs, costs, *, sample_ids):
    if decision.state == 'cascade_enabled':
        if candidate is None or (candidate.candidate_id, candidate.candidate_hash) != (decision.candidate_id, decision.candidate_hash):
            raise ValueError('Deployment candidate ID/hash mismatch')
        return simulate_cascade(outputs, candidate.thresholds, costs, sample_ids=sample_ids)
    # Validate the complete precomputed matrix without running candidate routing.
    from compcrc.execution.cascade import ModelOutput
    stages = tuple(tuple(stage) for stage in outputs)
    ids = tuple(sample_ids)
    if (len(stages) != 3 or not ids or len(ids) != len(set(ids))
            or any(len(stage) != len(ids) for stage in stages)
            or any(not isinstance(v, ModelOutput) for stage in stages for v in stage)):
        raise ValueError('Fallback requires complete evaluated outputs and unique sample IDs')
    route = QueryRoute((False,) * 3, (False,) * 3, None)
    queries = tuple(QueryResult(route, certification_failure_answer(), 0., (False,) * 3) for _ in ids)
    stats = tuple(StageResult(None, 0, len(ids), 0, 0, 0., 0., 0., None) for _ in range(3))
    return SimulationResult(ids, queries, stats, 0., 0., 0., 1., costs.basis, costs.weights)
