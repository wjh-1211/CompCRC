"""Independent stage certification for one frozen standard cascade."""

from dataclasses import dataclass
from math import fsum
from typing import Sequence

from compcrc.core.crc import certify
from compcrc.core.routing import route_cascade
from compcrc.core.stage import _binary, evaluate_stage


from compcrc.core.candidate import FrozenPolicy, _identifier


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
    policy: FrozenPolicy, *, d1: StageData, d2: StageData, d3: StageData, progress=None,
) -> CertificationResult:
    """Certify a frozen candidate on its three preassigned independent sets.

    No threshold search, candidate selection, or budget update occurs here.
    Each stage contribution uses all samples in its own complete D_k.
    """
    stages = []
    for k, data in enumerate((d1, d2, d3)):
        if progress:
            progress(f'[D{k + 1}] 开始检查 L{k + 1}，样本数 {len(data.errors)}')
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
        if progress:
            progress(f'[D{k + 1}] 完成：m/n={stats.accepted_error_count}/{stats.sample_count}，修正风险={crc.corrected_risk:.6g}，预算={policy.local_budgets[k]:.6g}，通过={crc.certified}')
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


def certify_selected(candidate, selection, *, manifest, outputs_by_split, progress=None):
    """Bind one independently selected candidate to the manifest's full D1-D3.

    outputs_by_split contains only certification outputs, in manifest order.
    Core CRC arithmetic remains exclusively in certify_cascade/certify.
    """
    if (selection.status != 'selected' or selection.candidate_id != candidate.candidate_id
            or selection.candidate_hash != candidate.candidate_hash):
        raise ValueError('Selected candidate ID/hash mismatch')
    import json
    provenance = json.loads(candidate.audit_json).get('provenance', {})
    if provenance.get('manifest_hash') != manifest.manifest_hash:
        raise ValueError('Candidate/manifest hash mismatch')
    if selection.split_hash != manifest.split_hash('D_rule'):
        raise ValueError('Selection/manifest split hash mismatch')
    if set(outputs_by_split) != {'D1', 'D2', 'D3'}:
        raise ValueError('Certification requires exactly D1, D2, D3')
    policy = candidate.certification_policy(tuple(manifest.split_hash(f'D{k}') for k in (1, 2, 3)))
    data = []
    for k in range(3):
        name = f'D{k + 1}'
        stages = tuple(tuple(stage) for stage in outputs_by_split[name])
        if len(stages) != 3 or any(len(stage) != len(manifest.splits[name]) for stage in stages):
            raise ValueError(f'{name} must contain complete three-layer outputs')
        data.append(StageData(candidate.candidate_hash, manifest.split_hash(name),
                              tuple(tuple(v.confidence for v in stage) for stage in stages),
                              tuple(v.error for v in stages[k])))
    return certify_cascade(policy, d1=data[0], d2=data[1], d3=data[2], progress=progress)


def certification_diagnostics(result):
    """Report frozen thresholds and utilization without changing CRC decisions."""
    from math import inf
    rows = []
    for stage, threshold in zip(result.stages, result.policy.thresholds):
        rows.append({
            'stage': f'L{stage.stage_index}', 'split_hash': stage.split_hash,
            'n_k': stage.sample_count, 'm_k': stage.accepted_error_count,
            'reach_count': stage.reach_count, 'accepted_count': stage.accepted_count,
            't_k': threshold, 'alpha_k': stage.alpha_k,
            'z_hat_k': stage.risk_contribution, 'z_tilde_k': stage.corrected_risk,
            'U_k': stage.corrected_risk / stage.alpha_k if stage.alpha_k else inf,
            'margin': stage.margin, 'A_k': stage.certified,
            'crc_status': 'Pass' if stage.certified else 'NC',
        })
    return {'stages': rows, 'failed_stages': [r['stage'] for r in rows if not r['A_k']],
            'highest_utilization_stage': max(rows, key=lambda r: r['U_k'])['stage'],
            'sum_corrected_risk': result.corrected_risk_sum, 'A': result.all_certified}
