"""Independent D_rule comparison; never searches or certifies candidates."""

from dataclasses import dataclass
from math import inf

from compcrc.core.allocation import RULES
from compcrc.datasets import stable_hash
from compcrc.execution.simulation import simulate_cascade


@dataclass(frozen=True)
class SelectionScore:
    candidate_id: str
    candidate_hash: str
    rule: str
    accuracy: float
    average_cost: float
    cei: float
    rank: int


@dataclass(frozen=True)
class SelectionResult:
    status: str
    candidate_id: str | None
    candidate_hash: str | None
    split_hash: str
    data_hash: str
    ranking: tuple[SelectionScore, ...]
    rule_order: tuple[str, ...]

    @classmethod
    def no_candidate(cls, *, split_hash, rule_order):
        return cls('no_candidate', None, None, split_hash, '', (), tuple(rule_order))


def select_candidate(pool, *, manifest, outputs, costs, rule_order, objective='cei',
                     reference=None, rho_max=None):
    """Filter by the same D_rule reference, then rank frozen candidates.

    CEI ties prefer lower maximum D_rule empirical risk/budget utilization,
    then higher accuracy and lower cost before the fixed rule/ID order.
    This is development-set ranking, not certification. Frozen thresholds and
    budgets never change, and independent certification results are not read.
    """
    from dataclasses import asdict
    import json
    if objective not in {'cei', 'accuracy'}:
        raise ValueError('Unknown candidate selection objective')
    if reference is not None:
        from compcrc.execution.costs import _price
        _price(rho_max, 'rho_max', positive=True)
    order = tuple(rule_order)
    if len(order) != len(RULES) or set(order) != set(RULES):
        raise ValueError("Selection rule_order must contain each allocation rule exactly once")
    if json.loads(pool.provenance_json)['manifest_hash'] != manifest.manifest_hash:
        raise ValueError("Candidate pool/selection manifest hash mismatch")
    split_hash = manifest.split_hash('D_rule')
    if not pool.candidates:
        return SelectionResult.no_candidate(split_hash=split_hash, rule_order=order)
    ids = manifest.splits['D_rule']
    stages = tuple(tuple(stage) for stage in outputs)
    data_hash = stable_hash({'split_hash': split_hash, 'ids': ids,
                             'outputs': [[asdict(v) for v in stage] for stage in stages]})
    scores = []
    for candidate in pool.candidates:
        result = simulate_cascade(stages, candidate.thresholds, costs, sample_ids=ids)
        if reference is not None and (result.accuracy < reference.accuracy
                                     or result.cost_ratio(reference) > rho_max):
            continue
        utilization = max(stage.risk_contribution / budget if budget else
                          (inf if stage.risk_contribution else 0.)
                          for stage, budget in zip(result.stages, candidate.local_budgets))
        scores.append((candidate, result.accuracy, result.average_cost,
                       result.average_cost / result.accuracy if result.accuracy else inf,
                       utilization))
    scores.sort(key=lambda row: ((row[3], row[4], -row[1], row[2])
                                if objective == 'cei' else (-row[1], row[2]))
                + (order.index(row[0].rule), row[0].candidate_id))
    ranking = tuple(SelectionScore(c.candidate_id, c.candidate_hash, c.rule, accuracy,
                                   cost, cei, rank)
                    for rank, (c, accuracy, cost, cei, _) in enumerate(scores, 1))
    if not ranking:
        return SelectionResult('no_candidate', None, None, split_hash, data_hash, (), order)
    winner = ranking[0]
    return SelectionResult('selected', winner.candidate_id, winner.candidate_hash,
                           split_hash, data_hash, ranking, order)
