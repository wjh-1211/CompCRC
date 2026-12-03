"""Sequential online execution: call only reached models; no precomputation."""

from dataclasses import dataclass
from math import fsum

from compcrc.execution.cascade import QueryRoute, ModelOutput
from compcrc.execution.fallback import FinalAnswer, certification_failure_answer
from compcrc.execution.simulation import QueryResult


@dataclass(frozen=True)
class OnlineResult:
    query: QueryResult
    outputs: tuple[ModelOutput | None, ...]
    fallback_type: str | None


def execute_query(sample, *, decision, candidate, costs, invoke):
    """invoke(stage_index, sample) returns ModelOutput; no hidden extra calls."""
    if decision.state != 'cascade_enabled':
        route = QueryRoute((False,) * 3, (False,) * 3, None)
        return OnlineResult(QueryResult(route, certification_failure_answer(), 0., (False,) * 3),
                            (None,) * 3, 'certification_failure')
    if candidate is None or (candidate.candidate_id, candidate.candidate_hash) != (decision.candidate_id, decision.candidate_hash):
        raise ValueError('Online deployment candidate ID/hash mismatch')
    outputs = [None] * 3
    arrive = [False] * 3
    accepted = [False] * 3
    accepted_stage = None
    for k, threshold in enumerate(candidate.thresholds):
        arrive[k] = True
        output = invoke(k, sample)
        if not isinstance(output, ModelOutput):
            raise ValueError('invoke must return evaluated ModelOutput')
        outputs[k] = output
        if output.confidence >= threshold:
            accepted[k], accepted_stage = True, k
            break
    source = accepted_stage if accepted_stage is not None else max(range(3), key=lambda i: outputs[i].confidence)
    final = FinalAnswer(outputs[source], source, accepted_stage is None)
    route = QueryRoute(tuple(arrive), tuple(accepted), accepted_stage)
    loss = tuple(bool(a and v.error) for a, v in zip(accepted, outputs))
    return OnlineResult(QueryResult(route, final, fsum(costs.weights[k] for k in range(3) if arrive[k]), loss),
                        tuple(outputs), 'cascade_end' if accepted_stage is None else None)
