"""Fixed ordered model calls with early acceptance and a forced last answer."""

from math import fsum, isfinite

from compcrc.execution.cascade import ModelOutput, QueryRoute
from compcrc.execution.fallback import FinalAnswer
from compcrc.execution.simulation import QueryResult, SimulationResult
from compcrc.core.stage import StageResult


def validate_inputs(outputs, sample_ids):
    stages = tuple(tuple(stage) for stage in outputs)
    ids = tuple(sample_ids)
    if (len(stages) != 3 or not ids or len(ids) != len(set(ids))
            or any(not isinstance(sid, str) or not sid for sid in ids)
            or any(len(stage) != len(ids) for stage in stages)
            or any(not isinstance(v, ModelOutput) for stage in stages for v in stage)):
        raise ValueError('Ordered cascade requires three complete stages and unique sample IDs')
    return stages, ids


def ordered_choices(scores, order, thresholds, *, strict):
    """Return source model and actual call order; never inspect correctness."""
    order, thresholds = tuple(order), tuple(thresholds)
    if (not order or any(type(k) is not int or k not in range(3) for k in order)
            or len(set(order)) != len(order) or len(thresholds) != len(order) - 1
            or any(isinstance(t, bool) or not isinstance(t, (int, float)) or not isfinite(t) for t in thresholds)):
        raise ValueError('Invalid unique model order or nonterminal thresholds')
    if len(scores) != 3 or not scores[0] or len({len(stage) for stage in scores}) != 1:
        raise ValueError('Scores must contain three equally sized nonempty stages')
    result = []
    for i in range(len(scores[0])):
        called = []
        for position, k in enumerate(order):
            called.append(k)
            if position == len(order) - 1:
                break
            score, threshold = scores[k][i], thresholds[position]
            accepted = score > threshold if strict else score >= threshold
            if accepted:
                break
        result.append((k, tuple(called)))
    return tuple(result)


def choice_metrics(outputs, choices, costs):
    n = len(choices)
    accuracy = sum(not outputs[k][i].error for i, (k, _) in enumerate(choices)) / n
    average_cost = fsum(fsum(costs.weights[k] for k in calls) for _, calls in choices) / n
    return accuracy, average_cost


def simulate_ordered(outputs, costs, *, sample_ids, order, thresholds, strict=False):
    stages, ids = validate_inputs(outputs, sample_ids)
    order, thresholds = tuple(order), tuple(thresholds)
    scores = tuple(tuple(v.confidence for v in stage) for stage in stages)
    choices = ordered_choices(scores, order, thresholds, strict=strict)
    if len(choices) != len(ids):
        raise ValueError('Scores must match output sample count')
    queries = []
    for i, (source, called) in enumerate(choices):
        arrive = tuple(k in called for k in range(3))
        accept = tuple(k == source for k in range(3))
        losses = tuple(accept[k] and stages[k][i].error for k in range(3))
        queries.append(QueryResult(QueryRoute(arrive, accept, source),
                                   FinalAnswer(stages[source][i], source, False),
                                   fsum(costs.weights[k] for k in called), losses))
    n = len(ids)
    statistics = []
    for k in range(3):
        reach = sum(q.route.arrive[k] for q in queries)
        accepted = sum(q.route.accept[k] for q in queries)
        errors = sum(q.stage_losses[k] for q in queries)
        # Full-dataset contribution is errors/n, as in standard simulations.
        threshold = thresholds[tuple(order).index(k)] if k in order[:-1] else None
        statistics.append(StageResult(threshold, reach, n, accepted, errors,
                                      errors / n, accepted / n,
                                      sum(q.route.arrive[k] and not q.route.accept[k] and not stages[k][i].error
                                          for i, q in enumerate(queries)) / n,
                                      errors / accepted if accepted else None))
    accuracy, average_cost = choice_metrics(stages, choices, costs)
    return SimulationResult(ids, tuple(queries), tuple(statistics), average_cost,
                            accuracy, sum(q.final.output.error for q in queries) / n,
                            0., costs.basis, costs.weights)
