"""Offline evaluation of fixed policies with precomputed three-layer outputs."""

from dataclasses import dataclass
from math import fsum

from compcrc.execution.cascade import ModelOutput, QueryRoute, standard_cascade
from compcrc.execution.costs import CostModel
from compcrc.execution.fallback import FinalAnswer, select_answer
from compcrc.core.routing import _three
from compcrc.core.stage import StageResult, _vector, evaluate_stage


@dataclass(frozen=True)
class QueryResult:
    route: QueryRoute
    final: FinalAnswer
    cost: float
    stage_losses: tuple[bool, bool, bool]


@dataclass(frozen=True)
class SimulationResult:
    sample_ids: tuple[str, ...]
    queries: tuple[QueryResult, ...]
    stages: tuple[StageResult, ...]
    average_cost: float
    accuracy: float
    accepted_error_risk: float
    fallback_rate: float
    cost_basis: str
    cost_weights: tuple[float, float, float]

    def cost_ratio(self, reference: "SimulationResult") -> float:
        if self.sample_ids != reference.sample_ids:
            raise ValueError("Cost comparisons require the same evaluation samples and order")
        if (self.cost_basis, self.cost_weights) != (reference.cost_basis, reference.cost_weights):
            raise ValueError("Cost comparisons require the same cost basis and weights")
        return self.average_cost / reference.average_cost


def simulate_cascade(outputs, thresholds, costs: CostModel, *, sample_ids, route_thresholds=None) -> SimulationResult:
    """Use only a frozen threshold vector; no tuning, CRC correction or I/O.

    outputs is stage-major, in the same query order for all three stages.
    Precomputation/cache hits do not change the policy's charged calls.
    The caller binds that query order to its manifest or evaluation split.
    """
    stages = tuple(_vector(xs, "stage outputs") for xs in _three(outputs, "outputs"))
    if len({len(xs) for xs in stages}) != 1:
        raise ValueError("Output stages must have equal sample counts")
    if any(not isinstance(value, ModelOutput) for xs in stages for value in xs):
        raise ValueError("Every stage output must be an evaluated ModelOutput")
    sample_ids = tuple(sample_ids)
    if (len(sample_ids) != len(stages[0])
            or any(not isinstance(value, str) or not value for value in sample_ids)
            or len(set(sample_ids)) != len(sample_ids)):
        raise ValueError("Unique non-empty sample IDs must match the output query order")
    scores = tuple(tuple(value.confidence for value in xs) for xs in stages)
    errors = tuple(tuple(value.error for value in xs) for xs in stages)
    thresholds = tuple(thresholds)
    if route_thresholds is None:
        execution = standard_cascade(scores, thresholds)
    else:
        from compcrc.core.routing import route_gated_cascade, _thresholds
        from compcrc.execution.cascade import StandardExecution
        route_thresholds = _thresholds(route_thresholds, "route_thresholds")
        routing = route_gated_cascade(scores, scores, route_thresholds, thresholds)
        execution = StandardExecution(routing, tuple(
            QueryRoute(arrive, accept, next((k for k, yes in enumerate(accept) if yes), None))
            for arrive, accept in zip(zip(*routing.arrive), zip(*routing.accept))))
        thresholds = tuple(max(a, b) for a, b in zip(thresholds, route_thresholds))
    costs_per_query = costs.query_costs(execution.routing.arrive)
    statistics = tuple(evaluate_stage(score, error, arrive, threshold)
                       for score, error, arrive, threshold in
                       zip(scores, errors, execution.routing.arrive, thresholds))
    queries = []
    for values, route, cost in zip(zip(*stages), execution.queries, costs_per_query):
        final = select_answer(values, accepted_stage=route.accepted_stage)
        losses = tuple(accepted and value.error for accepted, value in zip(route.accept, values))
        queries.append(QueryResult(route, final, cost, losses))
    n = len(queries)
    return SimulationResult(
        sample_ids, tuple(queries), statistics, fsum(costs_per_query) / n,
        sum(not query.final.output.error for query in queries) / n,
        sum(sum(query.stage_losses) for query in queries) / n,
        sum(query.final.cascade_end_fallback for query in queries) / n,
        costs.basis, costs.weights,
    )
