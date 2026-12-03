"""Test-only metrics from actual deployed traces, independent of CRC records."""

from dataclasses import asdict


def evaluate_test(result, reference, *, deployment_state=None):
    ratio = result.cost_ratio(reference)
    n = len(result.sample_ids)
    failure_count = n if deployment_state in ('no_candidate', 'certification_failed') else 0
    end_count = sum(q.final.cascade_end_fallback for q in result.queries)
    return {
        'test_count': n, 'abstention_count': failure_count, 'answer_coverage': (n - failure_count) / n, 'observed_risk': result.accepted_error_risk,
        'accuracy': result.accuracy, 'average_cost': result.average_cost,
        'route_only_average_cost': reference.average_cost,
        'normalized_cost_ratio': ratio, 'accuracy_per_cost': result.accuracy / ratio if ratio else None,
        'accuracy_per_cost_unit': result.accuracy / result.average_cost if result.average_cost else None,
        'fallback_count': failure_count + end_count,
        'fallback_rate': (failure_count + end_count) / n,
        'certification_failure_count': failure_count, 'certification_failure_rate': failure_count / n,
        'cascade_end_count': end_count, 'cascade_end_rate': end_count / n,
        'stages': [{'stage': f'L{k}', **asdict(stage)} for k, stage in enumerate(result.stages, 1)],
    }


def query_records(result, outputs, costs, *, deployment_state=None):
    """Keep precomputed output separate from whether a policy actually called it."""
    failure = deployment_state in ('no_candidate', 'certification_failed')
    rows = []
    for i, (sid, query) in enumerate(zip(result.sample_ids, result.queries)):
        layers = []
        for k, stage in enumerate(outputs):
            value = stage[i]
            layers.append({'stage': f'L{k + 1}', **asdict(value),
                           'correctness': not value.error,
                           'reached': query.route.arrive[k], 'accepted': query.route.accept[k],
                           'invocation_cost': costs.weights[k] if query.route.arrive[k] else 0.})
        rows.append({'sample_id': sid, 'layers': layers,
                     'final_answer': query.final.output.answer if query.final.output is not None else None,
                     'final_correctness': not query.final.output.error if query.final.output is not None else None,
                     'answer_source_stage': f'L{query.final.source_stage + 1}' if query.final.source_stage is not None else None,
                     'accepted_stage': None if query.route.accepted_stage is None else f'L{query.route.accepted_stage + 1}',
                     'fallback_type': 'certification_failure' if failure else ('cascade_end' if query.final.cascade_end_fallback else None),
                     'total_invocation_cost': query.cost})
    return rows
