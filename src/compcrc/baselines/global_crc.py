"""Single-threshold full-system baseline, independently checked after freezing.

Adapted from legacy global_crc_v2; no historical relaxed-constraint fallback.
The arithmetic check alone is not a formal aggregate risk theorem.
"""

from dataclasses import asdict
from math import nextafter, inf

from compcrc.core.crc import certify, _unit_interval
from compcrc.datasets import stable_hash
from compcrc.execution.ordered_cascade import validate_inputs, ordered_choices, choice_metrics, simulate_ordered


def simulate_global(outputs, costs, *, sample_ids, threshold):
    return simulate_ordered(outputs, costs, sample_ids=sample_ids,
                            order=(0, 1, 2), thresholds=(threshold, threshold))


def fit_global(outputs, costs, *, sample_ids, alpha, reference_cost, reference_accuracy, cost_ratio_cap):
    reference_accuracy = _unit_interval(reference_accuracy, 'reference_accuracy')
    stages, ids = validate_inputs(outputs, sample_ids)
    scores = tuple(tuple(v.confidence for v in stage) for stage in stages)
    # Preserve legacy's observed-value candidates, including the L3 values.
    candidates = sorted({0., *(v for stage in scores for v in stage),
                         nextafter(max(v for stage in scores for v in stage), inf)})
    rows = []
    for threshold in candidates:
        choices = ordered_choices(scores, (0, 1, 2), (threshold, threshold), strict=False)
        accuracy, cost = choice_metrics(stages, choices, costs)
        errors = sum(stages[k][i].error for i, (k, _) in enumerate(choices))
        corrected = (errors + 1) / (len(ids) + 1)
        rows.append({'threshold': threshold, 'accuracy': accuracy, 'average_cost': cost,
                     'error_count': errors, 'corrected_design_risk': corrected,
                     'feasible': corrected <= alpha and accuracy >= reference_accuracy
                     and cost <= reference_cost * cost_ratio_cap})
    feasible = [row for row in rows if row['feasible']]
    if not feasible:
        return None, rows
    selected = min(feasible, key=lambda r: (
        r['average_cost'] / r['accuracy'] if r['accuracy'] else inf,
        r['average_cost'], -r['accuracy'], r['threshold']))
    policy = {'version': 'global-crc-independent-check-v4',
              'threshold': selected['threshold'], 'alpha': alpha,
              'best_design_accuracy': max(row['accuracy'] for row in feasible),
              'minimum_design_accuracy': reference_accuracy,
              'design_accuracy': selected['accuracy'], 'design_average_cost': selected['average_cost'],
              'corrected_design_risk': selected['corrected_design_risk'],
              'design_hash': stable_hash({'ids': ids, 'outputs': [[asdict(v) for v in s] for s in stages]}),
              'reference_cost': reference_cost, 'cost_ratio_cap': cost_ratio_cap,
              'selection': 'min_cost_per_accuracy_under_risk_accuracy_and_cost_constraints'}
    return policy, rows


def check_global(policy, outputs, costs, *, sample_ids):
    result = simulate_global(outputs, costs, sample_ids=sample_ids, threshold=policy['threshold'])
    check = certify([float(q.final.output.error) for q in result.queries], policy['alpha'])
    return {'policy_hash': stable_hash(policy), 'sample_ids': list(result.sample_ids),
            'check': asdict(check), 'status': 'Pass' if check.certified else 'NC',
            'scope': 'independent_full_system_corrected_risk_check'}
