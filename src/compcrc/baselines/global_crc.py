"""Single-threshold full-system baseline, independently checked after freezing.

Adapted from legacy global_crc_v2; no historical relaxed-constraint fallback.
The arithmetic check alone is not a formal aggregate risk theorem.
"""

from dataclasses import asdict
from math import nextafter, inf

from compcrc.core.crc import certify
from compcrc.datasets import stable_hash
from compcrc.execution.ordered_cascade import validate_inputs, ordered_choices, choice_metrics, simulate_ordered


def simulate_global(outputs, costs, *, sample_ids, threshold):
    return simulate_ordered(outputs, costs, sample_ids=sample_ids,
                            order=(0, 1, 2), thresholds=(threshold, threshold))


def fit_global(outputs, costs, *, sample_ids, alpha, reference_cost, cost_ratio_cap):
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
                     'corrected_design_risk': corrected,
                     'feasible': corrected <= alpha and cost <= reference_cost * cost_ratio_cap})
    feasible = [row for row in rows if row['feasible']]
    selected = min(feasible, key=lambda r: (-r['accuracy'], r['average_cost'], r['threshold'])) if feasible else None
    policy = None if selected is None else {'version': 'global-crc-independent-check-v1',
              'threshold': selected['threshold'], 'alpha': alpha,
              'design_hash': stable_hash({'ids': ids, 'outputs': [[asdict(v) for v in s] for s in stages]}),
              'reference_cost': reference_cost, 'cost_ratio_cap': cost_ratio_cap,
              'selection': 'max_accuracy_then_min_cost_then_min_threshold'}
    return policy, rows


def check_global(policy, outputs, costs, *, sample_ids):
    result = simulate_global(outputs, costs, sample_ids=sample_ids, threshold=policy['threshold'])
    check = certify([float(q.final.output.error) for q in result.queries], policy['alpha'])
    return {'policy_hash': stable_hash(policy), 'sample_ids': list(result.sample_ids),
            'check': asdict(check), 'status': 'Pass' if check.certified else 'NC',
            'formal_guarantee': 'none', 'scope': 'independent_full_system_corrected_risk_check'}
