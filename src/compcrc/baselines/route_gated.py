"""Independent Route-Gated empirical experiment, with no formal CRC claim.

Current raw and CRC confidences both use the configured token confidence.
Thus dual gates equal a maximum threshold. This variant maximizes development
accuracy under the existing risk/cost constraints, with cost as a tie-break.
Test calls the named gated router. No standard candidate or certification
outcome is consumed here.
"""

from dataclasses import asdict

from compcrc.core.candidate_builder import build_candidate_pool
from compcrc.core.selection import SelectionResult, select_candidate
from compcrc.core.certification import certify_selected, certification_diagnostics
from compcrc.datasets import stable_hash
from compcrc.execution.deployment import decide_deployment, simulate_deployment
from compcrc.execution.simulation import simulate_cascade

METHOD = 'Route-Gated CompCRC'


def compare_route_gates(candidate, decision, route_thresholds, reference, variant):
    """Describe gate activity after evaluation, without selecting any parameters."""
    if reference.sample_ids != variant.sample_ids:
        raise ValueError('Gate comparisons require identical samples and order')
    deployed = decision.state == 'cascade_enabled'
    thresholds = candidate.thresholds if deployed else None
    rows = []
    for k, gate in enumerate(route_thresholds):
        threshold = thresholds[k] if thresholds is not None else None
        rows.append({
            'stage': f'L{k + 1}', 'route_threshold': gate,
            'effective_threshold': max(gate, threshold) if threshold is not None else None,
            'risk_gate_stricter': threshold > gate if threshold is not None else None,
            'route_only_accept_count': sum(q.route.accept[k] for q in reference.queries),
            'variant_accept_count': sum(q.route.accept[k] for q in variant.queries),
        })
    changed_routes = sum(a.route != b.route for a, b in zip(reference.queries, variant.queries))
    return {
        'same_score_max_rule': True,
        'policy_equivalent_to_route_only': deployed and all(
            threshold <= gate for threshold, gate in zip(thresholds, route_thresholds)),
        'changed_route_count': changed_routes,
        'changed_answer_count': sum((a.final.output.answer if a.final.output else None)
                                    != (b.final.output.answer if b.final.output else None)
                                    for a, b in zip(reference.queries, variant.queries)),
        'same_observed_routes': changed_routes == 0,
        'stages': rows,
        'interpretation': ('not_deployed' if not deployed else
                           'route_gate_dominates' if all(t <= g for t, g in zip(thresholds, route_thresholds))
                           else 'risk_gate_adds_constraint'),
    }


def prepare_route_gated(*, config, manifest, route, costs, get_outputs, global_alpha, progress=None):
    def notify(message):
        if progress:
            progress(f'[Route-Gated]{message}')

    notify(f'[D_alloc] 开始独立构建：{len(manifest.splits["D_alloc"])}题')
    pool = build_candidate_pool(manifest=manifest, sample_ids=manifest.splits['D_alloc'],
                                outputs=get_outputs('D_alloc'), route_policy=route, config=config,
                                global_alpha=global_alpha, route_thresholds=route.thresholds,
                                objective='max_accuracy', progress=lambda message: notify(f'[D_alloc]{message}'))
    notify(f'[D_alloc] 完成：{len(pool.candidates)}条有效候选')
    candidate = check = None
    if pool.candidates:
        notify(f'[D_rule] 开始独立选择：{len(manifest.splits["D_rule"])}题')
        selection = select_candidate(pool, manifest=manifest, outputs=get_outputs('D_rule'),
                                     costs=costs, rule_order=config.values['selection']['rule_order'],
                                     objective='accuracy')
        candidate = next(c for c in pool.candidates if c.candidate_id == selection.candidate_id)
        notify(f'[D_rule] 完成：选中 {candidate.rule}')
        # Numerically the same complete-split finite-sample check, explicitly
        # reported as empirical; this is not the standard CompCRC guarantee.
        check = certify_selected(candidate, selection, manifest=manifest,
                                 outputs_by_split={name: get_outputs(name) for name in ('D1', 'D2', 'D3')},
                                 progress=lambda message: notify(f'[经验检查]{message}'))
    else:
        notify('无有效候选，跳过 D_rule、D1、D2、D3，直接拒答')
        selection = SelectionResult.no_candidate(split_hash=manifest.split_hash('D_rule'),
                                                  rule_order=config.values['selection']['rule_order'])
    decision = decide_deployment(candidate, check)
    notify(f'[部署] {decision.state}（经验变体，无正式CRC保证）')
    diagnostics = certification_diagnostics(check) if check else None
    if diagnostics:
        for row in diagnostics['stages']:
            row['empirical_check_status'] = 'Pass' if row['A_k'] else 'NC'
            row['crc_status'] = 'N/A'
    protocol = {'variant': 'route_gated_accuracy_first_v2', 'formal_guarantee': 'none',
                'route_policy_hash': route.policy_hash, 'route_thresholds': route.thresholds,
                'raw_confidence': config.values['versions']['confidence'],
                'crc_confidence': config.values['versions']['confidence'],
                'confidence_protocol': 'raw_equals_crc_token_confidence',
                'construction': 'independent_eight_rules_with_effective_threshold_at_least_route_gate',
                'construction_objective': 'max_accuracy_then_min_cost_then_threshold_tuple',
                'construction_cost_ratio_cap': config.values['allocator']['rho_max'],
                'cost_cap_scope': 'D_alloc_only; not a bound on D_rule or Test',
                'selection': 'independent_D_rule_max_accuracy_then_min_cost', 'failure_fallback': 'abstain',
                'manifest_hash': manifest.manifest_hash, 'config_hash': config.config_hash,
                'global_alpha': global_alpha, 'pool_hash': pool.to_dict()['pool_hash']}
    audit = {'protocol': protocol, 'variant_id': 'route-gated-' + stable_hash(protocol),
             'candidate_pool': pool.to_dict(), 'selection': asdict(selection),
             'empirical_check': asdict(check) if check else None,
             'empirical_diagnostics': diagnostics, 'deployment': asdict(decision),
             'empirical_check_status': ('Pass' if check.all_certified else 'NC') if check else 'N/A'}
    return candidate, decision, audit


def simulate_route_gated(candidate, decision, outputs, costs, *, sample_ids, route_thresholds):
    if decision.state != 'cascade_enabled':
        return simulate_deployment(decision, candidate, outputs, costs, sample_ids=sample_ids)
    return simulate_cascade(outputs, candidate.thresholds, costs, sample_ids=sample_ids,
                            route_thresholds=route_thresholds)
