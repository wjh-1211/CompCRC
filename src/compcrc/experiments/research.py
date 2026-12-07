"""RQ2–RQ4 reuse the current standard kernel; freeze every point before Test."""
from compcrc.baselines.route_baseline import calibrate_route_only, calibrate_route_reference
from compcrc.baselines.global_crc import fit_global, check_global, simulate_global
from compcrc.core.allocation import RULES
from compcrc.core.certification import StageData, certify_cascade, certification_diagnostics
from compcrc.datasets import stable_hash
from compcrc.datasets.splitting import SplitSizes
from compcrc.execution.costs import CostModel
from compcrc.execution.deployment import DeploymentDecision, decide_deployment, simulate_deployment
from compcrc.execution.simulation import simulate_cascade
from compcrc.execution.evaluation import evaluate_test, query_records
from compcrc.runtime.artifacts import save_artifacts
from compcrc.runtime.overall_comparison import baseline_settings, split_baseline_pool
from compcrc.runtime.pipeline import prepare_compcrc

ALPHAS = tuple(i / 100 for i in range(20, 81, 5))
RQ2_ALPHAS = {'mmlu': (.20, .45), 'gsm8k': (.25, .45), 'hellaswag': (.35, .45)}


def run_research(*, experiment, config, manifest, output_source, global_alpha, run_id,
                 output_root=None, progress=None):
    if experiment not in ('rq2', 'rq3', 'rq4') or global_alpha != .45:
        raise ValueError('RQ2–RQ4 use fixed protocol grids; do not override --alpha')
    if (config.dataset != manifest.dataset or output_source.manifest.to_dict() != manifest.to_dict()
            or output_source.config_hash != config.config_hash
            or stable_hash(manifest.payload()) != manifest.manifest_hash
            or manifest.sizes != SplitSizes.from_config(config)):
        raise ValueError('Research dataset/config/manifest mismatch')
    from compcrc.datasets.splitting import LEAVES
    if set(output_source.records) != {sid for name in LEAVES for sid in manifest.splits[name]}:
        raise ValueError('RQ2–RQ4 require full seven-leaf outputs, not an RQ1-only export')
    grid = RQ2_ALPHAS[config.dataset] if experiment == 'rq2' else (.45,) if experiment == 'rq3' else ALPHAS
    if tuple(config.values['experiments'][experiment]['alpha']) != grid:
        raise ValueError('Config budget grid does not match fixed protocol grids; use the current research config')
    def notify(message):
        if progress:
            progress(message)
    cached = {}
    def get(name):
        if name not in cached:
            cached[name] = output_source.get(name)
        return cached[name]
    costs = CostModel.from_config(config)
    route_outputs = get('D_route')
    route = calibrate_route_only(manifest=manifest, sample_ids=manifest.splits['D_route'],
                                confidences=tuple(tuple(v.confidence for v in s) for s in route_outputs),
                                config=config, outputs=route_outputs)
    route_reference = calibrate_route_reference(
        manifest=manifest, sample_ids=manifest.splits['D_route'],
        confidences=tuple(tuple(v.confidence for v in stage) for stage in route_outputs), config=config)
    specifications = [(alpha, RULES) for alpha in grid]
    settings = baseline_settings(config) if experiment == 'rq4' else None
    if settings:
        design_ids, cert_ids = split_baseline_pool(manifest, settings['design_fraction'])
        design = output_source.get_subset('baseline_design', design_ids)
        baseline_cert = output_source.get_subset('baseline_cert', cert_ids)
        design_reference = route.simulate(design, costs, sample_ids=design_ids)
    points = []
    for index, (alpha, rules) in enumerate(specifications, 1):
        notify(f'[{experiment.upper()} {index}/{len(specifications)}] alpha={alpha:.2f}, rules={",".join(rules)}')
        pool, selection, candidate, certification, decision = prepare_compcrc(
            config=config, manifest=manifest, get_outputs=get, route=route_reference, costs=costs,
            global_alpha=alpha, rules=rules, progress=progress)
        gated = None
        if experiment == 'rq4':
            from compcrc.baselines.route_gated import prepare_route_gated
            gated_candidate, gated_decision, gated_audit = prepare_route_gated(
                config=config, manifest=manifest, route=route_reference, costs=costs,
                get_outputs=get, global_alpha=alpha, progress=progress)
            gated = (gated_candidate, gated_decision, gated_audit)
        if experiment == 'rq3':
            # Uniform is a predeclared ablation, not a competing rule selection.
            # Its thresholds and budgets were frozen in the same D_alloc pool.
            uniform = next((c for c in pool.candidates if c.rule == 'uniform'), None)
            uniform_cert = None
            if uniform is not None:
                data = []
                for k, name in enumerate(('D1', 'D2', 'D3')):
                    outputs = get(name)
                    data.append(StageData(
                        uniform.candidate_hash, manifest.split_hash(name),
                        tuple(tuple(v.confidence for v in stage) for stage in outputs),
                        tuple(v.error for v in outputs[k])))
                policy = uniform.certification_policy(tuple(manifest.split_hash(f'D{k}') for k in (1, 2, 3)))
                uniform_cert = certify_cascade(policy, d1=data[0], d2=data[1], d3=data[2])
            points.append(dict(alpha=alpha, rule='uniform', pool=pool, selection=None,
                               candidate=uniform, certification=uniform_cert,
                               decision=decide_deployment(uniform, uniform_cert)))
        points.append(dict(alpha=alpha, rule=None,
                           pool=pool, selection=selection, candidate=candidate,
                           certification=certification, decision=decision,
                           gated=gated))
        if settings:
            policy, _ = fit_global(design, costs, sample_ids=design_ids, alpha=alpha,
                                   reference_cost=design_reference.average_cost,
                                   reference_accuracy=design_reference.accuracy,
                                   cost_ratio_cap=config.values['allocator']['rho_max'])
            check = check_global(policy, baseline_cert, costs, sample_ids=cert_ids) if policy else None
            state = 'no_candidate' if policy is None else 'cascade_enabled' if check['status'] == 'Pass' else 'certification_failed'
            points[-1].update(global_policy=policy, global_check=check, global_state=state)
    notify(f'[{experiment.upper()}] 所有策略与认证已冻结；开始 Test')
    test = get('Test')
    ids = manifest.splits['Test']
    reference = route.simulate(test, costs, sample_ids=ids)
    common = dict(dataset=config.dataset, experiment=experiment, run_id=run_id,
                  config_hash=config.config_hash, manifest_hash=manifest.manifest_hash)
    rows, cert_rows, queries, stages = [], [], [], {}
    for point in points:
        alpha, candidate, cert, decision = (point[k] for k in ('alpha','candidate','certification','decision'))
        diagnostic = certification_diagnostics(cert) if cert else None
        context = dict(global_alpha=alpha, allocation_rule=point['rule'] or (candidate.rule if candidate else None))
        for k in range(3):
            detail = diagnostic['stages'][k] if diagnostic else dict(
                stage=f'L{k+1}', split_hash=manifest.split_hash(f'D{k+1}'), n_k=len(manifest.splits[f'D{k+1}']),
                m_k=None, reach_count=None, accepted_count=None, t_k=None, alpha_k=None,
                z_hat_k=None, z_tilde_k=None, U_k=None, margin=None, A_k=None, crc_status='NC')
            cert_rows.append({**common, **context, 'method':'CompCRC', **detail,
                              'stage_status': ('Pass' if detail['A_k'] else 'Fail') if cert else 'no_candidate'})
        deployed = simulate_deployment(decision, candidate, test, costs, sample_ids=ids)
        hypothetical = simulate_cascade(test, candidate.thresholds, costs, sample_ids=ids) if candidate else None
        methods = [('CompCRC', deployed, hypothetical, decision.state,
                    'Pass' if decision.state == 'cascade_enabled' else 'NC', candidate)]
        if settings:
            policy, state = point['global_policy'], point['global_state']
            hypothetical_global = simulate_global(test, costs, sample_ids=ids, threshold=policy['threshold']) if policy else None
            actual = hypothetical_global if state == 'cascade_enabled' else simulate_deployment(
                DeploymentDecision(state, 'baseline_unavailable', None, None), None, test, costs, sample_ids=ids)
            check = point['global_check']
            raw = check['check'] if check else None
            cert_rows.append({**common, **context, 'method':'Global-CRC', 'allocation_rule':None, 'stage':'system',
                              'split_hash':None, 'n_k':len(cert_ids),
                              'm_k':raw['loss_sum'] if raw else None,
                              'reach_count':None, 'accepted_count':None,
                              't_k':policy['threshold'] if policy else None, 'alpha_k':alpha,
                              'z_hat_k':raw['empirical_risk'] if raw else None,
                              'z_tilde_k':raw['corrected_risk'] if raw else None,
                              'U_k':raw['corrected_risk']/alpha if raw else None,
                              'margin':alpha-raw['corrected_risk'] if raw else None,
                              'A_k':state == 'cascade_enabled', 'crc_status':'N/A',
                              'stage_status':('Pass' if state == 'cascade_enabled' else 'Fail') if policy else 'no_candidate'})
            methods.append(('Global-CRC', actual, hypothetical_global, state,
                            'Pass' if state == 'cascade_enabled' else 'NC', None))
        if experiment == 'rq4':
            gated_candidate, gated_decision, gated_audit = point['gated']
            from compcrc.baselines.route_gated import simulate_route_gated
            gated_result = simulate_route_gated(
                gated_candidate, gated_decision, test, costs, sample_ids=ids,
                route_thresholds=route_reference.thresholds)
            gated_status = ('Pass' if gated_audit['empirical_check_status'] == 'Pass' else 'NC')
            methods.append(('Route-Gated CompCRC', gated_result, gated_result,
                            gated_decision.state, gated_status, gated_candidate))
            gated_diagnostics = gated_audit.get('empirical_diagnostics')
            if gated_diagnostics:
                for detail in gated_diagnostics['stages']:
                    cert_rows.append({**common, 'global_alpha': alpha,
                                      'allocation_rule': gated_candidate.rule,
                                      'method': 'Route-Gated CompCRC',
                                      **{key: detail.get(key) for key in (
                                          'stage', 'split_hash', 'n_k', 'm_k', 'reach_count',
                                          'accepted_count', 't_k', 'alpha_k', 'z_hat_k',
                                          'z_tilde_k', 'U_k', 'margin', 'A_k')},
                                      'stage_status': gated_status, 'crc_status': 'N/A'})
        for method, actual, hypothetical, state, status, selected in methods:
            method_context = {**context, 'allocation_rule':
                              selected.rule if method == 'Route-Gated CompCRC' and selected else
                              context['allocation_rule'] if method == 'CompCRC' else None}
            metrics = evaluate_test(actual, reference, deployment_state=state)
            key = f'{method}/{alpha:.2f}/{point["rule"] or "all"}'
            stages[key] = metrics.pop('stages')
            rows.append({**common, **method_context, 'method':method, **metrics,
                         'deployment_state':state, 'crc_status':status if method == 'CompCRC' else 'N/A',
                         'empirical_check_status':status if method in ('Global-CRC', 'Route-Gated CompCRC') else 'N/A',
                         'certification_status':status,
                         'formal_guarantee':'stagewise_accepted_error_crc' if method == 'CompCRC' else 'none',
                         'candidate_id':selected.candidate_id if selected else None,
                         'candidate_hash':selected.candidate_hash if selected else None,
                         'thresholds':selected.thresholds if selected else ((point['global_policy']['threshold'],) if method == 'Global-CRC' and point['global_policy'] else None),
                         'local_budgets':selected.local_budgets if selected else None,
                         'candidate_observed_risk':hypothetical.accepted_error_risk if hypothetical else None,
                         'candidate_average_cost':hypothetical.average_cost if hypothetical else None,
                         'candidate_cost_ratio':hypothetical.cost_ratio(reference) if hypothetical else None,
                         'highest_utilization_stage':diagnostic['highest_utilization_stage'] if diagnostic and method == 'CompCRC' else None,
                         'minimum_passing_alpha':None, 'efficiency_change_percent':None})
            queries.extend({**method_context, 'method':method, **q} for q in query_records(actual, test, costs, deployment_state=state))
    if experiment == 'rq4':
        for method in ('CompCRC', 'Global-CRC', 'Route-Gated CompCRC'):
            passed = [r['global_alpha'] for r in rows if r['method'] == method and r['certification_status'] == 'Pass']
            for row in rows:
                if row['method'] == method:
                    row['minimum_passing_alpha'] = min(passed) if passed else None
    if experiment == 'rq3':
        base, selected = rows
        if base['accuracy_per_cost'] and selected['accuracy_per_cost'] is not None:
            selected['efficiency_change_percent'] = (selected['accuracy_per_cost'] / base['accuracy_per_cost'] - 1) * 100
    # Reuse existing artifact fields only; experiment results live in result/certificate rows.
    audit = dict(config=config.to_dict(), config_hash=config.config_hash, manifest=manifest.to_dict(),
                 output_protocol=output_source.model_protocol, route_policy=route.to_dict(),
                 deployment={'candidate_id':None, 'candidate_hash':None},
                 test_metrics={f'{r["method"]}/{r["global_alpha"]}/{r["allocation_rule"]}':r for r in rows},
                 test_stages=stages)
    root = output_root if output_root is not None else config.output_root()
    path = save_artifacts(root, dataset=config.dataset, experiment=experiment, run_id=run_id,
                          audit=audit, main_rows=rows, certification_rows=cert_rows, queries=queries)
    from compcrc.runtime.publication import generate_publication
    generate_publication(root)
    notify(f'[结果] {path}')
    return dict(path=path, main_rows=rows, certification_rows=cert_rows, audit=audit, queries=queries,
                preparations=points)
