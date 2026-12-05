"""RQ1: eight aligned methods, D_cal development and frozen standard-run Test."""

import json
import random

from compcrc.baselines.global_crc import fit_global, check_global, simulate_global
from compcrc.baselines.frugalgpt import fit_frugal, simulate_frugal
from compcrc.baselines.single_model import simulate_single_model
from compcrc.core.crc import _unit_interval
from compcrc.datasets import stable_hash
from compcrc.execution.costs import CostModel
from compcrc.execution.deployment import DeploymentDecision, simulate_deployment
from compcrc.execution.simulation import simulate_cascade
from compcrc.execution.evaluation import evaluate_test, query_records
from compcrc.runtime.artifacts import load_artifacts, save_artifacts

METHODS = ('L1 only', 'L2 only', 'L3 only', 'Route-only', 'FrugalGPT-style',
           'Global-CRC', 'CompCRC', 'Route-Gated CompCRC')


def load_baseline_reference(config, manifest, reference_run):
    reference = load_artifacts(config.path(reference_run))
    if (reference['config_hash'] != config.config_hash
            or reference['manifest'] != json.loads(json.dumps(manifest.to_dict()))):
        raise ValueError('Baselines require exactly the CompCRC reference config and manifest')
    route = reference['route_policy']
    if route['route_split_hash'] != manifest.split_hash('D_route'):
        raise ValueError('Reference Route-only policy does not match manifest')
    if reference.get('selection_protocol'):
        selection = reference['selection_protocol']
        if selection['objective'] != 'min_cei_then_rule_order_then_candidate_id':
            # Preserve the existing measured run; report the protocol difference
            # rather than silently rerunning CompCRC on already-seen Test data.
            reference['rq1_protocol_note'] = 'Reference CompCRC selection differs from current constrained CEI protocol'
    return reference


def baseline_settings(config):
    settings = json.loads(config.path('config/compcrc/baselines.json').read_text())
    expected = {
        'version': 'aligned-baselines-no-training-v5', 'development_pool': 'D_cal',
        'design_fraction': .5, 'failure_fallback': 'abstain',
        'frugal_scorer': 'compcrc_native_confidence_no_training',
        'global_accuracy_tolerance': .02, 'global_selection': 'min_cost_with_accuracy_tolerance',
        'frugal_selection': 'max_accuracy_under_budget', 'frugal_order': [0, 1, 2],
        'frugal_budget_fraction': .7,
        'frugal_optimizer': 'conditional_quantile_brute_nelder_mead', 'frugal_quantile_grid_size': 40,
    }
    if settings != expected:
        raise ValueError('Unsupported baseline protocol; update protocol implementation before changing settings')
    return settings


def split_baseline_pool(manifest, fraction):
    """Deterministically repartition only the parent's D_cal membership."""
    ids = list(manifest.splits['D_cal'])
    random.Random(manifest.seed).shuffle(ids)
    boundary = int(len(ids) * fraction)
    return tuple(ids[:boundary]), tuple(ids[boundary:])


def run_rq1(*, config, manifest, output_source, global_alpha, run_id, reference_run,
                  output_root=None, progress=None):
    alpha = _unit_interval(global_alpha, 'alpha')
    if alpha != .45:
        raise ValueError('RQ1 uses alpha=0.45; budget sweeps belong to RQ4')
    reference = load_baseline_reference(config, manifest, reference_run)
    settings = baseline_settings(config)
    if reference['test_metrics']['CompCRC']['global_alpha'] != alpha:
        raise ValueError('Baseline alpha must match the CompCRC reference run')
    if (output_source.config_hash != config.config_hash
            or output_source.manifest.to_dict() != manifest.to_dict()
            or stable_hash(manifest.payload()) != manifest.manifest_hash):
        raise ValueError('Baseline output/config/manifest mismatch')
    def notify(message):
        if progress:
            progress(message)
    # Split only the exact pre-existing D_cal pool, independent of labels/cache.
    design_ids, cert_ids = split_baseline_pool(manifest, settings['design_fraction'])
    ids = (*design_ids, *cert_ids)
    test_ids = tuple(manifest.splits['Test'])
    if not design_ids or not cert_ids or set(ids) & set(test_ids):
        raise ValueError('Need nonempty isolated D_cal design/cert and Test')
    reference_outputs = reference['offline_outputs']['outputs']
    if any(output_source.records[sid] != reference_outputs[sid] for sid in ids):
        raise ValueError('Baseline D_cal outputs must exactly match the CompCRC reference run')
    reference_models = reference['output_protocol'].get('models')
    if reference_models is not None and output_source.model_protocol.get('models') != reference_models:
        raise ValueError('Baseline model protocol must exactly match the CompCRC reference run')
    costs = CostModel.from_config(config)
    cap = config.values['allocator']['rho_max']
    frugal_cap = cap * settings['frugal_budget_fraction']
    thresholds = reference['route_policy']['thresholds']
    notify(f'[RQ1] D_cal={len(ids)}; design={len(design_ids)}, cert={len(cert_ids)}; no D_route/D_rule access')
    if reference.get('rq1_protocol_note'):
        notify(f'[RQ1] {reference["rq1_protocol_note"]}; source={reference_run}')
    design = output_source.get_subset('baseline_design', design_ids)
    design_reference = simulate_cascade(design, thresholds, costs, sample_ids=design_ids)
    global_policy, candidates = fit_global(design, costs, sample_ids=design_ids, alpha=alpha,
                                          reference_cost=design_reference.average_cost, cost_ratio_cap=cap,
                                          accuracy_tolerance=settings['global_accuracy_tolerance'])
    frugal_policy, search = fit_frugal(design, costs, sample_ids=design_ids,
                                      reference_cost=design_reference.average_cost, cost_ratio_cap=frugal_cap)
    frozen_global = stable_hash(global_policy)
    frozen_frugal = stable_hash(frugal_policy)
    check = None
    if global_policy:
        cert = output_source.get_subset('baseline_cert', cert_ids)
        check = check_global(global_policy, cert, costs, sample_ids=cert_ids)
    global_state = ('no_candidate' if global_policy is None else
                    'cascade_enabled' if check['status'] == 'Pass' else 'certification_failed')
    if (stable_hash(global_policy), stable_hash(frugal_policy)) != (frozen_global, frozen_frugal):
        raise ValueError('Frozen policy changed during certification')
    notify('[RQ1] strategies frozen; begin aligned eight-method Test comparison')
    test = output_source.get('Test')
    if any(output_source.records[sid] != reference_outputs[sid] for sid in test_ids):
        raise ValueError('Baseline Test outputs must exactly match the CompCRC reference run')
    route_result = simulate_cascade(test, thresholds, costs, sample_ids=test_ids)
    # Ensure the denominator and every per-query output align with the run being
    # compared, rather than merely trusting an identical sample count.
    recorded = reference['test_metrics']['Route-only']
    if any(abs(recorded[key] - value) > 1e-12 for key, value in
           (('average_cost', route_result.average_cost), ('accuracy', route_result.accuracy))):
        raise ValueError('Test outputs do not reproduce the reference Route-only metrics')
    def abstain(state):
        return simulate_deployment(DeploymentDecision(state, 'baseline_unavailable', None, None),
                                   None, test, costs, sample_ids=test_ids)
    global_result = (simulate_global(test, costs, sample_ids=test_ids, threshold=global_policy['threshold'])
                     if global_state == 'cascade_enabled' else abstain(global_state))
    frugal_state = 'cascade_enabled' if frugal_policy else 'no_candidate'
    frugal_result = (simulate_frugal(frugal_policy, test, costs, sample_ids=test_ids)
                     if frugal_policy else abstain(frugal_state))
    common = {'dataset': config.dataset, 'experiment': 'rq1', 'run_id': run_id,
              'manifest_hash': manifest.manifest_hash, 'config_hash': config.config_hash}
    methods = [(f'L{k+1} only', simulate_single_model(test, costs, sample_ids=test_ids, model_index=k),
                'single_model', None) for k in range(3)]
    methods += [('Route-only', route_result, 'route_only', None),
               ('FrugalGPT-style', frugal_result, frugal_state, frozen_frugal),
               ('Global-CRC', global_result, global_state, frozen_global)]
    rows, queries, stages = [], [], {}
    for method, result, state, policy_hash in methods:
        metrics = evaluate_test(result, route_result, deployment_state=state)
        stages[method] = metrics.pop('stages')
        rows.append({**common, 'method': method, 'global_alpha': alpha if method == 'Global-CRC' else None,
                     'candidate_hash': policy_hash, 'deployment_state': state, **metrics,
                     'crc_status': 'N/A', 'formal_guarantee': 'none',
                     'empirical_check_status': check['status'] if method == 'Global-CRC' and check else 'N/A'})
        queries.extend({'method': method, 'candidate_hash': policy_hash, **q} for q in
                       query_records(result, test, costs, deployment_state=state))
    # Call sequence is important when Frugal searches nonmonotone model orders.
    for q in queries:
        if q['method'] == 'FrugalGPT-style' and frugal_policy:
            q['call_order'] = [f'L{k+1}' for k in frugal_policy['order'] if q['layers'][k]['reached']]
        else:
            q['call_order'] = [v['stage'] for v in q['layers'] if v['reached']]
    # Compare with the exact already-evaluated standard run, preserving its
    # deployed metrics and certification status rather than rebuilding policies.
    for row in rows:
        row['source_run_id'] = run_id
    reference_rows = {}
    reference_queries = [json.loads(line) for line in
                         (config.path(reference_run) / 'queries.jsonl').read_text().splitlines()]
    for method in ('CompCRC', 'Route-Gated CompCRC'):
        original = reference['test_metrics'][method]
        reference_rows[method] = original
        rows.append({**common, **{key: original[key] for key in rows[0]
                                 if key not in common and key != 'source_run_id'},
                     'source_run_id': original['run_id']})
        stages[method] = reference['test_stages'][method]
        original_queries = [q for q in reference_queries if q['method'] == method]
        if tuple(q['sample_id'] for q in original_queries) != test_ids:
            raise ValueError('Reference comparison queries must match the same ordered Test IDs')
        queries.extend({**{key: value for key, value in q.items()
                           if key not in ('run_id', 'manifest_hash', 'config_hash')},
                        'source_run_id': original['run_id'],
                        'call_order': [v['stage'] for v in q['layers'] if v['reached']]}
                       for q in original_queries)
    for q in queries:
        q.setdefault('source_run_id', run_id)
    rows.sort(key=lambda row: METHODS.index(row['method']))
    for row in rows:
        row.update(method_status='completed', status_reason=None)
    audit = {'config': config.to_dict(), 'config_hash': config.config_hash, 'manifest': manifest.to_dict(),
             'settings': settings, 'reference_run': str(reference_run),
             'comparison_reference': {
                 'rows': reference_rows,
                 'certification': reference['certification'],
                 'deployment': reference['deployment'],
                 'selection_protocol': reference.get('selection_protocol'),
                 'protocol_note': reference.get('rq1_protocol_note'),
                 'route_gated': {key: reference['route_gated'][key] for key in
                                 ('variant_id', 'deployment', 'empirical_check', 'empirical_check_status')},
                 'cost_denominator': 'same_Test_Route-only_average_cost',
             },
             'reference_outputs_hash': stable_hash({sid: reference_outputs[sid] for sid in (*ids, *test_ids)}),
             'cost_ratio_cap': cap, 'cost_cap_scope': 'baseline_design_only',
             'confidence_protocol': config.values['versions']['confidence'],
             'reference_route_policy_hash': stable_hash(reference['route_policy']),
             'output_protocol': output_source.model_protocol,
             'split_protocol': {'pool': 'D_cal', 'pool_count': len(ids), 'seed': manifest.seed,
                                'design_ids': design_ids, 'cert_ids': cert_ids, 'test_ids': test_ids,
                                'design_cert_overlap': len(set(design_ids) & set(cert_ids)),
                                'development_test_overlap': len(set(ids) & set(test_ids))},
             'global_crc': {'policy': global_policy, 'policy_hash': frozen_global, 'candidates': candidates,
                            'certification': check, 'deployment_state': global_state},
             'frugalgpt': {'policy': frugal_policy, 'policy_hash': frozen_frugal, 'search': search,
                          'training': 'none', 'reproduction': 'user_requested_no_training_style_adaptation',
                          'budget': {'base_cost_ratio_cap': cap,
                                     'fraction': settings['frugal_budget_fraction'],
                                     'effective_cost_ratio_cap': frugal_cap,
                                     'selection_origin': 'user_selected_after_exploratory_Test_budget_scan'}},
             'deployment': {'candidate_id': None, 'candidate_hash': None},
             'test_metrics': {row['method']: row for row in rows}, 'test_stages': stages,
             'phase_order': list(output_source.access_log)}
    path = save_artifacts(output_root if output_root is not None else config.output_root(),
                          dataset=config.dataset, experiment='rq1', run_id=run_id, audit=audit,
                          main_rows=rows, certification_rows=[], queries=queries)
    return {'path': path, 'main_rows': rows, 'certification_rows': [], 'audit': audit, 'queries': queries}
