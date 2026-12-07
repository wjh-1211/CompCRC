"""One offline standard pipeline: isolated construction, selection, CRC, Test."""

from dataclasses import asdict
import json

from compcrc.baselines.route_baseline import calibrate_route_only, calibrate_route_reference
from compcrc.core.candidate_builder import build_candidate_pool
from compcrc.core.selection import SelectionResult, select_candidate
from compcrc.core.certification import certify_selected, certification_diagnostics
from compcrc.datasets import stable_hash
from compcrc.datasets.splitting import LEAVES, SplitSizes
from compcrc.execution.costs import CostModel
from compcrc.execution.deployment import decide_deployment, simulate_deployment
from compcrc.execution.evaluation import evaluate_test, query_records
from compcrc.runtime.artifacts import save_artifacts


class OfflineOutputs:
    """Explicit evaluated-output fixture/export, not a trusted model-cache claim.

    Phase access validates exact IDs and vector lengths. This reads no model or
    shared inference cache; official trusted-cache validation belongs to CMP-F.
    """

    def __init__(self, *, manifest, config, records, model_protocol):
        if not isinstance(model_protocol, dict) or not model_protocol:
            raise ValueError('Explicit model protocol metadata is required')
        expected = {sid for name in LEAVES for sid in manifest.splits[name]}
        baseline_expected = {sid for name in ('D_alloc', 'D1', 'D2', 'D3', 'Test') for sid in manifest.splits[name]}
        if set(records) not in (expected, baseline_expected):
            raise ValueError('Offline outputs must cover exactly the full manifest or D_cal plus Test')
        self.manifest = manifest
        self.config_hash = config.config_hash
        self.records = records
        self.model_protocol = json.loads(json.dumps(model_protocol, allow_nan=False))
        self.access_log = []
        self.samples = None
        self.adapter = None

    def get(self, name):
        if name not in LEAVES:
            raise ValueError('Only leaf split outputs may be consumed')
        return self.get_subset(name, self.manifest.splits[name])

    def get_subset(self, name, sample_ids):
        from compcrc.execution.cascade import ModelOutput
        ids = tuple(sample_ids)
        if (not ids or len(ids) != len(set(ids))
                or not set(ids) <= set(self.manifest.splits['D_cal'])
                and not (name in LEAVES and ids == tuple(self.manifest.splits[name]))):
            raise ValueError('Custom output subsets must belong to D_cal')
        if any(sid not in self.records for sid in ids):
            raise ValueError(f'Output export does not contain requested {name}')
        self.access_log.append(name)
        if any(len(self.records[sid]) != 3 for sid in ids):
            raise ValueError(f'{name} requires exactly three model outputs per sample')
        try:
            stages = tuple(tuple(ModelOutput(**self.records[sid][k]) for sid in ids) for k in range(3))
        except TypeError as exc:
            raise ValueError(f'{name} has malformed ModelOutput fields') from exc
        if self.samples is not None:
            for stage in stages:
                for sid, value in zip(ids, stage):
                    evaluated = self.adapter.evaluate(value.raw_output, self.samples[sid])
                    if (value.answer, value.error) != (evaluated.parsed.answer, evaluated.error):
                        raise ValueError(f'Offline output parser/evaluator mismatch: {sid}')
        return stages

    def payload(self):
        return {'version': 'compcrc-offline-outputs-v1', 'dataset': self.manifest.dataset,
                'manifest_hash': self.manifest.manifest_hash, 'config_hash': self.config_hash,
                'model_protocol': self.model_protocol, 'outputs': self.records}

    @classmethod
    def load(cls, path, *, manifest, config):
        raw = json.loads(config.path(path).read_text(encoding='utf-8'))
        if not isinstance(raw, dict) or set(raw) != {'version', 'dataset', 'manifest_hash', 'config_hash', 'model_protocol', 'outputs'}:
            raise ValueError('Invalid offline output export schema')
        if (raw.get('version') != 'compcrc-offline-outputs-v1'
                or raw.get('dataset') != manifest.dataset or config.dataset != manifest.dataset
                or raw.get('manifest_hash') != manifest.manifest_hash or raw.get('config_hash') != config.config_hash):
            raise ValueError('Offline outputs dataset/config/manifest hash mismatch')
        return cls(manifest=manifest, config=config, records=raw['outputs'], model_protocol=raw['model_protocol'])


def prepare_compcrc(*, config, manifest, get_outputs, route, costs, global_alpha, progress=None, rules=None):
    """Shared frozen construction, independent selection and stage certification."""
    def notify(message):
        if progress:
            progress(message)
    notify(f'[CompCRC][D_alloc] 开始构建：{len(manifest.splits["D_alloc"])}题')
    pool = build_candidate_pool(manifest=manifest, sample_ids=manifest.splits['D_alloc'],
                                outputs=get_outputs('D_alloc'), route_policy=route,
                                config=config, global_alpha=global_alpha, rules=rules,
                                progress=lambda message: notify(f'[CompCRC][D_alloc]{message}'))
    notify(f'[CompCRC][D_alloc] 完成：{len(pool.candidates)}条有效候选')
    pool_hash = pool.to_dict()['pool_hash']
    candidate = certification = None
    if pool.candidates:
        notify(f'[CompCRC][D_rule] 开始选择：{len(manifest.splits["D_rule"])}题')
        rule_outputs = get_outputs('D_rule')
        rule_reference = route.simulate(rule_outputs, costs, sample_ids=manifest.splits['D_rule'])
        selection = select_candidate(pool, manifest=manifest, outputs=rule_outputs,
                                     costs=costs, rule_order=config.values['selection']['rule_order'],
                                     objective='cei', reference=rule_reference,
                                     rho_max=config.values['allocator']['rho_max'])
        if selection.status == 'selected':
            candidate = next(c for c in pool.candidates if c.candidate_id == selection.candidate_id)
            notify(f'[CompCRC][D_rule] 完成：选中 {candidate.rule}（质量与成本筛选后 CEI 最小）')
            certification = certify_selected(candidate, selection, manifest=manifest,
                                               outputs_by_split={name: get_outputs(name) for name in ('D1', 'D2', 'D3')},
                                               progress=lambda message: notify(f'[CompCRC]{message}'))
        else:
            notify('[CompCRC][D_rule] 无满足准确率及成本约束的候选，跳过认证，直接拒答')
    else:
        notify('[CompCRC] 无有效候选，跳过 D_rule、D1、D2、D3，直接拒答')
        selection = SelectionResult.no_candidate(split_hash=manifest.split_hash('D_rule'),
                                                  rule_order=config.values['selection']['rule_order'])
    decision = decide_deployment(candidate, certification)
    notify(f'[CompCRC][部署] {decision.state}')
    if pool.to_dict()['pool_hash'] != pool_hash:
        raise ValueError('Frozen pool changed during selection/certification')
    return pool, selection, candidate, certification, decision


def run_standard(*, config, manifest, output_source, global_alpha, run_id, output_root=None, progress=None):
    """All inputs are explicit; Test outputs are accessed only after deployment."""
    from compcrc.core.crc import _unit_interval
    global_alpha = _unit_interval(global_alpha, 'global_alpha')
    if (config.dataset != manifest.dataset or output_source.manifest.to_dict() != manifest.to_dict()
            or output_source.config_hash != config.config_hash):
        raise ValueError('Pipeline dataset/config/manifest mismatch')
    if stable_hash(manifest.payload()) != manifest.manifest_hash:
        raise ValueError('Manifest content/hash mismatch')
    if manifest.sizes != SplitSizes.from_config(config):
        raise ValueError('Manifest/config split sizes mismatch')
    # Reuse each fixed split's outputs across methods without regenerating or
    # changing the audited phase access order.
    split_outputs = {}
    def get_outputs(name):
        if name not in split_outputs:
            split_outputs[name] = output_source.get(name)
        return split_outputs[name]
    def notify(message):
        if progress:
            progress(message)

    costs = CostModel.from_config(config)
    notify(f'[Route-only][D_route] 开始校准：{len(manifest.splits["D_route"])}题')
    route_outputs = get_outputs('D_route')
    route = calibrate_route_only(manifest=manifest, sample_ids=manifest.splits['D_route'],
                                 confidences=tuple(tuple(v.confidence for v in s) for s in route_outputs),
                                 config=config, outputs=route_outputs)
    route_reference = calibrate_route_reference(
        manifest=manifest, sample_ids=manifest.splits['D_route'],
        confidences=tuple(tuple(v.confidence for v in stage) for stage in route_outputs), config=config)
    notify('[Route-only][D_route] 校准完成')
    pool, selection, candidate, certification, decision = prepare_compcrc(
        config=config, manifest=manifest, get_outputs=get_outputs, route=route_reference, costs=costs,
        global_alpha=global_alpha, progress=progress)
    pool_hash = pool.to_dict()['pool_hash']
    rule_reference = (route_reference.simulate(get_outputs('D_rule'), costs, sample_ids=manifest.splits['D_rule'])
                      if pool.candidates else None)
    from compcrc.baselines.route_gated import METHOD, compare_route_gates, prepare_route_gated, simulate_route_gated
    gated_candidate, gated_decision, gated_audit = prepare_route_gated(
        config=config, manifest=manifest, route=route_reference, costs=costs,
        get_outputs=get_outputs, global_alpha=global_alpha, progress=progress)
    notify(f'[Test] 开始三方法评估：{len(manifest.splits["Test"])}题')
    test_outputs = get_outputs('Test')
    reference = route.simulate(test_outputs, costs, sample_ids=manifest.splits['Test'])
    deployed = simulate_deployment(decision, candidate, test_outputs, costs, sample_ids=manifest.splits['Test'])
    gated = simulate_route_gated(gated_candidate, gated_decision, test_outputs, costs,
                                  sample_ids=manifest.splits['Test'], route_thresholds=route_reference.thresholds)
    gate_reference = route_reference.simulate(test_outputs, costs, sample_ids=manifest.splits['Test'])
    gated_audit['gate_activity'] = compare_route_gates(
        gated_candidate, gated_decision, route_reference.thresholds, gate_reference, gated)
    notify(f'[Route-Gated][Test诊断] {gated_audit["gate_activity"]["interpretation"]}；'
           f'相对内部路由参考路由变化 {gated_audit["gate_activity"]["changed_route_count"]}题，'
           f'答案变化 {gated_audit["gate_activity"]["changed_answer_count"]}题')
    methods = (('Route-only', reference, 'route_only'),
               ('CompCRC', deployed, decision.state), (METHOD, gated, gated_decision.state))
    notify('[Test] 三方法评估完成，开始汇总与保存结果')
    common = {'dataset': config.dataset, 'experiment': 'standard', 'run_id': run_id,
              'manifest_hash': manifest.manifest_hash, 'config_hash': config.config_hash}
    main_rows = []
    test_metrics = {}
    for method, result, state in methods:
        metrics = evaluate_test(result, reference, deployment_state=state)
        test_metrics[method] = metrics
        current_candidate = candidate if method == 'CompCRC' else gated_candidate if method == METHOD else None
        current_decision = decision if method == 'CompCRC' else gated_decision if method == METHOD else None
        main_rows.append({**common, 'method': method,
                          'global_alpha': global_alpha if method != 'Route-only' else None,
                          'allocation_rule': current_candidate.rule if current_candidate else None,
                          'candidate_id': current_candidate.candidate_id if current_candidate else None,
                          'candidate_hash': current_candidate.candidate_hash if current_candidate else None,
                          'deployment_state': state, 'deployment_reason': current_decision.reason if current_decision else None,
                          **{k: v for k, v in metrics.items() if k != 'stages'},
                          'crc_status': ('Pass' if decision.state == 'cascade_enabled' else 'NC') if method == 'CompCRC' else 'N/A',
                          'formal_guarantee': 'stagewise_accepted_error_crc' if method == 'CompCRC' else 'none',
                          'variant_id': gated_audit['variant_id'] if method == METHOD else None,
                          'empirical_check_status': gated_audit['empirical_check_status'] if method == METHOD else 'N/A'})
    diagnostics = certification_diagnostics(certification) if certification else None
    cert_rows = [{**common, 'candidate_id': candidate.candidate_id,
                  'candidate_hash': candidate.candidate_hash, **row,
                  **{k: v for k, v in diagnostics.items() if k != 'stages'}}
                 for row in diagnostics['stages']] if diagnostics else []
    queries = []
    for method, result, state in methods:
        current_candidate = candidate if method == 'CompCRC' else gated_candidate if method == METHOD else None
        queries.extend({'method': method,
                        'candidate_id': current_candidate.candidate_id if current_candidate else None,
                        'candidate_hash': current_candidate.candidate_hash if current_candidate else None, **row} for row in query_records(result, test_outputs, costs, deployment_state=state))
    # Full output export includes parsing/confidence/correctness for every split.
    candidate_records = []
    for item in pool.candidates:
        detail = json.loads(item.audit_json)
        stats = detail['final_stats']
        candidate_records.append({'candidate_id': item.candidate_id,
                                  'candidate_hash': item.candidate_hash, 'rule': item.rule,
                                  'p': stats['arrival_rates'], 'e': stats['accepted_error_rates'],
                                  'empirical_contributions': stats['risk_contributions'],
                                  'accuracy': stats['accuracy'], 'average_cost': stats['average_cost'],
                                  'cost_ratio': stats['average_cost'] / detail['reference_stats']['average_cost'],
                                  'feasible': True})
    audit = {'config': config.to_dict(), 'config_hash': config.config_hash,
             'manifest': manifest.to_dict(), 'output_protocol': output_source.model_protocol,
             'outputs_hash': stable_hash(output_source.payload()), 'offline_outputs': output_source.payload(),
             'route_policy': route.to_dict(), 'candidate_pool': pool.to_dict(),
             'candidate_records': candidate_records, 'pool_hash_before_selection': pool_hash,
             'pool_hash_after_certification': pool.to_dict()['pool_hash'],
             'selection_protocol': {
                 'version': 'compcrc-drule-constrained-cei-v2',
                 'objective': 'min_cei_then_d_rule_risk_then_accuracy_cost_then_rule_order_then_candidate_id',
                 'reference': 'frozen_route_reference_on_same_D_rule',
                 'minimum_accuracy': rule_reference.accuracy if pool.candidates else None,
                 'reference_average_cost': rule_reference.average_cost if pool.candidates else None,
                 'cost_ratio_cap': config.values['allocator']['rho_max'],
                 'cost_cap_scope': 'D_rule_only; not a bound on Test',
                 'construction_objective': 'min_cost',
             },
             'selection': asdict(selection), 'certification': asdict(certification) if certification else None,
             'certification_diagnostics': diagnostics, 'deployment': asdict(decision),
             'route_gated': gated_audit,
             'test_metrics': {row['method']: row for row in main_rows},
             'test_stages': {method: metrics['stages'] for method, metrics in test_metrics.items()},
             'phase_order': list(output_source.access_log)}
    path = save_artifacts(output_root if output_root is not None else config.output_root(),
                           dataset=config.dataset, experiment='standard', run_id=run_id,
                           audit=audit, main_rows=main_rows, certification_rows=cert_rows, queries=queries)
    notify(f'[结果] 保存完成：{path}')
    return {'path': path, 'main_rows': main_rows, 'certification_rows': cert_rows,
            'audit': audit, 'queries': queries}
