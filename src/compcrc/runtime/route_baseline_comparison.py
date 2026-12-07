"""Re-evaluate a Route-only baseline against two already frozen CRC policies."""

from copy import deepcopy
import json
from pathlib import Path

from compcrc.baselines.route_baseline import calibrate_route_only
from compcrc.baselines.route_gated import simulate_route_gated
from compcrc.core.candidate import FrozenCandidate, canonical_json
from compcrc.datasets import stable_hash
from compcrc.datasets.splitting import SplitManifest, SplitSizes
from compcrc.execution.costs import CostModel
from compcrc.execution.deployment import DeploymentDecision, simulate_deployment
from compcrc.execution.evaluation import evaluate_test, query_records
from compcrc.runtime.artifacts import load_artifacts, save_artifacts
from compcrc.runtime.pipeline import OfflineOutputs


def run_comparison(*, config, reference_run, run_id, output_root=None):
    """Keep candidates, budgets and certificates; select only the new baseline."""
    original = load_artifacts(reference_run)
    previous_config = original['config']
    output_settings = ('dataset', 'sources', 'versions', 'generation', 'splits',
                       'cost_reference', 'cost_model')
    if (any(previous_config['config'][key] != config.values[key] for key in output_settings)
            or previous_config['model_registry'] != config.model_registry):
        raise ValueError('Frozen-policy comparison requires identical data, models and output/cost protocols')
    raw = original['manifest']
    manifest = SplitManifest(
        dataset=raw['dataset'], seed=raw['seed'], sizes=SplitSizes.from_config(config),
        source_hashes=raw['source_hashes'], splits={k: tuple(v) for k, v in raw['splits'].items()},
        members=raw['members'], manifest_hash=raw['manifest_hash'], version=raw['version'])
    if manifest.to_dict() != raw or stable_hash(manifest.payload()) != manifest.manifest_hash:
        raise ValueError('Frozen-policy comparison manifest mismatch')
    source = OfflineOutputs(manifest=manifest, config=config,
                            records=original['offline_outputs']['outputs'],
                            model_protocol=original['output_protocol'])
    costs = CostModel.from_config(config)
    route_outputs = source.get('D_route')
    route = calibrate_route_only(
        manifest=manifest, sample_ids=manifest.splits['D_route'], config=config,
        confidences=tuple(tuple(v.confidence for v in s) for s in route_outputs), outputs=route_outputs)

    def frozen_policy(pool, deployment):
        decision = DeploymentDecision(**deployment)
        if decision.candidate_id is None:
            return None, decision
        raw_candidate = next(c for c in pool['candidates'] if c['candidate_id'] == decision.candidate_id)
        candidate = FrozenCandidate(
            raw_candidate['rule'], tuple(raw_candidate['thresholds']), tuple(raw_candidate['local_budgets']),
            raw_candidate['global_budget'], canonical_json(raw_candidate['audit']))
        if candidate.candidate_hash != decision.candidate_hash:
            raise ValueError('Frozen candidate/deployment mismatch')
        return candidate, decision

    candidate, decision = frozen_policy(original['candidate_pool'], original['deployment'])
    gated_audit = original['route_gated']
    gated_candidate, gated_decision = frozen_policy(gated_audit['candidate_pool'], gated_audit['deployment'])
    gates = tuple(gated_audit['protocol']['route_thresholds'])
    test = source.get('Test')
    ids = manifest.splits['Test']
    reference = route.simulate(test, costs, sample_ids=ids)
    deployed = simulate_deployment(decision, candidate, test, costs, sample_ids=ids)
    gated = simulate_route_gated(gated_candidate, gated_decision, test, costs,
                                 sample_ids=ids, route_thresholds=gates)
    methods = (('Route-only', reference, 'route_only'),
               ('CompCRC', deployed, decision.state), ('Route-Gated CompCRC', gated, gated_decision.state))
    common = dict(run_id=run_id, experiment='route_only_comparison', config_hash=config.config_hash)
    rows, queries, stages = [], [], {}
    original_queries = [json.loads(line) for line in (Path(reference_run) / 'queries.jsonl').read_text().splitlines()]
    for method, result, state in methods:
        metrics = evaluate_test(result, reference, deployment_state=state)
        records = query_records(result, test, costs, deployment_state=state)
        if method != 'Route-only':
            saved = [row for row in original_queries if row['method'] == method]
            if len(saved) != len(records) or any(
                    any(before[key] != value for key, value in after.items())
                    for before, after in zip(saved, records)):
                raise ValueError('Frozen CRC query results changed')
        row = {**deepcopy(original['test_metrics'][method]), **common,
               **{k: v for k, v in metrics.items() if k != 'stages'}}
        rows.append(row)
        stages[method] = metrics['stages']
        queries.extend(dict(method=method, candidate_id=row['candidate_id'],
                            candidate_hash=row['candidate_hash'], **record) for record in records)
    audit = deepcopy(original)
    audit.update(config=config.to_dict(), config_hash=config.config_hash, route_policy=route.to_dict(),
                 offline_outputs=source.payload(), outputs_hash=stable_hash(source.payload()),
                 test_metrics={row['method']: row for row in rows}, test_stages=stages,
                 phase_order=list(source.access_log))
    cert_rows = json.loads((Path(reference_run) / 'certification.json').read_text())['rows']
    cert_rows = [{**row, **common} for row in cert_rows]
    path = save_artifacts(output_root if output_root is not None else config.output_root(),
                          dataset=config.dataset, experiment='route_only_comparison', run_id=run_id,
                          audit=audit, main_rows=rows, certification_rows=cert_rows, queries=queries)
    return dict(path=path, main_rows=rows, audit=audit, queries=queries)


def main():
    import argparse
    from datetime import datetime, timezone
    import uuid
    from compcrc.config import load_config
    from compcrc.runtime.reporting import render_summary
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', required=True)
    args = parser.parse_args()
    original = load_artifacts(args.reference_run)
    config = load_config(original['manifest']['dataset'])
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    result = run_comparison(config=config, reference_run=args.reference_run, run_id=run_id)
    print(render_summary(result['main_rows'], []))
    print(result['path'])


if __name__ == '__main__':
    main()
