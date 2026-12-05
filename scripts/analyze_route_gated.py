"""Diagnose a frozen run using development splits only; never evaluate Test."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from compcrc.baselines.route_baseline import calibrate_route_only
from compcrc.baselines.route_gated import prepare_route_gated, simulate_route_gated
from compcrc.config import ExperimentConfig
from compcrc.core.candidate_builder import build_candidate_pool
from compcrc.core.candidate import CandidatePool, FrozenCandidate, canonical_json
from compcrc.core.selection import select_candidate
from compcrc.core.certification import certify_selected
from compcrc.execution.deployment import decide_deployment
from compcrc.datasets import stable_hash
from compcrc.datasets.splitting import LEAVES, SplitManifest, SplitSizes
from compcrc.execution.cascade import ModelOutput
from compcrc.execution.costs import CostModel
from compcrc.runtime.reporting import json_text


def analyze(audit):
    snapshot = audit['config']
    config = ExperimentConfig(audit['manifest']['dataset'], snapshot['config'],
                              Path.cwd(), snapshot['model_registry'])
    if config.config_hash != audit['config_hash']:
        raise ValueError('Config snapshot hash mismatch')
    raw = audit['manifest']
    manifest = SplitManifest(raw['dataset'], raw['seed'],
        SplitSizes(*[raw['counts'][name] for name in LEAVES]), raw['source_hashes'],
        {name: tuple(ids) for name, ids in raw['splits'].items()}, raw['members'],
        raw['manifest_hash'], raw['version'])
    if stable_hash(manifest.payload()) != manifest.manifest_hash:
        raise ValueError('Manifest snapshot hash mismatch')
    records = audit['offline_outputs']['outputs']
    accessed = []

    def get_outputs(name):
        if name == 'Test':
            raise ValueError('Test is excluded from protocol diagnosis')
        accessed.append(name)
        return tuple(tuple(ModelOutput(**records[sid][k])
                           for sid in manifest.splits[name]) for k in range(3))

    route = calibrate_route_only(manifest=manifest, sample_ids=manifest.splits['D_route'],
        confidences=tuple(tuple(v.confidence for v in stage)
                          for stage in get_outputs('D_route')), config=config)
    costs = CostModel.from_config(config)
    rows = []
    # All preassigned points, including failed checks; never select using Test.
    alpha_grid = config.values['experiments']['rq4']['alpha']
    for alpha in alpha_grid:
        candidate, decision, detail = prepare_route_gated(config=config, manifest=manifest,
            route=route, costs=costs, get_outputs=get_outputs, global_alpha=alpha)
        row = {'alpha': alpha, 'deployment_state': decision.state,
               'empirical_check_status': detail['empirical_check_status'],
               'candidate_thresholds': list(candidate.thresholds) if candidate else None,
               'route_thresholds': list(route.thresholds),
               'valid_candidate_count': len(detail['candidate_pool']['candidates']),
               'selected_rule': candidate.rule if candidate else None, 'splits': {}}
        row['candidates'] = [{'rule': score['rule'], 'accuracy': score['accuracy'],
                              'average_cost': score['average_cost'], 'rank': score['rank']}
                             for score in detail['selection']['ranking']]
        # Diagnostic only: apply one fixed D_rule quality tolerance to the
        # existing accuracy-first D_alloc rule candidates, then independently
        # check the chosen alternative. This does not change the live protocol.
        slack = 0.015
        snapshot = detail['candidate_pool']
        route_gated_pool = CandidatePool(
            tuple(FrozenCandidate.from_dict(value) for value in snapshot['candidates']),
            canonical_json(snapshot['excluded']), canonical_json(snapshot['provenance']))
        slack_ranking = select_candidate(route_gated_pool, manifest=manifest,
            outputs=get_outputs('D_rule'), costs=costs,
            rule_order=config.values['selection']['rule_order'], objective='accuracy')
        slack_row = {'accuracy_tolerance': slack, 'deployment_state': 'no_candidate',
                     'selected_rule': None, 'thresholds': None,
                     'max_D_rule_accuracy': None, 'D_rule_accuracy': None,
                     'D_rule_cost_ratio': None, 'empirical_check_status': 'N/A'}
        if slack_ranking.ranking:
            best_accuracy = max(score.accuracy for score in slack_ranking.ranking)
            eligible = [score for score in slack_ranking.ranking
                        if score.accuracy >= best_accuracy - slack - 1e-12]
            chosen_score = min(eligible, key=lambda score: (
                score.average_cost, config.values['selection']['rule_order'].index(score.rule),
                score.candidate_id))
            slack_candidate = next(c for c in route_gated_pool.candidates
                                   if c.candidate_id == chosen_score.candidate_id)
            slack_selection = replace(slack_ranking, candidate_id=chosen_score.candidate_id,
                                      candidate_hash=chosen_score.candidate_hash)
            slack_check = certify_selected(slack_candidate, slack_selection,
                manifest=manifest,
                outputs_by_split={name: get_outputs(name) for name in ('D1', 'D2', 'D3')})
            slack_decision = decide_deployment(slack_candidate, slack_check)
            slack_deployed = simulate_route_gated(slack_candidate, slack_decision,
                get_outputs('D_rule'), costs, sample_ids=manifest.splits['D_rule'],
                route_thresholds=route.thresholds)
            slack_baseline = route.simulate(get_outputs('D_rule'), costs,
                sample_ids=manifest.splits['D_rule'])
            slack_row.update(deployment_state=slack_decision.state,
                selected_rule=slack_candidate.rule,
                thresholds=list(slack_candidate.thresholds),
                max_D_rule_accuracy=best_accuracy,
                D_rule_accuracy=slack_deployed.accuracy,
                D_rule_cost_ratio=slack_deployed.cost_ratio(slack_baseline),
                empirical_check_status='Pass' if slack_check.all_certified else 'NC')
        row['fixed_accuracy_slack_sensitivity'] = slack_row
        # Current standard: cost-first construction, feasibility screening, then CEI.
        standard_pool = build_candidate_pool(manifest=manifest,
            sample_ids=manifest.splits['D_alloc'], outputs=get_outputs('D_alloc'),
            route_policy=route, config=config, global_alpha=alpha)
        standard = {'deployment_state': 'no_candidate', 'candidate_accuracy': None,
                    'candidate_cost_ratio': None, 'thresholds': None}
        if standard_pool.candidates:
            rule_outputs = get_outputs('D_rule')
            baseline = route.simulate(rule_outputs, costs,
                                      sample_ids=manifest.splits['D_rule'])
            selected = select_candidate(standard_pool, manifest=manifest,
                outputs=rule_outputs, costs=costs,
                rule_order=config.values['selection']['rule_order'],
                objective='cei', reference=baseline,
                rho_max=config.values['allocator']['rho_max'])
            if selected.status == 'selected':
                chosen = next(c for c in standard_pool.candidates
                              if c.candidate_id == selected.candidate_id)
                checked = certify_selected(chosen, selected, manifest=manifest,
                    outputs_by_split={name: get_outputs(name) for name in ('D1', 'D2', 'D3')})
                standard.update(deployment_state=decide_deployment(chosen, checked).state,
                    candidate_accuracy=selected.ranking[0].accuracy,
                    candidate_cost_ratio=selected.ranking[0].average_cost / baseline.average_cost,
                    thresholds=list(chosen.thresholds))
        row['standard_cost_first_reference'] = standard
        for name in ('D_alloc', 'D_rule'):
            ids = manifest.splits[name]
            outputs = get_outputs(name)
            reference = route.simulate(outputs, costs, sample_ids=ids)
            deployed = simulate_route_gated(candidate, decision, outputs, costs,
                                            sample_ids=ids, route_thresholds=route.thresholds)
            row['splits'][name] = {
                'count': len(ids), 'route_accuracy': reference.accuracy,
                'variant_accuracy': deployed.accuracy,
                'cost_ratio': deployed.cost_ratio(reference),
                'changed_routes': sum(a.route != b.route for a, b in
                                      zip(reference.queries, deployed.queries)),
                'changed_answers': sum((a.final.output.answer if a.final.output else None)
                                        != (b.final.output.answer if b.final.output else None)
                                        for a, b in zip(reference.queries, deployed.queries)),
            }
        rows.append(row)
    # Match the quality objective to separate its effect from the route gate.
    pool = build_candidate_pool(manifest=manifest, sample_ids=manifest.splits['D_alloc'],
        outputs=get_outputs('D_alloc'), route_policy=route, config=config, global_alpha=.45,
        objective='max_accuracy')
    ablation = {'objective': 'max_accuracy_then_min_cost', 'route_gate': False,
                'valid_candidate_count': len(pool.candidates)}
    if pool.candidates:
        selection = select_candidate(pool, manifest=manifest, outputs=get_outputs('D_rule'),
            costs=costs, rule_order=config.values['selection']['rule_order'], objective='accuracy')
        candidate = next(c for c in pool.candidates if c.candidate_id == selection.candidate_id)
        check = certify_selected(candidate, selection, manifest=manifest,
            outputs_by_split={name: get_outputs(name) for name in ('D1', 'D2', 'D3')})
        decision = decide_deployment(candidate, check)
        ablation.update(thresholds=list(candidate.thresholds), rule=candidate.rule,
                        deployment_state=decision.state,
                        D_rule_accuracy=selection.ranking[0].accuracy,
                        D_rule_average_cost=selection.ranking[0].average_cost)
    return {'scope': 'development-only diagnosis; no Test evaluation or model calls',
            'protocol': 'route-gated-accuracy-first-v2',
            'manifest_hash': manifest.manifest_hash, 'config_hash': config.config_hash,
            'accessed_splits': sorted(set(accessed)), 'fixed_alpha_grid': alpha_grid,
            'rows': rows, 'matched_objective_ungated_ablation': ablation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.audit.read_text(encoding='utf-8')))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text(result), encoding='utf-8')
    print(json_text(result))


if __name__ == '__main__':
    main()
