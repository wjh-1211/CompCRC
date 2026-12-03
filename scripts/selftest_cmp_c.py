"""CMP-C integration with real MMLU samples and explicit synthetic outputs.

No model inference, independent candidate selection, certification or Test run.
Only a small report is retained; the full frozen pool roundtrip is temporary.
"""

import argparse
import copy
import json
from pathlib import Path
import tempfile

from compcrc import ModelOutput, calibrate_route_only, build_candidate_pool, CandidatePool
from compcrc.config import load_config, ExperimentConfig
from compcrc.core.screening import screen_candidate
from compcrc.datasets import get_adapter, stable_hash
from compcrc.datasets.splitting import DataSplitter, SplitSizes
from compcrc.execution.costs import CostModel
from compcrc.execution.simulation import simulate_cascade

OUTPUT = Path(__file__).resolve().parents[1] / 'tests/cmp_c_selftest/selftest_report.json'


def run(*, seed):
    base = load_config('mmlu', verify_sources=True)
    values = copy.deepcopy(base.values)
    # Explicit compact integration fixture; production grid remains 25 points.
    values['threshold_search']['grid_size'] = 5
    config = ExperimentConfig(base.dataset, values, base.project_root, base.model_registry)
    adapter = get_adapter(config.dataset, versions=config.values['versions'])
    pool = adapter.load(config.source_path('train'), source_split='train')
    test_pool = adapter.load(config.source_path('test'), source_split='test')
    manifest = DataSplitter(SplitSizes.from_config(config), seed=seed).split(pool, test_pool)
    samples = {sample.sample_id: sample for sample in pool}

    def synthetic(ids):
        return tuple(tuple(ModelOutput(str(samples[sid].gold), str(samples[sid].gold),
                           (int(stable_hash({'id':sid,'stage':k})[:8],16) % 999 + 1)/1000, False)
                           for sid in ids) for k in range(3))

    route_ids = manifest.splits['D_route']
    route_outputs = synthetic(route_ids)
    route = calibrate_route_only(manifest=manifest, sample_ids=route_ids,
                                  confidences=tuple(tuple(v.confidence for v in s) for s in route_outputs), config=config)
    ids = manifest.splits['D_alloc']
    outputs = synthetic(ids)
    costs = CostModel.from_config(config)
    reference = route.simulate(outputs, costs, sample_ids=ids)
    candidates = build_candidate_pool(manifest=manifest, sample_ids=ids, outputs=outputs,
                                      route_policy=route, config=config, global_alpha=.45)
    assert len(candidates.candidates) == 8
    reports = []
    for candidate in candidates.candidates:
        result = simulate_cascade(outputs,candidate.thresholds,costs,sample_ids=ids)
        screening = screen_candidate(result,reference,candidate.local_budgets,.45,rho_max=1.5)
        assert screening.feasible
        audit = json.loads(candidate.audit_json)
        assert audit['final_stats']['average_cost'] == result.average_cost
        assert all(row['e_ref'] == [0,0,0] for row in audit['history'])
        reports.append({'rule':candidate.rule,'candidate_id':candidate.candidate_id,
                        'thresholds':candidate.thresholds,'local_budgets':candidate.local_budgets,
                        'average_cost':result.average_cost,'cost_ratio':screening.cost_ratio,
                        'converged':audit['converged'],'final_flow_delta':audit['final_flow_delta'],
                        'search_calls':len(audit['history']),
                        'combinations_per_search':audit['history'][-1]['enumerated_count']})
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'frozen_pool.json'
        candidates.save(path)
        assert CandidatePool.load(path) == candidates
    try:
        build_candidate_pool(manifest=manifest,sample_ids=manifest.splits['D_rule'],outputs=outputs,
                             route_policy=route,config=config,global_alpha=.45)
    except ValueError:
        pass
    else:
        raise AssertionError('D_rule must not enter candidate construction')
    report = {'status':'PASS','scope':'CMP-C real MMLU samples / synthetic all-correct outputs only',
              'real_model_inference':False,'formal_experiment':False,'fixture_seed':seed,
              'config_hash':config.config_hash,'production_grid_size':25,'fixture_grid_size':5,
              'manifest_hash':manifest.manifest_hash,'dalloc_sample_count':len(ids),
              'route_sample_count':len(route_ids),'pool_hash':candidates.to_dict()['pool_hash'],
              'candidate_count':len(candidates.candidates),'excluded':json.loads(candidates.excluded_json),
              'reference_average_cost':reference.average_cost,'candidates':reports,
              'roundtrip_verified':True,'non_dalloc_rejected':True,
              'unverified':'real model candidate feasibility, historical results and full-size 25-point search timing'}
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,required=True,help='fixture seed, not a frozen experiment seed')
    run(seed=parser.parse_args().seed)
