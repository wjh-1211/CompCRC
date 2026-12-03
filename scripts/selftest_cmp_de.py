"""CMP-D/E full chain on real MMLU sample sources with synthetic outputs.

No user model weights are loaded. Full run artifacts are verified in temporary
storage; only a compact evidence report remains under tests/.
"""

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

from compcrc.config import load_config, ExperimentConfig
from compcrc.datasets import get_adapter, stable_hash
from compcrc.datasets.splitting import DataSplitter, SplitSizes
from compcrc.execution.cascade import ModelOutput
from compcrc.runtime.artifacts import load_artifacts
from compcrc.runtime.pipeline import OfflineOutputs, run_standard


def run(seed):
    base = load_config('mmlu', verify_sources=True)
    values = copy.deepcopy(base.values)
    values['threshold_search']['grid_size'] = 5
    values['allocator']['refine_rounds'] = 2
    values['splits']['seed'] = seed
    values['deployment']['certification_failure_fallback'] = 'abstain'
    config = ExperimentConfig('mmlu', values, base.project_root, base.model_registry)
    adapter = get_adapter('mmlu', versions=config.values['versions'])
    pool = adapter.load(config.source_path('train'), source_split='train')
    test_pool = adapter.load(config.source_path('test'), source_split='test')
    manifest = DataSplitter(SplitSizes.from_config(config), seed=seed).split(pool, test_pool)
    samples = {s.sample_id: s for s in (*pool, *test_pool)}
    records = {}
    for name in ('D_route', 'D_alloc', 'D_rule', 'D1', 'D2', 'D3', 'Test'):
        for sid in manifest.splits[name]:
            records[sid] = [asdict(ModelOutput(str(samples[sid].gold), str(samples[sid].gold),
                            (int(stable_hash({'id': sid, 'stage': k})[:8], 16) % 999 + 1) / 1000, False))
                            for k in range(3)]
    reports = []
    with tempfile.TemporaryDirectory() as directory:
        for mode, expected in (('pass', 'cascade_enabled'), ('fail', 'certification_failed'), ('empty', 'no_candidate')):
            modified = copy.deepcopy(records)
            if mode != 'pass':
                name = 'D1' if mode == 'fail' else 'D_alloc'
                for sid in manifest.splits[name]:
                    for row in modified[sid]:
                        wrong = next(answer for answer in 'ABCD' if answer != samples[sid].gold)
                        row.update(raw_output=wrong, answer=wrong, error=True)
            source = OfflineOutputs(manifest=manifest, config=config, records=modified,
                                    model_protocol={'scope': 'explicit synthetic outputs, all-correct Test',
                                                    'real_model_inference': False})
            source.samples, source.adapter = samples, adapter
            result = run_standard(config=config, manifest=manifest, output_source=source,
                                  global_alpha=.45, run_id=mode, output_root=directory)
            audit = load_artifacts(result['path'])
            assert audit['deployment']['state'] == expected
            assert source.access_log[-1] == 'Test'
            assert audit['pool_hash_before_selection'] == audit['pool_hash_after_certification']
            rows = json.loads((result['path'] / 'results.json').read_text())['rows']
            assert rows == result['main_rows']
            if expected != 'cascade_enabled':
                deployed = rows[1]
                assert deployed['answer_coverage'] == deployed['accuracy'] == deployed['average_cost'] == 0
                assert deployed['abstention_count'] == len(manifest.splits['Test'])
                assert deployed['accuracy_per_cost'] is None
                for row in result['queries']:
                    if row['method'] == 'CompCRC':
                        assert row['final_answer'] is row['answer_source_stage'] is row['final_correctness'] is None
                        assert row['total_invocation_cost'] == 0
                        assert not any(layer['reached'] for layer in row['layers'])
            reports.append({'fixture': mode, 'deployment_state': expected,
                            'candidate_count': len(audit['candidate_pool']['candidates']),
                            'phase_order': source.access_log, 'main_rows': rows,
                            'artifact_roundtrip_verified': True})
    report = {'status': 'PASS', 'scope': 'CMP-19 through CMP-25 and EXP-03',
              'real_model_inference': False, 'formal_experiment': False,
              'data': 'real local MMLU sources / synthetic evaluated outputs',
              'fixture_seed': seed, 'fixture_grid_size': 5,
              'manifest_hash': manifest.manifest_hash, 'split_counts': manifest.sizes.as_dict(),
              'cases': reports,
              'unverified': ['real model outputs/costs', 'trusted shared-cache identity (CMP-F)',
                             'GSM8K/HellaSwag adapters (CMP-G)']}
    destination = base.project_root / 'tests/cmp_de_selftest/selftest_report.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(f'PASS: 3 deployment paths, full seven splits; report: {destination}')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, help='explicit fixture seed, not a recovered paper seed')
    run(parser.parse_args().seed)
