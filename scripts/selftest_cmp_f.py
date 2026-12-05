"""CMP-F full-size local-generation integration using an explicit synthetic backend.

Real dataset sources, production 25-point search, real shared cache/pipeline.
No user weight loading or model inference. Temporary outputs/cache are removed.
"""

from contextlib import redirect_stdout
from dataclasses import replace
import argparse
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import time

from compcrc.config import load_config
from compcrc.datasets import get_adapter, stable_hash
from compcrc.datasets.splitting import DataSplitter, SplitSizes
from compcrc.runtime.artifacts import load_artifacts
from compcrc.runtime.local_standard import run_local_standard, load_runtime
from compcrc.runtime.model_outputs import evaluate_generation


class SyntheticModel:
    loads = 0
    generations = 0

    def __init__(self, config, layer, runtime):
        self.layer, self.runtime = layer, runtime
        self.metadata = {'model': 'CMP-F-synthetic-fixture', 'layer': layer,
                         'model_identity': {'identity_hash': 'synthetic-no-real-weights'},
                         'dtype': 'synthetic', 'torch_version': 'none', 'transformers_version': 'none',
                         'generation': dict(config.values['generation']),
                         'template': runtime['chat_template'], 'chat_template_sha256': 'synthetic',
                         'enable_thinking': False, 'generation_seed': runtime['generation_seed'],
                         'seed_rule': 'explicit synthetic fixture'}

    def prepare(self):
        return self

    def record_identity(self, sample, adapter):
        return {'prompt_hash': stable_hash(adapter.build_prompt(sample)),
                'model_identity_hash': 'synthetic', 'effective_seed': self.runtime['generation_seed']}

    def __enter__(self):
        type(self).loads += 1
        return self

    def generate(self, sample, adapter):
        type(self).generations += 1
        score = (int(stable_hash([sample.sample_id, self.layer])[:8], 16) % 999 + 1) / 1000
        raw, finish, evidence = str(sample.gold), 'eos', None
        ids, logprobs = [1], [math.log(score)]
        if sample.dataset == 'mmlu':
            from compcrc.runtime.answer_protocols import restricted_probabilities
            score = .25 + .75 * score
            evidence = {'prompt_hash': stable_hash(adapter.build_prompt(sample)),
                        'token_ids': dict(zip('ABCD', range(1, 5))),
                        'logits': {key: math.log(score if key == sample.gold else (1-score)/3)
                                   for key in 'ABCD'}}
            probabilities = restricted_probabilities(evidence['logits'], 'ABCD')
            ids, logprobs, finish = [evidence['token_ids'][raw]], [math.log(probabilities[raw])], 'choice'
        elif sample.dataset == 'gsm8k':
            raw = 'Synthetic calculation.\n#### ' + str(sample.gold)
            evidence = {'prompt_hash': stable_hash(adapter.verifier_prompt(sample, raw)),
                        'token_ids': {'A': 1, 'B': 2},
                        'logits': {'A': math.log(score), 'B': math.log(1-score)}}
        elif sample.dataset == 'hellaswag':
            from compcrc.runtime.answer_protocols import restricted_probabilities
            score = .25 + .75 * score
            evidence = {'prompt_hash': stable_hash(adapter.build_prompt(sample)),
                        'token_ids': dict(zip('ABCD', range(1,5))),
                        'logits': {k: math.log(score if k == sample.gold else (1-score)/3) for k in 'ABCD'}}
            probabilities = restricted_probabilities(evidence['logits'], 'ABCD')
            ids, logprobs, finish = [evidence['token_ids'][raw]], [math.log(probabilities[raw])], 'choice'
        return evaluate_generation(adapter=adapter, sample=sample, raw_output=raw,
                                   token_ids=ids, token_logprobs=logprobs, finish_reason=finish,
                                   metadata=self.record_identity(sample, adapter), protocol_evidence=evidence)

    def __exit__(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mmlu", "gsm8k", "hellaswag"), default="mmlu")
    dataset = parser.parse_args().dataset
    started = time.monotonic()
    base = load_config(dataset, 'config/compcrc/mmlu_local.json' if dataset == 'mmlu' else None, verify_sources=True)
    runtime = load_runtime(base)
    adapter = get_adapter(dataset, versions=base.values['versions'])
    pool = adapter.load(base.source_path('train'), source_split='train')
    test_name = base.values['splits']['test_source']
    test = adapter.load(base.source_path(test_name), source_split=test_name)
    manifest = DataSplitter(SplitSizes.from_config(base), seed=base.values['splits']['seed']).split(pool, test)
    samples = {s.sample_id: s for s in (*pool, *test)}
    assert base.values['threshold_search']['grid_size'] == 25
    with tempfile.TemporaryDirectory() as directory:
        values = copy.deepcopy(base.values)
        values['deployment']['certification_failure_fallback'] = 'abstain'
        values['output_root'] = str(Path(directory) / 'results')
        registry = copy.deepcopy(base.model_registry)
        for entry in registry['models'].values():
            entry['local_path'] = directory
        config = replace(base, project_root=Path(directory), values=values, model_registry=registry)
        with redirect_stdout(io.StringIO()):
            first = run_local_standard(config=config, manifest=manifest, samples=samples, runtime=runtime,
                                       global_alpha=.45, run_id='generate', model_factory=SyntheticModel)
            generated, loads = SyntheticModel.generations, SyntheticModel.loads
            second = run_local_standard(config=config, manifest=manifest, samples=samples, runtime=runtime,
                                        global_alpha=.45, run_id='cache-only', cache_only=True, model_factory=SyntheticModel)
        first_audit, second_audit = load_artifacts(first['path']), load_artifacts(second['path'])
        assert generated == 12225 and loads == 3
        assert SyntheticModel.generations == generated and SyntheticModel.loads == loads
        for key in ('candidate_pool', 'selection', 'certification', 'deployment', 'route_gated'):
            assert first_audit[key] == second_audit[key]
        assert second['report']['precompute_calls'] == 0
        assert second['report']['cache_hits'] == 12225
        assert len(first_audit['candidate_pool']['candidates']) == 8
        assert first['main_rows'][1]['deployment_state'] == 'cascade_enabled'
        assert len(first['main_rows']) == 3
        assert 'Route-Gated CompCRC' in second['report']['policy_calls']
        report = {'status': 'PASS', 'scope': 'Controlled standard full chain including dataset-specific evidence cache',
                  'data': f'real {dataset} sources / synthetic model responses only',
                  'real_model_inference': False, 'paper_reproduction': False,
                  'fixture_seed': 101, 'grid_size': 25, 'split_counts': manifest.sizes.as_dict(),
                  'manifest_hash': manifest.manifest_hash, 'precompute_outputs': generated,
                  'model_loads': loads, 'cache_only_hits': second['report']['cache_hits'],
                  'cache_only_generations': second['report']['precompute_calls'],
                  'methods': [row['method'] for row in first['main_rows']],
                  'route_gated_empirical_status': first['main_rows'][2]['empirical_check_status'],
                  'route_gated_candidate_count': len(first_audit['route_gated']['candidate_pool']['candidates']),
                  'candidate_count': 8, 'crc_status': first['main_rows'][1]['crc_status'],
                  'candidate_pool_hash': first_audit['candidate_pool']['pool_hash'],
                  'algorithm_and_policy_costs_equal_across_cache_runs': all(
                      first['main_rows'][i][key] == second['main_rows'][i][key]
                      for i in range(3) for key in ('accuracy', 'observed_risk', 'average_cost', 'normalized_cost_ratio')),
                  'artifact_roundtrip_verified': True,
                  'elapsed_seconds': round(time.monotonic() - started, 3),
                  'unverified': 'User three-model real loading/generation, GPU memory and wall time, real Pass/NC/Test results; CMP-28 real acceptance pending'}
    destination = base.project_root / f'tests/cmp_f_selftest/{dataset}_selftest_report.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(f'PASS: production 25-point/full 4075 samples, 12225 synthetic outputs; {destination}')


if __name__ == '__main__':
    main()
