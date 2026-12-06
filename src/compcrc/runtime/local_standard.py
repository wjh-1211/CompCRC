"""Real seven-split precomputation and shared-pipeline MMLU validation."""

from contextlib import ExitStack
from dataclasses import asdict
import json
import shutil
import time

from compcrc.config import LAYERS
from compcrc.datasets import get_adapter
from compcrc.datasets.splitting import LEAVES
from compcrc.runtime.artifacts import validate_run_id, prune_preparations
from compcrc.runtime.model_outputs import LocalModel, TEMPLATE
from compcrc.runtime.output_cache import OutputCache, output_identity, encode_body, model_protocol
from compcrc.runtime.pipeline import OfflineOutputs, run_standard
from compcrc.runtime.reporting import json_text


class MissingOutputs(ValueError):
    pass


def load_runtime(config, path='config/compcrc/local_runtime.json'):
    raw = json.loads(config.path(path).read_text(encoding='utf-8'))
    if set(raw) != {'gpu_memory_gib', 'gpu_reserve_gib', 'cpu_memory_gib'}:
        raise ValueError('Invalid local runtime memory settings')
    for key, value in raw.items():
        if type(value) is not int or value < (0 if key == 'gpu_reserve_gib' else 1):
            raise ValueError(f'Invalid runtime {key}')
    generation = config.values['generation']
    if type(generation['seed']) is not int or generation['chat_template'] != TEMPLATE:
        raise ValueError('Local generation requires explicit generation.seed and supported chat_template')
    return {**raw, 'generation_seed': generation['seed'], 'chat_template': generation['chat_template']}


def run_local_standard(*, config, manifest, samples, runtime, global_alpha, run_id,
                       cache_only=False, prepare_only=False, model_factory=LocalModel,
                       experiment='standard', reference_run=None):
    """All samples are fixed before any cache access; cache-only never enters a model.

    Real generation is explicit offline three-stage preparation. Report policy
    calls separately; precomputation may include outputs never used by a policy.
    """
    validate_run_id(run_id)
    from compcrc.core.crc import _unit_interval
    from compcrc.datasets.splitting import SplitSizes
    from compcrc.datasets import stable_hash
    _unit_interval(global_alpha, 'global_alpha')
    if (manifest.sizes != SplitSizes.from_config(config) or manifest.seed != config.values['splits']['seed']
            or stable_hash(manifest.payload()) != manifest.manifest_hash):
        raise ValueError('Local manifest/config counts/seed/hash mismatch')
    if (runtime['generation_seed'] != config.values['generation']['seed']
            or runtime['chat_template'] != config.values['generation']['chat_template']):
        raise ValueError('Runtime generation seed/template must match experiment config')
    adapter = get_adapter(config.dataset, versions=config.values['versions'])
    runner = run_standard
    extra = {}
    leaves = LEAVES
    if experiment == 'rq1':
        if global_alpha != .45:
            raise ValueError('RQ1 uses alpha=0.45; budget sweeps belong to RQ4')
        from compcrc.runtime.overall_comparison import run_rq1, load_baseline_reference, baseline_settings
        load_baseline_reference(config, manifest, reference_run)
        baseline_settings(config)
        runner, extra = run_rq1, {'reference_run': reference_run}
        leaves = ('D_alloc', 'D1', 'D2', 'D3', 'Test')
    elif experiment in ('rq2', 'rq3', 'rq4'):
        if global_alpha != .45:
            raise ValueError('RQ2–RQ4 use fixed protocol grids; do not override --alpha')
        from compcrc.experiments.research import run_research
        runner, extra = run_research, {'experiment': experiment}
    elif experiment != 'standard':
        raise ValueError('Unsupported local experiment')
    ids = tuple(sid for name in leaves for sid in manifest.splits[name])
    if any(sid not in samples for sid in ids):
        raise ValueError('Selected manifest sample missing from source pool')
    if manifest.dataset != config.dataset:
        raise ValueError('Local generation dataset/manifest mismatch')
    for layer in LAYERS:
        if not config.model_for(layer)[1].is_dir():
            raise FileNotFoundError(f'Registered {layer} model directory is missing')
    # Preparation and failure diagnostics survive inference interrupts, separately
    # from the final atomic algorithm artifacts directory.
    directory = config.output_root() / config.dataset / 'preparation' / run_id
    if directory.exists():
        previous_report = json.loads((directory / 'report.json').read_text())
        if previous_report['status'] == 'RUNNING':
            raise RuntimeError(f'Preparation is still running: {run_id}')
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=False)
    manifest.save(directory / 'manifest.json')
    (directory / 'config.json').write_text(json_text(config.values), encoding='utf-8')
    started = time.monotonic()
    report = {'status': 'RUNNING', 'run_id': run_id, 'dataset': config.dataset,
              'experiment': experiment, 'config_hash': config.config_hash, 'manifest_hash': manifest.manifest_hash,
              'sample_counts': manifest.sizes.as_dict(), 'runtime': runtime,
              'execution_mode': 'offline_three_stage_precomputation_then_frozen_simulation',
              'cache_only': cache_only, 'models': [], 'missing_outputs': [],
              'precompute_calls': 0, 'cache_hits': 0, 'real_model_inference': False,
              'uses_real_model_outputs': model_factory is LocalModel,
              'paper_reproduction': False,
              'protocol_note': 'Explicit local validation seed/template; historical paper protocol not recovered',
              'cost_note': 'Policy costs use frozen reference API units per reached layer including its confidence protocol; actual token/GPU billing and verifier forward counts are separate'}

    def save():
        report['elapsed_seconds'] = round(time.monotonic() - started, 3)
        temp = directory / 'report.tmp'
        temp.write_text(json_text(report), encoding='utf-8')
        temp.replace(directory / 'report.json')

    save()
    prune_preparations(directory.parent.parent)
    print(f'{config.dataset}真实验证准备：{len(ids)}题 × 3层；报告：{directory}', flush=True)
    cache = OutputCache(config.path('cache/compcrc'))
    records = {sid: [None] * 3 for sid in ids}
    protocols = []
    l1_logits = {}
    split_positions = {sid: (name, i, len(manifest.splits[name]))
                       for name in leaves for i, sid in enumerate(manifest.splits[name], 1)}
    try:
        with (directory / 'generations.jsonl').open('w', encoding='utf-8') as stream:
            for k, layer in enumerate(LAYERS):
                model = model_factory(config, layer, runtime)
                with ExitStack() as stack:
                    model.prepare()
                    protocols.append(model_protocol(model.metadata))
                    identities, cached, split_counts = [], [], {}
                    for name in leaves:
                        split_ids = manifest.splits[name]
                        print(f'[{layer}][{name}] 开始核验缓存：{len(split_ids)}题', flush=True)
                        hits = 0
                        for i, sid in enumerate(split_ids, 1):
                            identity = output_identity(model, samples[sid], adapter)
                            value = cache.get(identity, samples[sid], adapter)
                            identities.append(identity)
                            cached.append(value)
                            hits += value is not None
                            if i % 100 == 0 or i == len(split_ids):
                                print(f'[{layer}][{name}] 缓存核验 {i}/{len(split_ids)}', flush=True)
                        split_counts[name] = {'sample_count': len(split_ids), 'cache_hits': hits,
                                              'cache_misses': len(split_ids) - hits, 'generated_count': 0}
                        print(f'[{layer}][{name}] 缓存命中 {hits}/{len(split_ids)}，待生成 {len(split_ids) - hits}', flush=True)
                    missing = [sid for sid, value in zip(ids, cached) if value is None]
                    info = {**model.metadata, 'cache_hits': len(ids) - len(missing),
                            'cache_misses': len(missing), 'generated_count': 0, 'splits': split_counts, 'weights_loaded': False,
                            'parse_failures': 0, 'zero_confidence': 0, 'finish_counts': {},
                            'new_verifier_forwards': 0, 'protocol_verifier_forwards': 0}
                    report['models'].append(info)
                    report['cache_hits'] += info['cache_hits']
                    print(f'[{layer}] 缓存命中 {info["cache_hits"]}/{len(ids)}，缺失 {len(missing)}', flush=True)
                    if missing and cache_only:
                        report['missing_outputs'].extend({'layer': layer, 'sample_id': sid,
                                                          'cache_key': str(cache.path(identity))}
                                                         for sid, identity, value in zip(ids, identities, cached) if value is None)
                        save()
                        continue
                    if missing:
                        print(f'[{layer}] 开始加载模型，仅生成各划分缺失输出', flush=True)
                        try:
                            stack.enter_context(model)
                        finally:
                            info.update(model.metadata)
                            save()
                        info['weights_loaded'] = True
                    for sid, identity, value in zip(ids, identities, cached):
                        name, position, split_size = split_positions[sid]
                        if position == 1:
                            print(f'[{layer}][{name}] 开始准备预测：{split_size}题', flush=True)
                        hit = value is not None
                        if not hit:
                            value = model.generate(samples[sid], adapter)
                            cache.put(identity, value, samples[sid], adapter)
                            info['new_verifier_forwards'] += int(value.metadata.get('protocol_evidence') is not None and adapter.VERSIONS['adapter'] == 'gsm8k-v1')
                            info['generated_count'] += 1
                            split_counts[name]['generated_count'] += 1
                            report['precompute_calls'] += 1
                            report['real_model_inference'] = model_factory is LocalModel
                        info['protocol_verifier_forwards'] += int(value.metadata.get('protocol_evidence') is not None and adapter.VERSIONS['adapter'] == 'gsm8k-v1')
                        records[sid][k] = asdict(value.output)
                        if config.dataset == 'hellaswag' and k == 0:
                            l1_logits[sid] = value.metadata['protocol_evidence']['logits']
                        finish = value.metadata['finish_reason']
                        info['finish_counts'][finish] = info['finish_counts'].get(finish, 0) + 1
                        info['parse_failures'] += value.output.answer is None
                        info['zero_confidence'] += value.output.confidence == 0
                        stream.write(json.dumps({'layer': layer, 'cache_hit': hit, **encode_body(value.metadata)}, ensure_ascii=False, allow_nan=False) + '\n')
                        stream.flush()
                        if not hit or position % 100 == 0 or position == split_size:
                            print(f'[{layer}][{name}] {position}/{split_size} {"缓存" if hit else "生成"} answer={value.output.answer} confidence={value.output.confidence:.4f} finish={finish}', flush=True)
                        if position == split_size:
                            counts = split_counts[name]
                            print(f'[{layer}][{name}] 完成：缓存 {counts["cache_hits"]}，新生成 {counts["generated_count"]}', flush=True)
                        save()
                print(f'[{layer}] 完成并释放', flush=True)
        if report['missing_outputs']:
            report['status'] = 'MISSING_OUTPUTS'
            save()
            raise MissingOutputs(f'cache-only missing {len(report["missing_outputs"])} outputs; exact IDs in {directory / "report.json"}')
        if config.dataset == 'hellaswag':
            from compcrc.scoring.choice_bias import correct_hellaswag_l1
            correct_hellaswag_l1(manifest=manifest, samples=samples, records=records, logits=l1_logits)
        source = OfflineOutputs(manifest=manifest, config=config, records=records,
                                model_protocol={'models': protocols, 'source': 'validated shared OutputCache',
                                                'uses_real_model_outputs': model_factory is LocalModel,
                                                'preparation_report': str(directory / 'report.json')})
        source.samples, source.adapter = samples, adapter
        (directory / 'outputs.json').write_text(json_text(source.payload()), encoding='utf-8')
        report['precompute_outputs'] = len(ids) * 3
        report['status'] = 'PREPARED'
        save()
        if prepare_only:
            return {'preparation_path': directory, 'report': report}
        print(f'预测准备完成，开始 {experiment} 冻结策略评估', flush=True)
        result = runner(**extra, config=config, manifest=manifest, output_source=source,
                              global_alpha=global_alpha, run_id=run_id,
                              progress=lambda message: print(message, flush=True))
        report['result_path'] = str(result['path'])
        report['policy_calls'] = {name: [stage['reach_count'] for stage in stages]
                                  for name, stages in result['audit']['test_stages'].items()}
        report['status'] = 'COMPLETED'
        save()
        prune_preparations(directory.parent.parent)
        return {**result, 'preparation_path': directory, 'report': report}
    except MissingOutputs:
        raise
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                      error={'type': type(exc).__name__, 'message': str(exc)})
        save()
        raise
