"""Shared dataset CLI; imports/help perform no data/model/cache I/O."""

import argparse
from datetime import datetime, timezone
import uuid


def run_dataset(dataset_name, argv=None):
    parser = argparse.ArgumentParser(description=f'{dataset_name}: CompCRC standard validation')
    parser.add_argument('--experiment', default='standard', help='standard; RQ commands await their EXP tasks')
    parser.add_argument('--config', help=f'default: config/compcrc/{dataset_name}.json')
    parser.add_argument('--manifest', help='existing manifest; omitted for a new seeded split')
    parser.add_argument('--outputs', help='explicit offline export; omitted to use local models/shared cache')
    parser.add_argument('--runtime', default='config/compcrc/local_runtime.json', help='GPU/CPU memory budgets')
    parser.add_argument('--cache-only', action='store_true', help='validate shared cache; never load model weights or generate')
    parser.add_argument('--prepare-only', action='store_true', help='prepare predictions/manifest without candidate construction')
    parser.add_argument('--alpha', type=float, default=.45, help='single global risk budget (default .45)')
    parser.add_argument('--run-id', help='unique run identifier; generated when omitted')
    args = parser.parse_args(argv)
    try:
        from compcrc.config import load_config
        from compcrc.core.crc import _unit_interval
        from compcrc.datasets import get_adapter
        from compcrc.datasets.splitting import DataSplitter, SplitManifest, SplitSizes
        from compcrc.runtime.pipeline import OfflineOutputs, run_standard
        from compcrc.runtime.reporting import render_summary
        from compcrc.runtime.artifacts import validate_run_id
        if args.experiment != 'standard':
            raise NotImplementedError(f'Experiment {args.experiment!r} is not ready; use standard')
        if args.outputs and (args.cache_only or args.prepare_only):
            raise ValueError('--outputs cannot be combined with --cache-only/--prepare-only')
        _unit_interval(args.alpha, 'alpha')
        run_id = args.run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
        validate_run_id(run_id)
        adapter = get_adapter(dataset_name)
        config = load_config(dataset_name, args.config)
        get_adapter(dataset_name, versions=config.values['versions'])
        if config.values['splits']['seed'] is None:
            raise ValueError('Config must explicitly fix the split seed; use the documented local validation config')
        if args.outputs and not args.manifest:
            raise ValueError('--outputs requires its existing --manifest')
        runtime = None
        if not args.outputs:
            from compcrc.runtime.local_standard import load_runtime
            runtime = load_runtime(config, args.runtime)
        pool_source = config.values['splits']['pool_source']
        test_source = config.values['splits']['test_source']
        pool = adapter.load(config.source_path(pool_source), source_split=pool_source)
        test_pool = adapter.load(config.source_path(test_source), source_split=test_source)
        sizes = SplitSizes.from_config(config)
        if args.manifest:
            manifest = SplitManifest.load(config.path(args.manifest), pool=pool, test_pool=test_pool)
        else:
            manifest = DataSplitter(sizes, seed=config.values['splits']['seed']).split(pool, test_pool)
        if manifest.dataset != dataset_name or manifest.sizes != sizes or manifest.seed != config.values['splits']['seed']:
            raise ValueError('Manifest dataset/counts/seed do not match selected config')
        samples = {s.sample_id: s for s in (*pool, *test_pool)}
        if args.outputs:
            source = OfflineOutputs.load(args.outputs, manifest=manifest, config=config)
            source.samples, source.adapter = samples, adapter
            result = run_standard(config=config, manifest=manifest, output_source=source,
                                  global_alpha=args.alpha, run_id=run_id,
                                  progress=lambda message: print(message, flush=True))
        else:
            from compcrc.runtime.local_standard import run_local_standard
            result = run_local_standard(config=config, manifest=manifest, samples=samples,
                                        runtime=runtime, global_alpha=args.alpha, run_id=run_id,
                                        cache_only=args.cache_only, prepare_only=args.prepare_only)
        if 'main_rows' in result:
            print(render_summary(result['main_rows'], result['certification_rows']), end='')
            print(f"Artifacts: {result['path']}")
        else:
            print(f"Prepared: {result['preparation_path']}")
        return 0
    except (ValueError, OSError, RuntimeError, NotImplementedError) as exc:
        parser.exit(2, f'{dataset_name}: {exc}\n')
    except KeyboardInterrupt:
        parser.exit(130, f'{dataset_name}: interrupted; completed output cache entries preserved\n')
