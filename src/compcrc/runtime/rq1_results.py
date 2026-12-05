"""Assemble the three dataset RQ1 runs; missing datasets remain explicitly unrun."""

import argparse
import json
from pathlib import Path

from compcrc.config import DATASET_NAMES
from compcrc.datasets import stable_hash
from compcrc.runtime.artifacts import load_artifacts, result_directory, prune_artifact_runs
from compcrc.runtime.overall_comparison import METHODS
from compcrc.runtime.reporting import csv_text, json_text, render_summary, rq1_table_rows


def collect_rq1(paths):
    by_dataset, sources, shared = {}, {}, None
    for path in paths:
        path = Path(path)
        audit = load_artifacts(path)
        rows = json.loads((path / 'results.json').read_text())['rows']
        dataset = audit['manifest']['dataset']
        if (dataset not in DATASET_NAMES or dataset in by_dataset
                or tuple(row['method'] for row in rows) != METHODS
                or any(row['dataset'] != dataset or row['experiment'] != 'rq1'
                       or row['method_status'] != 'completed' for row in rows)):
            raise ValueError('Expected one complete eight-method RQ1 run per dataset')
        config = audit['config']
        identity = {'model_registry': config['model_registry'],
                    'cost_reference': config['config']['cost_reference'],
                    'cost_model': config['config']['cost_model'], 'settings': audit['settings']}
        if shared is not None and identity != shared:
            raise ValueError('RQ1 dataset runs must use the same model pool, costs and baseline protocol')
        shared = identity
        reference_cost = audit['test_metrics']['Route-only']['average_cost']
        for row in rows:
            if (row['manifest_hash'] != audit['manifest']['manifest_hash']
                    or row['config_hash'] != audit['config_hash']
                    or row['route_only_average_cost'] != reference_cost
                    or row['test_count'] != len(audit['manifest']['splits']['Test'])
                    or row['global_alpha'] not in (None, .45)
                    or abs(row['normalized_cost_ratio'] - row['average_cost'] / reference_cost) > 1e-12):
                raise ValueError('RQ1 row identity, alpha or cost denominator mismatch')
        by_dataset[dataset] = rows
        sources[dataset] = {'path': str(path), 'config_hash': audit['config_hash'],
                            'manifest_hash': audit['manifest']['manifest_hash'],
                            'index_hash': stable_hash((path / 'index.json').read_text())}
    matrix = []
    fields = ('observed_risk', 'accuracy', 'normalized_cost_ratio', 'accuracy_per_cost',
              'answer_coverage', 'abstention_count', 'fallback_rate', 'crc_status',
              'empirical_check_status', 'deployment_state', 'formal_guarantee')
    for dataset in DATASET_NAMES:
        if dataset in by_dataset:
            matrix.extend(by_dataset[dataset])
        else:
            matrix.extend({'dataset': dataset, 'experiment': 'rq1', 'method': method,
                           **dict.fromkeys(fields), 'method_status': 'not_run',
                           'status_reason': 'No RQ1 run supplied for this dataset'} for method in METHODS)
    return {'status': 'COMPLETED' if len(by_dataset) == 3 else 'PARTIAL',
            'completed_count': len(by_dataset) * 8, 'expected_count': 24,
            'sources': sources, 'rows': matrix}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', help='one existing rq1 artifact directory per dataset')
    parser.add_argument('--output', required=True, help='latest summary directory; replaces previous output')
    args = parser.parse_args(argv)
    try:
        result = collect_rq1(args.runs)
        output = Path(args.output)
        # Refuse a summary destination that would overwrite its input runs.
        if any(Path(run).resolve().is_relative_to(output.resolve()) for run in args.runs):
            raise ValueError('Summary output must not contain input run directories')
        with result_directory(output) as directory:
            table = rq1_table_rows(result['rows'])
            contents = {'matrix.json': json_text(result), 'rq1_table.csv': csv_text(table),
                        'summary.md': render_summary(result['rows'], [])}
            for name, text in contents.items():
                (directory / name).write_text(text)
            (directory / 'index.json').write_text(json_text({name: stable_hash(text) for name, text in contents.items()}))
        prune_artifact_runs(output.parent, output)
        print(render_summary(result['rows'], []), end='')
        print(f'{result["status"]}: {result["completed_count"]}/24; artifacts: {output}')
        return 0
    except (ValueError, OSError) as exc:
        parser.exit(2, f'RQ1: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
