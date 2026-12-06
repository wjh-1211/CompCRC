"""Read validated results and export full-precision tables and paper figures."""
import argparse
import json
from pathlib import Path

from compcrc.runtime.artifacts import load_artifacts, result_directory
from compcrc.runtime.reporting import csv_text, json_text, rq1_table_rows

DATASETS = ('mmlu', 'gsm8k', 'hellaswag')

PAPER_METHODS = ('L1 only', 'Route-only', 'Route-Gated CompCRC', 'CompCRC', 'Global-CRC',
                 'FrugalGPT-style')
PAPER_LABELS = {
    'L1 only': 'L1 only',
    'Route-only': 'Route-only',
    'Route-Gated CompCRC': 'Route-Gated CompCRC (ours)',
    'CompCRC': 'CompCRC (ours)',
    'Global-CRC': 'Global CRC',
    'FrugalGPT-style': 'FrugalGPT',
}
PAPER_STYLES = {
    'L1 only': dict(color='#8c564b', linestyle='-.', marker='v'),
    'Route-only': dict(color='#7f7f7f', linestyle='--', marker='s'),
    'Route-Gated CompCRC': dict(color='#2ca02c', linestyle=':', marker='D'),
    'CompCRC': dict(color='#ff7f0e', linestyle='-', marker='o'),
    'Global-CRC': dict(color='#1f77b4', linestyle='-', marker='o'),
    'FrugalGPT-style': dict(color='#7f3fbf', linestyle='--', marker='^'),
}
RQ4_METHOD_STYLES = {
    'Global-CRC': dict(color='#1f77b4', linestyle='-', marker='s'),
    'Route-Gated CompCRC': dict(color='#2ca02c', linestyle='-.', marker='D'),
    'CompCRC': dict(color='#ff7f0e', linestyle='-', marker='o'),
}
RQ4_METHOD_LABELS = {
    'Global-CRC': 'Black-box GlobalCRC',
    'Route-Gated CompCRC': 'Route-Gated CompCRC (ours)',
    'CompCRC': 'CompCRC (ours)',
}


def _plots(rows, experiment, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    def save(fig, stem, rect=None):
        fig.tight_layout(rect=rect)
        fig.savefig(directory / (stem + '.png'), dpi=300, bbox_inches='tight')
        fig.savefig(directory / (stem + '.pdf'), bbox_inches='tight')
        plt.close(fig)
    if experiment == 'rq4':
        stems = dict(mmlu='figure4_rq4_mmlu', gsm8k='figure_a3_rq4_gsm8k', hellaswag='figure_a4_rq4_hellaswag')
        for dataset in DATASETS:
            current = [r for r in rows if r['dataset'] == dataset]
            if not current:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            methods = ('Global-CRC', 'CompCRC', 'Route-Gated CompCRC')
            for ax, field, ylabel in zip(axes, ('observed_risk', 'normalized_cost_ratio'),
                                         ('Observed risk', 'Cost ratio')):
                for index, method in enumerate(methods):
                    points = sorted((r for r in current if r['method'] == method),
                                    key=lambda r: float(r['global_alpha']))
                    if not points:
                        continue
                    x = [float(r['global_alpha']) for r in points]
                    y = [float(r[field]) if r['certification_status'] == 'Pass' else float('nan')
                         for r in points]
                    line, = ax.plot(x, y, label=RQ4_METHOD_LABELS[method],
                                    **RQ4_METHOD_STYLES[method])
                    nc = [float(r['global_alpha']) for r in points
                          if r['certification_status'] != 'Pass']
                    status_y = ((.035 + .045 * index) if field == 'observed_risk'
                                else (.93 + .065 * index))
                    for value in nc:
                        ax.scatter(value, status_y,
                                   marker='x', color=line.get_color(), s=72,
                                   linewidths=2.8, clip_on=False)
                        ax.text(value, status_y + (.018 if field == 'observed_risk' else .025), 'NC',
                                color=line.get_color(), ha='center', va='bottom', fontsize=9)
                if field == 'observed_risk':
                    x_target = [float(r['global_alpha']) for r in current]
                    x_target = sorted(set(x_target))
                    ax.plot(x_target, x_target, color='#d62728', linestyle='--', marker='o',
                            label='target risk y=α')
                    ax.set_ylim(0, .84)
                else:
                    x_target = sorted(set(float(r['global_alpha']) for r in current))
                    ax.plot(x_target, [1.] * len(x_target), color='#80b7df', linestyle='--',
                            marker='o', label='route-only = 1.0')
                    passing_costs = [float(r[field]) for r in current
                                     if r['certification_status'] == 'Pass']
                    lower = min(.9, min(passing_costs) - .05) if passing_costs else .9
                    ax.set_ylim(lower, 1.85)
                ax.set_xlabel('Target risk budget α')
                ax.set_ylabel(ylabel)
                ax.set_title(('Observed risk vs target α' if field == 'observed_risk'
                              else 'Cost ratio vs target α'), fontweight='bold')
                ax.grid(alpha=.25)
                ax.legend(loc='upper center', ncol=2, frameon=False)
            save(fig, stems[dataset])
    elif experiment == 'rq1' and rows:
        methods = [m for m in PAPER_METHODS if any(r['method'] == m for r in rows)]
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        x = ('MMLU', 'GSM8K', 'HellaSwag')
        fields = (('observed_risk', '(a) Observed risk', (0, .4)),
                  ('normalized_cost_ratio', '(b) Cost ratio', (0, 2.5)),
                  ('accuracy', '(c) Accuracy', (.5, 1.)))
        for ax, (field, title, limits) in zip(axes, fields):
            for method in methods:
                values = []
                for dataset in DATASETS:
                    matches = [r for r in rows if r['dataset'] == dataset and r['method'] == method]
                    values.append(matches[0][field] if matches else float('nan'))
                ax.plot(x, values, label=PAPER_LABELS[method], **PAPER_STYLES[method])
            ax.set_title(title, fontweight='bold')
            plotted = [r[field] for r in rows if r['method'] in methods]
            ax.set_ylim(min(limits[0], min(plotted) - .05),
                        max(limits[1], max(plotted) + .05))
            ax.grid(alpha=.25)
            ax.tick_params(axis='x')
            ax.set_xlabel('')
        axes[0].set_ylabel('Observed risk')
        axes[1].set_ylabel('Cost ratio')
        axes[2].set_ylabel('Accuracy')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3,
                   bbox_to_anchor=(.5, .035), frameon=False)
        fig.subplots_adjust(bottom=.2)
        save(fig, 'figure3_rq1_overall', rect=(0, .14, 1, 1))
        for dataset, stem in (('gsm8k','figure_a1_rq1_gsm8k'),('hellaswag','figure_a2_rq1_hellaswag')):
            current = [r for r in rows if r['dataset'] == dataset]
            if not current:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, field in zip(axes, ('observed_risk','normalized_cost_ratio')):
                ax.bar([r['method'] for r in current], [r[field] for r in current])
                ax.set_ylabel(field.replace('_',' '))
                ax.tick_params(axis='x', labelrotation=65)
            save(fig, stem)


def generate_publication(root):
    root = Path(root)
    destination = root.parent if root.name == 'compcrc' else root / 'publication'
    results = {exp:[] for exp in ('rq1','rq2','rq3','rq4')}
    certificates = {exp:[] for exp in results}
    for dataset in DATASETS:
        for exp in results:
            paths = list((root / dataset / exp).glob('*/index.json'))
            if not paths:
                continue
            path = max(paths, key=lambda p:p.stat().st_mtime_ns).parent
            load_artifacts(path)
            results[exp].extend(json.loads((path / 'results.json').read_text())['rows'])
            certificates[exp].extend(json.loads((path / 'certification.json').read_text())['rows'])
    with result_directory(destination / 'tables') as tables:
        if results['rq1']:
            (tables / 'table3_rq1_overall.csv').write_text(csv_text(rq1_table_rows(results['rq1'])))
        for dataset, name in (('mmlu','table4_rq2_mmlu.csv'),('gsm8k','table_a2_rq2_gsm8k.csv'),('hellaswag','table_a3_rq2_hellaswag.csv')):
            rows = []
            working_points = {(r['global_alpha'], r['allocation_rule']):r for r in results['rq2']
                              if r['dataset'] == dataset}
            for certificate in certificates['rq2']:
                if certificate['dataset'] == dataset:
                    point = working_points[(certificate['global_alpha'], certificate['allocation_rule'])]
                    rows.append({**certificate, 'certification_status':point['certification_status'],
                                 'deployment_state':point['deployment_state']})
            if rows:
                (tables / name).write_text(csv_text(rows))
        if results['rq3']:
            (tables / 'table5_rq3_allocation.csv').write_text(csv_text(results['rq3']))
        if results['rq4']:
            (tables / 'sensitivity_all_datasets.csv').write_text(csv_text(results['rq4']))
    with result_directory(destination / 'figures') as figures:
        for exp in ('rq1','rq4'):
            _plots(results[exp], exp, figures)
    with result_directory(destination / 'raw') as raw:
        for exp, rows in results.items():
            if rows:
                (raw / (exp + '_results.json')).write_text(json_text(rows))
                (raw / (exp + '_results.csv')).write_text(csv_text(rows))
                (raw / (exp + '_certification.csv')).write_text(csv_text(certificates[exp]))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='results/compcrc')
    args = parser.parse_args()
    print(generate_publication(args.root))


if __name__ == '__main__':
    main()
