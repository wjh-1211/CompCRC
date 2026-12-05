"""Self-contained, content-checked run artifacts; never merge historical runs."""

import json
from pathlib import Path
import re
import shutil

from compcrc.datasets import stable_hash
from compcrc.runtime.reporting import csv_text, json_text, render_summary, rq1_table_rows


def validate_run_id(run_id):
    if not isinstance(run_id, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id) is None:
        raise ValueError('run_id must be a non-empty path-safe identifier')
    return run_id


def save_artifacts(root, *, dataset, experiment, run_id, audit, main_rows, certification_rows, queries):
    validate_run_id(run_id)
    path = Path(root) / dataset / experiment / run_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()  # Duplicate runs raise FileExistsError, without touching them.
    links = {'run_id': run_id, 'manifest_hash': audit['manifest']['manifest_hash'],
             'config_hash': audit['config_hash'], 'candidate_id': audit['deployment']['candidate_id'],
             'candidate_hash': audit['deployment']['candidate_hash']}
    try:
        content = {
            'audit.json': json_text({**audit, 'links': links}),
            'results.json': json_text({'links': links, 'rows': main_rows}),
            'results.csv': csv_text(main_rows),
            'certification.json': json_text({'links': links, 'rows': certification_rows}),
            'certification.csv': csv_text(certification_rows),
            'queries.jsonl': ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
                                    for row in ({**links, **q} for q in queries)),
            'summary.md': render_summary(main_rows, certification_rows),
        }
        if experiment == 'rq1':
            table = rq1_table_rows(main_rows)
            content['rq1_table.csv'] = csv_text(table)
            content['rq1_table.json'] = json_text({'links': links, 'rows': table})
        for name, value in content.items():
            (path / name).write_text(value, encoding='utf-8')
        index = {'version': 'compcrc-artifacts-v1', 'links': links,
                 'files': {name: stable_hash(value) for name, value in content.items()}}
        (path / 'index.json').write_text(json_text(index), encoding='utf-8')
    except BaseException:
        shutil.rmtree(path)
        raise
    return path


def load_artifacts(path):
    path = Path(path)
    index = json.loads((path / 'index.json').read_text(encoding='utf-8'))
    for name, digest in index['files'].items():
        if Path(name).name != name or stable_hash((path / name).read_bytes().decode('utf-8')) != digest:
            raise ValueError('Artifact content/hash mismatch')
    audit = json.loads((path / 'audit.json').read_text(encoding='utf-8'))
    for name in ('audit.json', 'results.json', 'certification.json'):
        if json.loads((path / name).read_text(encoding='utf-8'))['links'] != index['links']:
            raise ValueError('Artifact run/candidate/split linkage mismatch')
    if (audit['config_hash'] != index['links']['config_hash']
            or audit['manifest']['manifest_hash'] != index['links']['manifest_hash']
            or audit['deployment']['candidate_hash'] != index['links']['candidate_hash']):
        raise ValueError('Artifact audit linkage mismatch')
    return audit
