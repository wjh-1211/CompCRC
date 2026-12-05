"""Self-contained, content-checked run artifacts; never merge historical runs."""

import json
from pathlib import Path
import re
import shutil
import tempfile
from contextlib import contextmanager

from compcrc.datasets import stable_hash
from compcrc.runtime.reporting import csv_text, json_text, render_summary, rq1_table_rows


def validate_run_id(run_id):
    if not isinstance(run_id, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id) is None:
        raise ValueError('run_id must be a non-empty path-safe identifier')
    return run_id


@contextmanager
def result_directory(path):
    """Publish a complete replacement before removing previous run artifacts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix='.pending-', dir=path.parent))
    backup = path.parent / staged.name.replace('.pending-', '.previous-', 1)
    try:
        yield staged
        if path.exists():
            path.rename(backup)
        try:
            staged.rename(path)
        except BaseException:
            if backup.exists():
                backup.rename(path)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def prune_artifact_runs(parent, keep):
    """Only remove recognized run artifacts inside this experiment directory."""
    marker = 'matrix.json' if (Path(keep) / 'matrix.json').exists() else 'audit.json'
    for sibling in Path(parent).iterdir():
        if sibling != Path(keep) and sibling.is_dir() and not sibling.name.startswith('.'):
            if (sibling / 'index.json').is_file() and (sibling / marker).is_file():
                shutil.rmtree(sibling)


def prune_preparations(dataset_root):
    """Retain latest preparation per experiment, active runs and reference inputs."""
    dataset_root = Path(dataset_root)
    parent = dataset_root / 'preparation'
    if not parent.exists():
        return
    keep, latest = set(), {}
    for audit_path in (dataset_root / 'standard').glob('*/audit.json'):
        audit = json.loads(audit_path.read_text())
        keep.add(audit_path.parent.name)
        protocol = audit.get('output_protocol', {})
        if protocol.get('preparation_report'):
            keep.add(Path(protocol['preparation_report']).parent.name)
    for path in parent.iterdir():
        report_path = path / 'report.json'
        if not path.is_dir() or not report_path.is_file():
            continue
        report = json.loads(report_path.read_text())
        if report['status'] == 'RUNNING':
            keep.add(path.name)
        experiment = report.get('experiment', 'standard')
        if experiment not in latest or report_path.stat().st_mtime_ns > latest[experiment][0]:
            latest[experiment] = (report_path.stat().st_mtime_ns, path.name)
    keep.update(value[1] for value in latest.values())
    for path in parent.iterdir():
        if path.is_dir() and (path / 'report.json').is_file() and path.name not in keep:
            shutil.rmtree(path)


def prune_local_route_runs(parent, keep):
    for path in Path(parent).iterdir():
        report_path = path / 'report.json'
        if path != Path(keep) and path.is_dir() and report_path.is_file():
            if json.loads(report_path.read_text())['status'] != 'RUNNING':
                shutil.rmtree(path)


def save_artifacts(root, *, dataset, experiment, run_id, audit, main_rows, certification_rows, queries):
    validate_run_id(run_id)
    path = Path(root) / dataset / experiment / run_id
    links = {'run_id': run_id, 'manifest_hash': audit['manifest']['manifest_hash'],
             'config_hash': audit['config_hash'], 'candidate_id': audit['deployment']['candidate_id'],
             'candidate_hash': audit['deployment']['candidate_hash']}
    with result_directory(path) as directory:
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
            (directory / name).write_text(value, encoding='utf-8')
        index = {'version': 'compcrc-artifacts-v1', 'links': links,
                 'files': {name: stable_hash(value) for name, value in content.items()}}
        (directory / 'index.json').write_text(json_text(index), encoding='utf-8')
    prune_artifact_runs(path.parent, path)
    prune_preparations(path.parent.parent)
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
