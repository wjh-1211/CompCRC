"""Render the same structured metric rows in every output format."""

import csv
import io
import json
from math import isfinite


def json_value(value):
    """Non-finite diagnostic values retain meaning as explicit JSON strings."""
    if isinstance(value, float) and not isfinite(value):
        if value != value:
            raise ValueError('NaN is not a valid experiment result')
        return 'Infinity' if value > 0 else '-Infinity'
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


def json_text(value):
    return json.dumps(json_value(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'


def csv_text(rows):
    if not rows:
        return ''
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(json_value(rows))
    return stream.getvalue()


def display(value):
    if value is None:
        return 'N/A'
    if isinstance(value, float):
        return f'{value:.6g}'
    return str(value)


def markdown_table(rows, fields):
    lines = ['| ' + ' | '.join(fields) + ' |', '| ' + ' | '.join(['---'] * len(fields)) + ' |']
    lines.extend('| ' + ' | '.join(display(row[field]) for field in fields) + ' |' for row in rows)
    return '\n'.join(lines)


def render_summary(main_rows, certification_rows):
    main = ('method', 'observed_risk', 'accuracy', 'answer_coverage', 'abstention_count', 'normalized_cost_ratio', 'accuracy_per_cost', 'fallback_rate', 'crc_status', 'empirical_check_status', 'deployment_state')
    text = markdown_table(main_rows, main)
    if certification_rows:
        text += '\n\n' + markdown_table(certification_rows, ('stage', 'n_k', 'm_k', 't_k', 'alpha_k', 'z_hat_k', 'z_tilde_k', 'U_k', 'margin', 'A_k'))
    return text + '\n'
