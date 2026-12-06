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
    if main_rows and main_rows[0]['experiment'] in ('rq2', 'rq3', 'rq4'):
        fields = ('method', 'global_alpha', 'allocation_rule', 'certification_status', 'accuracy',
                  'observed_risk', 'normalized_cost_ratio', 'accuracy_per_cost', 'deployment_state')
        text = markdown_table(main_rows, fields)
        if certification_rows:
            text += '\n\n' + markdown_table(certification_rows, ('method', 'global_alpha', 'stage', 'n_k', 'm_k',
                      't_k', 'alpha_k', 'z_tilde_k', 'U_k', 'stage_status'))
        return text + '\n\nNC means no certified deployment; abstention has zero invocation cost and is not a correct answer.\n'
    if main_rows and main_rows[0]['experiment'] == 'rq1':
        main = rq1_table_rows(main_rows)
        details = [{'Dataset': row['dataset'], 'Method': row['method'],
                    'Coverage': row['answer_coverage'], 'Abstentions': row['abstention_count'],
                    'Fallback rate': row['fallback_rate'],
                    'Empirical check': row['empirical_check_status'],
                    'Deployment': row['deployment_state'], 'Method status': row['method_status']}
                   for row in main_rows]
        return (markdown_table(main, tuple(main[0])) + '\n\n'
                + markdown_table(details, tuple(details[0]))
                + '\n\nCost = average cost / Route-only average cost on the same Test; '
                  'Acc./Cost = Accuracy / Cost. Risk uses each method\'s accepted-error loss; '
                  'abstention is not a correct answer. Empirical checks do not imply a formal guarantee.\n')
    main = ('method', 'observed_risk', 'accuracy', 'answer_coverage', 'abstention_count', 'normalized_cost_ratio', 'accuracy_per_cost', 'fallback_rate', 'crc_status', 'empirical_check_status', 'deployment_state')
    text = markdown_table(main_rows, main)
    if certification_rows:
        text += '\n\n' + markdown_table(certification_rows, ('stage', 'n_k', 'm_k', 't_k', 'alpha_k', 'z_hat_k', 'z_tilde_k', 'U_k', 'margin', 'A_k'))
    return text + '\n'


def rq1_table_rows(rows):
    """Paper-facing columns projected from the same full-precision metric rows."""
    return [{'Dataset': row['dataset'], 'Method': row['method'],
             'Risk': row['observed_risk'], 'Accuracy': row['accuracy'],
             'Cost': row['normalized_cost_ratio'], 'Acc./Cost': row['accuracy_per_cost'],
             'Formal guarantee': row['formal_guarantee'], 'CRC status': row['crc_status']}
            for row in rows]
