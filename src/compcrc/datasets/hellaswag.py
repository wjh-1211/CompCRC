"""Labeled HellaSwag JSONL with restricted next-letter probabilities."""
import json
from pathlib import Path
from . import make_sample, validate_unique
from compcrc.scoring.parsing import PARSER_VERSION, evaluate_choice

VERSIONS = dict(adapter='hellaswag-v1', prompt='hellaswag-continuation-choice-v1',
                evaluator='multiple-choice-v1', parser=PARSER_VERSION,
                confidence='restricted-next-letter-softmax-v1')
INFERENCE = 'choice-logits'
PROBABILITY_SOURCE = 'transformers-restricted-choice-logits-v1'


def load(path, *, source_split):
    samples = []
    with Path(path).open(encoding='utf-8') as stream:
        for index, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                context, endings, label = row['ctx'], row['endings'], row['label']
                if not isinstance(context, str) or not context.strip():
                    raise ValueError('empty context')
                if not isinstance(endings, list) or len(endings) != 4 or any(not isinstance(x, str) or not x.strip() for x in endings):
                    raise ValueError('four nonempty endings required')
                if type(label) not in (int, str) or str(label) not in ('0', '1', '2', '3'):
                    raise ValueError('labeled source required: label must be 0/1/2/3')
                samples.append(make_sample(dataset='hellaswag', source_split=source_split, source_row=index,
                    input_content={'context': context.strip(), 'choices': dict(zip('ABCD', (x.strip() for x in endings)))},
                    gold='ABCD'[int(label)], prompt_version=VERSIONS['prompt'], evaluator_version=VERSIONS['evaluator'],
                    metadata={'source_path': str(path), 'source_id': row.get('source_id'), 'ind': row.get('ind'), 'original_label': label}))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'Invalid labeled HellaSwag row {path}:{index}: {exc}') from exc
    validate_unique(samples)
    return tuple(samples)


def build_prompt(sample):
    if sample.dataset != 'hellaswag' or sample.prompt_version != VERSIONS['prompt']:
        raise ValueError('HellaSwag prompt dataset/version mismatch')
    return ('Context: ' + sample.input_content['context'] + '\nChoose the most plausible continuation.\n' +
            ''.join(f'{k}. {v}\n' for k, v in sample.input_content['choices'].items()) +
            'Answer with only one letter: A, B, C, or D.\nAnswer:')


def evaluate(raw_output, sample):
    return evaluate_choice(raw_output, sample.gold, choices=sample.input_content['choices'])
