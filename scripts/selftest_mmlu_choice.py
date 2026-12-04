"""Check real MMLU token continuations for all registered model tokenizers."""
import json
from pathlib import Path

from transformers import AutoTokenizer
from compcrc.config import load_config
from compcrc.datasets import get_adapter
from compcrc.runtime.local_standard import load_runtime
from compcrc.runtime.model_outputs import LocalModel
from compcrc.runtime.answer_protocols import label_token_ids


def main():
    config = load_config('mmlu', 'config/compcrc/mmlu_local.json')
    adapter = get_adapter('mmlu', versions=config.values['versions'])
    split = config.values['splits']['pool_source']
    samples = adapter.load(config.source_path(split), source_split=split)[:10]
    checks = []
    for layer in ('L1', 'L2', 'L3'):
        name, path = config.model_for(layer)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if layer == 'L3' and 'Qwen3' in name:
            assert 'enable_thinking' in str(tokenizer.chat_template)
        model = LocalModel(config, layer, load_runtime(config))
        model.tokenizer = tokenizer
        model.prepare()
        for sample in samples:
            prompt = adapter.build_prompt(sample)
            rendered = model.render_prompt(prompt)
            token_ids = label_token_ids(tokenizer, rendered, 'ABCD')
            checks.append({'layer': layer, 'sample_id': sample.sample_id,
                           'token_ids': token_ids, 'distinct': len(set(token_ids.values())) == 4})
        del model, tokenizer
    assert len(checks) == 30 and all(row['distinct'] for row in checks)
    report = {'status': 'PASS', 'question_count': len(samples), 'model_count': 3,
              'checks': len(checks), 'gpu_weights_loaded': False,
              'all_letters_single_continuation_token': True}
    Path('tests/mmlu_choice_tokenizer_selftest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
