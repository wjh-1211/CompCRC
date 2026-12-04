"""Tiny random model: actual multi-GPU + CPU offload versus CPU, ten prompts."""
import json
from pathlib import Path
import tempfile

import torch
from transformers import LlamaConfig, LlamaForCausalLM, AutoModelForCausalLM
from accelerate.utils.modeling import compute_module_sizes
from compcrc.runtime.gpu import GIB, plan_model_devices


def main():
    torch.set_num_threads(1)
    torch.manual_seed(101)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, eos_token_id=None,
        pad_token_id=0)).to(dtype=torch.bfloat16).eval()
    sizes = compute_module_sizes(model)
    free = sorted(range(torch.cuda.device_count()), key=lambda i: -torch.cuda.mem_get_info(i)[0])[:2]
    assert len(free) == 2 and all(torch.cuda.mem_get_info(i)[0] > 2 * GIB for i in free)
    layer = sizes['model.layers.0']
    budgets = {free[0]: 4 * layer, free[1]: 2 * layer}
    allocation = {'visible_gpus': [{'index': i, 'usable_gib': budgets.get(i, 0) / GIB}
                                  for i in range(torch.cuda.device_count())]}
    plan = plan_model_devices(model, allocation, cpu_memory_gib=1)
    assert set(plan['selected_gpu_indices']) == set(free) and plan['cpu_weight_gib'] > 0
    with tempfile.TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        dispatched = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.bfloat16,
            device_map=plan['device_map'], attn_implementation='sdpa').eval()
        main_device = torch.device('cuda', plan['selected_gpu_indices'][0])
        rows = []
        with torch.inference_mode():
            for i in range(10):
                tokens = torch.tensor([[3 + i, 20 + i, 40 + i]])
                expected = model.generate(tokens, max_new_tokens=3, do_sample=False)
                actual = dispatched.generate(tokens.to(main_device), max_new_tokens=3, do_sample=False)
                assert torch.equal(expected, actual.cpu()), (expected, actual)
                rows.append({'prompt': i, 'tokens_equal': True, 'generated_tokens': actual.cpu().tolist()})
        del dispatched
    report = {'status': 'PASS', 'kind': 'random tiny Llama, actual CUDA dispatch/CPU offload; not user model throughput',
              'plan': plan, 'prompts': rows}
    Path('tests/gpu_dispatch_selftest.json').write_text(json.dumps(report, indent=2) + '\n')
    print('PASS: actual two-GPU + CPU offload, ten prompts match CPU greedy tokens')


if __name__ == '__main__':
    main()
