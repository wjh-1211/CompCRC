"""Compare real registered architectures on fixed GPU snapshots, without loading weights."""
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights, infer_auto_device_map
from accelerate.utils.modeling import compute_module_sizes, get_balanced_memory
from transformers import AutoConfig, AutoModelForCausalLM

from compcrc.runtime.gpu import GIB, plan_cuda_allocation, plan_model_devices


SNAPSHOTS = {
    'mmlu_restart': [1.585, 3.103, 13.297, 3.056],
    'fragmented': [13, 7, 18, 3],
    'idle': [80, 80, 80, 80],
}
MODELS = {
    'L1': '/mnt/Data/multi-agent/Llama-3.2-3B-Instruct',
    'L2': '/mnt/Data/multi-agent/GLM-4-9B-0414',
    'L3': '/mnt/Data/multi-agent/Qwen/Qwen3-14B',
}


def main():
    report = {'kind': 'real architecture meta-only; no throughput measurement', 'cases': []}
    for layer, path in MODELS.items():
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(
                AutoConfig.from_pretrained(path, local_files_only=True), dtype=torch.bfloat16)
        model.tie_weights()
        sizes = compute_module_sizes(model, dtype=torch.bfloat16)
        for snapshot, free in SNAPSHOTS.items():
            allocation = plan_cuda_allocation(
                [(int(x * GIB), 'A100') for x in free], sizes[''],
                per_gpu_limit_gib=18, reserve_gib=2)
            # Reproduce the replaced file-size/prefix selection and auto policy.
            selected = {}
            capacity = 0
            for gpu in sorted(allocation['visible_gpus'], key=lambda g: (-g['usable_gib'], g['index'])):
                if gpu['usable_gib'] <= 0:
                    continue
                selected[gpu['index']] = int(gpu['usable_gib'] * GIB)
                capacity += selected[gpu['index']]
                if capacity >= sizes['']:
                    break
            memory = {**selected, 'cpu': '128GiB'}
            no_split = list(model._no_split_modules or [])
            old = infer_auto_device_map(
                model, max_memory=get_balanced_memory(model, max_memory=memory,
                    no_split_module_classes=no_split, dtype=torch.bfloat16),
                no_split_module_classes=no_split, dtype=torch.bfloat16)
            old_cpu = sum(sizes[name] for name, device in old.items() if device == 'cpu')
            new = plan_model_devices(model, allocation, cpu_memory_gib=128)
            assert new['weight_bytes_by_device'].get('cpu', 0) <= old_cpu
            assert 'disk' not in new['device_map'].values()
            for name in new['device_map']:
                if name.startswith('model.layers.'):
                    assert len(name.split('.')) == 3, name
            report['cases'].append({
                'layer': layer, 'snapshot': snapshot, 'old_cpu_gib': old_cpu / GIB,
                'new_cpu_gib': new['cpu_weight_gib'], 'new': new,
            })
        del model
    report['status'] = 'PASS'
    output = Path('tests/gpu_allocation_selftest.json')
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'cases': len(report['cases']),
                      'report': str(output)}))


if __name__ == '__main__':
    main()
