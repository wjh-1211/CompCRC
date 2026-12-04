"""Memory-aware CUDA allocation without model loading or CUDA import side effects."""

from itertools import permutations

GIB = 1024 ** 3


def plan_cuda_allocation(free_memory, weight_bytes, *, per_gpu_limit_gib, reserve_gib):
    """Snapshot all safe GPU budgets; layer placement selects the actual cards."""
    if weight_bytes <= 0 or per_gpu_limit_gib <= 0 or reserve_gib < 0:
        raise ValueError("Model size and per-GPU limit must be positive; reserve cannot be negative")
    capacities = []
    for index, (free_bytes, name) in enumerate(free_memory):
        free_gib = free_bytes / GIB
        usable_gib = min(float(per_gpu_limit_gib), free_gib - float(reserve_gib))
        usable_gib = max(0, int(max(0.0, usable_gib) * 100)) / 100
        capacities.append({"index": index, "name": name, "free_gib": free_gib,
                           "usable_gib": usable_gib})
    if not any(gpu["usable_gib"] > 0 for gpu in capacities):
        raise RuntimeError("No visible CUDA GPU has memory above the configured reserve")
    return {
        "model_weight_gib": weight_bytes / GIB,
        "reserve_per_gpu_gib": float(reserve_gib),
        "per_gpu_limit_gib": float(per_gpu_limit_gib),
        "visible_gpus": capacities,
    }


def plan_model_devices(model, allocation, *, cpu_memory_gib):
    """Plan on a meta model, preserving Accelerate's layer/swap safety rules.

    Virtual GPU indices let Accelerate consider capacity order instead of sorting
    physical CUDA indices. No CUDA tensors or model weights are allocated here.
    """
    import torch
    from accelerate import infer_auto_device_map
    from accelerate.utils.modeling import compute_module_sizes

    sizes = compute_module_sizes(model, dtype=torch.bfloat16)
    budgets = {gpu["index"]: int(gpu["usable_gib"] * GIB)
               for gpu in allocation["visible_gpus"] if gpu["usable_gib"] > 0}
    cpu_budget = int(cpu_memory_gib * GIB)
    if cpu_budget <= 0:
        raise ValueError("CPU memory budget must be positive")
    # Count tied tensors once, just as Accelerate does, including buffers.
    tensors = list(model.named_parameters()) + list(model.named_buffers())

    def usage(device_map):
        totals = {}
        seen = set()
        for name, tensor in tensors:
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            prefix = name
            while prefix not in device_map:
                prefix = prefix.rpartition(".")[0]
                if not prefix and "" not in device_map:
                    raise ValueError(f"Unmapped tensor: {name}")
            device = device_map[prefix]
            totals[device] = totals.get(device, 0) + sizes[name]
        return totals

    # Prefer one fully resident card when possible: no swap reserve is needed.
    for gpu in sorted(budgets, key=lambda i: (-budgets[i], i)):
        if sizes[""] <= budgets[gpu]:
            return {"device_map": {"": gpu}, "weight_bytes_by_device": {gpu: sizes[""]},
                    "cpu_weight_gib": 0.0, "selected_gpu_indices": [gpu]}

    best = None
    indices = sorted(budgets, key=lambda i: (-budgets[i], i))
    # Exhaustive order search is bounded by the visible cards (four on this
    # server). Each pass is metadata-only, not a model load or inference.
    for count in range(1, len(indices) + 1):
        for order in permutations(indices, count):
            virtual = infer_auto_device_map(
                model, max_memory={**{i: budgets[gpu] for i, gpu in enumerate(order)},
                                   "cpu": cpu_budget},
                no_split_module_classes=list(model._no_split_modules or []),
                dtype=torch.bfloat16, fallback_allocation=True,
            )
            if "disk" in virtual.values():
                continue
            active = list(dict.fromkeys(d for d in virtual.values() if isinstance(d, int)))
            # CPU hooks execute on the first resident GPU. Its swap space must
            # be the space Accelerate reserved on virtual device zero.
            if not active or ("cpu" in virtual.values() and active[0] != 0):
                continue
            device_map = {name: order[d] if isinstance(d, int) else d
                          for name, d in virtual.items()}
            totals = usage(device_map)
            if totals.get("cpu", 0) > cpu_budget or any(
                    totals.get(gpu, 0) > budget for gpu, budget in budgets.items()):
                continue
            devices = list(device_map.values())
            transitions = sum(a != b for a, b in zip(devices, devices[1:]))
            score = (totals.get("cpu", 0), len(active), transitions)
            if best is None or score < best[0]:
                best = (score, {"device_map": device_map, "weight_bytes_by_device": totals,
                                "cpu_weight_gib": totals.get("cpu", 0) / GIB,
                                "selected_gpu_indices": [order[i] for i in active]})
    if best is None:
        raise RuntimeError("Model cannot fit safe GPU/CPU budgets without disk offload")
    return best[1]


def plan_local_model(path, allocation, *, cpu_memory_gib):
    """Read architecture only; actual checkpoint loading happens exactly once."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    model.tie_weights()
    return plan_model_devices(model, allocation, cpu_memory_gib=cpu_memory_gib)

