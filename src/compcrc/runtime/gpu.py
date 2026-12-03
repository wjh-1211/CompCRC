"""Memory-aware CUDA allocation without model loading or CUDA import side effects."""

GIB = 1024 ** 3


def plan_cuda_allocation(free_memory, weight_bytes, *, per_gpu_limit_gib, reserve_gib):
    """Choose the fewest visible GPUs whose safe budgets cover model weights."""
    if weight_bytes <= 0 or per_gpu_limit_gib <= 0 or reserve_gib < 0:
        raise ValueError("Model size and per-GPU limit must be positive; reserve cannot be negative")
    capacities = []
    for index, (free_bytes, name) in enumerate(free_memory):
        free_gib = free_bytes / GIB
        usable_gib = min(float(per_gpu_limit_gib), free_gib - float(reserve_gib))
        usable_gib = max(0, int(max(0.0, usable_gib) * 100)) / 100
        capacities.append({"index": index, "name": name, "free_gib": free_gib,
                           "usable_gib": usable_gib})
    candidates = sorted((gpu for gpu in capacities if gpu["usable_gib"] > 0),
                        key=lambda gpu: (-gpu["usable_gib"], gpu["index"]))
    selected = []
    capacity_gib = 0.0
    required_gib = weight_bytes / GIB
    for gpu in candidates:
        selected.append(gpu)
        capacity_gib += gpu["usable_gib"]
        if capacity_gib >= required_gib:
            break
    if not selected:
        raise RuntimeError("No visible CUDA GPU has memory above the configured reserve")
    selected_indices = [gpu["index"] for gpu in selected]
    max_memory = {
        gpu["index"]: f"{gpu['usable_gib']:.2f}GiB"
        for gpu in selected
    }
    return {
        "model_weight_gib": required_gib,
        "reserve_per_gpu_gib": float(reserve_gib),
        "per_gpu_limit_gib": float(per_gpu_limit_gib),
        "visible_gpus": [{**gpu, "selected": gpu["index"] in selected_indices}
                          for gpu in capacities],
        "selected_gpu_indices": selected_indices,
        "selected_gpu_capacity_gib": capacity_gib,
        "cpu_offload_expected": capacity_gib < required_gib,
        "max_memory": max_memory,
    }

