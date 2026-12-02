from __future__ import annotations

import os
from typing import Mapping


LAYER_KEYS = ("L1", "L2", "L3")
SCHEDULER_CORRECTED_ENV = "FGPT_SCHEDULER_CORRECTED_ABLATION"
SCHEDULER_CORRECTED_VERSION = "scheduler_corrected_v1"


def scheduler_corrected_enabled(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = str(source.get(SCHEDULER_CORRECTED_ENV, "0")).strip().lower()
    return raw in {"1", "true", "yes"}


def corrected_cache_token(enabled: bool) -> str:
    return SCHEDULER_CORRECTED_VERSION if bool(enabled) else ""


def clamp_layer_probs(
    p_layers: Mapping[str, float] | None,
    *,
    min_p: float = 0.0,
    max_p: float = 1.0,
    force_l1_one: bool = True,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in LAYER_KEYS:
        value = 0.0 if p_layers is None else float(p_layers.get(key, 0.0))
        value = max(float(min_p), min(float(max_p), float(value)))
        out[key] = float(value)
    if force_l1_one:
        out["L1"] = 1.0
    return out


def scheduler_seed_p_layers(
    static_p: Mapping[str, float] | None,
    dynamic_p: Mapping[str, float] | None,
    *,
    prefer_dynamic: bool,
    min_p: float = 0.0,
    max_p: float = 1.0,
) -> dict[str, float]:
    use_dynamic = bool(prefer_dynamic and dynamic_p and sum(float(dynamic_p.get(k, 0.0)) for k in LAYER_KEYS) > 0.0)
    base = dynamic_p if use_dynamic else static_p
    return clamp_layer_probs(base, min_p=min_p, max_p=max_p, force_l1_one=True)


def blend_anchor_layers(
    current_p: Mapping[str, float],
    observed_p: Mapping[str, float],
    *,
    beta: float = 0.5,
    min_p: float = 0.0,
    max_p: float = 1.0,
) -> dict[str, float]:
    beta = max(0.0, min(1.0, float(beta)))
    blended = {
        key: (beta * float(current_p.get(key, 0.0))) + ((1.0 - beta) * float(observed_p.get(key, 0.0)))
        for key in LAYER_KEYS
    }
    return clamp_layer_probs(blended, min_p=min_p, max_p=max_p, force_l1_one=True)


def layer_subset_close(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    keys: tuple[str, ...] = ("L2", "L3"),
    tol: float = 1e-3,
) -> bool:
    return all(abs(float(a.get(key, 0.0)) - float(b.get(key, 0.0))) <= float(tol) for key in keys)


def layer_alignment_penalties(
    candidate_p: Mapping[str, float],
    seed_p: Mapping[str, float],
) -> tuple[float, float]:
    flow_align_penalty = abs(float(candidate_p.get("L2", 0.0)) - float(seed_p.get("L2", 0.0))) + abs(
        float(candidate_p.get("L3", 0.0)) - float(seed_p.get("L3", 0.0))
    )
    l3_overreach_penalty = max(0.0, float(candidate_p.get("L3", 0.0)) - float(seed_p.get("L3", 0.0)))
    return float(flow_align_penalty), float(l3_overreach_penalty)


def within_alignment_window(
    candidate_p: Mapping[str, float],
    seed_p: Mapping[str, float],
    *,
    l2_window: float,
    l3_window: float,
) -> bool:
    return bool(
        abs(float(candidate_p.get("L2", 0.0)) - float(seed_p.get("L2", 0.0))) <= float(l2_window) + 1e-12
        and abs(float(candidate_p.get("L3", 0.0)) - float(seed_p.get("L3", 0.0))) <= float(l3_window) + 1e-12
    )
