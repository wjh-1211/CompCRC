from __future__ import annotations

import math
import os


ALPHA_ALLOCATOR_VERSION = "shared_alpha_alloc_v1"

_RULE_ALIASES = {
    "uniform": "uniform",
    "uniform_budget": "uniform",
    "uniform-budget": "uniform",
    "cost_only": "cost_only",
    "cost-only": "cost_only",
    "cost only": "cost_only",
    "flow_only": "flow_only",
    "flow-only": "flow_only",
    "flow only": "flow_only",
    "error_only": "error_only",
    "error-only": "error_only",
    "error only": "error_only",
    "cost_flow": "cost_flow",
    "cost-flow": "cost_flow",
    "cost flow": "cost_flow",
    "cost_error": "cost_error",
    "cost-error": "cost_error",
    "cost error": "cost_error",
    "flow_error": "flow_error",
    "flow-error": "flow_error",
    "flow error": "flow_error",
    "cost_flow_error": "cost_flow_error",
    "cost-flow-error": "cost_flow_error",
    "cost flow error": "cost_flow_error",
    "full": "cost_flow_error",
    "full_compcrc": "cost_flow_error",
}

_RULE_FORMULAS = {
    "uniform": "alpha_k = alpha / 3",
    "cost_only": "w_k = u_k",
    "flow_only": "w_k = p_k^(-1/2)",
    "error_only": "w_k = 1 + e_k",
    "cost_flow": "w_k = u_k * p_k^(-1/2)",
    "cost_error": "w_k = u_k * (1 + e_k)",
    "flow_error": "w_k = p_k^(-1/2) * (1 + e_k)",
    "cost_flow_error": "w_k = u_k * p_k^(-1/2) * (1 + e_k)",
}


def normalize_alpha_alloc_rule(raw: str | None) -> str:
    text = str(raw or "cost_flow_error").strip().lower()
    return _RULE_ALIASES.get(text, "cost_flow_error")


def describe_alpha_alloc_rule(rule: str) -> str:
    return _RULE_FORMULAS.get(normalize_alpha_alloc_rule(rule), _RULE_FORMULAS["cost_flow_error"])


def _alpha_floor_from_env() -> float:
    try:
        value = float(os.environ.get("FGPT_ALPHA_MIN_FLOOR", "0").strip() or 0.0)
    except Exception:
        value = 0.0
    return max(0.0, value)


def _active_layer_keys(p_layers: dict | None) -> list[str]:
    keys = list((p_layers or {}).keys())
    return keys or ["L1", "L2", "L3"]


def _build_rule_weights(
    rule: str,
    keys: list[str],
    p_layers: dict | None,
    u_layers: dict,
    err_layers: dict | None,
    *,
    eps: float,
) -> dict[str, float]:
    weights: dict[str, float] = {}
    err_layers = err_layers or {}
    rule = normalize_alpha_alloc_rule(rule)
    for key in keys:
        p = max(float((p_layers or {}).get(key, 0.0)), eps)
        u = float((u_layers or {}).get(key, 1.0))
        e_hat = max(0.0, float(err_layers.get(key, 0.0)))
        if rule == "uniform":
            weight = 1.0
        elif rule == "cost_only":
            weight = u
        elif rule == "flow_only":
            weight = 1.0 / math.sqrt(p)
        elif rule == "error_only":
            weight = 1.0 + e_hat
        elif rule == "cost_flow":
            weight = u * (1.0 / math.sqrt(p))
        elif rule == "cost_error":
            weight = u * (1.0 + e_hat)
        elif rule == "flow_error":
            weight = (1.0 / math.sqrt(p)) * (1.0 + e_hat)
        else:
            weight = u * (1.0 / math.sqrt(p)) * (1.0 + e_hat)
        weights[key] = float(weight)
    return weights


def _prior_alphas(keys: list[str], global_alpha: float, u_layers: dict | None) -> dict[str, float]:
    prior_weights = {key: float((u_layers or {}).get(key, 1.0)) for key in keys}
    prior_denom = sum(prior_weights.values()) or 1.0
    return {key: float(global_alpha) * (prior_weights[key] / prior_denom) for key in keys}


def _mix_alpha_with_prior(
    alphas: dict[str, float],
    keys: list[str],
    global_alpha: float,
    u_layers: dict | None,
    *,
    prior_mix: float,
) -> dict[str, float]:
    mix = max(0.0, min(1.0, float(prior_mix)))
    if mix <= 0:
        return dict(alphas)
    prior_alphas = _prior_alphas(keys, global_alpha, u_layers)
    return {
        key: (1.0 - mix) * float(alphas.get(key, 0.0)) + mix * float(prior_alphas.get(key, 0.0))
        for key in keys
    }


def _contribution_finalize(
    global_alpha: float,
    keys: list[str],
    alphas: dict[str, float],
    *,
    alpha_cap: float | None,
    alpha_floor: float,
) -> dict[str, float]:

    cap = float(alpha_cap) if alpha_cap is not None and float(alpha_cap) > 0 else None
    if cap is not None:
        alphas = {key: min(float(value), cap) for key, value in alphas.items()}
    if alpha_floor > 0:
        floor_eff = min(float(alpha_floor), float(cap)) if cap is not None else float(alpha_floor)
        alphas = {key: max(float(value), floor_eff) for key, value in alphas.items()}

    sum_alpha = sum(float(alphas.get(key, 0.0)) for key in keys)
    if sum_alpha > float(global_alpha) + 1e-12 and sum_alpha > 0:
        if alpha_floor > 0:
            floor_eff = min(float(alpha_floor), float(cap)) if cap is not None else float(alpha_floor)
            free = [key for key in keys if float(alphas[key]) > floor_eff + 1e-12]
            if free:
                free_slack = sum(float(alphas[key]) - floor_eff for key in free)
                over = sum_alpha - float(global_alpha)
                if free_slack > 0 and over > 0:
                    frac = min(1.0, over / free_slack)
                    for key in free:
                        alphas[key] = float(alphas[key]) - frac * (float(alphas[key]) - floor_eff)
        sum_alpha = sum(float(alphas.get(key, 0.0)) for key in keys)
        if sum_alpha > float(global_alpha) + 1e-12 and sum_alpha > 0:
            scale_down = float(global_alpha) / sum_alpha
            alphas = {key: float(value) * scale_down for key, value in alphas.items()}

    sum_alpha = sum(float(alphas.get(key, 0.0)) for key in keys)
    diff = abs(sum_alpha - float(global_alpha))
    if cap is None and alpha_floor <= 0:
        assert diff <= 1e-9, "Contribution alpha allocation must sum to global alpha."
    else:
        assert sum_alpha <= float(global_alpha) + 1e-9, "Contribution alpha allocation exceeds global alpha."
    return alphas


def _conditional_finalize(
    global_alpha: float,
    keys: list[str],
    alphas: dict[str, float],
    p_layers: dict | None,
    *,
    eps: float,
    alpha_cap: float | None,
    alpha_floor: float,
) -> dict[str, float]:
    cap = float(alpha_cap) if alpha_cap is not None else None
    p_for_budget = {key: max(float((p_layers or {}).get(key, 0.0)), eps) for key in keys}

    if cap is None or cap <= 0:
        if alpha_floor > 0:
            alphas = {key: max(float(value), alpha_floor) for key, value in alphas.items()}
            p_norm_total = sum(max(0.0, float((p_layers or {}).get(key, 0.0))) for key in keys)
            p_norm = {
                key: (
                    max(0.0, float((p_layers or {}).get(key, 0.0))) / p_norm_total
                    if p_norm_total > 0
                    else 0.0
                )
                for key in keys
            }
            budget = float(global_alpha)
            weighted_alpha = sum(float(p_norm.get(key, 0.0)) * float(alphas.get(key, 0.0)) for key in keys)
            if weighted_alpha > budget + 1e-12:
                free = [key for key in keys if float(alphas[key]) > alpha_floor + 1e-12]
                if free:
                    w_free = sum(float(p_norm.get(key, 0.0)) * (float(alphas[key]) - alpha_floor) for key in free)
                    if w_free > 0:
                        over = weighted_alpha - budget
                        frac = min(1.0, over / w_free)
                        for key in free:
                            alphas[key] = float(alphas[key]) - frac * (float(alphas[key]) - alpha_floor)
        return alphas

    alphas = {key: min(float(value), cap) for key, value in alphas.items()}
    if alpha_floor > 0:
        floor_eff = min(float(alpha_floor), float(cap))
        alphas = {key: max(float(value), floor_eff) for key, value in alphas.items()}

    weighted_alpha = sum(float(p_for_budget.get(key, 0.0)) * float(alphas.get(key, 0.0)) for key in keys)
    budget = float(global_alpha)
    if weighted_alpha > budget + 1e-12 and weighted_alpha > 0:
        if alpha_floor > 0:
            floor_eff = min(float(alpha_floor), float(cap))
            free = [key for key in keys if float(alphas[key]) > floor_eff + 1e-12]
            if free:
                w_free = sum(float(p_for_budget.get(key, 0.0)) * (float(alphas[key]) - floor_eff) for key in free)
                over = weighted_alpha - budget
                if w_free > 0 and over > 0:
                    frac = min(1.0, over / w_free)
                    for key in free:
                        alphas[key] = float(alphas[key]) - frac * (float(alphas[key]) - floor_eff)
                weighted_alpha2 = sum(float(p_for_budget.get(key, 0.0)) * float(alphas.get(key, 0.0)) for key in keys)
                if weighted_alpha2 > budget + 1e-12:
                    scale_down = budget / weighted_alpha2
                    alphas = {key: float(value) * scale_down for key, value in alphas.items()}
        else:
            scale_down = budget / weighted_alpha
            alphas = {key: float(value) * scale_down for key, value in alphas.items()}
    return alphas


def allocate_layer_alphas(
    global_alpha,
    p_layers,
    u_layers,
    *,
    err_layers=None,
    eps: float = 1e-6,
    alpha_cap: float | None = None,
    prior_mix: float = 0.0,
    risk_object: str = "contribution",
    rule: str = "cost_flow_error",
):
    keys = _active_layer_keys(p_layers)
    rule = normalize_alpha_alloc_rule(rule)
    alpha_floor = _alpha_floor_from_env()

    if rule == "uniform":
        n = max(1, len(keys))
        alphas = {key: float(global_alpha) / n for key in keys}
        if str(risk_object).strip().lower() == "contribution":
            return _contribution_finalize(
                float(global_alpha),
                keys,
                alphas,
                alpha_cap=alpha_cap,
                alpha_floor=alpha_floor,
            )
        return _conditional_finalize(
            float(global_alpha),
            keys,
            alphas,
            p_layers,
            eps=eps,
            alpha_cap=alpha_cap,
            alpha_floor=alpha_floor,
        )

    weights = _build_rule_weights(rule, keys, p_layers, u_layers or {}, err_layers or {}, eps=eps)
    denom = sum(float(weights.get(key, 0.0)) for key in keys)
    if denom <= 0:
        n = max(1, len(keys))
        return {key: float(global_alpha) / n for key in keys}

    if str(risk_object).strip().lower() == "contribution":
        scale = float(global_alpha) / denom
        dyn_alphas = {key: float(weights.get(key, 0.0)) * scale for key in keys}
        old_weighted_sum = sum(
            max(float((p_layers or {}).get(key, 0.0)), eps) * float(weights.get(key, 0.0))
            for key in keys
        )
        old_scale = float(global_alpha) / old_weighted_sum if old_weighted_sum > 0 else 0.0
        old_alphas = {key: float(weights.get(key, 0.0)) * old_scale for key in keys}
        alphas = _mix_alpha_with_prior(
            dyn_alphas,
            keys,
            float(global_alpha),
            u_layers or {},
            prior_mix=prior_mix,
        )
        alphas = _contribution_finalize(
            float(global_alpha),
            keys,
            alphas,
            alpha_cap=alpha_cap,
            alpha_floor=alpha_floor,
        )
        sum_alpha = sum(float(alphas.get(key, 0.0)) for key in keys)
        diff = abs(sum_alpha - float(global_alpha))
        print(
            "  [AlphaAlloc:contribution] "
            f"rule={rule} "
            f"old_weighted=(L1={old_alphas.get('L1', 0.0):.6f}, L2={old_alphas.get('L2', 0.0):.6f}, L3={old_alphas.get('L3', 0.0):.6f}) | "
            f"new_sum=(L1={alphas.get('L1', 0.0):.6f}, L2={alphas.get('L2', 0.0):.6f}, L3={alphas.get('L3', 0.0):.6f}) | "
            f"sum_new={sum_alpha:.12f} alpha={float(global_alpha):.12f} diff={diff:.3e}"
        )
        return alphas

    weighted_weight_sum = sum(
        max(float((p_layers or {}).get(key, 0.0)), eps) * float(weights.get(key, 0.0))
        for key in keys
    )
    if weighted_weight_sum <= 0:
        return {key: min(float(alpha_cap or 1.0), float(global_alpha)) for key in keys}
    scale = float(global_alpha) / weighted_weight_sum
    dyn_alphas = {key: float(weights.get(key, 0.0)) * scale for key in keys}
    alphas = _mix_alpha_with_prior(
        dyn_alphas,
        keys,
        float(global_alpha),
        u_layers or {},
        prior_mix=prior_mix,
    )
    return _conditional_finalize(
        float(global_alpha),
        keys,
        alphas,
        p_layers,
        eps=eps,
        alpha_cap=alpha_cap,
        alpha_floor=alpha_floor,
    )
