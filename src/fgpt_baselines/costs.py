from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class CostInfo:
    ratios: dict[str, float]
    fallback_ratio: float
    effective_prices_per_1m: dict[str, float]
    output_weight: float
    source: str


def _effective_price_per_1m(input_price: float, output_price: float, *, output_weight: float) -> float:
    return float(input_price) + float(output_weight) * float(output_price)


def _price_table(model_names: dict[str, str] | None = None) -> dict[str, dict[str, float | str]]:
    model_names = model_names or {}
    return {
        "L1": {
            "model": model_names.get("L1", "Llama-3.2-3B-Instruct"),
            "input": float(os.environ.get("FGPT_PRICE_L1_INPUT", "0.06")),
            "output": float(os.environ.get("FGPT_PRICE_L1_OUTPUT", "0.12")),
        },
        "L2": {
            "model": model_names.get("L2", "GLM-4-9B-0414"),
            "input": float(os.environ.get("FGPT_PRICE_L2_INPUT", "0.10")),
            "output": float(os.environ.get("FGPT_PRICE_L2_OUTPUT", "0.20")),
        },
        "L3": {
            "model": model_names.get("L3", "Qwen3-14B"),
            "input": float(os.environ.get("FGPT_PRICE_L3_INPUT", "0.50")),
            "output": float(os.environ.get("FGPT_PRICE_L3_OUTPUT", "0.50")),
        },
        "FALLBACK": {
            "model": os.environ.get("FGPT_FALLBACK_MODEL_NAME", "QwQ-32B-AWQ"),
            "input": float(os.environ.get("FGPT_PRICE_FALLBACK_INPUT", "0.90")),
            "output": float(os.environ.get("FGPT_PRICE_FALLBACK_OUTPUT", "0.90")),
        },
    }


def build_cost_info(model_names: dict[str, str] | None = None) -> CostInfo:
    output_weight = float(os.environ.get("FGPT_COST_OUTPUT_WEIGHT", "3.0"))
    table = _price_table(model_names)
    effective = {
        key: _effective_price_per_1m(
            float(value["input"]),
            float(value["output"]),
            output_weight=output_weight,
        )
        for key, value in table.items()
    }
    base = max(effective["L1"], 1e-12)
    ratios = {
        "L1": effective["L1"] / base,
        "L2": effective["L2"] / base,
        "L3": effective["L3"] / base,
    }
    return CostInfo(
        ratios=ratios,
        fallback_ratio=effective["FALLBACK"] / base,
        effective_prices_per_1m=effective,
        output_weight=output_weight,
        source="fgpt_api_price_units",
    )


def cost_for_layer(layer: str, *, model_names: dict[str, str] | None = None) -> tuple[float, CostInfo]:
    info = build_cost_info(model_names)
    return float(info.ratios.get(str(layer).strip().upper(), 0.0)), info

