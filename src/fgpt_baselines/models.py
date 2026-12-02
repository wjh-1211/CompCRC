from __future__ import annotations

import os
from typing import Any

from .types import Example, ModelOutput


DEFAULT_MODELS = {
    "default": {
        "L1": "Llama-3.2-3B-Instruct",
        "L2": "GLM-4-9B-0414",
        "L3": "Qwen3-14B",
    },
    "coqa": {
        "L1": "Llama-3.2-3B-Instruct",
        "L2": "GLM-4-9B-0414",
        "L3": "Qwen2.5-14B-Instruct",
    },
}


def resolve_model_name(dataset: str, label: str, overrides: dict[str, str] | None = None) -> str:
    overrides = overrides or {}
    label = label.strip()
    dataset_key = dataset.strip().lower()
    for key in (f"{dataset_key}.{label}", label):
        if key in overrides:
            return overrides[key]
    defaults = DEFAULT_MODELS.get(dataset_key, DEFAULT_MODELS["default"])
    return defaults.get(label, label)


def _ensure_env(adapter: Any) -> None:
    os.environ["FRUGALGPT_LOCAL_CHAT_MODEL"] = "1"
    os.environ["FRUGALGPT_OFFLINE"] = "0"
    os.environ.setdefault("OPENAI_API_KEY", "DUMMY_OPENAI_KEY")
    os.environ["FGPT_USE_CHAT_TEMPLATE"] = "1"
    if getattr(adapter, "provider_kind", "") == "gsm8k":
        os.environ.setdefault("FGPT_GSM8K_CONF_MODE", "verifier_ab")


def create_provider(adapter: Any, model_name: str):
    _ensure_env(adapter)
    if getattr(adapter, "provider_kind", "") == "gsm8k":
        from service.modelservice_gsm8k import OpenAIChatModelProvider
    else:
        from service.modelservice import OpenAIChatModelProvider

    return OpenAIChatModelProvider(model=model_name)


def create_genparams(adapter: Any):
    if getattr(adapter, "provider_kind", "") == "gsm8k":
        from service.modelservice_gsm8k import GenerationParameter
    else:
        from service.modelservice import GenerationParameter

    return GenerationParameter(
        max_tokens=int(getattr(adapter, "max_tokens", 120)),
        temperature=float(getattr(adapter, "temperature", 0.1)),
        stop=list(getattr(adapter, "stop", ["\n\n\n\n"])),
    )


def run_model(adapter: Any, provider: Any, example: Example) -> ModelOutput:
    genparams = create_genparams(adapter)
    prompt = f"Context: {example.context}\n{example.q}" if example.context else example.q
    y_true = example.y_true
    choices = y_true.get("choices") if isinstance(y_true, dict) else None
    if choices and hasattr(provider, "get_choice_completion"):
        result = provider.get_choice_completion(prompt, choices, genparams=genparams)
    else:
        result = provider.getcompletion(context=prompt, genparams=genparams)
    answer = (result.get("completion") or "").strip()
    meta_keys = [
        "choice_probs",
        "cost",
        "latency",
        "confidence_mode",
        "confidence_all_tokens",
        "confidence_final_answer_geom",
        "confidence_final_answer_min",
        "confidence_answer_token_count",
        "confidence_parse_failed",
    ]
    meta = {k: result.get(k) for k in meta_keys if k in result}
    return ModelOutput(answer=answer, confidence=float(result.get("confidence") or 0.0), meta=meta)
