from __future__ import annotations

import statistics
from typing import Callable

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from .cache import JsonOutputCache
from .costs import cost_for_layer
from .models import create_provider, resolve_model_name, run_model
from .types import DatasetBundle, ModelOutput, RunConfig
from . import io
from .global_crc import run_global_crc


ProviderFactory = Callable[[object, str], object]
ModelRunner = Callable[[object, object, object], ModelOutput]


def _summarize(rows: list[dict], *, dataset: str, split_id: str, layer: str, model_name: str, baseline: str) -> dict:
    n = len(rows)
    correct = sum(1 for r in rows if bool(r.get("correct")))
    wrong = n - correct
    confs = [float(r.get("confidence") or 0.0) for r in rows]
    costs = [float(r.get("cost_units") or 0.0) for r in rows]
    f1s = [float((r.get("metrics") or {}).get("f1")) for r in rows if "f1" in (r.get("metrics") or {})]
    ems = [float((r.get("metrics") or {}).get("em")) for r in rows if "em" in (r.get("metrics") or {})]
    total_cost = float(sum(costs))
    summary = {
        "baseline": baseline,
        "dataset": dataset,
        "split_id": split_id,
        "layer": layer,
        "model": model_name,
        "n": n,
        "correct": correct,
        "wrong": wrong,
        "accuracy": (correct / n) if n else 0.0,
        "error_rate": (wrong / n) if n else 0.0,
        "overall_risk": (wrong / n) if n else 0.0,
        "coverage": 1.0 if n else 0.0,
        "abstain_rate": 0.0,
        "avg_cost": (total_cost / n) if n else 0.0,
        "cost_units": total_cost,
        "cost_source": "fgpt_api_price_units",
        "mean_confidence": statistics.fmean(confs) if confs else 0.0,
        "cache_hits": sum(1 for r in rows if bool(r.get("cache_hit"))),
    }
    if f1s:
        summary["mean_f1"] = statistics.fmean(f1s)
    if ems:
        summary["mean_em"] = statistics.fmean(ems)
    return summary


def run_single_model(
    config: RunConfig,
    bundle: DatasetBundle,
    *,
    cache: JsonOutputCache,
    provider_factory: ProviderFactory = create_provider,
    model_runner: ModelRunner = run_model,
) -> list[dict]:
    adapter = bundle.adapter
    summaries: list[dict] = []
    for layer in config.models:
        model_name = resolve_model_name(bundle.name, layer, config.model_overrides)
        layer_cost, cost_info = cost_for_layer(layer, model_names={layer: model_name})
        provider = provider_factory(adapter, model_name)
        namespace = cache.namespace(bundle.name, model_name)
        rows: list[dict] = []
        examples = bundle.examples
        if tqdm is not None:
            examples = tqdm(
                examples,
                total=len(examples),
                desc=f"[SingleModel][{bundle.name}][{layer}]",
            )
        for idx, ex in enumerate(examples):
            key = cache.make_key(adapter.cache_identity(), model_name, ex)
            output = cache.get(namespace, key)
            cache_hit = output is not None
            if output is None:
                output = model_runner(adapter, provider, ex)
                cache.set(namespace, key, output)
            score = adapter.score(output.answer, ex.y_true)
            rows.append({
                "dataset": bundle.name,
                "split": bundle.split,
                "split_id": bundle.split_id,
                "example_id": ex.id,
                "example_index": idx,
                "layer": layer,
                "model": model_name,
                "answer": output.answer,
                "confidence": output.confidence,
                "pred": score.pred,
                "gold": score.gold,
                "correct": bool(score.correct),
                "err": int(score.err),
                "cost_units": layer_cost,
                "cost_source": cost_info.source,
                "metrics": score.metrics,
                "model_meta": output.meta,
                "cache_hit": cache_hit,
            })
        summary = _summarize(rows, dataset=bundle.name, split_id=bundle.split_id, layer=layer, model_name=model_name, baseline=config.baseline)
        io.write_predictions(config, bundle.name, config.baseline, layer, rows)
        io.write_summary(config, bundle.name, config.baseline, layer, summary)
        print(
            "[Summary] "
            f"dataset={bundle.name} split_id={bundle.split_id} layer={layer} "
            f"model={model_name} accuracy={summary['accuracy']:.4f} "
            f"overall_risk={summary['overall_risk']:.4f} "
            f"avg_cost={summary['avg_cost']:.4f} "
            f"cost_units={summary['cost_units']:.2f} "
            f"cache_hits={summary['cache_hits']}"
        )
        summaries.append(summary)
    return summaries


BASELINE_REGISTRY = {
    "single_model": run_single_model,
    "global_crc": run_global_crc,
}


def get_baseline_runner(name: str):
    key = name.strip().lower()
    if key not in BASELINE_REGISTRY:
        raise ValueError(f"unknown baseline: {name}")
    return BASELINE_REGISTRY[key]
