from __future__ import annotations

import os
import statistics
from typing import Any, Callable

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from . import io
from .adapters import example_hash, load_dataset
from .cache import JsonOutputCache, MainExperimentOutputCache
from .costs import cost_for_layer
from .models import create_provider, resolve_model_name, run_model
from .types import DatasetBundle, Example, ModelOutput, RunConfig


ProviderFactory = Callable[[object, str], object]
ModelRunner = Callable[[object, object, Example], ModelOutput]


GLOBAL_CRC_SCHEMA_VERSION = "global_crc_v2"
GLOBAL_LAYERS = ("L1", "L2", "L3")
# HellaSwag's balanced operating point.  This is deliberately scoped to that
# dataset; all other datasets retain the caller's configured cap semantics.
HELLASWAG_BALANCED_GLOBAL_CRC_MAX_AVG_COST = 2.40


def _iter_progress(iterable, *, total: int | None = None, desc: str = ""):
    if tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, leave=False)


def _calibration_split_name(dataset: str) -> str:
    key = dataset.strip().lower()
    if key == "cmmlu":
        return os.environ.get("FGPT_CMMLU_CALIB_SPLIT", "test").strip() or "test"
    # HellaSwag's official test split is unlabeled.  Its labeled train split
    # is reserved for D_global, while the shared adapter evaluates on val.
    if key == "hellaswag":
        return "train"
    return "train"


def load_d_global(config: RunConfig, dataset: str) -> DatasetBundle:
    """Build D_global outside the existing FGPT_CAL_LIMIT calibration pool."""
    calib_split = _calibration_split_name(dataset)
    needed = int(config.calib_limit) + int(config.global_crc_size)
    full_bundle = load_dataset(
        dataset,
        repo_root=config.repo_root,
        split=calib_split,
        limit=needed,
        split_mode="ordered",
        seed=config.test_seed,
        exclude_head=0,
    )
    examples = list(full_bundle.examples)
    excluded = {example_hash(ex) for ex in examples[: max(0, int(config.calib_limit))]}
    selected = [ex for ex in examples if example_hash(ex) not in excluded]
    selected = selected[: max(0, int(config.global_crc_size))]
    if len(selected) < int(config.global_crc_size):
        raise ValueError(
            "D_global has insufficient non-overlapping calibration examples: "
            f"dataset={dataset} split={calib_split} requested={config.global_crc_size} "
            f"available={len(selected)} excluded_calib_limit={config.calib_limit}. "
            "Lower --calib-limit or --global-crc-size."
        )
    split_id = f"{calib_split}_global_crc_exclude{int(config.calib_limit)}_n{len(selected)}"
    return DatasetBundle(full_bundle.name, calib_split, split_id, selected, full_bundle.adapter)


def _model_maps(config: RunConfig, dataset: str) -> tuple[dict[str, str], dict[str, float], str]:
    layers = tuple(str(x).strip().upper() for x in config.models)
    if layers != GLOBAL_LAYERS:
        raise ValueError("global_crc requires --models L1,L2,L3 in that order")
    model_names = {
        layer: resolve_model_name(dataset, layer, config.model_overrides)
        for layer in GLOBAL_LAYERS
    }
    costs: dict[str, float] = {}
    cost_source = ""
    for layer in GLOBAL_LAYERS:
        cost, cost_info = cost_for_layer(layer, model_names=model_names)
        costs[layer] = float(cost)
        cost_source = cost_info.source
    return model_names, costs, cost_source


def _run_layer(
    *,
    config: RunConfig,
    bundle: DatasetBundle,
    cache: JsonOutputCache,
    main_cache: MainExperimentOutputCache,
    provider: object,
    model_runner: ModelRunner,
    layer: str,
    model_name: str,
    ex: Example,
    example_index: int,
) -> dict[str, Any]:
    adapter = bundle.adapter
    namespace = cache.namespace(bundle.name, model_name)
    key = cache.make_key(adapter.cache_identity(), model_name, ex)
    output = main_cache.get(bundle.name, layer, model_name, ex)
    cache_source = "main_experiment_full" if output is not None else ""
    if output is None:
        output = cache.get(namespace, key)
        if output is not None:
            cache_source = "global_crc"
    cache_hit = output is not None
    if output is None:
        output = model_runner(adapter, provider, ex)
        cache.set(namespace, key, output)
        cache_source = "model"
    score = adapter.score(output.answer, ex.y_true)
    return {
        "dataset": bundle.name,
        "split": bundle.split,
        "split_id": bundle.split_id,
        "example_id": ex.id,
        "example_hash": example_hash(ex),
        "example_index": int(example_index),
        "layer": layer,
        "model": model_name,
        "answer": output.answer,
        "confidence": float(output.confidence),
        "pred": score.pred,
        "gold": score.gold,
        "correct": bool(score.correct),
        "err": int(score.err),
        "metrics": score.metrics,
        "model_meta": output.meta,
        "cache_hit": bool(cache_hit),
        "cache_source": cache_source,
    }


def collect_global_calibration_rows(
    config: RunConfig,
    bundle: DatasetBundle,
    *,
    cache: JsonOutputCache,
    main_cache: MainExperimentOutputCache,
    provider_factory: ProviderFactory = create_provider,
    model_runner: ModelRunner = run_model,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    model_names, _costs, _cost_source = _model_maps(config, bundle.name)
    providers = {
        layer: provider_factory(bundle.adapter, model_names[layer])
        for layer in GLOBAL_LAYERS
    }
    rows: list[dict[str, Any]] = []
    total = len(bundle.examples)
    for idx, ex in enumerate(_iter_progress(bundle.examples, total=total, desc=f"[GlobalCRC][{bundle.name}] D_global")):
        layers = {
            layer: _run_layer(
                config=config,
                bundle=bundle,
                cache=cache,
                main_cache=main_cache,
                provider=providers[layer],
                model_runner=model_runner,
                layer=layer,
                model_name=model_names[layer],
                ex=ex,
                example_index=idx,
            )
            for layer in GLOBAL_LAYERS
        }
        rows.append({
            "dataset": bundle.name,
            "split": bundle.split,
            "split_id": bundle.split_id,
            "example_id": ex.id,
            "example_hash": example_hash(ex),
            "example_index": int(idx),
            "layers": layers,
        })
    return rows, model_names


def _final_layer_for_threshold(layers: dict[str, dict[str, Any]], threshold: float) -> str:
    if float(layers["L1"].get("confidence", 0.0)) >= float(threshold):
        return "L1"
    if float(layers["L2"].get("confidence", 0.0)) >= float(threshold):
        return "L2"
    return "L3"


def global_crc_candidates(calibration_rows: list[dict[str, Any]]) -> list[float]:
    values = [0.0]
    for row in calibration_rows:
        layers = row.get("layers") or {}
        for layer in GLOBAL_LAYERS:
            values.append(float((layers.get(layer) or {}).get("confidence", 0.0)))
    max_conf = max(values) if values else 0.0
    values.append(float(max_conf) + 1e-12)
    return sorted(set(float(x) for x in values))


def evaluate_global_threshold(
    calibration_rows: list[dict[str, Any]],
    threshold: float,
    layer_costs: dict[str, float] | None = None,
) -> dict[str, Any]:
    layer_costs = layer_costs or {"L1": 1.0, "L2": 1.0, "L3": 1.0}
    n = len(calibration_rows)
    errors = 0
    l1_accept = 0
    l2_accept = 0
    l3_forced = 0
    total_cost = 0.0
    for row in calibration_rows:
        layers = row.get("layers") or {}
        total_cost += float(layer_costs.get("L1", 0.0))
        final_layer = _final_layer_for_threshold(layers, threshold)
        if final_layer == "L1":
            l1_accept += 1
        elif final_layer == "L2":
            l2_accept += 1
            total_cost += float(layer_costs.get("L2", 0.0))
        else:
            l3_forced += 1
            total_cost += float(layer_costs.get("L2", 0.0))
            total_cost += float(layer_costs.get("L3", 0.0))
        errors += int((layers.get(final_layer) or {}).get("err", 1))
    empirical_risk = (float(errors) / float(n)) if n else 1.0
    z_crc = empirical_risk + (1.0 / float(n + 1))
    avg_cost = (float(total_cost) / float(n)) if n else 0.0
    return {
        "threshold": float(threshold),
        "n": int(n),
        "errors": int(errors),
        "correct": int(max(0, n - errors)),
        "system_accuracy": (float(n - errors) / float(n)) if n else 0.0,
        "empirical_risk": float(empirical_risk),
        "z_crc_global": float(z_crc),
        "calib_avg_cost": float(avg_cost),
        "l1_accept": int(l1_accept),
        "l2_accept": int(l2_accept),
        "l3_forced": int(l3_forced),
    }


def _cost_accuracy_key(row: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(row.get("calib_avg_cost", 0.0)),
        -float(row.get("system_accuracy", 0.0)),
        float(row.get("threshold", 0.0)),
    )


def _accuracy_cost_key(row: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(row.get("system_accuracy", 0.0)),
        -float(row.get("calib_avg_cost", 0.0)),
        -float(row.get("threshold", 0.0)),
    )


def select_global_threshold(
    calibration_rows: list[dict[str, Any]],
    alpha: float,
    *,
    layer_costs: dict[str, float] | None = None,
    max_avg_cost: float | None = None,
    min_calib_accuracy: float | None = None,
    max_calib_accuracy: float | None = None,
    selection_strategy: str = "cost_capped_accuracy",
    accuracy_tolerance: float = 0.03,
) -> dict[str, Any]:
    if selection_strategy not in {"min_cost", "cost_capped_accuracy", "accuracy_retention_min_cost"}:
        raise ValueError(f"Unsupported Global-CRC selection strategy: {selection_strategy!r}")
    if float(accuracy_tolerance) < 0.0:
        raise ValueError("accuracy_tolerance cannot be negative")
    candidates = global_crc_candidates(calibration_rows)
    evaluated = [
        evaluate_global_threshold(calibration_rows, threshold, layer_costs=layer_costs)
        for threshold in _iter_progress(
            candidates,
            total=len(candidates),
            desc=f"[GlobalCRC] thresholds alpha={float(alpha):.3f}",
        )
    ]
    feasible = [
        row for row in evaluated
        if float(row["z_crc_global"]) <= float(alpha) + 1e-12
    ]
    accuracy_floor = None if min_calib_accuracy is None or float(min_calib_accuracy) <= 0.0 else float(min_calib_accuracy)
    accuracy_ceiling = None if max_calib_accuracy is None or float(max_calib_accuracy) <= 0.0 else float(max_calib_accuracy)
    if accuracy_floor is not None and accuracy_ceiling is not None and accuracy_floor > accuracy_ceiling:
        raise ValueError("min_calib_accuracy cannot exceed max_calib_accuracy")
    accuracy_feasible = feasible
    if accuracy_floor is not None or accuracy_ceiling is not None:
        accuracy_feasible = [
            row for row in feasible
            if (
                (accuracy_floor is None or float(row.get("system_accuracy", 0.0)) >= accuracy_floor - 1e-12)
                and (accuracy_ceiling is None or float(row.get("system_accuracy", 0.0)) <= accuracy_ceiling + 1e-12)
            )
        ]

    cost_feasible = list(accuracy_feasible)
    has_cost_cap = max_avg_cost is not None
    if max_avg_cost is not None:
        cost_feasible = [
            row for row in accuracy_feasible
            if float(row.get("calib_avg_cost", 0.0)) <= float(max_avg_cost) + 1e-12
        ]
    accuracy_constraint = accuracy_floor is not None or accuracy_ceiling is not None
    if accuracy_floor is not None and accuracy_ceiling is not None:
        accuracy_label = "accuracy_band"
    elif accuracy_floor is not None:
        accuracy_label = "accuracy_floor"
    else:
        accuracy_label = "accuracy_ceiling"
    if accuracy_constraint and cost_feasible:
        selected = min(
            cost_feasible,
            key=lambda row: (
                float(row.get("calib_avg_cost", 0.0)),
                -float(row.get("system_accuracy", 0.0)),
                -float(row.get("threshold", 0.0)),
            ),
        )
        selected = dict(selected)
        selected["global_cert_ok"] = True
        selected["selection_reason"] = (
            f"cert_min_cost_{accuracy_label}"
            if has_cost_cap
            else f"cert_min_cost_{accuracy_label}_no_cost_cap"
        )
    elif accuracy_constraint and accuracy_feasible:
        selected = min(
            accuracy_feasible,
            key=lambda row: (
                float(row.get("calib_avg_cost", 0.0)),
                -float(row.get("system_accuracy", 0.0)),
                -float(row.get("threshold", 0.0)),
            ),
        )
        selected = dict(selected)
        selected["global_cert_ok"] = True
        selected["selection_reason"] = f"cert_min_cost_{accuracy_label}_no_cost_cap"
    elif cost_feasible:
        if selection_strategy == "cost_capped_accuracy":
            selected = max(cost_feasible, key=_accuracy_cost_key)
            selection_reason = "cert_accuracy_cost_cap" if has_cost_cap else "cert_accuracy"
        elif selection_strategy == "accuracy_retention_min_cost":
            best_accuracy = max(float(row.get("system_accuracy", 0.0)) for row in cost_feasible)
            retained = [
                row for row in cost_feasible
                if float(row.get("system_accuracy", 0.0)) >= best_accuracy - float(accuracy_tolerance) - 1e-12
            ]
            selected = min(retained, key=_cost_accuracy_key)
            selection_reason = "cert_accuracy_retention_min_cost"
        else:
            selected = min(cost_feasible, key=_cost_accuracy_key)
            selection_reason = "cert_min_cost"
        selected = dict(selected)
        selected["global_cert_ok"] = True
        selected["selection_reason"] = selection_reason
    elif accuracy_constraint and feasible:
        selected = min(
            feasible,
            key=lambda row: (
                max(0.0, (accuracy_floor or 0.0) - float(row.get("system_accuracy", 0.0)))
                + max(0.0, float(row.get("system_accuracy", 0.0)) - (accuracy_ceiling or float("inf"))),
                float(row.get("calib_avg_cost", 0.0)),
                -float(row.get("threshold", 0.0)),
            ),
        )
        selected = dict(selected)
        selected["global_cert_ok"] = True
        selected["selection_reason"] = f"cert_{accuracy_label}_unavailable"
    elif feasible:
        selected = min(feasible, key=_cost_accuracy_key)
        selected = dict(selected)
        selected["global_cert_ok"] = True
        selected["selection_reason"] = "cert_min_cost_no_cost_fit"
    else:
        selected = min(
            evaluated,
            key=lambda row: (
                float(row["z_crc_global"]),
                -float(row.get("system_accuracy", 0.0)),
                float(row.get("calib_avg_cost", 0.0)),
                float(row["threshold"]),
            ),
        )
        selected = dict(selected)
        selected["global_cert_ok"] = False
        selected["selection_reason"] = "no_cert_min_z"
    selected["alpha"] = float(alpha)
    selected["candidate_count"] = int(len(evaluated))
    selected["global_crc_max_avg_cost"] = None if max_avg_cost is None else float(max_avg_cost)
    selected["global_crc_min_calib_accuracy"] = accuracy_floor
    selected["global_crc_max_calib_accuracy"] = accuracy_ceiling
    selected["global_crc_selection"] = selection_strategy
    selected["global_crc_accuracy_tolerance"] = float(accuracy_tolerance)
    selected["calib_accuracy_band_ok"] = (
        (accuracy_floor is None or float(selected.get("system_accuracy", 0.0)) >= accuracy_floor - 1e-12)
        and (accuracy_ceiling is None or float(selected.get("system_accuracy", 0.0)) <= accuracy_ceiling + 1e-12)
    )
    return selected


def _summarize_global_predictions(
    rows: list[dict[str, Any]],
    *,
    dataset: str,
    split_id: str,
    model_names: dict[str, str],
    threshold_info: dict[str, Any],
    cost_source: str,
) -> dict[str, Any]:
    n = len(rows)
    correct = sum(1 for row in rows if bool(row.get("correct")))
    wrong = n - correct
    total_cost = float(sum(float(row.get("cost_units", 0.0)) for row in rows))
    final_confs = [float(row.get("confidence", 0.0)) for row in rows]
    f1s = [float((row.get("metrics") or {}).get("f1")) for row in rows if "f1" in (row.get("metrics") or {})]
    ems = [float((row.get("metrics") or {}).get("em")) for row in rows if "em" in (row.get("metrics") or {})]
    summary = {
        "baseline": "Global-CRC",
        "dataset": dataset,
        "split_id": split_id,
        "alpha": float(threshold_info["alpha"]),
        "t_global": float(threshold_info["threshold"]),
        "z_crc_global": float(threshold_info["z_crc_global"]),
        "global_cert_ok": bool(threshold_info["global_cert_ok"]),
        "selection_reason": str(threshold_info["selection_reason"]),
        "candidate_count": int(threshold_info["candidate_count"]),
        "calib_accuracy": float(threshold_info.get("system_accuracy", 0.0)),
        "calib_empirical_risk": float(threshold_info.get("empirical_risk", 0.0)),
        "calib_avg_cost": float(threshold_info.get("calib_avg_cost", 0.0)),
        "global_crc_max_avg_cost": threshold_info.get("global_crc_max_avg_cost"),
        "global_crc_min_calib_accuracy": threshold_info.get("global_crc_min_calib_accuracy"),
        "global_crc_max_calib_accuracy": threshold_info.get("global_crc_max_calib_accuracy"),
        "global_crc_selection": threshold_info.get("global_crc_selection"),
        "global_crc_accuracy_tolerance": threshold_info.get("global_crc_accuracy_tolerance"),
        "calib_accuracy_band_ok": bool(threshold_info.get("calib_accuracy_band_ok", True)),
        "layer_cert_ok": "N/A",
        "sum_z_crc": "N/A",
        "n": int(n),
        "correct": int(correct),
        "wrong": int(wrong),
        "accuracy": (float(correct) / float(n)) if n else 0.0,
        "error_rate": (float(wrong) / float(n)) if n else 0.0,
        "overall_risk": (float(wrong) / float(n)) if n else 0.0,
        "coverage": 1.0 if n else 0.0,
        "abstain_rate": 0.0,
        "avg_cost": (total_cost / float(n)) if n else 0.0,
        "cost_units": total_cost,
        "cost_source": cost_source,
        "mean_confidence": statistics.fmean(final_confs) if final_confs else 0.0,
        "l1_accept": sum(1 for row in rows if row.get("final_layer") == "L1"),
        "l2_accept": sum(1 for row in rows if row.get("final_layer") == "L2"),
        "l3_forced": sum(1 for row in rows if row.get("final_layer") == "L3"),
        "model_l1": model_names["L1"],
        "model_l2": model_names["L2"],
        "model_l3": model_names["L3"],
        "schema_version": GLOBAL_CRC_SCHEMA_VERSION,
    }
    if f1s:
        summary["mean_f1"] = statistics.fmean(f1s)
    if ems:
        summary["mean_em"] = statistics.fmean(ems)
    return summary


def run_global_crc(
    config: RunConfig,
    bundle: DatasetBundle,
    *,
    cache: JsonOutputCache,
    provider_factory: ProviderFactory = create_provider,
    model_runner: ModelRunner = run_model,
) -> list[dict[str, Any]]:
    main_cache = MainExperimentOutputCache(
        config.repo_root,
        enabled=bool(config.global_crc_reuse_main_cache),
    )
    d_global = load_d_global(config, bundle.name)
    print(
        "[GlobalCRC] "
        f"dataset={bundle.name} D_global_split={d_global.split_id} "
        f"n={len(d_global.examples)} excluded_calib_limit={int(config.calib_limit)}"
    )
    calibration_rows, model_names = collect_global_calibration_rows(
        config,
        d_global,
        cache=cache,
        main_cache=main_cache,
        provider_factory=provider_factory,
        model_runner=model_runner,
    )
    io.write_predictions(config, bundle.name, config.baseline, "calibration", calibration_rows)
    print(f"[GlobalCRC] dataset={bundle.name} calibration rows collected: {len(calibration_rows)}")

    model_names, costs, cost_source = _model_maps(config, bundle.name)
    providers = {
        layer: provider_factory(bundle.adapter, model_names[layer])
        for layer in GLOBAL_LAYERS
    }
    alphas = config.alpha_sweep or [0.2]
    summaries: list[dict[str, Any]] = []
    configured_max_avg_cost = float(config.global_crc_max_avg_cost)
    if configured_max_avg_cost > 0.0:
        max_avg_cost = configured_max_avg_cost
    elif bundle.name.strip().lower() == "hellaswag":
        # Without a cap, cost_capped_accuracy degenerates to accuracy-first
        # and sends nearly every example to L3.  Keep HellaSwag on the
        # cost/accuracy knee while leaving other datasets unchanged.
        max_avg_cost = float(HELLASWAG_BALANCED_GLOBAL_CRC_MAX_AVG_COST)
    else:
        max_avg_cost = None

    for alpha in alphas:
        print(f"[GlobalCRC] dataset={bundle.name} selecting threshold for alpha={float(alpha):.3f}")
        threshold_info = select_global_threshold(
            calibration_rows,
            float(alpha),
            layer_costs=costs,
            max_avg_cost=max_avg_cost,
            min_calib_accuracy=float(config.global_crc_min_calib_accuracy),
            max_calib_accuracy=float(config.global_crc_max_calib_accuracy),
            selection_strategy=str(config.global_crc_selection),
            accuracy_tolerance=float(config.global_crc_accuracy_tolerance),
        )
        threshold = float(threshold_info["threshold"])
        rows: list[dict[str, Any]] = []
        total_examples = len(bundle.examples)
        for idx, ex in enumerate(
            _iter_progress(
                bundle.examples,
                total=total_examples,
                desc=f"[GlobalCRC][{bundle.name}] test alpha={float(alpha):.3f}",
            )
        ):
            path: list[dict[str, Any]] = []
            total_cost = 0.0
            final_layer = "L3"
            final_output: dict[str, Any] | None = None
            for layer in GLOBAL_LAYERS:
                output = _run_layer(
                    config=config,
                    bundle=bundle,
                    cache=cache,
                    main_cache=main_cache,
                    provider=providers[layer],
                    model_runner=model_runner,
                    layer=layer,
                    model_name=model_names[layer],
                    ex=ex,
                    example_index=idx,
                )
                total_cost += float(costs[layer])
                path.append({
                    "layer": layer,
                    "model": model_names[layer],
                    "cache_source": str(output.get("cache_source", "")),
                    "confidence": float(output["confidence"]),
                    "threshold": threshold,
                    "accepted": bool(layer == "L3" or float(output["confidence"]) >= threshold),
                    "forced": bool(layer == "L3" and float(output["confidence"]) < threshold),
                    "correct": bool(output["correct"]),
                    "err": int(output["err"]),
                })
                if layer == "L3" or float(output["confidence"]) >= threshold:
                    final_layer = layer
                    final_output = output
                    break
            assert final_output is not None
            rows.append({
                "dataset": bundle.name,
                "split": bundle.split,
                "split_id": bundle.split_id,
                "example_id": ex.id,
                "example_hash": example_hash(ex),
                "example_index": int(idx),
                "baseline": "Global-CRC",
                "alpha": float(alpha),
                "t_global": threshold,
                "z_crc_global": float(threshold_info["z_crc_global"]),
                "global_cert_ok": bool(threshold_info["global_cert_ok"]),
                "final_layer": final_layer,
                "model": model_names[final_layer],
                "answer": final_output["answer"],
                "confidence": float(final_output["confidence"]),
                "pred": final_output["pred"],
                "gold": final_output["gold"],
                "correct": bool(final_output["correct"]),
                "err": int(final_output["err"]),
                "metrics": final_output["metrics"],
                "path": path,
                "cost_units": float(total_cost),
                "cost_source": cost_source,
            })
        layer_name = f"alpha_{float(alpha):.3f}"
        io.write_predictions(config, bundle.name, config.baseline, layer_name, rows)
        summary = _summarize_global_predictions(
            rows,
            dataset=bundle.name,
            split_id=bundle.split_id,
            model_names=model_names,
            threshold_info=threshold_info,
            cost_source=cost_source,
        )
        summary["d_global_split_id"] = d_global.split_id
        summary["d_global_n"] = len(d_global.examples)
        summary["d_global_excluded_calib_limit"] = int(config.calib_limit)
        summary["calib_main_cache_hits"] = sum(
            1
            for row in calibration_rows
            for output in (row.get("layers") or {}).values()
            if output.get("cache_source") == "main_experiment_full"
        )
        summary["calib_model_inferences"] = sum(
            1
            for row in calibration_rows
            for output in (row.get("layers") or {}).values()
            if output.get("cache_source") == "model"
        )
        summary["test_main_cache_hits"] = sum(
            1
            for row in rows
            for step in (row.get("path") or [])
            if step.get("cache_source") == "main_experiment_full"
        )
        summary["test_model_inferences"] = sum(
            1
            for row in rows
            for step in (row.get("path") or [])
            if step.get("cache_source") == "model"
        )
        io.write_summary(config, bundle.name, config.baseline, layer_name, summary)
        print(
            "[Summary] "
            f"dataset={bundle.name} split_id={bundle.split_id} baseline=Global-CRC "
            f"alpha={float(alpha):.3f} t_global={threshold:.6f} "
            f"z_crc_global={float(threshold_info['z_crc_global']):.6f} "
            f"global_cert_ok={int(bool(threshold_info['global_cert_ok']))} "
            f"accuracy={summary['accuracy']:.4f} overall_risk={summary['overall_risk']:.4f} "
            f"avg_cost={summary['avg_cost']:.4f} cost_units={summary['cost_units']:.2f}"
        )
        summaries.append(summary)
    return summaries
