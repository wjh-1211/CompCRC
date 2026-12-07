"""Strict, project-relative configuration for CompCRC experiments."""

from __future__ import annotations

import json
import math
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


DATASET_NAMES = ("mmlu", "gsm8k", "hellaswag")
LAYERS = ("L1", "L2", "L3")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(ValueError):
    """Invalid, incomplete, or mismatched experiment configuration."""


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str
    values: Mapping[str, Any]
    project_root: Path
    model_registry: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serializable protocol snapshot, including the exact model registration."""
        return json.loads(json.dumps({"config": self.values, "model_registry": self.model_registry}, allow_nan=False))

    @property
    def config_hash(self) -> str:
        raw = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.project_root / path

    def source_path(self, split: str) -> Path:
        try:
            return self.path(self.values["sources"][split]["path"])
        except KeyError as exc:
            raise ConfigError(f"No configured {split!r} source for {self.dataset}") from exc

    def output_root(self) -> Path:
        return self.path(self.values["output_root"])

    def model_for(self, layer: str) -> tuple[str, Path]:
        if layer not in LAYERS:
            raise ConfigError(f"Unknown model layer: {layer!r}")
        try:
            name = self.model_registry["datasets"][self.dataset]["layers"][layer]
            path = self.model_registry["models"][name]["local_path"]
        except KeyError as exc:
            raise ConfigError(f"Model registry has no {self.dataset}/{layer} model") from exc
        return name, self.path(path)


def _expect_keys(value: Mapping[str, Any], expected: set[str], where: str) -> None:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be an object")
    missing = expected - value.keys()
    unknown = value.keys() - expected
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing {sorted(missing)}")
        if unknown:
            details.append(f"unknown {sorted(unknown)}")
        raise ConfigError(f"Invalid {where}: {'; '.join(details)}")


def _finite_number(value: Any, where: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number")
    result = float(value)
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise ConfigError(f"{where} must be finite and in [{minimum}, {maximum}]")
    return result


def _read_json(path: Path, where: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except OSError as exc:
        raise ConfigError(f"Cannot read {where}: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {where}: {path}:{exc.lineno}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a JSON object")
    return value


def _validate_registry(registry: Mapping[str, Any]) -> None:
    _expect_keys(registry, {"schema_version", "registry_version", "layers", "models", "datasets"}, "model registry")
    if registry["schema_version"] != 1 or tuple(registry["layers"]) != LAYERS:
        raise ConfigError("Model registry schema or layer order is unsupported")
    if set(registry["datasets"]) != set(DATASET_NAMES):
        raise ConfigError("Model registry must define mmlu, gsm8k, and hellaswag")
    if not registry["models"]:
        raise ConfigError("Model registry has no models")
    for name, model in registry["models"].items():
        _expect_keys(model, {"local_path"}, f"model {name}")
        if not isinstance(model["local_path"], str) or not model["local_path"].strip():
            raise ConfigError(f"Model {name} must have a non-empty local_path")
    for dataset, entry in registry["datasets"].items():
        _expect_keys(entry, {"layers"}, f"registry dataset {dataset}")
        _expect_keys(entry["layers"], set(LAYERS), f"registry dataset {dataset}.layers")
        for layer, model_name in entry["layers"].items():
            if model_name not in registry["models"]:
                raise ConfigError(f"No registered model {model_name!r} for {dataset}/{layer}")


def _validate_config(values: Mapping[str, Any], dataset: str) -> None:
    _expect_keys(values, {
        "schema_version", "config_version", "dataset", "sources", "models_registry",
        "versions", "generation", "cost_reference", "cost_model", "splits", "experiments",
        "allocator", "threshold_search", "selection", "route_only", "deployment", "output_root",
    }, "experiment configuration")
    if values["schema_version"] != 1 or values["dataset"] != dataset:
        raise ConfigError(f"Configuration dataset must match selected dataset {dataset!r}")
    if not isinstance(values["config_version"], str) or not values["config_version"].strip():
        raise ConfigError("config_version must be a non-empty string")
    if not isinstance(values["output_root"], str) or not values["output_root"].strip():
        raise ConfigError("output_root must be a non-empty path")
    if not isinstance(values["models_registry"], str) or not values["models_registry"].strip():
        raise ConfigError("models_registry must be a non-empty path")

    sources = values["sources"]
    if not isinstance(sources, dict) or not sources:
        raise ConfigError("sources must be a non-empty object of named sources")
    for split, source in sources.items():
        _expect_keys(source, {"path", "purpose", "expected_rows", "labels"}, f"source {split}")
        if not isinstance(source["path"], str) or not source["path"].strip():
            raise ConfigError(f"source {split}.path must be a non-empty path")
        if not isinstance(source["purpose"], list) or not source["purpose"]:
            raise ConfigError(f"source {split}.purpose must be a non-empty list")
        if isinstance(source["expected_rows"], bool) or not isinstance(source["expected_rows"], int) or source["expected_rows"] <= 0:
            raise ConfigError(f"source {split}.expected_rows must be a positive integer")
        if source["labels"] not in {"labeled", "unlabeled"}:
            raise ConfigError(f"source {split}.labels must be 'labeled' or 'unlabeled'")

    versions = values["versions"]
    _expect_keys(versions, {"adapter", "prompt", "evaluator", "parser", "confidence"}, "versions")
    if any(not isinstance(version, str) or not version.strip() for version in versions.values()):
        raise ConfigError("All adapter, prompt, evaluator, parser, and confidence versions are required")

    generation = values["generation"]
    _expect_keys(generation, {"temperature", "max_tokens", "stop", "seed", "chat_template"}, "generation")
    _finite_number(generation["temperature"], "generation.temperature", minimum=0.0, maximum=2.0)
    if isinstance(generation["max_tokens"], bool) or not isinstance(generation["max_tokens"], int) or generation["max_tokens"] <= 0:
        raise ConfigError("generation.max_tokens must be a positive integer")
    if not isinstance(generation["stop"], list) or any(not isinstance(item, str) for item in generation["stop"]):
        raise ConfigError("generation.stop must be a list of strings")
    if generation["seed"] is not None and type(generation["seed"]) is not int:
        raise ConfigError("generation.seed must be an integer or null")
    if generation["chat_template"] is not None and (not isinstance(generation["chat_template"], str) or not generation["chat_template"].strip()):
        raise ConfigError("generation.chat_template must be a versioned identifier or null")

    costs = values["cost_reference"]
    if not isinstance(costs, list) or len(costs) != 3:
        raise ConfigError("cost_reference must contain exactly three positive layer costs")
    for index, cost in enumerate(costs):
        _finite_number(cost, f"cost_reference[{index}]", minimum=0.0, maximum=float("inf"))
        if cost == 0:
            raise ConfigError("cost_reference values must be positive")

    from compcrc.execution.costs import CostModel
    cost_model = values["cost_model"]
    _expect_keys(cost_model, {"basis", "input_prices", "output_prices", "output_weight"}, "cost_model")
    try:
        exact_cost = CostModel.from_prices(cost_model["input_prices"], cost_model["output_prices"],
                                          output_weight=cost_model["output_weight"], basis=cost_model["basis"])
        CostModel(tuple(costs), cost_model["basis"])
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if tuple(round(value, 4) for value in exact_cost.weights) != tuple(costs):
        raise ConfigError("cost_reference must match the four-decimal normalized reference prices")

    splits = values["splits"]
    _expect_keys(splits, {"pool_source", "test_source", "seed", "counts"}, "splits")
    if splits["pool_source"] not in sources or splits["test_source"] not in sources:
        raise ConfigError("split source names must refer to configured data sources")
    if splits["seed"] is not None and (isinstance(splits["seed"], bool) or not isinstance(splits["seed"], int)):
        raise ConfigError("splits.seed must be an explicit integer or null when unresolved")
    counts = splits["counts"]
    _expect_keys(counts, {"route", "cal", "rule", "test", "cal_children"}, "split counts")
    for name in ("route", "cal", "rule", "test"):
        if isinstance(counts[name], bool) or not isinstance(counts[name], int) or counts[name] <= 0:
            raise ConfigError(f"split count {name} must be a positive integer")
    children = counts["cal_children"]
    _expect_keys(children, {"alloc", "D1", "D2", "D3"}, "calibration child counts")
    if any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in children.values()):
        raise ConfigError("calibration child counts must be positive integers")
    if sum(children.values()) != counts["cal"]:
        raise ConfigError("D_alloc, D1, D2, and D3 counts must sum to D_cal")

    experiments = values["experiments"]
    _expect_keys(experiments, {"rq1", "rq2", "rq3", "rq4"}, "experiments")
    for name, experiment in experiments.items():
        _expect_keys(experiment, {"alpha"}, f"experiment {name}")
        if not isinstance(experiment["alpha"], list) or not experiment["alpha"]:
            raise ConfigError(f"experiment {name}.alpha must be a non-empty list")
        for index, alpha in enumerate(experiment["alpha"]):
            _finite_number(alpha, f"experiments.{name}.alpha[{index}]", minimum=0.0, maximum=1.0)

    allocator = values["allocator"]
    _expect_keys(allocator, {
        "eta", "eta_evidence", "p_floor", "p_floor_evidence", "initial_flow",
        "reference_rule", "reference_error_source",
        "refine_rounds", "stopping_rule", "rho_max",
    }, "allocator")
    if not isinstance(allocator["eta"], list) or len(allocator["eta"]) != 3:
        raise ConfigError("allocator.eta must contain three positive layer values")
    for index, value in enumerate(allocator["eta"]):
        _finite_number(value, f"allocator.eta[{index}]", minimum=0.0, maximum=float("inf"))
        if value == 0:
            raise ConfigError("allocator.eta values must be positive")
    _finite_number(allocator["p_floor"], "allocator.p_floor", minimum=0.0, maximum=1.0)
    if allocator["p_floor"] == 0:
        raise ConfigError("allocator.p_floor must be positive")
    if isinstance(allocator["refine_rounds"], bool) or not isinstance(allocator["refine_rounds"], int) or allocator["refine_rounds"] <= 0:
        raise ConfigError("allocator.refine_rounds must be a positive integer")
    _finite_number(allocator["rho_max"], "allocator.rho_max", minimum=0.0, maximum=float("inf"))
    if allocator["rho_max"] == 0:
        raise ConfigError("allocator.rho_max must be positive")
    for key in ("eta_evidence", "p_floor_evidence"):
        if not isinstance(allocator[key], str) or not allocator[key].strip():
            raise ConfigError(f"allocator.{key} must identify its evidence")
    protocols = {"initial_flow": "dalloc_route_arrivals", "reference_rule": "frozen_route_only",
                 "reference_error_source": "dalloc_route_accepted", "stopping_rule": "max_absolute_flow_delta"}
    for key, expected in protocols.items():
        if allocator[key] != expected:
            raise ConfigError(f"allocator.{key} must be {expected}")

    threshold = values["threshold_search"]
    _expect_keys(threshold, {"grid_size", "quantile_method", "stopping_tolerance", "tie_break"}, "threshold_search")
    if type(threshold["grid_size"]) is not int or threshold["grid_size"] < 2:
        raise ConfigError("threshold_search.grid_size must be an integer >= 2")
    if threshold["quantile_method"] != "linear":
        raise ConfigError("threshold_search.quantile_method must be linear")
    if threshold["tie_break"] != "threshold_tuple_ascending":
        raise ConfigError("threshold_search.tie_break must be threshold_tuple_ascending")
    _finite_number(threshold["stopping_tolerance"], "threshold_search.stopping_tolerance", minimum=0.0, maximum=1.0)
    from compcrc.core.allocation import RULES
    _expect_keys(values['selection'], {'rule_order', 'tie_break', 'evidence'}, 'selection')
    order = values['selection']['rule_order']
    if not isinstance(order, list) or len(order) != len(RULES) or set(order) != set(RULES):
        raise ConfigError('selection.rule_order must contain each of the eight rules once')
    if values['selection']['tie_break'] != 'd_rule_risk_then_accuracy_cost_then_rule_order_then_candidate_id':
        raise ConfigError('Unsupported selection tie break')
    if not isinstance(values['selection']['evidence'], str) or not values['selection']['evidence'].strip():
        raise ConfigError('selection.evidence is required')
    for section in ("route_only", "deployment"):
        if not isinstance(values[section], dict):
            raise ConfigError(f"{section} must be an object")
    route_keys = {"calibration_method", "target_coverage", "subset_fractions", "failure_fallback"}
    if dataset == "gsm8k":
        route_keys.add("accuracy_tolerance")
    _expect_keys(values["route_only"], route_keys, "route_only")
    _expect_keys(values["deployment"], {"certification_failure_fallback", "cascade_end_fallback", "cascade_end_tie_break"}, "deployment")
    for key, value in values["route_only"].items():
        if key == "accuracy_tolerance":
            _finite_number(value, "route_only.accuracy_tolerance", minimum=0.0, maximum=1.0)
            continue
        if value is not None and key not in {"target_coverage", "subset_fractions"} and (not isinstance(value, str) or not value.strip()):
            raise ConfigError(f"route_only.{key} must be a non-empty identifier or null")
        if value is not None and key in {"target_coverage", "subset_fractions"}:
            if not isinstance(value, list) or len(value) != 3:
                raise ConfigError(f"route_only.{key} must be three values or null")
            for index, coverage in enumerate(value):
                _finite_number(coverage, f"route_only.{key}[{index}]", minimum=0.0, maximum=1.0)
                if coverage == 0:
                    raise ConfigError(f"route_only.{key} values must be positive")
            if key == "subset_fractions" and not math.isclose(sum(value), 1.0, rel_tol=0, abs_tol=1e-12):
                raise ConfigError("route_only.subset_fractions must sum to one")
    route_method = "l1_accuracy_retention_min_cost_v1" if dataset == "gsm8k" else "independent_quantile_v1"
    for key, expected in (("calibration_method", route_method), ("failure_fallback", "error")):
        if values["route_only"][key] not in (None, expected):
            raise ConfigError(f"route_only.{key} only supports {expected!r}")
    failure = values['deployment']['certification_failure_fallback']
    if failure != 'abstain':
        raise ConfigError('Certification failure fallback must be abstain')
    for key, value in values["deployment"].items():
        if key == 'certification_failure_fallback':
            continue
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ConfigError(f"deployment.{key} must be a non-empty string or null")
    if values["deployment"]["cascade_end_fallback"] != "highest_confidence":
        raise ConfigError("Only highest_confidence cascade-end fallback is implemented")
    if values["deployment"]["cascade_end_tie_break"] != "earliest_stage":
        raise ConfigError("Only earliest_stage cascade-end tie breaking is implemented")


def load_config(
    dataset: str,
    config_path: str | Path | None = None,
    *,
    project_root: str | Path | None = None,
    verify_sources: bool = False,
) -> ExperimentConfig:
    """Load and validate the selected dataset config without model/service imports."""
    if dataset not in DATASET_NAMES:
        raise ConfigError(f"Unknown dataset {dataset!r}; expected one of {', '.join(DATASET_NAMES)}")
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    path = Path(config_path) if config_path is not None else root / "config" / "compcrc" / f"{dataset}.json"
    if not path.is_absolute():
        path = root / path
    values = _read_json(path, "experiment configuration")
    _validate_config(values, dataset)
    registry_path = root / values["models_registry"]
    registry = _read_json(registry_path, "model registry")
    _validate_registry(registry)
    if verify_sources:
        for split in values["sources"]:
            source_path = root / values["sources"][split]["path"]
            if not source_path.is_file():
                raise ConfigError(f"Configured {split} source does not exist: {source_path}")
    return ExperimentConfig(dataset, values, root, registry)


def unresolved_settings(config: ExperimentConfig) -> tuple[str, ...]:
    """Return settings that deliberately have no evidence-backed value yet."""
    values = config.values
    unresolved = []
    for key in ("seed", "chat_template"):
        if values["generation"][key] is None:
            unresolved.append(f"generation.{key}")
    if values["splits"]["seed"] is None:
        unresolved.append("split seed")
    allocator = values["allocator"]
    for key in ("initial_flow", "reference_rule", "reference_error_source", "stopping_rule"):
        if allocator[key] is None:
            unresolved.append(f"allocator.{key}")
    for key, value in values["threshold_search"].items():
        if value is None:
            unresolved.append(f"threshold_search.{key}")
    for key, value in values["route_only"].items():
        if value is None:
            unresolved.append(f"route_only.{key}")
    for key, value in values["deployment"].items():
        if value is None:
            unresolved.append(f"deployment.{key}")
    return tuple(unresolved)


def model_path_status(config: ExperimentConfig) -> dict[str, bool]:
    """Check local model paths explicitly; loading config itself stays offline."""
    return {layer: path.is_dir() for layer in LAYERS for _, path in (config.model_for(layer),)}
