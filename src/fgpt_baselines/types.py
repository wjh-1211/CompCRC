from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


JsonDict = dict[str, Any]


@dataclass
class Example:
    id: str
    q: str
    y_true: Any
    context: str = ""
    meta: JsonDict = field(default_factory=dict)


@dataclass
class ScoreResult:
    pred: str
    gold: str
    correct: bool
    err: int
    metrics: JsonDict = field(default_factory=dict)


@dataclass
class ModelOutput:
    answer: str
    confidence: float
    meta: JsonDict = field(default_factory=dict)


@dataclass
class DatasetBundle:
    name: str
    split: str
    split_id: str
    examples: list[Example]
    adapter: Any


@dataclass
class RunConfig:
    baseline: str
    datasets: list[str]
    models: list[str]
    run_id: str
    repo_root: str
    output_root: str
    cache_dir: str
    test_limit: int
    test_split_mode: str
    test_seed: int
    test_exclude_head: int
    overwrite: bool = False
    append_run: bool = False
    dry_run: bool = False
    disable_cache: bool = False
    alpha_sweep: list[float] = field(default_factory=list)
    global_crc_size: int = 1500
    global_crc_max_avg_cost: float = 0.0
    global_crc_min_calib_accuracy: float = 0.0
    global_crc_max_calib_accuracy: float = 0.0
    global_crc_reuse_main_cache: bool = True
    global_crc_selection: str = "cost_capped_accuracy"
    global_crc_accuracy_tolerance: float = 0.03
    calib_limit: int = 1500
    model_overrides: dict[str, str] = field(default_factory=dict)
