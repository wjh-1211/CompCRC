from __future__ import annotations

import csv
import json
import os
import shutil
from dataclasses import asdict
from typing import Any

from .types import RunConfig


def run_dir(config: RunConfig) -> str:
    return os.path.join(config.output_root, config.run_id)


def prepare_run_dir(config: RunConfig) -> str:
    path = run_dir(config)
    if os.path.exists(path):
        if not config.overwrite:
            if config.append_run:
                return path
            raise FileExistsError(f"run output already exists: {path} (pass --overwrite to replace it)")
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    return path


def write_manifest(config: RunConfig, extra: dict[str, Any] | None = None) -> None:
    path = os.path.join(run_dir(config), "manifest.json")
    payload = asdict(config)
    if extra:
        payload.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_predictions(config: RunConfig, dataset: str, baseline: str, layer: str, rows: list[dict[str, Any]]) -> str:
    out_dir = os.path.join(run_dir(config), dataset, baseline, layer)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "predictions.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def write_summary(config: RunConfig, dataset: str, baseline: str, layer: str, summary: dict[str, Any]) -> str:
    out_dir = os.path.join(run_dir(config), dataset, baseline, layer)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return path


def _fmt_md_value(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def _write_markdown_aggregate(path: str, baseline: str, summaries: list[dict[str, Any]]) -> None:
    title = baseline.replace("_", " ").title()
    lines: list[str] = [f"# {title} Summary", ""]
    if not summaries:
        lines.append("No rows.")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return

    datasets: list[str] = []
    for row in summaries:
        dataset = str(row.get("dataset", "unknown"))
        if dataset not in datasets:
            datasets.append(dataset)

    lines.append("## Overview")
    lines.append("")
    lines.append(f"- Baseline: `{baseline}`")
    lines.append(f"- Total rows: `{len(summaries)}`")
    lines.append(f"- Datasets: `{', '.join(datasets)}`")
    lines.append("")

    default_columns = [
        "dataset",
        "alpha",
        "global_cert_ok",
        "selection_reason",
        "accuracy",
        "mean_f1",
        "mean_em",
        "avg_cost",
        "t_global",
        "z_crc_global",
        "calib_accuracy",
        "calib_empirical_risk",
        "calib_avg_cost",
        "candidate_count",
        "split_id",
        "d_global_split_id",
    ]

    for dataset in datasets:
        dataset_rows = [row for row in summaries if str(row.get("dataset", "unknown")) == dataset]
        columns = [col for col in default_columns if any(col in row for row in dataset_rows)]
        lines.append(f"## {dataset}")
        lines.append("")
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
        for row in dataset_rows:
            cells = [_fmt_md_value(row.get(col, "")) for col in columns]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_aggregate(config: RunConfig, baseline: str, summaries: list[dict[str, Any]]) -> None:
    json_path = os.path.join(run_dir(config), f"{baseline}_summary.json")
    csv_path = os.path.join(run_dir(config), f"{baseline}_summary.csv")
    md_path = os.path.join(run_dir(config), f"{baseline}_summary.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    _write_markdown_aggregate(md_path, baseline, summaries)
    if not summaries:
        return
    fieldnames: list[str] = []
    for row in summaries:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)
