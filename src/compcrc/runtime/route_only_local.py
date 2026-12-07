"""User-started local Route-only test; separate from formal main experiments."""

from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import json
import time
import uuid

from compcrc.config import load_config
from compcrc.execution.costs import CostModel
from compcrc.datasets import get_adapter, stable_hash
from compcrc.runtime.model_outputs import LocalModel, TEMPLATE
from compcrc.runtime.output_cache import OutputCache, encode_body, output_identity
from compcrc.runtime.artifacts import prune_local_route_runs
from compcrc.baselines.route_baseline import calibrate_route_only
from compcrc.datasets.splitting import DataSplitter, SplitSizes

RUNTIME_FILE = "config/compcrc/route_only_local.json"


def load_runtime(config):
    runtime = json.loads(config.path(RUNTIME_FILE).read_text(encoding="utf-8"))
    expected = {"run_kind", "split_seed", "route_samples", "test_samples", "generation_seed",
                "chat_template", "gpu_memory_gib", "gpu_reserve_gib", "cpu_memory_gib"}
    if set(runtime) != expected or runtime["run_kind"] != "local_route_only_test":
        raise ValueError("Invalid local Route-only test configuration")
    for key in ("split_seed", "generation_seed"):
        if type(runtime[key]) is not int or runtime[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("route_samples", "test_samples", "gpu_memory_gib", "cpu_memory_gib"):
        if type(runtime[key]) is not int or runtime[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(runtime["gpu_reserve_gib"]) is not int or runtime["gpu_reserve_gib"] < 0:
        raise ValueError("gpu_reserve_gib must be a nonnegative integer")
    if runtime["chat_template"] != TEMPLATE:
        raise ValueError(f"chat_template must be {TEMPLATE}")
    counts = config.values["splits"]["counts"]
    if not 4 <= runtime["route_samples"] <= counts["route"]:
        raise ValueError(f"route_samples must be between 4 and {counts['route']}")
    if runtime["test_samples"] > counts["test"]:
        raise ValueError(f"test_samples must not exceed {counts['test']}")
    return runtime


def run(*, config=None, runtime=None, model_factory=LocalModel):
    """Reuse validated per-output cache, generate missing outputs, then freeze policy."""
    config = config or load_config("mmlu")
    runtime = runtime if runtime is not None else load_runtime(config)
    adapter = get_adapter(config.dataset, versions=config.values["versions"])
    # Validate model registrations before loading data or starting a GPU job.
    for layer in ("L1", "L2", "L3"):
        name, path = config.model_for(layer)
        if not path.is_dir():
            raise FileNotFoundError(f"Registered {layer} {name} weights missing: {path}")
    started = time.monotonic()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    directory = config.path("tests/route_only_local") / run_id
    directory.mkdir(parents=True, exist_ok=False)
    report_path = directory / "report.json"
    report = {"status": "RUNNING", "run_id": run_id, "formal_experiment": False,
              "real_model_inference": False,
              "execution_mode": "offline_three_layer_precompute_then_frozen_simulation",
              "runtime": runtime, "config_hash": config.config_hash,
              "config": config.to_dict(), "models": [],
              "cache": {"hits": 0, "misses": 0, "imported": 0, "skipped_import_records": 0},
              "limitations": ["Test-only split/generation seeds and tokenizer chat templates; not a paper reproduction",
                              "Reference costs are simulated policy costs, not wall time or GPU billing",
                              "Local model identity uses SHA256 contents; historical paper weight revision remains unverified",
                              "Route-only has no CRC guarantee; full CompCRC runs through the shared standard entry"]}

    def save_report():
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        temp = report_path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(report_path)

    save_report()
    print(f"Route-only 本地测试：D_route={runtime['route_samples']}，Test={runtime['test_samples']}。", flush=True)
    print(f"报告目录：{directory}\n依次加载三模型；CPU 卸载可能较慢。Ctrl+C 可停止，保留诊断记录。", flush=True)
    try:
        pool_source = config.values["splits"]["pool_source"]
        test_source = config.values["splits"]["test_source"]
        pool = adapter.load(config.source_path(pool_source), source_split=pool_source)
        test_pool = adapter.load(config.source_path(test_source), source_split=test_source)
        sizes = replace(SplitSizes.from_config(config), route=runtime["route_samples"], test=runtime["test_samples"])
        manifest = DataSplitter(sizes, seed=runtime["split_seed"]).split(pool, test_pool)
        route_ids, test_ids = manifest.splits["D_route"], manifest.splits["Test"]
        samples = {sample.sample_id: sample for sample in (*pool, *test_pool)}
        ids = route_ids + test_ids
        report.update(manifest_hash=manifest.manifest_hash,
                      source_hashes=dict(manifest.source_hashes),
                      route_ids=route_ids, test_ids=test_ids,
                      effective_split_counts=sizes.as_dict())
        save_report()
        cache = OutputCache(config.path("cache/compcrc"))
        for sample_id in ids:
            cache.remember_sample(samples[sample_id])
        stage_outputs = []
        with (directory / "generations.jsonl").open("w", encoding="utf-8") as stream:
            for layer in ("L1", "L2", "L3"):
                model = model_factory(config, layer, runtime)
                model.prepare()
                audit = cache.import_current_runs(directory.parent, model,
                                                  [samples[sid] for sid in ids], adapter)
                report["cache"]["imported"] += audit["imported"]
                report["cache"]["skipped_import_records"] += audit["skipped"]
                identities = [output_identity(model, samples[sid], adapter) for sid in ids]
                records = [cache.get(identity, samples[sid], adapter)
                           for identity, sid in zip(identities, ids)]
                hits = sum(record is not None for record in records)
                misses = len(ids) - hits
                report["cache"]["hits"] += hits
                report["cache"]["misses"] += misses
                model_report = {**model.metadata, "cache_hits": hits, "cache_misses": misses,
                                "generated_count": 0, "weights_loaded": False}
                report["models"].append(model_report)
                save_report()
                print(f"[{layer}] 缓存命中 {hits}/{len(ids)}，待生成 {misses}，导入 {audit['imported']}。", flush=True)
                outputs = []
                finish_counts = {"choice": 0, "eos": 0, "stop_string": 0, "length": 0}
                with ExitStack() as stack:
                    if misses:
                        print(f"[{layer}] 加载 {config.model_for(layer)[0]} ...", flush=True)
                        try:
                            stack.enter_context(model)
                        finally:
                            model_report.update(model.metadata)
                            save_report()
                        model_report.update(model.metadata, weights_loaded=True)
                        save_report()
                    else:
                        print(f"[{layer}] 全部命中，跳过权重加载。", flush=True)
                    for i, (sample_id, identity, record) in enumerate(zip(ids, identities, records), 1):
                        cached = record is not None
                        if not cached:
                            record = model.generate(samples[sample_id], adapter)
                            cache.put(identity, record, samples[sample_id], adapter)
                            model_report["generated_count"] += 1
                            report["real_model_inference"] = model_factory is LocalModel
                        outputs.append(record.output)
                        finish_counts[record.metadata["finish_reason"]] += 1
                        stream.write(json.dumps({"layer": layer, **encode_body(record.metadata)},
                                                ensure_ascii=False, allow_nan=False) + "\n")
                        stream.flush()
                        print(f"[{layer}] {i}/{len(ids)} "
                              f"{'D_route' if i <= len(route_ids) else 'Test'} "
                              f"{'缓存' if cached else '生成'} answer={record.output.answer} "
                              f"confidence={record.output.confidence:.4f} "
                              f"finish={record.metadata['finish_reason']}", flush=True)
                stage_outputs.append(tuple(outputs))
                model_report.update(
                    output_count=len(outputs), finish_counts=finish_counts,
                    parse_failures=sum(value.answer is None for value in outputs),
                    zero_confidence=sum(value.confidence == 0 for value in outputs),
                )
                save_report()
                if misses:
                    print(f"[{layer}] 已释放模型。", flush=True)
        report["uses_real_model_outputs"] = model_factory is LocalModel
        n = len(route_ids)
        policy = calibrate_route_only(
            manifest=manifest, sample_ids=route_ids,
            confidences=tuple(tuple(output.confidence for output in stage[:n]) for stage in stage_outputs),
            config=config, outputs=tuple(tuple(stage[:n]) for stage in stage_outputs),
        )
        frozen_hash = policy.policy_hash
        result = policy.simulate(tuple(stage[n:] for stage in stage_outputs),
                                 CostModel.from_config(config), sample_ids=test_ids)
        if policy.policy_hash != frozen_hash:
            raise AssertionError("Evaluation changed the calibrated policy")
        queries = [{"sample_id": sid, "arrive": query.route.arrive, "accept": query.route.accept,
                    "accepted_stage": query.route.accepted_stage, "answer": query.final.output.answer,
                    "answer_source_stage": query.final.source_stage, "error": query.final.output.error,
                    "cascade_end_fallback": query.final.cascade_end_fallback, "cost": query.cost}
                   for sid, query in zip(test_ids, result.queries)]
        normalized_cost_ratio = result.cost_ratio(result)
        report.update(
            status="COMPLETED", policy=policy.to_dict(), policy_hash=frozen_hash,
            dataset=config.dataset, method="Route-only", test_count=len(test_ids),
            crc_status="N/A", formal_guarantee="none",
            sample_ids_hash=stable_hash(ids),
            metrics={"accuracy": result.accuracy, "average_cost": result.average_cost,
                     "accepted_error_risk": result.accepted_error_risk,
                     "route_only_average_cost": result.average_cost,
                     "normalized_cost_ratio": normalized_cost_ratio,
                     "accuracy_per_cost": result.accuracy / normalized_cost_ratio,
                     "fallback_rate": result.fallback_rate, "cost_basis": result.cost_basis,
                     "cost_weights": result.cost_weights,
                     "stage_arrivals": [sum(q.route.arrive[k] for q in result.queries) for k in range(3)],
                     "stage_accepts": [sum(q.route.accept[k] for q in result.queries) for k in range(3)],
                     "precompute_calls": sum(m["generated_count"] for m in report["models"]),
                     "precompute_outputs": len(ids) * 3,
                     "cache_hits": report["cache"]["hits"],
                     "policy_calls": sum(sum(q.route.arrive) for q in result.queries)},
            test_queries=queries,
        )
        save_report()
        prune_local_route_runs(directory.parent, directory)
        metrics = report["metrics"]
        print("\nRoute-only 流程完成：本地测试集结果（非正式主实验）", flush=True)
        print("Dataset | Method | Test N | Risk | Accuracy | Cost | Acc./Cost | CRC", flush=True)
        print(f"{report['dataset']} | {report['method']} | {report['test_count']} | "
              f"{metrics['accepted_error_risk']:.4f} | {metrics['accuracy']:.4f} | "
              f"{metrics['normalized_cost_ratio']:.4f} | {metrics['accuracy_per_cost']:.4f} | "
              f"{report['crc_status']}", flush=True)
        print("Cost = 平均累计调用成本 / 同一 Test 上 Route-only 的平均累计调用成本；"
              "Acc./Cost = Accuracy / Cost。", flush=True)
        print(f"Average Cost={metrics['average_cost']:.4f}；"
              f"Fallback Rate={metrics['fallback_rate']:.4f}；正式风险保证：none。", flush=True)
        print(f"Test 各层到达数：{report['metrics']['stage_arrivals']}；阈值：{policy.thresholds}", flush=True)
        print(f"报告：{report_path}\n原始输出与 token 概率：{directory / 'generations.jsonl'}", flush=True)
        if any(model["zero_confidence"] for model in report["models"]):
            print("注意：部分输出置信度为 0，请检查 generations.jsonl 中的解析或截断原因。", flush=True)
        return report
    except BaseException as exc:
        report.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                      failure={"type": type(exc).__name__, "message": str(exc)})
        save_report()
        print(f"运行未完成，诊断报告：{report_path}", flush=True)
        raise
