"""CMP-B real MMLU inputs with synthetic outputs; never a model experiment.

Run with PYTHONPATH=src and an explicit fixture --seed. Only a small report
is retained under tests/cmp_b_selftest; full predictions/manifests stay in RAM.
"""

import argparse
import json
import math
from pathlib import Path

from compcrc import CostModel, ModelOutput, calibrate_route_only, simulate_cascade
from compcrc.config import load_config
from compcrc.datasets import get_adapter, stable_hash
from compcrc.datasets.splitting import DataSplitter, LEAVES, SplitSizes

OUTPUT = Path(__file__).resolve().parents[1] / "tests" / "cmp_b_selftest" / "selftest_report.json"


def synthetic_outputs(ids, samples, adapter):
    stages = []
    for k in range(3):
        outputs = []
        for sample_id in ids:
            sample = samples[sample_id]
            fixture = int(stable_hash({"sample_id": sample_id, "stage": k})[:8], 16)
            raw = "" if fixture % 97 == 0 else "ABCD"[fixture % 4]
            evaluation = adapter.evaluate(raw, sample)
            probability = (fixture % 999 + 1) / 1000
            confidence = adapter.confidence(
                token_logprobs=[math.log(probability)], parsed=evaluation.parsed,
                complete=True, probability_source="cmp-b-synthetic-fixture",
            )
            outputs.append(ModelOutput(raw, evaluation.parsed.answer, confidence.score, evaluation.error))
        stages.append(tuple(outputs))
    return tuple(stages)


def run(*, seed):
    config = load_config("mmlu", verify_sources=True)
    adapter = get_adapter(config.dataset, versions=config.values["versions"])
    pool = adapter.load(config.source_path("train"), source_split="train")
    test_pool = adapter.load(config.source_path("test"), source_split="test")
    manifest = DataSplitter(SplitSizes.from_config(config), seed=seed).split(pool, test_pool)
    samples = {sample.sample_id: sample for sample in (*pool, *test_pool)}
    route_ids = manifest.splits["D_route"]
    outputs = synthetic_outputs(route_ids, samples, adapter)
    policy = calibrate_route_only(
        manifest=manifest, sample_ids=route_ids,
        confidences=tuple(tuple(value.confidence for value in stage) for stage in outputs),
        config=config,
    )
    original_hash = policy.policy_hash
    costs = CostModel.from_config(config)
    reports = {}
    for name in LEAVES:
        ids = manifest.splits[name]
        outputs = synthetic_outputs(ids, samples, adapter)
        reference = policy.simulate(outputs, costs, sample_ids=ids)
        # Explicit execution fixture, not a CompCRC searched/certified candidate.
        result = simulate_cascade(outputs, (.65, .75, .85), costs, sample_ids=ids)
        assert result == simulate_cascade(outputs, (.65, .75, .85), costs, sample_ids=ids)
        for query in result.queries:
            assert sum(query.route.accept) <= 1
            assert sum(query.stage_losses) == int(query.route.accepted_stage is not None and query.final.output.error)
            assert abs(query.cost - sum(d for d, arrived in zip(costs.weights, query.route.arrive) if arrived)) < 1e-12
            if query.final.cascade_end_fallback:
                assert query.route.arrive == (True, True, True)
                assert not any(query.stage_losses)
        assert [stage.sample_count for stage in result.stages] == [len(ids)] * 3
        reports[name] = {
            "sample_count": len(ids), "fixture_average_cost": result.average_cost,
            "fixture_accepted_error_risk": result.accepted_error_risk,
            "fixture_fallback_rate": result.fallback_rate,
            "route_only_average_cost": reference.average_cost,
            "fixture_cost_ratio": result.cost_ratio(reference),
        }
    assert policy.policy_hash == original_hash
    report = {
        "status": "PASS", "scope": "CMP-B real data / synthetic-output execution integration only",
        "real_model_inference": False, "formal_experiment": False,
        "fixture_seed": seed, "config_hash": config.config_hash,
        "manifest_hash": manifest.manifest_hash, "route_policy_hash": policy.policy_hash,
        "route_method": policy.method, "route_subset_counts": list(map(len, policy.subset_ids)),
        "route_target_coverage": policy.target_coverage, "route_achieved_coverage": policy.achieved_coverage,
        "route_thresholds": policy.thresholds, "cost_weights": costs.weights,
        "splits": reports,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, help="self-test fixture seed only")
    run(seed=parser.parse_args().seed)
