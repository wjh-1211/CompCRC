"""Exercise CMP-A on local MMLU data; synthetic outputs never imply inference.

Run with PYTHONPATH=src. The supplied seed is a self-test fixture only, not an
adopted experimental default or a recovered historical split.
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

from compcrc import FrozenPolicy, StageData, certify_cascade
from compcrc.config import load_config, model_path_status, unresolved_settings
from compcrc.datasets import get_adapter, stable_hash
from compcrc.datasets.splitting import DataSplitter, SplitManifest, SplitSizes

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "tests" / "cmp_a_selftest"


def run(*, seed: int):
    config = load_config("mmlu", verify_sources=True)
    adapter = get_adapter(config.dataset, versions=config.values["versions"])
    pool = adapter.load(config.source_path("train"), source_split="train")
    test_pool = adapter.load(config.source_path("test"), source_split="test")
    sizes = SplitSizes.from_config(config)
    manifest = DataSplitter(sizes, seed=seed).split(pool, test_pool)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cmp_a_manifest_", dir=OUTPUT_DIR) as temporary:
        manifest_path = Path(temporary) / "selftest_manifest.json"
        manifest.save(manifest_path)
        restored = SplitManifest.load(manifest_path, pool=pool, test_pool=test_pool)
        assert manifest.to_dict() == restored.to_dict()
    assert len(manifest.members) == 4075
    by_id = {sample.sample_id: sample for sample in (*pool, *test_pool)}
    for split in ("D_route", "D_alloc", "D1", "D2", "D3", "D_rule", "Test"):
        sample = by_id[manifest.splits[split][0]]
        prompt = adapter.build_prompt(sample)
        assert "Reply with exactly one uppercase letter: A, B, C, or D." in prompt
        assert f"Question: {sample.input_content['question']}\n" in prompt
        assert prompt.endswith("Reply with only the answer letter:")
        evaluation = adapter.evaluate(sample.gold, sample)
        confidence = adapter.confidence(token_logprobs=[math.log(0.81), math.log(0.49)], parsed=evaluation.parsed, complete=True, probability_source="synthetic-selftest")
        assert evaluation.correct and not evaluation.error
        assert abs(confidence.score - 0.63) < 1e-12

    # Verify the new split hashes and boolean error convention feed the existing
    # frozen CRC API without reading Test labels or modifying the frozen policy.
    split_hashes = tuple(manifest.split_hash(name) for name in ("D1", "D2", "D3"))
    policy = FrozenPolicy("cmp-a-selftest", stable_hash({"fixture": True, "manifest": manifest.manifest_hash}), split_hashes, (0.5, 0.5, 0.5), (0.15, 0.15, 0.15), 0.45)
    data = []
    for k, name in enumerate(("D1", "D2", "D3")):
        samples = [by_id[sample_id] for sample_id in manifest.splits[name]]
        stage_confidences = [[0.1] * len(samples) for _ in range(3)]
        stage_confidences[k] = [0.9] * len(samples)
        errors = [adapter.evaluate(sample.gold, sample).error for sample in samples]
        data.append(StageData(policy.candidate_hash, split_hashes[k], stage_confidences, errors))
    certificate = certify_cascade(policy, d1=data[0], d2=data[1], d3=data[2])
    assert certificate.all_certified
    assert [stage.sample_count for stage in certificate.stages] == [318, 318, 384]
    report = {
        "status": "PASS", "scope": "CMP-A local data and synthetic-output integration only",
        "real_model_inference": False, "seed_use": "selftest-only; no experimental seed adopted", "seed": seed,
        "config_hash": config.config_hash, "manifest_hash": manifest.manifest_hash,
        "source_rows": {"train": len(pool), "test": len(test_pool)},
        "split_counts": {name: len(ids) for name, ids in manifest.splits.items()},
        "empty_option_rows_preserved": {"train": sum(bool(sample.metadata["empty_choices"]) for sample in pool), "test": sum(bool(sample.metadata["empty_choices"]) for sample in test_pool)},
        "crc_synthetic_sample_counts": [stage.sample_count for stage in certificate.stages],
        "model_paths_present": model_path_status(config), "unresolved_settings": unresolved_settings(config),
    }
    (OUTPUT_DIR / "selftest_report.json").write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, help="explicit self-test fixture seed, not experiment configuration")
    args = parser.parse_args()
    run(seed=args.seed)


if __name__ == "__main__":
    main()
