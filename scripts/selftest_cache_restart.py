"""Audit real cache reuse across process restarts without new inference."""
import json
from pathlib import Path
from unittest.mock import patch

from compcrc.config import load_config
from compcrc.datasets import get_adapter
from compcrc.runtime.local_standard import load_runtime
from compcrc.runtime.model_outputs import LocalModel
from compcrc.runtime.output_cache import OutputCache, output_identity


def main():
    results = []
    for dataset, config_path, layer in (("mmlu", "config/compcrc/mmlu_local.json", "L1"),
                                        ("gsm8k", None, "L1")):
        config = load_config(dataset, config_path)
        adapter = get_adapter(dataset, versions=config.values["versions"])
        split = config.values["splits"]["pool_source"]
        samples = adapter.load(config.source_path(split), source_split=split)[:10]
        model = LocalModel(config, layer, load_runtime(config))
        model.prepare()
        cache = OutputCache(config.path("cache/compcrc"))
        hits = []
        with patch.object(LocalModel, "__enter__", side_effect=AssertionError("unexpected model load")), \
             patch.object(LocalModel, "generate", side_effect=AssertionError("unexpected inference")), \
             patch.object(LocalModel, "score_letters", side_effect=AssertionError("unexpected forward")):
            for sample in samples:
                identity = output_identity(model, sample, adapter)
                record = cache.get(identity, sample, adapter)
                hits.append(record is not None)
        results.append({"dataset": dataset, "layer": layer, "hits": sum(hits), "total": len(hits)})
    assert all(row["hits"] == row["total"] == 10 for row in results)
    print(json.dumps({"status": "PASS", "new_inference": False, "results": results}))


if __name__ == "__main__":
    main()
