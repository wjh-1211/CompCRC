"""Shared dataset/model output cache; independent of experiment, policy and alpha."""

from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile

from compcrc.config import DATASET_NAMES
from compcrc.datasets import stable_hash
from .model_outputs import PROBABILITY_SOURCE, evaluate_generation

SCHEMA = "local-model-output-v1"
MODEL_FIELDS = ("model", "layer", "model_identity", "dtype", "torch_version", "transformers_version",
                "generation", "template", "chat_template_sha256", "enable_thinking", "generation_seed", "seed_rule")


def model_protocol(metadata):
    if metadata.get("inference_protocol") == "mmlu-choice-logits-v1":
        fields = ("model", "layer", "model_identity", "dtype", "torch_version",
                  "transformers_version", "template", "chat_template_sha256",
                  "enable_thinking", "chat_template_date", "inference_protocol")
    else:
        fields = MODEL_FIELDS
    return deepcopy({key: metadata[key] for key in fields})


def output_identity(model, sample, adapter):
    return {"schema": SCHEMA, "dataset": sample.dataset, "sample_id": sample.sample_id,
            "content_hash": sample.content_hash, "gold": sample.gold,
            "model_protocol": model_protocol(model.metadata),
            "backend": f"{type(model).__module__}.{type(model).__qualname__}",
            "record_identity": model.record_identity(sample, adapter),
            "versions": dict(adapter.VERSIONS), "probability_source": getattr(adapter, "PROBABILITY_SOURCE", PROBABILITY_SOURCE)}


def validate_record(body, identity, sample, adapter):
    """Recompute parsing/error/confidence, rather than trusting saved derived fields."""
    for key, expected in (("dataset", sample.dataset), ("sample_id", sample.sample_id),
                          ("content_hash", sample.content_hash), ("gold", sample.gold),
                          ("versions", adapter.VERSIONS)):
        if identity[key] != expected:
            raise ValueError(f"Cache identity mismatch: {key}")
    if not isinstance(body["raw_output"], str):
        raise ValueError("Cached raw output must be text")
    ids, probabilities = body["token_ids"], body["token_logprobs"]
    if any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Invalid cached token IDs")
    if any(type(value) not in (int, float) or math.isnan(value) or value > 0 for value in probabilities):
        raise ValueError("Missing or invalid cached raw probabilities")
    result = evaluate_generation(
        adapter=adapter, sample=sample, raw_output=body["raw_output"], token_ids=ids,
        token_logprobs=probabilities, finish_reason=body["finish_reason"],
        metadata=identity["record_identity"], protocol_evidence=body.get("protocol_evidence"),
    )
    if result.metadata != body:
        raise ValueError("Cached output metadata/labels/confidence do not match the current protocol")
    return result


def encode_body(body):
    return {**body, "token_logprobs": ["-inf" if value == -math.inf else value for value in body["token_logprobs"]]}


def decode_body(body):
    return {**body, "token_logprobs": [-math.inf if value == "-inf" else value for value in body["token_logprobs"]]}


class OutputCache:
    def __init__(self, root):
        self.root = Path(root)

    def path(self, identity):
        dataset = identity["dataset"]
        if dataset not in DATASET_NAMES:
            raise ValueError(f"Unsupported cache dataset: {dataset}")
        key = stable_hash(identity)
        model_key = stable_hash(identity["model_protocol"])
        return self.root / dataset / "outputs" / model_key / key[:2] / f"{key}.json"

    def remember_sample(self, sample):
        """Store only selected questions; never select samples from this folder."""
        if sample.dataset not in DATASET_NAMES:
            raise ValueError(f"Unsupported cache dataset: {sample.dataset}")
        if stable_hash(sample.input_content) != sample.content_hash:
            raise ValueError("Sample content hash mismatch")
        payload = {"dataset": sample.dataset, "sample_id": sample.sample_id,
                   "content_hash": sample.content_hash, "input_content": sample.input_content,
                   "gold": sample.gold, "source_split": sample.source_split,
                   "source_row": sample.source_row, "prompt_version": sample.prompt_version,
                   "evaluator_version": sample.evaluator_version}
        path = self.root / sample.dataset / "samples" / f"{sample.content_hash}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def get(self, identity, sample, adapter):
        path = self.path(identity)
        if not path.exists():
            return None
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            if (set(envelope) != {"identity", "body", "body_hash"} or envelope["identity"] != identity
                    or envelope["body_hash"] != stable_hash(envelope["body"])):
                raise ValueError("Cache identity or payload checksum mismatch")
            return validate_record(decode_body(envelope["body"]), identity, sample, adapter)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid output cache {path}: {exc}") from exc

    def put(self, identity, record, sample, adapter):
        validate_record(record.metadata, identity, sample, adapter)
        self.remember_sample(sample)
        body = encode_body(record.metadata)
        payload = {"identity": identity, "body": body, "body_hash": stable_hash(body)}
        path = self.path(identity)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Only completed records become visible. Interruptions cannot leave a
        # partially written file at the cache key.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            try:
                json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
                stream.flush()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)

    def import_current_runs(self, run_root, model, samples, adapter):
        """Audit current runner logs with full model metadata; never legacy overlays.

        RUNNING/failed runs may contain completed records. Incomplete trailing
        JSONL lines are skipped; missing or incompatible evidence is counted.
        """
        wanted = {sample.sample_id: sample for sample in samples}
        imported = skipped = 0
        for report_path in sorted(Path(run_root).glob("*/report.json")):
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                entries = [entry for entry in report["models"] if entry.get("layer") == model.layer]
                if not entries or model_protocol(entries[0]) != model_protocol(model.metadata):
                    continue
                log = report_path.parent / "generations.jsonl"
                if not log.exists():
                    continue
                with log.open(encoding="utf-8") as stream:
                    for line in stream:
                        try:
                            raw = json.loads(line)
                            if raw.get("layer") != model.layer or raw.get("sample_id") not in wanted:
                                continue
                            sample = wanted[raw["sample_id"]]
                            identity = output_identity(model, sample, adapter)
                            if self.get(identity, sample, adapter) is not None:
                                continue
                            body = {key: value for key, value in raw.items() if key != "layer"}
                            record = validate_record(decode_body(body), identity, sample, adapter)
                            self.put(identity, record, sample, adapter)
                            imported += 1
                        except (KeyError, TypeError, ValueError):
                            skipped += 1
            except (KeyError, TypeError, ValueError):
                skipped += 1
        return {"imported": imported, "skipped": skipped}
