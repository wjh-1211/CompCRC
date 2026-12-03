"""Dataset-independent sample identity and explicit adapter selection."""

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping

from compcrc.config import DATASET_NAMES


def stable_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Sample:
    """Gold-independent identity, with physical provenance kept separately.

    input_content contains only model-visible task content. Neither file paths,
    labels nor experiment split assignments may contribute to sample identity.
    """

    sample_id: str
    dataset: str
    source_split: str
    source_row: int
    content_hash: str
    input_content: Mapping[str, Any]
    gold: Any
    prompt_version: str
    evaluator_version: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


def make_sample(
    *, dataset: str, source_split: str, source_row: int,
    input_content: Mapping[str, Any], gold: Any, prompt_version: str,
    evaluator_version: str, metadata: Mapping[str, Any] | None = None,
) -> Sample:
    """Build identity from canonical task content; exclude gold and source path."""
    if not dataset or not source_split or type(source_row) is not int or source_row < 1:
        raise ValueError("dataset, source split, and a positive source row are required")
    if not prompt_version or not evaluator_version or not input_content:
        raise ValueError("sample content and prompt/evaluator versions are required")
    content_hash = stable_hash(input_content)
    return Sample(
        f"{dataset}:{content_hash}", dataset, source_split, source_row,
        content_hash, dict(input_content), gold, prompt_version,
        evaluator_version, dict(metadata or {}),
    )


def validate_unique(samples) -> None:
    """Reject duplicate IDs or content, including copies in different files."""
    ids = {}
    contents = {}
    dataset = None
    for sample in samples:
        if dataset is None:
            dataset = sample.dataset
        if sample.dataset != dataset:
            raise ValueError("Cannot combine different datasets in one sample pool")
        if stable_hash(sample.input_content) != sample.content_hash:
            raise ValueError(f"Content fingerprint mismatch for {sample.sample_id}")
        if sample.sample_id in ids or sample.content_hash in contents:
            previous = ids.get(sample.sample_id) or contents[sample.content_hash]
            raise ValueError(
                f"Duplicate sample ID/content: {previous.source_split}:{previous.source_row} "
                f"and {sample.source_split}:{sample.source_row} ({sample.sample_id})"
            )
        ids[sample.sample_id] = sample
        contents[sample.content_hash] = sample


def get_adapter(dataset: str, *, versions: Mapping[str, str] | None = None):
    """Import only the requested concrete adapter; no data/model I/O at import."""
    if dataset not in DATASET_NAMES:
        raise ValueError(f"Unknown dataset: {dataset!r}")
    if dataset == "mmlu":
        from . import mmlu
        if versions is not None and dict(versions) != mmlu.VERSIONS:
            raise ValueError("Configured versions do not match the implemented MMLU adapter/prompt/evaluator/parser/confidence")
        return mmlu
    raise NotImplementedError(f"Dataset adapter {dataset!r} is not ready; scheduled in CMP-G")
