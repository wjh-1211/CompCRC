"""Seeded, cache-independent seven-leaf splits and verifiable manifests."""

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from compcrc.datasets import Sample, stable_hash, validate_unique

LEAVES = ("D_route", "D_alloc", "D1", "D2", "D3", "D_rule", "Test")
CAL_CHILDREN = ("D_alloc", "D1", "D2", "D3")
MANIFEST_VERSION = "compcrc-split-v1"


@dataclass(frozen=True)
class SplitSizes:
    route: int = 1500
    alloc: int = 255
    d1: int = 318
    d2: int = 318
    d3: int = 384
    rule: int = 1000
    test: int = 300

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in self.as_dict().values()):
            raise ValueError("All seven split sizes must be positive integers")

    def as_dict(self) -> dict[str, int]:
        return dict(zip(LEAVES, (self.route, self.alloc, self.d1, self.d2, self.d3, self.rule, self.test)))

    @classmethod
    def from_config(cls, config) -> "SplitSizes":
        counts = config.values["splits"]["counts"]
        children = counts["cal_children"]
        return cls(counts["route"], children["alloc"], children["D1"], children["D2"], children["D3"], counts["rule"], counts["test"])


def _source_records(samples: Sequence[Sample]) -> list[dict[str, Any]]:
    """Full pool digest includes labels/provenance; selection never reads gold."""
    return [
        {"sample_id": sample.sample_id, "content_hash": sample.content_hash,
         "source_split": sample.source_split, "source_row": sample.source_row,
         "gold": sample.gold, "prompt_version": sample.prompt_version,
         "evaluator_version": sample.evaluator_version}
        for sample in sorted(samples, key=lambda sample: sample.sample_id)
    ]


@dataclass(frozen=True)
class SplitManifest:
    dataset: str
    seed: int
    sizes: SplitSizes
    source_hashes: Mapping[str, str]
    splits: Mapping[str, tuple[str, ...]]
    members: Mapping[str, Mapping[str, Any]]
    manifest_hash: str
    version: str = MANIFEST_VERSION

    def payload(self) -> dict[str, Any]:
        return {
            "version": self.version, "dataset": self.dataset, "seed": self.seed,
            "counts": self.sizes.as_dict(), "source_hashes": dict(self.source_hashes),
            "splits": {key: list(value) for key, value in self.splits.items()},
            "members": dict(self.members),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload(), "manifest_hash": self.manifest_hash}

    def split_hash(self, name: str) -> str:
        """Distinct hashes suitable for the CRC StageData split contract."""
        if name not in self.splits:
            raise ValueError(f"Unknown split: {name}")
        return stable_hash({"manifest_hash": self.manifest_hash, "split": name, "ids": self.splits[name]})

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    def materialize(self, name: str, pool: Sequence[Sample], test_pool: Sequence[Sample]) -> tuple[Sample, ...]:
        self.verify_sources(pool, test_pool)
        by_id = {sample.sample_id: sample for sample in (*pool, *test_pool)}
        return tuple(by_id[sample_id] for sample_id in self.splits[name])

    def verify_sources(self, pool: Sequence[Sample], test_pool: Sequence[Sample]) -> None:
        expected = DataSplitter(self.sizes, seed=self.seed).split(pool, test_pool)
        if self.to_dict() != expected.to_dict():
            raise ValueError("Manifest/source mismatch: dataset, source content/labels/provenance, or split assignments changed")

    @classmethod
    def load(cls, path: str | Path, *, pool: Sequence[Sample], test_pool: Sequence[Sample]) -> "SplitManifest":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        expected_keys = {"version", "dataset", "seed", "counts", "source_hashes", "splits", "members", "manifest_hash"}
        if not isinstance(raw, dict) or set(raw) != expected_keys or raw["version"] != MANIFEST_VERSION:
            raise ValueError("Invalid split manifest schema/version")
        payload = {key: value for key, value in raw.items() if key != "manifest_hash"}
        if stable_hash(payload) != raw["manifest_hash"]:
            raise ValueError("Manifest hash mismatch")
        if set(raw["counts"]) != set(LEAVES):
            raise ValueError("Manifest must contain all seven leaf counts")
        manifest = cls(
            raw["dataset"], raw["seed"], SplitSizes(*[raw["counts"][name] for name in LEAVES]),
            raw["source_hashes"], {name: tuple(ids) for name, ids in raw["splits"].items()},
            raw["members"], raw["manifest_hash"], raw["version"],
        )
        manifest.verify_sources(pool, test_pool)
        return manifest


class DataSplitter:
    """Shuffle canonical IDs with an explicit seed, independently for Test.

    The caller supplies one development pool and a separate labeled Test source.
    All source contents must be unique, even before selection. Any duplicates
    are reported, never removed according to labels/cache availability.
    """

    def __init__(self, sizes: SplitSizes, *, seed: int):
        if type(seed) is not int:
            raise ValueError("An evidence-backed split seed is required; unresolved seed cannot run an experiment")
        self.sizes = sizes
        self.seed = seed

    def split(self, pool: Sequence[Sample], test_pool: Sequence[Sample]) -> SplitManifest:
        if not pool or not test_pool:
            raise ValueError("Development and independent Test source pools must be non-empty")
        validate_unique((*pool, *test_pool))
        if any(sample.gold is None for sample in (*pool, *test_pool)):
            raise ValueError("All split samples must have gold labels")
        counts = self.sizes.as_dict()
        needed_pool = sum(counts[name] for name in LEAVES if name != "Test")
        if len(pool) < needed_pool or len(test_pool) < counts["Test"]:
            raise ValueError(f"Insufficient samples: development {len(pool)}/{needed_pool}, Test {len(test_pool)}/{counts['Test']}")
        ordered_pool = sorted(pool, key=lambda sample: sample.sample_id)
        ordered_test = sorted(test_pool, key=lambda sample: sample.sample_id)
        random.Random(self.seed).shuffle(ordered_pool)
        random.Random(self.seed).shuffle(ordered_test)
        splits = {}
        offset = 0
        members = {}
        for name in LEAVES:
            selected = ordered_test[:counts[name]] if name == "Test" else ordered_pool[offset:offset + counts[name]]
            if name != "Test":
                offset += counts[name]
            splits[name] = tuple(sample.sample_id for sample in selected)
            for sample in selected:
                members[sample.sample_id] = {
                    "content_hash": sample.content_hash, "source_split": sample.source_split,
                    "source_row": sample.source_row,
                }
        splits["D_cal"] = tuple(sample_id for name in CAL_CHILDREN for sample_id in splits[name])
        source_hashes = {"development": stable_hash(_source_records(pool)), "test": stable_hash(_source_records(test_pool))}
        manifest = SplitManifest(pool[0].dataset, self.seed, self.sizes, source_hashes, splits, members, "")
        return SplitManifest(**{**manifest.__dict__, "manifest_hash": stable_hash(manifest.payload())})
