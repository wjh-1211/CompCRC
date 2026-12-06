"""Immutable policy snapshots and content-addressed D_alloc candidates."""

from dataclasses import dataclass
import json
from pathlib import Path

from compcrc.core.routing import _three, _thresholds
from compcrc.core.screening import validate_budgets
from compcrc.datasets import stable_hash


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class FrozenPolicy:
    """Candidate snapshot and expected independent certification splits."""

    candidate_id: str
    candidate_hash: str
    split_hashes: tuple[str, ...]
    thresholds: tuple[float, ...]
    local_budgets: tuple[float, ...]
    global_budget: float

    def __post_init__(self):
        object.__setattr__(self, "candidate_id", _identifier(self.candidate_id, "candidate_id"))
        object.__setattr__(self, "candidate_hash", _identifier(self.candidate_hash, "candidate_hash"))
        hashes = tuple(_identifier(value, f"split_hashes[{i}]")
                       for i, value in enumerate(_three(self.split_hashes, "split_hashes")))
        if len(set(hashes)) != 3:
            raise ValueError("split_hashes must identify three distinct certification sets")
        object.__setattr__(self, "split_hashes", hashes)
        object.__setattr__(self, "thresholds", _thresholds(self.thresholds, "thresholds"))
        budgets, global_budget = validate_budgets(self.local_budgets, self.global_budget)
        object.__setattr__(self, "local_budgets", budgets)
        object.__setattr__(self, "global_budget", global_budget)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class FrozenCandidate:
    """Audit data is canonical JSON: immutable even at nested levels.

    to_dict() produces a detached editable export. Certification gets the same
    thresholds/budgets and content ID through the existing FrozenPolicy type.
    """

    rule: str
    thresholds: tuple[float, ...]
    local_budgets: tuple[float, ...]
    global_budget: float
    audit_json: str

    def __post_init__(self):
        from compcrc.core.allocation import RULES
        if self.rule not in RULES:
            raise ValueError("Unknown allocation rule")
        object.__setattr__(self, "thresholds", _thresholds(self.thresholds, "thresholds"))
        budgets, alpha = validate_budgets(self.local_budgets, self.global_budget)
        object.__setattr__(self, "local_budgets", budgets)
        object.__setattr__(self, "global_budget", alpha)
        audit = json.loads(self.audit_json)
        if not isinstance(audit, dict):
            raise ValueError("audit must be an object")
        object.__setattr__(self, "audit_json", canonical_json(audit))

    def payload(self):
        return {"version": "compcrc-candidate-v1", "rule": self.rule,
                "thresholds": list(self.thresholds), "local_budgets": list(self.local_budgets),
                "global_budget": self.global_budget, "audit": json.loads(self.audit_json)}

    @property
    def candidate_hash(self):
        return stable_hash(self.payload())

    @property
    def candidate_id(self):
        return "candidate-" + self.candidate_hash

    def to_dict(self):
        return {**self.payload(), "candidate_id": self.candidate_id,
                "candidate_hash": self.candidate_hash}

    @classmethod
    def from_dict(cls, raw):
        candidate = cls(raw["rule"], raw["thresholds"], raw["local_budgets"],
                        raw["global_budget"], canonical_json(raw["audit"]))
        if candidate.to_dict() != raw:
            raise ValueError("Candidate content/hash/schema mismatch")
        return candidate

    def certification_policy(self, split_hashes):
        return FrozenPolicy(self.candidate_id, self.candidate_hash, split_hashes,
                            self.thresholds, self.local_budgets, self.global_budget)


@dataclass(frozen=True)
class CandidatePool:
    candidates: tuple[FrozenCandidate, ...]
    excluded_json: str
    provenance_json: str

    def __post_init__(self):
        from compcrc.core.allocation import RULES
        candidates = tuple(self.candidates)
        excluded = json.loads(self.excluded_json)
        rules = [c.rule for c in candidates] + [row["rule"] for row in excluded]
        if not rules or len(rules) != len(set(rules)) or not set(rules) <= set(RULES):
            raise ValueError("Pool must account for each declared allocation rule exactly once")
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "excluded_json", canonical_json(excluded))
        object.__setattr__(self, "provenance_json", canonical_json(json.loads(self.provenance_json)))

    def payload(self):
        return {"version": "compcrc-candidate-pool-v1",
                "candidates": [c.to_dict() for c in self.candidates],
                "excluded": json.loads(self.excluded_json),
                "provenance": json.loads(self.provenance_json)}

    def to_dict(self):
        payload = self.payload()
        return {**payload, "pool_hash": stable_hash(payload)}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(canonical_json(self.to_dict()) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        pool = cls(tuple(FrozenCandidate.from_dict(c) for c in raw["candidates"]),
                   canonical_json(raw["excluded"]), canonical_json(raw["provenance"]))
        if pool.to_dict() != raw:
            raise ValueError("Pool content/hash/schema mismatch")
        return pool
