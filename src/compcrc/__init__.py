"""Public interfaces for the model-independent CompCRC components."""

from compcrc.core.certification import (
    CertificationResult,
    FrozenPolicy,
    StageCertification,
    StageData,
    certify_cascade,
)
from compcrc.core.crc import CRCResult, certify
from compcrc.core.routing import RoutingResult, route_cascade, route_gated_cascade
from compcrc.core.search import SearchEvaluation, SearchResult, search_threshold
from compcrc.core.stage import StageResult, evaluate_stage

__all__ = [
    "CRCResult",
    "CertificationResult",
    "FrozenPolicy",
    "RoutingResult",
    "SearchEvaluation",
    "SearchResult",
    "StageCertification",
    "StageData",
    "StageResult",
    "certify",
    "certify_cascade",
    "evaluate_stage",
    "route_cascade",
    "route_gated_cascade",
    "search_threshold",
]
