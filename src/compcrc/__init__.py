"""Public interfaces for the model-independent CompCRC components."""

from .certification import (
    CertificationResult,
    FrozenPolicy,
    StageCertification,
    StageData,
    certify_cascade,
)
from .crc import CRCResult, certify
from .routing import RoutingResult, route_cascade, route_gated_cascade
from .search import SearchEvaluation, SearchResult, search_threshold
from .stage import StageResult, evaluate_stage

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
