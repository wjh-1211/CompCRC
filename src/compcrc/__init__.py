"""Public interfaces for the model-independent CompCRC components."""

from compcrc.core.certification import (
    CertificationResult,
    FrozenPolicy,
    StageCertification,
    StageData,
    certify_cascade,
)
from compcrc.core.crc import CRCResult, certify
from compcrc.execution.cascade import ModelOutput, standard_cascade
from compcrc.execution.costs import CostModel
from compcrc.execution.fallback import FinalAnswer, select_answer
from compcrc.execution.simulation import SimulationResult, simulate_cascade
from compcrc.baselines.route_baseline import RoutePolicy, calibrate_route_only
from compcrc.core.routing import RoutingResult, route_cascade, route_gated_cascade
from compcrc.core.search import SearchEvaluation, SearchResult, search_threshold
from compcrc.core.stage import StageResult, evaluate_stage

__all__ = [
    "ModelOutput", "CostModel", "FinalAnswer", "SimulationResult", "RoutePolicy",
    "standard_cascade", "select_answer", "simulate_cascade", "calibrate_route_only",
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

from compcrc.core.allocation import Allocation, RULES, allocate_local_budgets
from compcrc.core.allocation_stats import AllocationStats, allocation_stats
from compcrc.core.candidate import FrozenCandidate, CandidatePool
from compcrc.core.candidate_builder import build_candidate_pool
from compcrc.core.joint_search import joint_search
from compcrc.core.screening import screen_candidate
from compcrc.core.threshold_grid import threshold_grid, threshold_grids

__all__ += ["Allocation", "RULES", "allocate_local_budgets", "AllocationStats", "allocation_stats",
            "FrozenCandidate", "CandidatePool", "build_candidate_pool", "joint_search",
            "screen_candidate", "threshold_grid", "threshold_grids"]

from compcrc.core.selection import SelectionResult, SelectionScore, select_candidate
from compcrc.core.certification import certify_selected, certification_diagnostics
from compcrc.execution.deployment import DeploymentDecision, decide_deployment, simulate_deployment
from compcrc.execution.evaluation import evaluate_test

__all__ += ["SelectionResult", "SelectionScore", "select_candidate", "certify_selected",
            "certification_diagnostics", "DeploymentDecision", "decide_deployment",
            "simulate_deployment", "evaluate_test"]
