"""Fixed-reference-error / flow-only iteration, on D_alloc exclusively.

This restores the selected legacy construction order, not the alternative
simultaneous p/e fixed-point method. Non-convergence is recorded, not screened.
"""

from dataclasses import asdict, dataclass
import json

from compcrc.core.allocation import RULES, allocate_local_budgets
from compcrc.core.crc import _unit_interval
from compcrc.core.allocation_stats import allocation_stats
from compcrc.core.candidate import CandidatePool, FrozenCandidate, canonical_json
from compcrc.core.joint_search import joint_search
from compcrc.core.routing import _three
from compcrc.core.threshold_grid import threshold_grids
from compcrc.datasets import stable_hash
from compcrc.execution.costs import CostModel

PROTOCOL = "fixed_dalloc_reference_error_flow_iteration_v1"


@dataclass(frozen=True)
class RuleBuildResult:
    candidate: FrozenCandidate | None
    reason: str | None
    history_json: str


def build_rule_candidate(*, rule, outputs, sample_ids, costs, reference,
                         grids, global_alpha, settings, search_settings, provenance, progress=None,
                         objective='min_cost'):
    """Pure single-rule kernel; public pool entry binds inputs to D_alloc IDs."""
    ref_stats = allocation_stats(reference)
    if not ref_stats.valid:
        return RuleBuildResult(None, "invalid_reference_zero_accept", "[]")
    p = ref_stats.arrival_rates
    e_ref = ref_stats.accepted_error_rates
    history = []
    converged = False
    stop_reason = "max_rounds"

    def search_once(phase):
        if progress:
            label = f'迭代 {len(history) + 1}/{settings["refine_rounds"]}' if phase == 'refine' else '最终搜索'
            progress(f'{label}：开始分配预算并搜索阈值')
        allocation = allocate_local_budgets(global_alpha, p, e_ref, costs.weights,
                                             settings["eta"], rule, settings["p_floor"])
        search = joint_search(outputs, grids, costs, sample_ids=sample_ids,
                              local_budgets=allocation.local_budgets, global_budget=global_alpha,
                              reference=reference, rho_max=settings["rho_max"], objective=objective)
        if progress:
            progress(f'{label}：搜索完成，可行组合 {search.feasible_count}/{search.enumerated_count}')
        row = {"phase": phase, "p_input": p, "e_ref": e_ref,
               "allocation": asdict(allocation), "thresholds": search.thresholds,
               "enumerated_count": search.enumerated_count, "feasible_count": search.feasible_count,
               "rejection_counts": dict(search.rejection_counts)}
        history.append(row)
        if search.selected is None:
            row["stop_reason"] = "no_feasible_combination"
            return allocation, search, None, None
        stats = allocation_stats(search.selected)
        delta = tuple(abs(a - b) for a, b in zip(p, stats.arrival_rates))
        row.update({"p_output": stats.arrival_rates, "actual_stats": asdict(stats), "flow_delta": delta})
        return allocation, search, stats, delta

    for iteration in range(settings["refine_rounds"]):
        allocation, search, stats, delta = search_once("refine")
        if stats is None:
            return RuleBuildResult(None, "no_feasible_combination", canonical_json(history))
        if max(delta) <= search_settings["stopping_tolerance"]:
            converged = True
            stop_reason = "flow_tolerance"
            history[-1]["stop_reason"] = stop_reason
            # The old loop breaks before assigning next_p.
            break
        history[-1]["stop_reason"] = "max_rounds" if iteration == settings["refine_rounds"] - 1 else "continue"
        p = stats.arrival_rates
    # Always allocate and search again, including after early stopping.
    allocation, search, stats, delta = search_once("final")
    if stats is None:
        return RuleBuildResult(None, "no_feasible_combination", canonical_json(history))
    history[-1]["stop_reason"] = "final_search"
    audit = {"protocol": PROTOCOL, "converged": converged, "stop_reason": stop_reason,
             "final_flow_delta": delta, "final_flow_close": max(delta) <= search_settings["stopping_tolerance"],
             "reference_stats": asdict(ref_stats), "final_stats": asdict(stats),
             "allocation": asdict(allocation), "history": history, "provenance": provenance,
             "method_difference": "e_ref fixed; final flow mismatch/non-convergence does not invalidate feasibility"}
    if objective == 'max_accuracy':
        audit['objective'] = 'max_accuracy_then_min_cost_then_threshold_tuple'
    return RuleBuildResult(FrozenCandidate(rule, search.thresholds, allocation.local_budgets,
                                          global_alpha, canonical_json(audit)), None, canonical_json(history))


def build_candidate_pool(*, manifest, sample_ids, outputs, route_policy, config, global_alpha, route_thresholds=None, progress=None,
                         objective='min_cost', rules=None):
    """Accept exactly manifest D_alloc; no other split outputs are accepted."""
    global_alpha = _unit_interval(global_alpha, "global_alpha")
    if objective not in {'min_cost', 'max_accuracy'}:
        raise ValueError('Unknown candidate construction objective')
    rules = RULES if rules is None else tuple(rules)
    if not rules or len(rules) != len(set(rules)) or not set(rules) <= set(RULES):
        raise ValueError('Expected a nonempty distinct subset of allocation rules')
    ids = tuple(sample_ids)
    expected = tuple(manifest.splits["D_alloc"])
    if len(ids) != len(set(ids)) or len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError("Candidate inputs must contain exactly the manifest D_alloc IDs")
    if config.dataset != manifest.dataset or route_policy.dataset != manifest.dataset:
        raise ValueError("Candidate config, manifest and Route-only datasets must match")
    if route_policy.route_split_hash != manifest.split_hash("D_route"):
        raise ValueError("Reference policy must be frozen on this manifest D_route")
    settings = config.values["allocator"]
    search_settings = config.values["threshold_search"]
    required = {"initial_flow": "dalloc_route_arrivals", "reference_rule": "frozen_route_only",
                "reference_error_source": "dalloc_route_accepted", "stopping_rule": "max_absolute_flow_delta"}
    if any(settings.get(key) != value for key, value in required.items()):
        raise ValueError("Unsupported or unresolved candidate construction protocol")
    if search_settings["tie_break"] != "threshold_tuple_ascending":
        raise ValueError("Candidate tie-break must be threshold_tuple_ascending")
    # Normalize once to manifest order, copying all mutable input containers.
    stages = tuple(tuple(stage) for stage in _three(outputs, "outputs"))
    if any(len(stage) != len(ids) for stage in stages):
        raise ValueError("Each output stage must match D_alloc IDs")
    index = {sample_id: i for i, sample_id in enumerate(ids)}
    stages = tuple(tuple(stage[index[sample_id]] for sample_id in expected) for stage in stages)
    costs = CostModel.from_config(config)
    reference = route_policy.simulate(stages, costs, sample_ids=expected)
    grids = threshold_grids(tuple(tuple(v.confidence for v in stage) for stage in stages),
                            grid_size=search_settings["grid_size"])
    # Current raw and CRC scores are the same token confidence. Dual gates
    # are exactly confidence >= max(route_threshold, candidate_threshold).
    # Search that effective domain with the existing exhaustive kernel.
    if route_thresholds is not None:
        from compcrc.core.routing import _thresholds
        route_thresholds = _thresholds(route_thresholds, "route_thresholds")
        grids = tuple(tuple(sorted({max(t, gate) for t in grid}))
                      for grid, gate in zip(grids, route_thresholds))
    provenance = {"dataset": manifest.dataset, "manifest_hash": manifest.manifest_hash,
                  "dalloc_split_hash": manifest.split_hash("D_alloc"), "sample_ids": expected,
                  "seed": manifest.seed, "config": config.to_dict(), "config_hash": config.config_hash,
                  "route_policy": route_policy.to_dict(), "route_policy_hash": route_policy.policy_hash,
                  "outputs_hash": stable_hash([[asdict(v) for v in stage] for stage in stages]),
                  "grids": grids, "cost_basis": costs.basis, "cost_weights": costs.weights,
                  "global_alpha": global_alpha, "protocol": PROTOCOL,
                  "reference_stats": asdict(allocation_stats(reference))}
    if route_thresholds is not None:
        provenance.update(variant="route_gated_experimental", route_thresholds=route_thresholds,
                          confidence_protocol="raw_equals_crc_token_confidence",
                          effective_threshold_rule="max(route_threshold, crc_threshold)")
    if objective == 'max_accuracy':
        provenance['objective'] = 'max_accuracy_then_min_cost_then_threshold_tuple'
    candidates, excluded = [], []
    for rule_index, rule in enumerate(rules, 1):
        if progress:
            progress(f'[alloc rule {rule_index}/{len(rules)}: {rule}] 开始')
        rule_progress = (lambda message: progress(f'[alloc rule {rule_index}/{len(rules)}: {rule}] {message}')) if progress else None
        result = build_rule_candidate(rule=rule, outputs=stages, sample_ids=expected, costs=costs,
                                      reference=reference, grids=grids, global_alpha=global_alpha,
                                      settings=settings, search_settings=search_settings, provenance=provenance,
                                      progress=rule_progress, objective=objective)
        if progress:
            progress(f'[alloc rule {rule_index}/{len(rules)}: {rule}] ' +
                     ('完成：保留有效候选' if result.candidate is not None else f'排除：{result.reason}'))
        if result.candidate is not None:
            candidates.append(result.candidate)
        else:
            excluded.append({"rule": rule, "reason": result.reason,
                             "history": json.loads(result.history_json)})
    return CandidatePool(tuple(candidates), canonical_json(excluded), canonical_json(provenance))
