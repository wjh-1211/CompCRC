"""Single-model RQ1 reference: exactly one call and one final answer per query."""

from compcrc.execution.ordered_cascade import simulate_ordered


def simulate_single_model(outputs, costs, *, sample_ids, model_index):
    return simulate_ordered(outputs, costs, sample_ids=sample_ids,
                            order=(model_index,), thresholds=())
