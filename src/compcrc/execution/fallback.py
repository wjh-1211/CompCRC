"""Cascade-end answer selection, separate from certification-failure policy."""

from dataclasses import dataclass

from compcrc.execution.cascade import ModelOutput
from compcrc.core.routing import _three


@dataclass(frozen=True)
class FinalAnswer:
    output: ModelOutput | None
    source_stage: int | None
    cascade_end_fallback: bool


def select_answer(outputs, *, accepted_stage: int | None) -> FinalAnswer:
    """Choose the accepted answer or highest-confidence already generated one.

    Ties choose L1 before L2 before L3. Failed parses stay eligible with their
    protocol score (usually zero); selection does not create a hidden gate.
    No model is called here and a fallback is never a stage acceptance.
    """
    values = _three(outputs, "outputs")
    if any(not isinstance(output, ModelOutput) for output in values):
        raise ValueError("Three evaluated ModelOutput records are required")
    if accepted_stage is not None and (type(accepted_stage) is not int or accepted_stage not in range(3)):
        raise ValueError("accepted_stage must be 0, 1, 2 or None")
    source = (max(range(3), key=lambda k: values[k].confidence)
              if accepted_stage is None else accepted_stage)
    return FinalAnswer(values[source], source, accepted_stage is None)


def certification_failure_answer():
    """No deployed policy: abstain without invoking any model."""
    return FinalAnswer(None, None, False)
