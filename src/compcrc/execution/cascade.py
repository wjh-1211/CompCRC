"""Fixed standard execution traces; the CRC router owns routing decisions."""

from dataclasses import dataclass

from compcrc.core.crc import _unit_interval
from compcrc.core.routing import RoutingResult, route_cascade


@dataclass(frozen=True)
class ModelOutput:
    """An adapter-evaluated output; error=True always means a wrong answer.

    Missing probabilities must be resolved by the output adapter before this
    boundary. A parsed failure may have answer=None and confidence=0.
    """

    raw_output: str
    answer: str | None
    confidence: float
    error: bool

    def __post_init__(self):
        if not isinstance(self.raw_output, str) or (self.answer is not None and not isinstance(self.answer, str)):
            raise ValueError("Output must preserve raw text and a string answer or None")
        if isinstance(self.confidence, bool):
            raise ValueError("confidence must be a numeric score")
        object.__setattr__(self, "confidence", _unit_interval(self.confidence, "confidence"))
        if type(self.error) is not bool or (self.answer is None and not self.error):
            raise ValueError("error must be boolean; an unparsed answer must be wrong")


@dataclass(frozen=True)
class QueryRoute:
    arrive: tuple[bool, bool, bool]
    accept: tuple[bool, bool, bool]
    accepted_stage: int | None  # zero-based; None means terminal rejection


@dataclass(frozen=True)
class StandardExecution:
    routing: RoutingResult
    queries: tuple[QueryRoute, ...]


def standard_cascade(confidences, thresholds) -> StandardExecution:
    routing = route_cascade(confidences, thresholds)
    queries = tuple(
        QueryRoute(arrive, accept, next((k for k, yes in enumerate(accept) if yes), None))
        for arrive, accept in zip(zip(*routing.arrive), zip(*routing.accept))
    )
    return StandardExecution(routing, queries)
