"""Model-independent confidence results; no dataset-specific hidden policy."""

from dataclasses import dataclass
import math
from typing import Sequence

from compcrc.scoring.parsing import ChoiceResult

CONFIDENCE_VERSION = "token-geometric-mean-v1"


@dataclass(frozen=True)
class ConfidenceResult:
    score: float | None
    status: str
    token_count: int
    probability_source: str
    version: str = CONFIDENCE_VERSION

    @property
    def protocol_satisfied(self) -> bool:
        return self.score is not None


def geometric_confidence(
    *, token_logprobs: Sequence[float | None] | None,
    parsed: ChoiceResult, complete: bool, probability_source: str,
) -> ConfidenceResult:
    """Compute exp(mean(log p)); missing probabilities have no usable score.

    Explicit log(p)= -inf represents p=0 and is valid. NaN, positive infinity,
    and positive log probabilities violate the probability protocol. Generation
    truncation/parse failure produces score zero as required by the protocol;
    zero remains an ordinary threshold-comparable confidence, not a route gate.
    """
    if type(complete) is not bool:
        raise ValueError("complete must explicitly be True or False")
    if not isinstance(probability_source, str) or not probability_source.strip():
        raise ValueError("probability_source must identify the raw generated-token probabilities")
    if not isinstance(parsed, ChoiceResult):
        raise ValueError("parsed must be a ChoiceResult")
    count = 0 if token_logprobs is None else len(token_logprobs)
    if not complete:
        return ConfidenceResult(0.0, "incomplete_generation", count, probability_source)
    if parsed.status != "parsed":
        return ConfidenceResult(0.0, f"parse_{parsed.status}", count, probability_source)
    if token_logprobs is None:
        return ConfidenceResult(None, "missing_logprobs", 0, probability_source)
    if not token_logprobs:
        return ConfidenceResult(None, "empty_tokens", 0, probability_source)
    if any(value is None for value in token_logprobs):
        return ConfidenceResult(None, "missing_logprobs", count, probability_source)
    values = []
    for value in token_logprobs:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Token log probabilities must be real numbers or explicit missing values")
        value = float(value)
        if math.isnan(value) or value > 0:
            raise ValueError("Token log probabilities must be non-positive; NaN/+inf are invalid")
        values.append(value)
    if any(value == -math.inf for value in values):
        return ConfidenceResult(0.0, "zero_probability", count, probability_source)
    # Divide first to avoid overflowing the sum of long, very negative sequences.
    score = math.exp(math.fsum(value / count for value in values))
    return ConfidenceResult(score, "ok", count, probability_source)
