"""Auditable restricted-label scoring for MMLU choice outputs."""
import math
from compcrc.datasets import stable_hash
from compcrc.scoring.confidence import ConfidenceResult


def restricted_probabilities(logits, letters):
    if list(logits) != list(letters) or any(type(v) not in (int, float) or not math.isfinite(v) for v in logits.values()):
        raise ValueError("Expected finite logits in canonical label order")
    maximum = max(logits.values())
    weights = [math.exp(logits[k] - maximum) for k in letters]
    total = math.fsum(weights)
    return dict(zip(letters, (v / total for v in weights)))


def validate_evidence(evidence, letters, prompt):
    if not isinstance(evidence, dict) or set(evidence) != {"prompt_hash", "token_ids", "logits"}:
        raise ValueError("Restricted scoring requires prompt, token IDs and raw logits evidence")
    ids = evidence["token_ids"]
    if list(ids) != list(letters) or any(type(v) is not int or v < 0 for v in ids.values()) or len(set(ids.values())) != len(letters):
        raise ValueError("Label tokens must be distinct single continuation tokens")
    if evidence["prompt_hash"] != stable_hash(prompt):
        raise ValueError("Scoring prompt evidence mismatch")
    return restricted_probabilities(evidence["logits"], letters)


def protocol_confidence(adapter, sample, raw, parsed, complete, evidence, ids, logprobs, finish):
    if finish != "choice":
        raise ValueError("Choice-logits adapter requires next-position choice scoring")
    probs = validate_evidence(evidence, "ABCD", adapter.build_prompt(sample))
    answer = max(probs, key=probs.get)
    if raw != answer or ids != [evidence["token_ids"][answer]] or logprobs != [math.log(probs[answer])]:
        raise ValueError("Choice output does not match restricted logits argmax")
    return ConfidenceResult(probs[answer], "ok", 1, adapter.PROBABILITY_SOURCE,
                            adapter.VERSIONS["confidence"])


def label_token_ids(tokenizer, rendered, letters):
    """Match exactly the immediate letter continuation; never guess a token ID."""
    prefix = tokenizer(rendered, add_special_tokens=False).input_ids
    result = {}
    for letter in letters:
        candidate = tokenizer(rendered + letter, add_special_tokens=False).input_ids
        suffix = candidate[len(prefix):]
        if candidate[:len(prefix)] != prefix or len(suffix) != 1:
            raise ValueError(f"{letter} must be a single next-position continuation token")
        result[letter] = suffix[0]
    if len(set(result.values())) != len(letters):
        raise ValueError("Letter continuation token IDs must be distinct")
    return result
