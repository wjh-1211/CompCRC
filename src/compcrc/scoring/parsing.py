"""Deterministic, ambiguity-aware four-choice parsing and error labels."""

from dataclasses import dataclass
import re
from typing import Mapping

PARSER_VERSION = "choice-parser-v2"
EVALUATOR_VERSION = "multiple-choice-v1"
CHOICES = frozenset("ABCD")


@dataclass(frozen=True)
class ChoiceResult:
    raw_output: str
    answer: str | None
    status: str
    version: str = PARSER_VERSION


@dataclass(frozen=True)
class ChoiceEvaluation:
    parsed: ChoiceResult
    gold: str
    correct: bool
    error: bool
    version: str = EVALUATOR_VERSION


def _normalize_text(value: str) -> str:
    return " ".join(value.strip().rstrip(".!。！").casefold().split())


def parse_choice(raw_output: str, *, choices: Mapping[str, str] | None = None) -> ChoiceResult:
    """Accept explicit uppercase choice answers or an exact option-text answer.

    Distinct standalone letters are ambiguous, even if one is marked 'final'.
    This deliberately rejects explanations enumerating conflicting options.
    A letter must stand alone, start an option-style answer, or follow an
    answer/option/choice marker. Option text is compared in full.
    """
    if not isinstance(raw_output, str):
        raise ValueError("raw_output must be a string")
    text = raw_output.strip()
    if not text:
        return ChoiceResult(raw_output, None, "empty")
    if choices is not None and (set(choices) != CHOICES or any(not isinstance(v, str) for v in choices.values())):
        raise ValueError("choices must contain four A/B/C/D string option fields")
    if choices is not None:
        normalized = _normalize_text(text)
        answers = {key for key, option in choices.items() if option.strip() and _normalize_text(option) == normalized}
        if len(answers) > 1:
            return ChoiceResult(raw_output, None, "ambiguous")
        if answers:
            return ChoiceResult(raw_output, next(iter(answers)), "parsed")
    # Normalize paired Markdown emphasis without choosing an answer from an
    # explanation. Distinct option letters remain ambiguous after normalization.
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    # Uppercase only prevents the English article 'a' from becoming option A.
    letters = set(re.findall(r"(?<![\w])([ABCD])(?![\w])", text))
    if len(letters) > 1:
        return ChoiceResult(raw_output, None, "ambiguous")
    explicit = (
        re.fullmatch(r"[\s(*]*[ABCD][\s).!*]*", text)
        or re.match(r"^\(?[ABCD][.)：:]\s", text)
        or re.search(r"(?i:\b(?:final\s+answer|correct\s+answer|answer|option|choice)\s*(?:is\s*)?[:=：]?\s*)\(?[ABCD]\b", text)
    )
    if letters and explicit:
        return ChoiceResult(raw_output, next(iter(letters)), "parsed")
    return ChoiceResult(raw_output, None, "no_answer")


def evaluate_choice(raw_output: str, gold: str, *, choices: Mapping[str, str] | None = None) -> ChoiceEvaluation:
    if not isinstance(gold, str) or gold not in CHOICES:
        raise ValueError("gold must be one of A/B/C/D; dataset adapters must map native labels explicitly")
    parsed = parse_choice(raw_output, choices=choices)
    correct = parsed.status == "parsed" and parsed.answer == gold
    return ChoiceEvaluation(parsed, gold, correct, not correct)
