"""MMLU CSV loading and prompt/evaluation delegation."""

import csv
from pathlib import Path

from . import Sample, make_sample, validate_unique
from compcrc.scoring.confidence import CONFIDENCE_VERSION, geometric_confidence
from compcrc.scoring.parsing import PARSER_VERSION, evaluate_choice

ADAPTER_VERSION = "mmlu-v1"
PROMPT_VERSION = "mmlu-choice-prompt-v2"
EVALUATOR_VERSION = "multiple-choice-v1"
CHOICES = "ABCD"
VERSIONS = {"adapter": ADAPTER_VERSION, "prompt": PROMPT_VERSION,
            "evaluator": EVALUATOR_VERSION, "parser": PARSER_VERSION,
            "confidence": CONFIDENCE_VERSION}


def load(path: str | Path, *, source_split: str) -> tuple[Sample, ...]:
    """Load all rows strictly, retaining CSV row provenance (header is row 1)."""
    path = Path(path)
    samples = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        required = {"prompt", "A", "B", "C", "D", "answer"}
        if fields is None or len(set(fields)) != len(fields) or not required <= set(fields) or set(fields) - required - {""}:
            raise ValueError(f"Invalid MMLU CSV header: {path}: {fields!r}")
        for row_index, row in enumerate(reader, 2):
            if None in row or any(row.get(key) is None for key in required):
                raise ValueError(f"Malformed MMLU CSV row: {path}:{row_index}")
            question = row["prompt"].strip()
            choices = {key: row[key].strip() for key in CHOICES}
            label = row["answer"].strip().upper()
            if not question or label not in CHOICES or len(label) != 1:
                raise ValueError(f"Invalid MMLU question/options/gold: {path}:{row_index}")
            samples.append(make_sample(
                dataset="mmlu", source_split=source_split, source_row=row_index,
                input_content={"question": question, "choices": choices}, gold=label,
                prompt_version=PROMPT_VERSION, evaluator_version=EVALUATOR_VERSION,
                metadata={"source_path": str(path), "source_row_id": row.get("", str(row_index - 2)), "adapter_version": ADAPTER_VERSION,
                          "empty_choices": tuple(key for key, value in choices.items() if not value)},
            ))
    validate_unique(samples)
    return tuple(samples)


def build_prompt(sample: Sample) -> str:
    """Use the same explicit single-letter answer contract for all three models."""
    if sample.dataset != "mmlu" or sample.prompt_version != PROMPT_VERSION:
        raise ValueError("MMLU prompt requires the matching dataset and prompt version")
    question = sample.input_content["question"]
    choices = sample.input_content["choices"]
    instruction = (
        "Answer the multiple-choice question. Reply with exactly one uppercase letter: A, B, C, or D. "
        "Do not include explanations, option text, or Markdown formatting.\n\n"
    )
    return instruction + f"Question: {question}\n" + "".join(
        f"{key}. {choices[key]}\n" for key in CHOICES
    ) + "Reply with only the answer letter:"


def evaluate(raw_output: str, sample: Sample):
    return evaluate_choice(raw_output, sample.gold, choices=sample.input_content["choices"])


def confidence(*, token_logprobs, parsed, complete: bool, probability_source: str):
    return geometric_confidence(
        token_logprobs=token_logprobs, parsed=parsed, complete=complete,
        probability_source=probability_source,
    )
