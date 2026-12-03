from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import string
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any

from .types import DatasetBundle, Example, ScoreResult


CHOICES = {"A", "B", "C", "D"}


def stable_hash(value: Any, length: int = 12) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:length]


def example_hash(ex: Example | dict[str, Any]) -> str:
    if isinstance(ex, Example):
        payload = {"q": ex.q, "context": ex.context, "y_true": ex.y_true}
    else:
        payload = {"q": ex.get("q"), "context": ex.get("context", ""), "y_true": ex.get("y_true")}
    return stable_hash(payload, 16)


def _assign_ids(name: str, split_id: str, rows: list[dict[str, Any]]) -> list[Example]:
    examples: list[Example] = []
    for idx, row in enumerate(rows):
        ex = Example(
            id=f"{name}:{split_id}:{idx}:{stable_hash(row, 8)}",
            q=str(row.get("q") or ""),
            y_true=row.get("y_true"),
            context=str(row.get("context") or ""),
            meta=dict(row.get("meta") or {}),
        )
        examples.append(ex)
    return examples


def _select_test_rows(
    all_rows: list[dict[str, Any]],
    *,
    name: str,
    limit: int,
    split_mode: str,
    seed: int,
    exclude_head: int,
    split_prefix: str = "",
) -> tuple[list[dict[str, Any]], str]:
    mode = str(split_mode or "ordered").strip().lower()
    if mode not in {"ordered", "random_extra"}:
        mode = "ordered"
    if mode == "random_extra":
        pool_start = max(0, min(int(exclude_head), len(all_rows)))
        pool = list(all_rows[pool_start:])
        rng = random.Random(int(seed))
        rng.shuffle(pool)
        rows = pool[: max(0, int(limit))]
        sig = stable_hash(rows, 12)
        prefix = f"{split_prefix}_" if split_prefix else ""
        split_id = f"{prefix}random_extra_seed{seed}_exclude{pool_start}_n{len(rows)}_{sig}"
        return rows, split_id
    rows = list(all_rows[: max(0, int(limit))])
    prefix = f"{split_prefix}_" if split_prefix else ""
    return rows, f"{prefix}ordered_head{len(rows)}"


def _normalize_choice_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[\.,;:!?\"'“”‘’（）()\[\]{}]", "", s)
    return s


def _extract_choice_letter(answer_text: str, choices: dict[str, str] | None = None) -> str | None:
    text = (answer_text or "").strip().upper()
    if not text:
        return None
    match = re.search(r"\b([ABCD])\b", text)
    if match:
        return match.group(1)
    if text[0] in CHOICES:
        return text[0]
    if choices:
        norm_answer = _normalize_choice_text(answer_text)
        for letter, option in choices.items():
            norm_option = _normalize_choice_text(option)
            if norm_option and (norm_option in norm_answer or norm_answer in norm_option):
                return letter
    return None


class BaseAdapter:
    name = "base"
    adapter_version = "1"
    provider_kind = "default"
    max_tokens = 120
    temperature = 0.1
    stop: list[str] = ["\n\n\n\n"]

    def __init__(self, repo_root: str):
        self.repo_root = repo_root

    def load_split(
        self,
        split: str,
        *,
        limit: int,
        split_mode: str,
        seed: int,
        exclude_head: int,
    ) -> DatasetBundle:
        raise NotImplementedError

    def score(self, answer_text: str, y_true: Any) -> ScoreResult:
        raise NotImplementedError

    def cache_identity(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "adapter_version": self.adapter_version,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stop": self.stop,
            "use_chat_template": os.environ.get("FGPT_USE_CHAT_TEMPLATE", "1").strip().lower()
            in {"1", "true", "yes"},
        }


class MultipleChoiceAdapter(BaseAdapter):
    def score(self, answer_text: str, y_true: Any) -> ScoreResult:
        if isinstance(y_true, dict):
            label = str(y_true.get("label", "")).strip().upper()
            choices = y_true.get("choices") or {}
        else:
            label = str(y_true).strip().upper()
            choices = {}
        pred = _extract_choice_letter(answer_text, choices)
        correct = bool(label in CHOICES and pred == label)
        return ScoreResult(
            pred=pred or "",
            gold=label,
            correct=correct,
            err=0 if correct else 1,
            metrics={"answer_text": answer_text},
        )


class HellaSwagAdapter(MultipleChoiceAdapter):
    """Adapter for the official HellaSwag JSONL format.

    The public HellaSwag test split is unlabeled, so the shared baseline CLI
    defaults to the labeled validation split (``val``) for reproducible local
    evaluation.  Labels are stored as integer indices 0--3 and are exposed to
    the model runner as the common A--D choice schema.
    """

    name = "hellaswag"
    # Version 2 aligns the shared baseline prompt with
    # ``newplan/fgpt_hella_easy_test.py``.  The runner already prepends
    # ``Context: ...`` for examples with context, so this adapter must not add
    # a second context line of its own.
    adapter_version = "hellaswag-v3-cascade-aligned-choice-prompt-context"
    # Match the HellaSwag cascade generation budget for a protocol-aligned
    # single-model comparison.  The environment override remains available
    # for controlled experiments, and max_tokens is part of the cache key.
    max_tokens = int(os.environ.get("FGPT_HELLASWAG_MAX_TOKENS", "120"))
    # Keep the shared single-model baseline aligned with the HellaSwag
    # cascade, which uses temperature=0.1.  This is part of the adapter
    # identity and therefore creates distinct cache keys from the previous
    # deterministic (temperature=0.0) baseline outputs.
    temperature = 0.1
    stop: list[str] = ["\n\n\n\n"]

    def build_prompt(self, context: str, choices: dict[str, str]) -> str:
        return (
            "Choose the most plausible continuation of the context.\n"
            f"A. {choices.get('A', '').strip()}\n"
            f"B. {choices.get('B', '').strip()}\n"
            f"C. {choices.get('C', '').strip()}\n"
            f"D. {choices.get('D', '').strip()}\n"
            "Answer with only one letter: A, B, C, or D.\n"
            "Answer:"
        )

    def _load_jsonl(self, path: str, *, require_labels: bool = True) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8-sig") as f:
            for line_number, raw_line in enumerate(f, start=1):
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid HellaSwag JSON at {path}:{line_number}: {exc}"
                    ) from exc
                context = str(row.get("ctx") or "").strip()
                endings = row.get("endings")
                source_id = str(row.get("source_id") or "").strip()
                if not context:
                    raise ValueError(f"Missing ctx at {path}:{line_number}")
                if not isinstance(endings, list) or len(endings) != 4:
                    raise ValueError(
                        f"Expected exactly four endings at {path}:{line_number}; got {endings!r}"
                    )
                if not source_id:
                    raise ValueError(f"Missing source_id at {path}:{line_number}")

                raw_label = row.get("label")
                label_index: int | None
                label: str | None
                if raw_label is None or str(raw_label).strip() == "":
                    if require_labels:
                        raise ValueError(
                            "HellaSwag split is unlabeled; use hellaswag_val.jsonl "
                            "for single-model evaluation."
                        )
                    label_index, label = None, None
                else:
                    try:
                        label_index = int(raw_label)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Invalid HellaSwag label at {path}:{line_number}: {raw_label!r}"
                        ) from exc
                    if label_index not in {0, 1, 2, 3}:
                        raise ValueError(
                            f"HellaSwag label must be 0, 1, 2, or 3 at {path}:{line_number}; "
                            f"got {label_index}."
                        )
                    label = "ABCD"[label_index]

                choices = {
                    letter: str(endings[index]).strip()
                    for index, letter in enumerate("ABCD")
                }
                rows.append({
                    "q": self.build_prompt(context, choices),
                    "y_true": {
                        "label": label,
                        "label_index": label_index,
                        "choices": choices,
                    },
                    # Keep context separate so the shared runner prepends it
                    # exactly once, matching the cascade protocol.
                    "context": context,
                    "meta": {
                        "hellaswag_id": row.get("ind"),
                        "source_id": source_id,
                        "activity_label": str(row.get("activity_label") or ""),
                        "split": str(row.get("split") or ""),
                        "split_type": str(row.get("split_type") or ""),
                    },
                })
        return rows

    def load_split(
        self,
        split: str,
        *,
        limit: int,
        split_mode: str,
        seed: int,
        exclude_head: int,
    ) -> DatasetBundle:
        data_dir = os.environ.get("FGPT_HELLASWAG_DATA_DIR", "").strip()
        if not data_dir:
            data_dir = os.path.join(self.repo_root, "data", "hellaswag-master", "data")
        path = os.path.join(data_dir, f"hellaswag_{split}.jsonl")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"HellaSwag JSONL not found: {path}. Set FGPT_HELLASWAG_DATA_DIR to override."
            )
        rows_all = self._load_jsonl(path, require_labels=True)
        rows, split_id = _select_test_rows(
            rows_all,
            name=self.name,
            limit=limit,
            split_mode=split_mode,
            seed=seed,
            exclude_head=exclude_head,
            split_prefix=split,
        )
        return DatasetBundle(self.name, split, split_id, _assign_ids(self.name, split_id, rows), self)


class MMLUAdapter(MultipleChoiceAdapter):
    name = "mmlu"
    adapter_version = "mmlu-v3-final-letter-native-chat-template"
    # MMLU protocol: fixed generation settings.
    max_tokens = 120
    temperature = 0.1
    stop: list[str] = ["\n\n\n\n"]

    def build_prompt(self, prompt: str, choices: dict[str, str]) -> str:
        return (
            f"Question: {prompt}\n"
            f"A. {choices.get('A', '').strip()}\n"
            f"B. {choices.get('B', '').strip()}\n"
            f"C. {choices.get('C', '').strip()}\n"
            f"D. {choices.get('D', '').strip()}\n"
            "Answer:\n"
            "Respond with only one uppercase option letter: A, B, C, or D. Do not explain.\n"
            "Answer:"
        )

    def _load_csv(self, path: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                prompt = (row.get("prompt") or "").strip()
                choices = {k: (row.get(k) or "").strip() for k in ["A", "B", "C", "D"]}
                label = (row.get("answer") or "").strip().upper()
                if not prompt or label not in CHOICES:
                    continue
                rows.append({
                    "q": self.build_prompt(prompt, choices),
                    "y_true": {"label": label, "choices": choices},
                    "context": "",
                })
        return rows

    def load_split(self, split: str, *, limit: int, split_mode: str, seed: int, exclude_head: int) -> DatasetBundle:
        path = os.path.join(self.repo_root, "data", "mmlu", f"{split}.csv")
        rows, split_id = _select_test_rows(
            self._load_csv(path),
            name=self.name,
            limit=limit,
            split_mode=split_mode,
            seed=seed,
            exclude_head=exclude_head,
        )
        return DatasetBundle(self.name, split, split_id, _assign_ids(self.name, split_id, rows), self)


class CMMLUAdapter(MultipleChoiceAdapter):
    name = "cmmlu"
    adapter_version = "cmmlu-v1"

    def __init__(self, repo_root: str):
        super().__init__(repo_root)
        self.sample_seed = os.environ.get("FGPT_CMMLU_SAMPLE_SEED", os.environ.get("FGPT_SAMPLE_SEED", "20260524"))
        self.sample_shuffle = os.environ.get("FGPT_CMMLU_SAMPLE_SHUFFLE", os.environ.get("FGPT_SAMPLE_SHUFFLE", "1")).lower() in {"1", "true", "yes"}

    def build_prompt(self, prompt: str, choices: dict[str, str]) -> str:
        return (
            f"题目：{prompt}\n"
            f"A. {choices.get('A', '').strip()}\n"
            f"B. {choices.get('B', '').strip()}\n"
            f"C. {choices.get('C', '').strip()}\n"
            f"D. {choices.get('D', '').strip()}\n"
            "请只输出正确选项对应的大写字母，不要输出解释。\n"
            "答案："
        )

    def _stable_seed(self, *parts: Any) -> int:
        raw = "||".join(str(p) for p in parts)
        return int(hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16], 16)

    def _load_subject_csv(self, path: str) -> list[dict[str, Any]]:
        subject = os.path.splitext(os.path.basename(path))[0]
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                prompt = (row.get("Question") or row.get("question") or row.get("prompt") or "").strip()
                choices = {k: (row.get(k) or "").strip() for k in ["A", "B", "C", "D"]}
                label = (row.get("Answer") or row.get("answer") or "").strip().upper()
                if not prompt or label not in CHOICES:
                    continue
                rows.append({
                    "q": self.build_prompt(prompt, choices),
                    "y_true": {"label": label, "choices": choices},
                    "context": "",
                    "meta": {"subject": subject},
                })
        return rows

    def _allocate_counts(self, sizes: list[int], limit: int | None) -> list[int]:
        total = sum(sizes)
        if total <= 0:
            return [0] * len(sizes)
        if limit is None or limit <= 0 or limit >= total:
            return list(sizes)
        raw = [(size * limit) / total for size in sizes]
        counts = [min(size, int(math.floor(x))) for size, x in zip(sizes, raw)]
        remaining = limit - sum(counts)
        order = sorted(range(len(sizes)), key=lambda i: (raw[i] - counts[i], sizes[i], -i), reverse=True)
        for idx in order:
            if remaining <= 0:
                break
            if counts[idx] < sizes[idx]:
                counts[idx] += 1
                remaining -= 1
        return counts

    def _sample_subject(self, rows: list[dict[str, Any]], count: int, tag: str) -> list[dict[str, Any]]:
        if count <= 0:
            return []
        if count >= len(rows):
            selected = list(rows)
        else:
            rng = random.Random(self._stable_seed("cmmlu_sample", self.sample_seed, tag, len(rows), count))
            selected = []
            for bucket_idx in range(count):
                start = math.floor(bucket_idx * len(rows) / count)
                end = math.floor((bucket_idx + 1) * len(rows) / count)
                end = max(end, min(start + 1, len(rows)))
                selected.append(rows[rng.randrange(start, end)])
        if self.sample_shuffle and len(selected) > 1:
            rng = random.Random(self._stable_seed("cmmlu_shuffle", self.sample_seed, tag, len(selected)))
            rng.shuffle(selected)
        return selected

    def _load_dir(self, split: str, limit: int | None) -> list[dict[str, Any]]:
        dir_path = os.path.join(self.repo_root, "data", "cmmlu", split)
        grouped: list[tuple[str, list[dict[str, Any]]]] = []
        for filename in sorted(os.listdir(dir_path)):
            if filename.endswith(".csv"):
                subject_rows = self._load_subject_csv(os.path.join(dir_path, filename))
                if subject_rows:
                    grouped.append((os.path.splitext(filename)[0], subject_rows))
        counts = self._allocate_counts([len(rows) for _, rows in grouped], limit)
        out: list[dict[str, Any]] = []
        for (subject, rows), count in zip(grouped, counts):
            out.extend(self._sample_subject(rows, count, f"{split}:{subject}"))
        if self.sample_shuffle and len(out) > 1:
            rng = random.Random(self._stable_seed("cmmlu_global", self.sample_seed, split, len(out)))
            rng.shuffle(out)
        return out

    def load_split(self, split: str, *, limit: int, split_mode: str, seed: int, exclude_head: int) -> DatasetBundle:
        rows_all = self._load_dir(split, None if split_mode == "random_extra" else limit)
        mode = str(split_mode or "ordered").strip().lower()
        if mode not in {"ordered", "random_extra"}:
            mode = "ordered"
        if mode == "random_extra":
            pool_start = max(0, min(int(exclude_head), len(rows_all)))
            pool = list(rows_all[pool_start:])
            rng = random.Random(int(seed))
            rng.shuffle(pool)
            rows = pool[: max(0, int(limit))]
            split_id = f"{split}_random_extra_seed{seed}_exclude{pool_start}_n{len(rows)}_{stable_hash(rows, 12)}"
        else:
            rows = list(rows_all[: max(0, int(limit))])
            split_id = f"{split}_ordered_n{len(rows)}_{stable_hash(rows, 12)}"
        return DatasetBundle(self.name, split, split_id, _assign_ids(self.name, split_id, rows), self)


class GSM8KAdapter(BaseAdapter):
    name = "gsm8k"
    adapter_version = "gsm8k-v1"
    provider_kind = "gsm8k"
    max_tokens = int(os.environ.get("FGPT_GSM8K_MAX_TOKENS", "192"))
    stop: list[str] = []

    def build_prompt(self, question: str) -> str:
        return (
            "Solve the math word problem. Show concise calculation steps like the GSM8K answer format.\n"
            "Do not output <think> tags or hidden reasoning markers.\n"
            "End your response with the final answer on its own line in this exact format:\n"
            "#### <number>\n\n"
            f"Problem:\n{question.strip()}\n\n"
            "Answer:"
        )

    def _extract_gold(self, raw_answer: str) -> str:
        match = re.search(r"####\s*(.+?)\s*$", raw_answer or "", flags=re.S)
        return (match.group(1) if match else raw_answer or "").strip()

    def _load_jsonl(self, path: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                question = (row.get("question") or "").strip()
                raw_answer = (row.get("answer") or "").strip()
                gold = self._extract_gold(raw_answer)
                if question and gold:
                    rows.append({
                        "q": self.build_prompt(question),
                        "y_true": {"answer": gold, "raw_answer": raw_answer},
                        "context": "",
                    })
        return rows

    def load_split(self, split: str, *, limit: int, split_mode: str, seed: int, exclude_head: int) -> DatasetBundle:
        path = os.path.join(self.repo_root, "data", "gsm8k", f"{split}.jsonl")
        rows, split_id = _select_test_rows(
            self._load_jsonl(path),
            name=self.name,
            limit=limit,
            split_mode=split_mode,
            seed=seed,
            exclude_head=exclude_head,
        )
        return DatasetBundle(self.name, split, split_id, _assign_ids(self.name, split_id, rows), self)

    def _clean_numeric(self, text: str) -> str:
        text = (text or "").strip().replace(",", "")
        text = re.sub(r"[$￥¥€£]", "", text)
        return text[:-1].strip() if text.endswith("%") else text.strip()

    def _decimal_or_none(self, text: str) -> Decimal | None:
        text = self._clean_numeric(text)
        if not text:
            return None
        try:
            return Decimal(text)
        except (InvalidOperation, ValueError):
            matches = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?%?", text)
            if not matches:
                return None
            try:
                return Decimal(self._clean_numeric(matches[-1]))
            except (InvalidOperation, ValueError):
                return None

    def _extract_prediction(self, answer_text: str) -> str | None:
        text = (answer_text or "").strip()
        matches = re.findall(r"####\s*([^\n\r]+)", text)
        if matches:
            return matches[-1].strip()
        allow_fallback = os.environ.get("FGPT_ALLOW_LAST_NUMBER_FALLBACK", "0").lower() in {"1", "true", "yes"}
        if not allow_fallback:
            return None
        nums = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?%?", text)
        return nums[-1].strip() if nums else None

    def score(self, answer_text: str, y_true: Any) -> ScoreResult:
        gold = str((y_true or {}).get("answer", "") if isinstance(y_true, dict) else y_true).strip()
        pred = self._extract_prediction(answer_text) or ""
        pred_dec = self._decimal_or_none(pred)
        gold_dec = self._decimal_or_none(gold)
        correct = bool(pred_dec is not None and gold_dec is not None and pred_dec == gold_dec)
        return ScoreResult(pred=pred, gold=gold, correct=correct, err=0 if correct else 1, metrics={"answer_text": answer_text})


class CoQAAdapter(BaseAdapter):
    name = "coqa"
    adapter_version = "coqa-v2-deterministic-native-chat"
    max_tokens = int(os.environ.get("FGPT_MAX_TOKENS", "32"))
    temperature = 0.0
    stop: list[str] = ["\n\n\n\n"]

    def __init__(self, repo_root: str):
        super().__init__(repo_root)
        self.f1_accept = float(os.environ.get("FGPT_COQA_F1_ACCEPT", "0.5"))
        self.short_hint = os.environ.get("FGPT_COQA_SHORT_ANSWER_HINT", "Give a short answer only.").strip()

    def _parse_prompt(self, raw_prompt: str) -> tuple[str, str]:
        match = re.match(
            r"^\s*Context:\s*(?P<context>.*?)\s*Question:\s*(?P<question>.*?)\s*Answer:\s*$",
            raw_prompt or "",
            flags=re.S,
        )
        if not match:
            return "", ""
        return match.group("context").strip(), match.group("question").strip()

    def _build_prompt(self, raw_prompt: str) -> str:
        prompt = (raw_prompt or "").strip()
        if self.short_hint:
            rewritten = re.sub(r"\s*Answer:\s*$", f"\nInstruction: {self.short_hint}\nAnswer:", prompt, flags=re.I)
            return rewritten if rewritten != prompt else f"{prompt}\n{self.short_hint}"
        return prompt

    def _load_csv(self, path: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or len(row) < 3:
                    continue
                raw_prompt = (row[0] or "").strip()
                gold = (row[1] or "").strip()
                qid = (row[2] or "").strip()
                context, question = self._parse_prompt(raw_prompt)
                if raw_prompt and gold:
                    rows.append({
                        "q": self._build_prompt(raw_prompt),
                        "y_true": {
                            "answer": gold,
                            "qid": qid,
                            "question": question,
                            "context_hash": hashlib.sha1(context.encode("utf-8")).hexdigest() if context else "",
                        },
                        "context": "",
                    })
        return rows

    def load_split(self, split: str, *, limit: int, split_mode: str, seed: int, exclude_head: int) -> DatasetBundle:
        path = os.path.join(self.repo_root, "data", "COQA", f"{split}.csv")
        rows, split_id = _select_test_rows(
            self._load_csv(path),
            name=self.name,
            limit=limit,
            split_mode=split_mode,
            seed=seed,
            exclude_head=exclude_head,
        )
        return DatasetBundle(self.name, split, split_id, _assign_ids(self.name, split_id, rows), self)

    def extract_answer(self, answer_text: str) -> str:
        text = (answer_text or "").strip()
        if not text:
            return ""
        tag = re.search(r"<answer>\s*(?P<ans>.*?)\s*</answer>", text, flags=re.I | re.S)
        if tag:
            text = tag.group("ans").strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S).strip()
        text = re.sub(r"</?(?:think|answer)>", "", text, flags=re.I).strip()
        text = re.sub(r"^\s*(?:answer|a)\s*:\s*", "", text, flags=re.I)
        answer_match = re.search(r"\bthe\s+answer\s+is\s*[:\-]?\s*(?P<ans>.+)", text, flags=re.I | re.S)
        if answer_match:
            text = answer_match.group("ans").strip()
        marker = re.search(r"\n\s*(?:context|question|q|answer|a)\s*:", text, flags=re.I)
        if marker:
            text = text[: marker.start()]
        parts = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
        if parts:
            text = parts[0]
        sentence_parts = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)
        if len(sentence_parts) > 1 and len(self._tokens(sentence_parts[0])) <= 12:
            text = sentence_parts[0]
        return text.strip().strip("\"'“”‘’")

    def normalize_answer(self, s: str) -> str:
        text = (s or "").lower()
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        text = re.sub(r"[-‐‑‒–—―]+", " ", text)
        text = "".join(ch for ch in text if ch not in string.punctuation)
        return " ".join(text.split())

    def _tokens(self, s: str) -> list[str]:
        norm = self.normalize_answer(s)
        return norm.split() if norm else []

    def f1(self, prediction: str, ground_truth: str) -> float:
        pred_toks = self._tokens(prediction)
        gold_toks = self._tokens(ground_truth)
        if not pred_toks and not gold_toks:
            return 1.0
        if not pred_toks or not gold_toks:
            return 0.0
        common = Counter(pred_toks) & Counter(gold_toks)
        same = sum(common.values())
        if same == 0:
            return 0.0
        precision = same / len(pred_toks)
        recall = same / len(gold_toks)
        return float(2 * precision * recall / (precision + recall))

    def em(self, prediction: str, ground_truth: str) -> float:
        return float(self.normalize_answer(prediction) == self.normalize_answer(ground_truth))

    def _canonical_polar(self, text: str) -> str | None:
        norm = self.normalize_answer(text)
        if norm in {"yes", "yeah", "yep"}:
            return "yes"
        if norm in {"no", "nope"}:
            return "no"
        if norm in {"unknown", "not known", "cannot answer", "cant answer", "unclear"}:
            return "unknown"
        return None

    def _leading_polar(self, text: str) -> str | None:
        raw = (text or "").strip().lower()
        if re.match(r"^(yes|yeah|yep)\b", raw):
            return "yes"
        if re.match(r"^(no|nope)\b", raw):
            return "no"
        if re.match(r"^(unknown|not known|cannot answer|can't answer|cant answer|unclear)\b", raw):
            return "unknown"
        return None

    def score(self, answer_text: str, y_true: Any) -> ScoreResult:
        golds = y_true.get("answers") or y_true.get("references") or [y_true.get("answer", "")] if isinstance(y_true, dict) else [str(y_true)]
        golds = [str(g) for g in golds if str(g).strip()]
        pred = self.extract_answer(answer_text)
        if not golds:
            return ScoreResult(pred=pred, gold="", correct=False, err=1, metrics={"f1": 0.0, "em": 0.0})
        candidates = [pred]
        if any(self._canonical_polar(g) is not None for g in golds):
            polar = self._leading_polar(pred)
            if polar and polar not in candidates:
                candidates.append(polar)
        scored = [(self.f1(c, g), self.em(c, g), g, c) for c in candidates for g in golds]
        best_f1, best_em, best_gold, best_pred = max(scored, key=lambda x: (x[0], x[1]))
        correct = float(best_f1) >= self.f1_accept
        return ScoreResult(
            pred=best_pred,
            gold=best_gold,
            correct=correct,
            err=0 if correct else 1,
            metrics={"f1": float(best_f1), "em": float(best_em), "answer_text": answer_text},
        )


DATASET_REGISTRY = {
    "mmlu": MMLUAdapter,
    "cmmlu": CMMLUAdapter,
    "gsm8k": GSM8KAdapter,
    "coqa": CoQAAdapter,
    "hellaswag": HellaSwagAdapter,
}


def get_dataset_adapter(name: str, repo_root: str) -> BaseAdapter:
    key = name.strip().lower()
    if key not in DATASET_REGISTRY:
        raise ValueError(f"unknown dataset: {name}")
    return DATASET_REGISTRY[key](repo_root)


def load_dataset(
    dataset_name: str,
    *,
    repo_root: str,
    split: str | None = None,
    limit: int,
    split_mode: str,
    seed: int,
    exclude_head: int,
) -> DatasetBundle:
    adapter = get_dataset_adapter(dataset_name, repo_root)
    # Official HellaSwag test.jsonl has no labels.  Use validation by default
    # so the single-model comparison produces scored results.
    split_name = split or (
        "dev" if adapter.name == "cmmlu" else "val" if adapter.name == "hellaswag" else "test"
    )
    return adapter.load_split(
        split_name,
        limit=limit,
        split_mode=split_mode,
        seed=seed,
        exclude_head=exclude_head,
    )
