from __future__ import annotations

import json
import os
import hashlib
from typing import Any

from .adapters import example_hash, stable_hash
from .types import Example, ModelOutput


class JsonOutputCache:
    def __init__(self, cache_dir: str, *, enabled: bool = True):
        self.cache_dir = cache_dir
        self.enabled = enabled
        self._data: dict[str, dict[str, Any]] = {}
        self._paths: dict[str, str] = {}
        if enabled:
            os.makedirs(cache_dir, exist_ok=True)

    def namespace(self, dataset: str, model_name: str) -> str:
        return f"{dataset}/{stable_hash(model_name, 12)}"

    def _path(self, namespace: str) -> str:
        if namespace in self._paths:
            return self._paths[namespace]
        safe = namespace.replace("/", os.sep)
        path = os.path.join(self.cache_dir, f"{safe}.json")
        self._paths[namespace] = path
        return path

    def _load_namespace(self, namespace: str) -> dict[str, Any]:
        if not self.enabled:
            return {}
        if namespace in self._data:
            return self._data[namespace]
        path = self._path(namespace)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._data[namespace] = data if isinstance(data, dict) else {}
            except Exception:
                self._data[namespace] = {}
        else:
            self._data[namespace] = {}
        return self._data[namespace]

    def make_key(self, adapter_identity: dict[str, Any], model_name: str, example: Example) -> str:
        payload = {
            "adapter": adapter_identity,
            "model": model_name,
            "example_hash": example_hash(example),
        }
        return stable_hash(payload, 40)

    def get(self, namespace: str, key: str) -> ModelOutput | None:
        data = self._load_namespace(namespace)
        raw = data.get(key)
        if not isinstance(raw, dict):
            return None
        return ModelOutput(
            answer=str(raw.get("answer") or ""),
            confidence=float(raw.get("confidence") or 0.0),
            meta=dict(raw.get("meta") or {}),
        )

    def set(self, namespace: str, key: str, output: ModelOutput) -> None:
        if not self.enabled:
            return
        data = self._load_namespace(namespace)
        data[key] = {"answer": output.answer, "confidence": output.confidence, "meta": output.meta}
        path = self._path(namespace)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)


class MainExperimentOutputCache:
    """Read compatible easy-copy FULL caches without altering their files."""

    _RELATIVE_PATHS = {
        "gsm8k": os.path.join("cache", "gsm8k", "GSM8K-FULL.json"),
        "mmlu": os.path.join("cache", "MMLU-FULL.json"),
        "coqa": os.path.join("cache", "COQA-FULL.json"),
    }

    def __init__(self, repo_root: str, *, enabled: bool = True):
        self.repo_root = repo_root
        self.enabled = enabled
        self._entries: dict[str, dict[str, dict[str, object]]] = {}

    def _load(self, dataset: str) -> dict[str, dict[str, object]]:
        key = dataset.strip().lower()
        if not self.enabled or key not in self._RELATIVE_PATHS:
            return {}
        if key in self._entries:
            return self._entries[key]
        path = os.path.join(self.repo_root, self._RELATIVE_PATHS[key])
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            entries = payload.get("entries", payload) if isinstance(payload, dict) else {}
            self._entries[key] = entries if isinstance(entries, dict) else {}
        except (OSError, json.JSONDecodeError):
            self._entries[key] = {}
        return self._entries[key]

    @staticmethod
    def _hash(dataset: str, example: Example) -> str:
        if dataset == "hellaswag":
            # Match newplan/fgpt_hella_easy_test._split_example_hash exactly.
            # The identifiers are retained in Example.meta by HellaSwagAdapter.
            payload: dict[str, object] = {
                "dataset": "hellaswag",
                "hellaswag_id": example.meta.get("hellaswag_id"),
                "source_id": example.meta.get("source_id"),
                "q": example.q,
                "context": example.context,
                "y_true": example.y_true,
            }
        else:
            payload = {
                "q": example.q,
                "context": example.context,
                "y_true": example.y_true,
            }
        if dataset == "gsm8k":
            payload["task_config"] = {
                "max_tokens": int(os.environ.get("FGPT_GSM8K_MAX_TOKENS", "192")),
                "use_chat_template": os.environ.get("FGPT_USE_CHAT_TEMPLATE", "1").strip().lower() in {"1", "true", "yes"},
                "gsm8k_conf_mode": os.environ.get("FGPT_GSM8K_CONF_MODE", "verifier_ab").strip().lower(),
                "gsm8k_verifier_output_chars": int(os.environ.get("FGPT_GSM8K_VERIFIER_OUTPUT_CHARS", "1800")),
                "disable_qwen_thinking": os.environ.get("FGPT_DISABLE_QWEN_THINKING", "1").strip().lower() in {"1", "true", "yes"},
                "allow_last_number_fallback": os.environ.get("FGPT_ALLOW_LAST_NUMBER_FALLBACK", "0").strip().lower() in {"1", "true", "yes"},
            }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def get(self, dataset: str, layer: str, model_name: str, example: Example) -> ModelOutput | None:
        key = dataset.strip().lower()
        entry = self._load(key).get(self._hash(key, example))
        if not isinstance(entry, dict):
            return None
        models = entry.get("models")
        output = entry.get(layer.lower())
        if (
            not isinstance(models, dict)
            or str(models.get(layer, "")) != str(model_name)
            or not isinstance(output, dict)
            or "ans" not in output
            or "conf" not in output
        ):
            return None
        return ModelOutput(
            answer=str(output.get("ans") or ""),
            confidence=float(output.get("conf") or 0.0),
            meta={"cache_source": "main_experiment_full"},
        )
