"""Local Transformers output adapter. Importing this module never loads a model."""

from dataclasses import dataclass
import gc
import hashlib
from pathlib import Path

from compcrc.execution.cascade import ModelOutput
from compcrc.datasets import stable_hash
from compcrc.runtime.gpu import plan_cuda_allocation, plan_local_model

PROBABILITY_SOURCE = "transformers-raw-logits-log-softmax-v1"
TEMPLATE = "tokenizer-chat-template-no-thinking-v1"
# Freeze the original validation protocol's date. Llama's default template
# otherwise inserts wall-clock time, changing both prompts and cache keys daily.
TEMPLATE_DATE = "03 Dec 2026"


@dataclass(frozen=True)
class GeneratedOutput:
    output: ModelOutput
    metadata: dict


def evaluate_generation(*, adapter, sample, raw_output, token_ids, token_logprobs,
                        finish_reason, metadata, protocol_evidence=None):
    """Keep missing probabilities distinct from parse failure and length stops."""
    if not token_ids or len(token_ids) != len(token_logprobs):
        raise ValueError("Generated tokens require one raw log probability each")
    if finish_reason not in {"eos", "stop_string", "length", "choice"}:
        raise ValueError("Unknown generation completion status")
    evaluation = adapter.evaluate(raw_output, sample)
    protocol = getattr(adapter, 'INFERENCE', None)
    if protocol:
        from .answer_protocols import protocol_confidence
        confidence = protocol_confidence(adapter, sample, raw_output, evaluation.parsed,
                                         finish_reason != 'length', protocol_evidence,
                                         list(token_ids), list(token_logprobs), finish_reason)
    else:
        if finish_reason == 'choice':
            raise ValueError('This adapter requires free generation')
        confidence = adapter.confidence(
            token_logprobs=token_logprobs, parsed=evaluation.parsed,
            complete=finish_reason != "length", probability_source=PROBABILITY_SOURCE,
        )
    extra = {} if not protocol else {
        'protocol_evidence': protocol_evidence,
        'completion_calls': int(protocol == 'generate-verifier-ab'),
        'scoring_forward_calls': int(protocol_evidence is not None),
        'verifier_forward_calls': int(protocol == 'generate-verifier-ab' and protocol_evidence is not None),
    }
    if not confidence.protocol_satisfied:
        raise ValueError(f"Unusable generated probabilities: {confidence.status}")
    return GeneratedOutput(
        ModelOutput(raw_output, evaluation.parsed.answer, confidence.score, evaluation.error),
        {**metadata, **extra, "sample_id": sample.sample_id, "raw_output": raw_output,
         "answer": evaluation.parsed.answer, "error": evaluation.error,
         "confidence": confidence.score, "confidence_status": confidence.status,
         "finish_reason": finish_reason, "complete": finish_reason != "length",
         "token_ids": list(token_ids), "token_logprobs": list(token_logprobs),
         "probability_source": getattr(adapter, "PROBABILITY_SOURCE", PROBABILITY_SOURCE),
         "token_scope": ("restricted next-letter distribution; prompt excluded" if protocol == "choice-logits"
                         else "all generated tokens including terminal EOS; prompt excluded"),
         "versions": adapter.VERSIONS},
    )


def local_model_identity(path):
    """Content SHA256 for every weight/config/tokenizer file; no metadata trust.

    Hashes are computed once per adapter preparation, also in cache-only mode.
    A file changing during hashing is rejected rather than assigned an identity.
    """
    path = Path(path)
    files = {}
    for file in sorted(path.rglob('*')):
        if not file.is_file() or file.suffix not in {'.json', '.jinja', '.safetensors', '.model', '.txt', '.tiktoken'}:
            continue
        before = file.stat()
        digest = hashlib.sha256()
        with file.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        after = file.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError(f'Model file changed while hashing: {file}')
        files[str(file.relative_to(path))] = {'bytes': after.st_size, 'sha256': digest.hexdigest()}
    if not any(name.endswith('.safetensors') for name in files):
        raise ValueError(f'No local safetensors weights: {path}')
    return {'path': str(path.resolve()), 'files': files,
            'identity_hash': stable_hash(files), 'identity_basis': 'sha256-all-model-files-v2'}


class LocalModel:
    """One registered BF16 model at a time, with explicitly budgeted CPU offload.

    This adapter performs explicit offline precomputation. It is not an online
    executor: the caller must charge simulated reached stages independently.
    """

    def __init__(self, config, layer, runtime):
        self.config, self.layer, self.runtime = config, layer, runtime
        self.inference_protocol = ("mmlu-choice-logits-v1"
                                   if config.dataset == "mmlu" else "generation")
        self.model = self.tokenizer = None
        self.gpu_plan = None

    def prepare(self):
        """Read identity/tokenizer/generation settings without loading weights or CUDA."""
        if self.tokenizer is not None:
            return self
        import torch
        import transformers
        from transformers import AutoTokenizer, GenerationConfig

        if self.runtime["chat_template"] != TEMPLATE:
            raise ValueError(f"Only {TEMPLATE} is implemented")
        self.name, self.path = self.config.model_for(self.layer)
        print(f'[{self.layer}] 核验本地模型文件 SHA256：{self.path}', flush=True)
        self.identity = local_model_identity(self.path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        if not self.tokenizer.chat_template:
            raise ValueError(f"Registered model has no chat template: {self.name}")
        if self.inference_protocol == "mmlu-choice-logits-v1":
            self.eos_ids = []
            self.generation = None
        else:
            eos = GenerationConfig.from_pretrained(self.path, local_files_only=True).eos_token_id
            if eos is None:
                raise ValueError(f"No EOS token configured for {self.name}")
            self.eos_ids = [eos] if isinstance(eos, int) else list(eos)
            generation = self.config.values["generation"]
            pad = self.tokenizer.pad_token_id
            self.generation = GenerationConfig(
                max_new_tokens=generation["max_tokens"],
                do_sample=generation["temperature"] > 0,
                temperature=generation["temperature"] if generation["temperature"] > 0 else 1.0,
                top_k=0, top_p=1.0, repetition_penalty=1.0,
                eos_token_id=self.eos_ids, pad_token_id=pad if pad is not None else self.eos_ids[0],
                stop_strings=generation["stop"] or None,
                return_dict_in_generate=True, output_logits=True,
            )
        self.metadata = {
            "model": self.name, "layer": self.layer, "model_identity": self.identity,
            "dtype": "bfloat16", "torch_version": torch.__version__,
            "transformers_version": transformers.__version__, "template": TEMPLATE,
            "chat_template_sha256": stable_hash(self.tokenizer.chat_template),
            "enable_thinking": False, "chat_template_date": TEMPLATE_DATE,
        }
        if self.inference_protocol == "mmlu-choice-logits-v1":
            self.metadata["inference_protocol"] = self.inference_protocol
        else:
            self.metadata.update({
                "generation": self.generation.to_dict(),
                "generation_seed": self.runtime["generation_seed"],
                "seed_rule": "sha256(generation_seed, sample_id, layer) modulo 2**32",
            })
        return self

    def render_prompt(self, prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
            date_string=TEMPLATE_DATE,
        )

    def record_identity(self, sample, adapter):
        prompt = adapter.build_prompt(sample)
        rendered = self.render_prompt(prompt)
        identity = {"model_identity_hash": self.identity["identity_hash"],
                    "prompt_hash": stable_hash(prompt), "rendered_prompt_hash": stable_hash(rendered)}
        if self.inference_protocol != "mmlu-choice-logits-v1":
            identity["effective_seed"] = int(stable_hash(
                [self.runtime["generation_seed"], sample.sample_id, self.layer])[:8], 16)
        return identity

    def __enter__(self):
        import torch
        from transformers import AutoModelForCausalLM

        self.prepare()
        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            raise RuntimeError("No CUDA GPU is visible to this process")
        weight_files = sorted(self.path.rglob("*.safetensors"))
        weight_bytes = sum(file.stat().st_size for file in weight_files)
        if not weight_files or weight_bytes == 0:
            raise ValueError(f"No local safetensors weights: {self.path}")
        free_memory = []
        for index in range(torch.cuda.device_count()):
            free, _ = torch.cuda.mem_get_info(index)
            properties = torch.cuda.get_device_properties(index)
            free_memory.append((free, properties.name))
        self.gpu_plan = plan_cuda_allocation(
            free_memory, weight_bytes,
            per_gpu_limit_gib=self.runtime["gpu_memory_gib"],
            reserve_gib=self.runtime["gpu_reserve_gib"],
        )
        placement = plan_local_model(
            self.path, self.gpu_plan, cpu_memory_gib=self.runtime["cpu_memory_gib"],
        )
        self.gpu_plan.update(placement)
        self.gpu_plan["cpu_offload_expected"] = placement["cpu_weight_gib"] > 0
        self.gpu_plan["weight_bytes_by_device"] = {
            str(device): size for device, size in placement["weight_bytes_by_device"].items()
        }
        self.selected_gpus = self.gpu_plan["selected_gpu_indices"]
        for gpu in self.gpu_plan["visible_gpus"]:
            gpu["selected"] = gpu["index"] in self.selected_gpus
        self.metadata["gpu_allocation"] = self.gpu_plan
        snapshot = ", ".join(
            f"cuda:{gpu['index']} free={gpu['free_gib']:.2f}GiB budget={gpu['usable_gib']:.2f}GiB"
            for gpu in self.gpu_plan["visible_gpus"]
        )
        print(f"[{self.layer}] GPU 显存：{snapshot}", flush=True)
        print(f"[{self.layer}] 按层分配 {self.selected_gpus}；权重约 "
              f"{self.gpu_plan['model_weight_gib']:.2f}GiB；"
              f"预计CPU权重={self.gpu_plan['cpu_weight_gib']:.2f}GiB", flush=True)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.path, local_files_only=True, dtype=torch.bfloat16,
                device_map=placement["device_map"],
                attn_implementation="sdpa",
            ).eval()
            # Single-device Transformers models may not have hf_device_map.
            device_map = getattr(self.model, "hf_device_map", None)
            if device_map is None:
                device_map = {"": self.model.device}
            self.metadata["device_map"] = {k: str(v) for k, v in device_map.items()}
            # Accelerate dispatch hooks move embedding inputs to their execution
            # device, including CPU-offloaded embeddings with meta weights.
            gpu_devices = [device for device in device_map.values()
                           if str(device) not in {"cpu", "disk"}]
            main_device = gpu_devices[0] if gpu_devices else "cpu"
            self.device = torch.device(f"cuda:{main_device}" if isinstance(main_device, int)
                                       else main_device)
            self.metadata["input_device"] = str(self.device)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def score_letters(self, prompt, letters, *, rendered=None):
        import torch
        from .answer_protocols import label_token_ids
        rendered = rendered if rendered is not None else self.render_prompt(prompt)
        ids = label_token_ids(self.tokenizer, rendered, letters)
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model(**inputs)
            logits = output.logits[0, -1].float()
            selected = {k: float(logits[v].item()) for k, v in ids.items()}
        return {'prompt_hash': stable_hash(prompt), 'token_ids': ids, 'logits': selected}

    def generate(self, sample, adapter):
        import torch
        from transformers import set_seed

        prompt = adapter.build_prompt(sample)
        rendered = self.render_prompt(prompt)
        if getattr(adapter, 'INFERENCE', None) == 'choice-logits':
            import math
            from .answer_protocols import restricted_probabilities
            evidence = self.score_letters(prompt, 'ABCD', rendered=rendered)
            probs = restricted_probabilities(evidence['logits'], 'ABCD')
            answer = max(probs, key=probs.get)
            return evaluate_generation(adapter=adapter, sample=sample, raw_output=answer,
                token_ids=[evidence['token_ids'][answer]], token_logprobs=[math.log(probs[answer])],
                finish_reason='choice', metadata=self.record_identity(sample, adapter), protocol_evidence=evidence)
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(self.device)
        seed = int(stable_hash([self.runtime["generation_seed"], sample.sample_id, self.layer])[:8], 16)
        set_seed(seed)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, generation_config=self.generation, tokenizer=self.tokenizer)
        ids = generated.sequences[0, inputs.input_ids.shape[1]:].tolist()
        if len(ids) != len(generated.logits):
            raise ValueError("Model did not supply raw logits for every generated token")
        # generate().scores may include temperature/top-p transforms. Use raw
        # logits explicitly and normalize in FP32 before selecting each token.
        logprobs = [float(torch.log_softmax(logits[0].float(), dim=-1)[token].item())
                    for token, logits in zip(ids, generated.logits)]
        raw = self.tokenizer.decode(ids, skip_special_tokens=True)
        stops = self.config.values["generation"]["stop"]
        stop_positions = [raw.index(stop) for stop in stops if stop and stop in raw]
        finish = "stop_string" if stop_positions else "eos" if ids and ids[-1] in self.eos_ids else "length"
        # Keep raw text including the matched stop string for an auditable record.
        del generated, inputs
        evidence = None
        if (getattr(adapter, 'INFERENCE', None) == 'generate-verifier-ab'
                and finish != 'length' and adapter.evaluate(raw, sample).parsed.answer is not None):
            evidence = self.score_letters(adapter.verifier_prompt(sample, raw), 'AB')
        result = evaluate_generation(
            adapter=adapter, sample=sample, raw_output=raw, token_ids=ids,
            token_logprobs=logprobs, finish_reason=finish, protocol_evidence=evidence,
            metadata={"model_identity_hash": self.identity["identity_hash"],
                      "prompt_hash": stable_hash(prompt), "rendered_prompt_hash": stable_hash(rendered),
                      "effective_seed": seed},
        )
        return result

    def __exit__(self, *args):
        self.model = self.tokenizer = None
        gc.collect()
        import torch
        for gpu in getattr(self, "selected_gpus", ()):
            with torch.cuda.device(gpu):
                torch.cuda.empty_cache()


class LocalInvoker:
    """On-demand online callback; never loads/calls an unreachable stage.

    A single stage is resident at a time. Cache hits return evaluated current
    outputs; cache-only misses raise before entering a model context.
    """

    def __init__(self, config, runtime, *, cache_only=False, model_factory=LocalModel):
        from compcrc.datasets import get_adapter
        from compcrc.runtime.output_cache import OutputCache
        self.config, self.runtime = config, runtime
        self.adapter = get_adapter(config.dataset, versions=config.values['versions'])
        self.cache = OutputCache(config.path('cache/compcrc'))
        self.cache_only, self.model_factory = cache_only, model_factory
        self.calls = []

    def __call__(self, stage, sample):
        from compcrc.runtime.output_cache import output_identity
        if stage not in range(3) or sample.dataset != self.config.dataset:
            raise ValueError('Online stage/dataset mismatch')
        self.calls.append((stage, sample.sample_id))
        model = self.model_factory(self.config, f'L{stage + 1}', self.runtime)
        model.prepare()
        identity = output_identity(model, sample, self.adapter)
        record = self.cache.get(identity, sample, self.adapter)
        if record is None:
            if self.cache_only:
                raise ValueError(f'Online cache-only missing L{stage + 1}/{sample.sample_id}')
            with model:
                record = model.generate(sample, self.adapter)
                self.cache.put(identity, record, sample, self.adapter)
        return record.output
