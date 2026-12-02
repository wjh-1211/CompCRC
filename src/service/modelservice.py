import os
import time
import json
import pickle 
import math

from .utils import compute_cost


_REPOSITORY_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_SERVICE_INFO_PATH = os.path.join(_REPOSITORY_ROOT, "config", "serviceinfo.json")

# ===========================
# 简单离线 tokenizer：仅用于粗略计数
# ===========================
class DummyTokenizer:
    def encode(self, text: str):
        return text.split()

tokenizer_FFAI = DummyTokenizer()

# ===========================
# GPU 选择工具：自动挑最空闲的卡
# ===========================
def pick_best_cuda_device(min_free_gb: float = 8.0) -> str:
    """
    选择空闲显存最多且 >= min_free_gb 的 GPU。
    返回 "cuda:{i}" 或 "cpu"。

    使用 torch.cuda.mem_get_info(i) 读取空闲/总显存（不依赖 nvidia-smi）
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"

        best_i = None
        best_free_bytes = -1

        for i in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(i)
            if free_bytes > best_free_bytes:
                best_free_bytes = free_bytes
                best_i = i

        if best_i is None:
            return "cpu"

        free_gb = best_free_bytes / (1024 ** 3)
        if free_gb < float(min_free_gb):
            return "cpu"

        return f"cuda:{best_i}"
    except Exception as e:
        print("[LocalChat] pick_best_cuda_device failed, fallback to cpu. err =", e)
        return "cpu"


def describe_cuda_memory() -> str:
    """打印用：展示每张卡的 free/total GiB。"""
    try:
        import torch
        if not torch.cuda.is_available():
            return "CUDA not available"
        parts = []
        for i in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(i)
            parts.append(
                f"cuda:{i} free={free_bytes/(1024**3):.2f}GiB total={total_bytes/(1024**3):.2f}GiB"
            )
        return " | ".join(parts)
    except Exception as e:
        return f"CUDA mem info unavailable: {e}"


# ===========================
# 通用参数类
# ===========================
class GenerationParameter(object):
    def __init__(
        self,
        max_tokens=100,
        temperature=0.1,
        stop=["\n"],
        date="20230301",
        trial=0,
    ):
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.stop = stop
        self.date = date
        self.readable = dict()
        self.readable["max_tokens"] = max_tokens
        self.readable["temperature"] = temperature
        self.readable["stop"] = stop
        self.readable["date"] = date

    def get_dict(self):
        return self.readable


# ===========================
# 抽象基类
# ===========================
class ModelService:
    """Base class for a model provider"""

    def getcompletion(
        self,
        context,
        use_save=False,
        savepath="raw.pkl",
        genparams=GenerationParameter(),
    ):
        raise NotImplementedError


# ===========================
# APIModelProvider：统一关闭 HTTP
# ===========================
class APIModelProvider(ModelService):
    """Provider that calculates conditional logprobs through a REST API"""

    with open(_SERVICE_INFO_PATH, encoding="utf-8") as config_file:
        _CONFIG = json.load(config_file)

    def getcompletion(
        self,
        context,
        use_save=False,
        savepath="raw.pkl",
        genparams=GenerationParameter(),
    ):
        endpoint = self._get_endpoint()
        req = self._request_format(context, genparams)
        self.context = context

        time1 = time.time()
        response = self._api_call(
            endpoint, data=req, api_key=getattr(self, "_API_KEY", None)
        )
        latency = time.time() - time1

        result = self._response_format(response)
        cost = self._get_cost(context, result)
        result["cost"] = cost
        result["latency"] = latency

        return result

    def read_response(self, path="test"):
        f = open(path, "rb")
        self.response = pickle.load(f)
        f.close()
        try:
            return self.response.json()
        except Exception:
            return self.response

    def write_response(self, path="test"):
        filehandler = open(path, "wb")
        pickle.dump(self.response, filehandler)
        filehandler.close()
        try:
            return self.response.json()
        except Exception:
            return self.response

    def _request_format(self, context, genparams):
        raise NotImplementedError

    def _response_format(self, response):
        raise NotImplementedError

    def _api_call(self, endpoint, data, api_key, retries=10, retry_grace_time=10):
        """
        默认实现：完全离线，返回 dummy。
        所有没有覆盖 _api_call 的子类都会走这里。
        """
        return {
            "choices": [
                {
                    "text": "LOCAL_DUMMY_ANSWER",
                    "message": {"content": "LOCAL_DUMMY_ANSWER"},
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        }

    def _get_cost(self, context, completion):
        tk1, tk2 = self._get_io_tokens(context, completion)
        cost = compute_cost(tk1, tk2, self._CONFIG[self._NAME][self._model])
        return cost

    def _get_endpoint(self):
        endpoint = self._ENDPOINT.format(engine=self._model)
        return endpoint

# ===========================
# OpenAI CHAT → 本地大模型
# ===========================
class OpenAIChatModelProvider(APIModelProvider):
    _ENDPOINT = os.environ.get(
        "OPENAICHAT_ENDPOINT",
        "https://api.openai.com/v1/chat/completions",
    )
    _API_KEY = os.environ.get("OPENAI_API_KEY", None)
    _NAME = "openaichat"

    def __init__(self, model):
        self._model = model
        print(
            "[OpenAIChat.__init__] model =", model,
            "LOCAL_CHAT_MODEL =", os.environ.get("FRUGALGPT_LOCAL_CHAT_MODEL")
        )

    def get_model_id(self) -> str:
        return str(self._model)

    def getcompletion(
        self,
        context,
        use_save=False,
        savepath="raw.pkl",
        genparams=GenerationParameter(),
    ):
        flag = os.environ.get("FRUGALGPT_LOCAL_CHAT_MODEL", "0")

        if flag == "1":
            if os.environ.get("FRUGALGPT_VERBOSE_MODEL_LOGS", "1").strip().lower() in {"1", "true", "yes"}:
                print("[OpenAIChat] >>> USING LOCAL MODEL for", self._model)
            answer_text, conf = self._local_generate_with_confidence(
                prompt=context,
                max_tokens=genparams.max_tokens,
                temperature=genparams.temperature,
            )
            response = {
                "choices": [{"message": {"content": answer_text}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
            result = self._response_format(response)
            result["cost"] = 0.0
            result["latency"] = 0.0
            result["confidence"] = conf
            return result

        return super().getcompletion(
            context,
            use_save=use_save,
            savepath=savepath,
            genparams=genparams,
        )

    def get_choice_completion(self, context, choices, *, genparams=GenerationParameter()):
        """
        返回基于单步 A/B/C/D 选项概率的结果，格式：
        {
            "completion": "A",
            "confidence": 0.73,
            "choice_probs": {"A":..., "B":..., "C":..., "D":...},
            ...
        }
        """
        flag = os.environ.get("FRUGALGPT_LOCAL_CHAT_MODEL", "0")
        if flag != "1":
            raise NotImplementedError("Choice-based scoring is currently implemented for local models only.")

        answer_text, conf, choice_probs = self._local_generate_choice_prediction(
            prompt=context,
            choices=choices,
        )
        response = {
            "choices": [{"message": {"content": answer_text}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        result = self._response_format(response)
        result["cost"] = 0.0
        result["latency"] = 0.0
        result["confidence"] = float(conf)
        result["choice_probs"] = {str(k): float(v) for k, v in choice_probs.items()}
        return result

    def _local_generate_with_confidence(self, prompt: str, max_tokens: int, temperature: float):
        """
        返回 (text, confidence)

        confidence：基于生成 token 的 softmax 概率做聚合，范围约在 [0,1]。
        默认用几何平均：exp(mean(log(p_tok)))
        """
        # print("[LocalChat] ENTER _local_generate_with_confidence")

        import torch
        import torch.nn.functional as F
        import math
        from transformers import AutoTokenizer, AutoModelForCausalLM

        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

        # ===== 本地模型路径：按模型名称映射（与级联层位置无关）=====
        # 环境变量按模型名称命名，不按层号，避免层交换后路径错乱
        model_map = {
            "Llama-3.2-3B-Instruct": os.environ.get(
                "FGPT_MODEL_PATH_LLAMA_3_2_3B_INSTRUCT",
                "/mnt/Data/multi-agent/Llama-3.2-3B-Instruct",
            ),
            # 常用本地模型（按模型名映射；与级联层 L2/L3 的位置无关）
            "gemma2-9B-it": os.environ.get(
                "FGPT_MODEL_PATH_GEMMA2_9B_IT",
                "/mnt/Data/multi-agent/gemma2-9B-it",
            ),
            "GLM-4-9B-0414": os.environ.get(
                "FGPT_MODEL_PATH_GLM_4_9B_0414",
                "/mnt/Data/multi-agent/GLM-4-9B-0414",
            ),
            "Qwen3-14B": os.environ.get(
                "FGPT_MODEL_PATH_QWEN3_14B",
                "/mnt/Data/multi-agent/Qwen/Qwen3-14B",
            ),
            "Qwen2.5-14B-Instruct": os.environ.get(
                "FGPT_MODEL_PATH_QWEN2_5_14B_INSTRUCT",
                "/mnt/Data/multi-agent/Qwen/Qwen2.5-14B-Instruct",
            ),
            "Qwen3.5-9B": os.environ.get(
                "FGPT_MODEL_PATH_QWEN3_5_9B",
                "/mnt/mess/models/Qwen3.5-9B",
            ),
            "DeepSeek-R1-Distill-Qwen-7B": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_R1_DISTILL_QWEN_7B",
                "/mnt/Data/multi-agent/DeepSeek-R1-Distill-Qwen-7B",
            ),
            "gemma-3-12b-it": os.environ.get(
                "FGPT_MODEL_PATH_GEMMA_3_12B_IT",
                "/mnt/Data/multi-agent/gemma-3-12b-it",
            ),
            "Meta-Llama-3-8B": os.environ.get(
                "FGPT_MODEL_PATH_META_LLAMA_3_8B",
                "/mnt/Data/multi-agent/Llama/Meta-Llama-3-8B",
            ),
            "glm-4-9b-chat": os.environ.get(
                "FGPT_MODEL_PATH_GLM_4_9B_CHAT",
                "/mnt/Data/multi-agent/glm/glm-4-9b-chat",
            ),
            "deepseek-llm-7b-chat": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_LLM_7B_CHAT",
                "/mnt/Data/multi-agent/deepseek/deepseek-llm-7b-chat",
            ),
            "DeepSeek-V2-Lite": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_V2_LITE",
                "/mnt/Data/multi-agent/deepseek/DeepSeek-V2-Lite",
            ),
            "DeepSeek-V2-Lite-Chat": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_V2_LITE_CHAT",
                "/mnt/Data/multi-agent/deepseek/DeepSeek-V2-Lite-Chat",
            ),
            "Hunyuan-7B-Instruct": os.environ.get(
                "FGPT_MODEL_PATH_HUNYUAN_7B_INSTRUCT",
                "/mnt/Data/multi-agent/Tencent-Hunyuan/Hunyuan-7B-Instruct",
            ),
            "DeepSeek-R1-0528-Qwen3-8B": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_R1_0528_QWEN3_8B",
                "/mnt/Data/multi-agent/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
            ),
            "XVERSE-7B-Chat": os.environ.get(
                "FGPT_MODEL_PATH_XVERSE_7B_CHAT",
                "/mnt/Data/multi-agent/yuanxiang/XVERSE-7B-Chat",
            ),
        }
        if self._model in model_map:
            model_path = model_map[self._model]
        elif os.path.exists(self._model):
            model_path = self._model
        else:
            raise ValueError(
                f"No local path mapping for model {self._model!r}. "
                "Set a model-specific FGPT_MODEL_PATH_* variable or pass an existing model path."
            )

        # print("[LocalChat] WILL LOAD local model from:", model_path)

        # ===== 设备选择：支持强制指定；否则自动挑空闲最多的卡 =====
        env_device = os.environ.get("LOCAL_CHAT_DEVICE", "").strip()
        if env_device:
            target_device = env_device
            # print("[LocalChat] target device forced by LOCAL_CHAT_DEVICE:", target_device)
        else:
            min_free_gb = float(os.environ.get("LOCAL_CHAT_MIN_FREE_GB", "8"))
            # print("[LocalChat] CUDA memory snapshot:", describe_cuda_memory())
            target_device = pick_best_cuda_device(min_free_gb=min_free_gb)
            # print("[LocalChat] target device picked automatically:", target_device, "(min_free_gb =", min_free_gb, ")")

        global _LOCAL_CHAT_MODELS
        try:
            _ = _LOCAL_CHAT_MODELS
        except NameError:
            _LOCAL_CHAT_MODELS = {}

        if model_path not in _LOCAL_CHAT_MODELS:
            print(f"[LocalChat] loading {model_path} ...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=(
                    torch.float16 if "cuda" in target_device and torch.cuda.is_available()
                    else torch.float32
                ),
            )

            # 尝试上 GPU，失败则回退 CPU
            try:
                if "cuda" in target_device and torch.cuda.is_available():
                    model = model.to(target_device)
                    device = target_device
                    print("[LocalChat] model moved to", target_device)
                else:
                    model = model.cpu()
                    device = "cpu"
                    print("[LocalChat] using CPU")
            except RuntimeError as e:
                print("[LocalChat] WARNING: move to", target_device, "failed:", e)
                model = model.cpu()
                device = "cpu"
                print("[LocalChat] falling back to CPU")

            model.eval()
            _LOCAL_CHAT_MODELS[model_path] = {
                "model": model,
                "tokenizer": tokenizer,
                "device": device
            }
            print("[LocalChat] model loaded successfully on device:", device)

        cached = _LOCAL_CHAT_MODELS[model_path]
        tokenizer = cached["tokenizer"]
        model = cached["model"]
        device = cached["device"]

        use_chat_template = os.environ.get("FGPT_USE_CHAT_TEMPLATE", "0").strip().lower() in {"1", "true", "yes"}
        if use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            try:
                template_kwargs = {}
                if str(getattr(model.config, "model_type", "")).lower() in {"qwen3", "qwen3_5"}:
                    template_kwargs["enable_thinking"] = False
                rendered_prompt = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                    **template_kwargs,
                )
            except Exception as e:
                print(f"[LocalChat] chat template failed for {self._model}; using raw prompt. err={e}")
                rendered_prompt = prompt
            inputs = tokenizer(rendered_prompt, return_tensors="pt", truncation=True, max_length=2048)
        else:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        generation_kwargs = {
            **inputs,
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": tokenizer.eos_token_id,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if temperature > 0.0:
            generation_kwargs["temperature"] = temperature
        with torch.no_grad():
            gen = model.generate(**generation_kwargs)

        sequences = gen.sequences
        prompt_len = inputs["input_ids"].shape[-1]
        gen_ids = sequences[0, prompt_len:]

        token_probs = []
        for step, step_scores in enumerate(gen.scores):
            if step >= gen_ids.shape[0]:
                break
            tok_id = int(gen_ids[step].item())
            step_prob = F.softmax(step_scores[0], dim=-1)[tok_id]
            token_probs.append(float(step_prob.detach().cpu().item()))

        if not token_probs:
            confidence = 0.0
        else:
            eps = 1e-12
            mean_logp = sum(math.log(max(p, eps)) for p in token_probs) / len(token_probs)
            confidence = float(math.exp(mean_logp))
            confidence = max(0.0, min(1.0, confidence))

        try:
            text = tokenizer.decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        except TypeError:
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        if os.environ.get("FRUGALGPT_VERBOSE_MODEL_LOGS", "1").strip().lower() in {"1", "true", "yes"}:
            print(f"[LocalChat] model={self._model} confidence(geom mean token prob): {confidence:.4f}")
        return text, confidence

    def getcompletion_samples(self, context, *, n_samples: int, genparams=GenerationParameter()):
        """Draw multiple local completions in one GPU generation batch.

        Conformal Cascade needs independent self-consistency responses but does not
        use token confidence.  ``num_return_sequences`` preserves the sampling
        distribution while avoiding N Python/model.generate round trips.
        """
        if int(n_samples) <= 0:
            raise ValueError("n_samples must be positive")
        if os.environ.get("FRUGALGPT_LOCAL_CHAT_MODEL", "0") != "1":
            return [
                self.getcompletion(context=context, genparams=genparams)
                for _ in range(int(n_samples))
            ]
        # A 14B model can exceed shared-GPU memory when all 16 returns are held
        # in one generation batch.  Micro-batching preserves N independent draws.
        batch_size = max(1, int(os.environ.get("CC_SAMPLE_BATCH_SIZE", "4")))
        texts = []
        remaining = int(n_samples)
        while remaining > 0:
            current_batch = min(batch_size, remaining)
            texts.extend(self._local_generate_samples(
                prompt=context,
                max_tokens=int(genparams.max_tokens),
                temperature=float(genparams.temperature),
                n_samples=current_batch,
            ))
            remaining -= current_batch
        return [{"completion": text, "cost": 0.0, "latency": 0.0} for text in texts]

    def _local_generate_samples(self, *, prompt: str, max_tokens: int, temperature: float, n_samples: int) -> list[str]:
        """Batch implementation for self-consistency sampling only."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        model_map = {
            "Llama-3.2-3B-Instruct": os.environ.get("FGPT_MODEL_PATH_LLAMA_3_2_3B_INSTRUCT", "/mnt/Data/multi-agent/Llama-3.2-3B-Instruct"),
            "gemma2-9B-it": os.environ.get("FGPT_MODEL_PATH_GEMMA2_9B_IT", "/mnt/Data/multi-agent/gemma2-9B-it"),
            "GLM-4-9B-0414": os.environ.get("FGPT_MODEL_PATH_GLM_4_9B_0414", "/mnt/Data/multi-agent/GLM-4-9B-0414"),
            "Qwen3-14B": os.environ.get("FGPT_MODEL_PATH_QWEN3_14B", "/mnt/Data/multi-agent/Qwen/Qwen3-14B"),
            "Qwen2.5-14B-Instruct": os.environ.get("FGPT_MODEL_PATH_QWEN2_5_14B_INSTRUCT", "/mnt/Data/multi-agent/Qwen/Qwen2.5-14B-Instruct"),
        }
        if self._model in model_map:
            model_path = model_map[self._model]
        elif os.path.exists(self._model):
            model_path = self._model
        else:
            raise ValueError(f"No local path mapping for model {self._model!r}.")

        env_device = os.environ.get("LOCAL_CHAT_DEVICE", "").strip()
        target_device = env_device or pick_best_cuda_device(
            min_free_gb=float(os.environ.get("LOCAL_CHAT_MIN_FREE_GB", "8"))
        )
        global _LOCAL_CHAT_MODELS
        try:
            _ = _LOCAL_CHAT_MODELS
        except NameError:
            _LOCAL_CHAT_MODELS = {}
        if model_path not in _LOCAL_CHAT_MODELS:
            max_loaded = max(0, int(os.environ.get("LOCAL_CHAT_MAX_LOADED_MODELS", "0")))
            if max_loaded and len(_LOCAL_CHAT_MODELS) >= max_loaded:
                # CC can visit heterogeneous tiers in one process. Bound the
                # resident model set when requested so a later large tier does
                # not accumulate weights from earlier tiers on the same GPU.
                for cached_path in list(_LOCAL_CHAT_MODELS):
                    del _LOCAL_CHAT_MODELS[cached_path]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"[LocalChat] loading {model_path} for batched sampling ...")
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=torch.float16 if "cuda" in target_device and torch.cuda.is_available() else torch.float32,
            )
            if "cuda" not in target_device or not torch.cuda.is_available():
                raise RuntimeError("CC batched sampling requires a CUDA device; refusing CPU fallback.")
            model = model.to(target_device)
            model.eval()
            _LOCAL_CHAT_MODELS[model_path] = {"model": model, "tokenizer": tokenizer, "device": target_device}
            print("[LocalChat] model loaded for batched sampling on", target_device)

        cached = _LOCAL_CHAT_MODELS[model_path]
        model, tokenizer, device = cached["model"], cached["tokenizer"], cached["device"]
        rendered_prompt = prompt
        use_chat_template = os.environ.get("FGPT_USE_CHAT_TEMPLATE", "0").strip().lower() in {"1", "true", "yes"}
        if use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            kwargs = {"enable_thinking": False} if str(getattr(model.config, "model_type", "")).lower() in {"qwen3", "qwen3_5"} else {}
            rendered_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, **kwargs
            )
        inputs = tokenizer(rendered_prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        generation_kwargs = {
            **inputs,
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
            "temperature": temperature if temperature > 0.0 else None,
            "pad_token_id": tokenizer.eos_token_id,
            "num_return_sequences": n_samples,
            "return_dict_in_generate": True,
            "output_scores": False,
        }
        if generation_kwargs["temperature"] is None:
            generation_kwargs.pop("temperature")
        with torch.inference_mode():
            generated = model.generate(**generation_kwargs)
        prompt_len = inputs["input_ids"].shape[-1]
        texts: list[str] = []
        for sequence in generated.sequences:
            token_ids = sequence[prompt_len:]
            try:
                text = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            except TypeError:
                text = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
            texts.append(text)
        if len(texts) != n_samples:
            raise RuntimeError(f"Expected {n_samples} sampled completions, received {len(texts)}")
        return texts

    def _local_generate_choice_prediction(self, prompt: str, choices: dict):
        """
        基于下一 token 的 A/B/C/D 四分类概率进行预测。
        返回 (best_letter, best_prob, choice_probs)
        """
        import torch
        import torch.nn.functional as F
        from transformers import AutoTokenizer, AutoModelForCausalLM

        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

        model_map = {
            "Llama-3.2-3B-Instruct": os.environ.get(
                "FGPT_MODEL_PATH_LLAMA_3_2_3B_INSTRUCT",
                "/mnt/Data/multi-agent/Llama-3.2-3B-Instruct",
            ),
            "gemma2-9B-it": os.environ.get(
                "FGPT_MODEL_PATH_GEMMA2_9B_IT",
                "/mnt/Data/multi-agent/gemma2-9B-it",
            ),
            "GLM-4-9B-0414": os.environ.get(
                "FGPT_MODEL_PATH_GLM_4_9B_0414",
                "/mnt/Data/multi-agent/GLM-4-9B-0414",
            ),
            "Qwen3-14B": os.environ.get(
                "FGPT_MODEL_PATH_QWEN3_14B",
                "/mnt/Data/multi-agent/Qwen/Qwen3-14B",
            ),
            "Qwen2.5-14B-Instruct": os.environ.get(
                "FGPT_MODEL_PATH_QWEN2_5_14B_INSTRUCT",
                "/mnt/Data/multi-agent/Qwen/Qwen2.5-14B-Instruct",
            ),
            "Qwen3.5-9B": os.environ.get(
                "FGPT_MODEL_PATH_QWEN3_5_9B",
                "/mnt/mess/models/Qwen3.5-9B",
            ),
            "DeepSeek-R1-Distill-Qwen-7B": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_R1_DISTILL_QWEN_7B",
                "/mnt/Data/multi-agent/DeepSeek-R1-Distill-Qwen-7B",
            ),
            "gemma-3-12b-it": os.environ.get(
                "FGPT_MODEL_PATH_GEMMA_3_12B_IT",
                "/mnt/Data/multi-agent/gemma-3-12b-it",
            ),
            "Meta-Llama-3-8B": os.environ.get(
                "FGPT_MODEL_PATH_META_LLAMA_3_8B",
                "/mnt/Data/multi-agent/Llama/Meta-Llama-3-8B",
            ),
            "glm-4-9b-chat": os.environ.get(
                "FGPT_MODEL_PATH_GLM_4_9B_CHAT",
                "/mnt/Data/multi-agent/glm/glm-4-9b-chat",
            ),
            "deepseek-llm-7b-chat": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_LLM_7B_CHAT",
                "/mnt/Data/multi-agent/deepseek/deepseek-llm-7b-chat",
            ),
            "DeepSeek-V2-Lite": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_V2_LITE",
                "/mnt/Data/multi-agent/deepseek/DeepSeek-V2-Lite",
            ),
            "DeepSeek-V2-Lite-Chat": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_V2_LITE_CHAT",
                "/mnt/Data/multi-agent/deepseek/DeepSeek-V2-Lite-Chat",
            ),
            "Hunyuan-7B-Instruct": os.environ.get(
                "FGPT_MODEL_PATH_HUNYUAN_7B_INSTRUCT",
                "/mnt/Data/multi-agent/Tencent-Hunyuan/Hunyuan-7B-Instruct",
            ),
            "DeepSeek-R1-0528-Qwen3-8B": os.environ.get(
                "FGPT_MODEL_PATH_DEEPSEEK_R1_0528_QWEN3_8B",
                "/mnt/Data/multi-agent/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
            ),
            "XVERSE-7B-Chat": os.environ.get(
                "FGPT_MODEL_PATH_XVERSE_7B_CHAT",
                "/mnt/Data/multi-agent/yuanxiang/XVERSE-7B-Chat",
            ),
        }
        if self._model in model_map:
            model_path = model_map[self._model]
        elif os.path.exists(self._model):
            model_path = self._model
        else:
            raise ValueError(
                f"No local path mapping for model {self._model!r}. "
                "Set a model-specific FGPT_MODEL_PATH_* variable or pass an existing model path."
            )

        env_device = os.environ.get("LOCAL_CHAT_DEVICE", "").strip()
        if env_device:
            target_device = env_device
        else:
            min_free_gb = float(os.environ.get("LOCAL_CHAT_MIN_FREE_GB", "8"))
            target_device = pick_best_cuda_device(min_free_gb=min_free_gb)

        global _LOCAL_CHAT_MODELS
        try:
            _ = _LOCAL_CHAT_MODELS
        except NameError:
            _LOCAL_CHAT_MODELS = {}

        if model_path not in _LOCAL_CHAT_MODELS:
            print(f"[LocalChat] loading {model_path} ...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=(
                    torch.float16 if "cuda" in target_device and torch.cuda.is_available()
                    else torch.float32
                ),
            )
            try:
                if "cuda" in target_device and torch.cuda.is_available():
                    model = model.to(target_device)
                    device = target_device
                    print("[LocalChat] model moved to", target_device)
                else:
                    model = model.cpu()
                    device = "cpu"
                    print("[LocalChat] using CPU")
            except RuntimeError as e:
                print("[LocalChat] WARNING: move to", target_device, "failed:", e)
                model = model.cpu()
                device = "cpu"
                print("[LocalChat] falling back to CPU")

            model.eval()
            _LOCAL_CHAT_MODELS[model_path] = {
                "model": model,
                "tokenizer": tokenizer,
                "device": device,
            }

        cached = _LOCAL_CHAT_MODELS[model_path]
        tokenizer = cached["tokenizer"]
        model = cached["model"]
        device = cached["device"]

        rendered_prompt = prompt
        use_chat_template = os.environ.get("FGPT_USE_CHAT_TEMPLATE", "0").strip().lower() in {"1", "true", "yes"}
        if use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                template_kwargs = {}
                if str(getattr(model.config, "model_type", "")).lower() in {"qwen3", "qwen3_5"}:
                    # Qwen3 otherwise begins in a reasoning channel, so the next-token
                    # A/B/C/D distribution is not an answer distribution.
                    template_kwargs["enable_thinking"] = False
                rendered_prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=False,
                    **template_kwargs,
                )
            except Exception as exc:
                raise RuntimeError(f"chat template rendering failed for choice prediction: {self._model}") from exc

        inputs = tokenizer(rendered_prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
        next_logits = outputs.logits[0, -1]

        choice_token_ids = {}
        if use_chat_template:
            prompt_ids = tokenizer(rendered_prompt, add_special_tokens=False).input_ids
            for letter in ["A", "B", "C", "D"]:
                candidate_ids = tokenizer(rendered_prompt + letter, add_special_tokens=False).input_ids
                suffix = candidate_ids[len(prompt_ids):]
                if candidate_ids[: len(prompt_ids)] != prompt_ids or len(suffix) != 1:
                    raise ValueError(
                        f"Choice {letter} is not a single continuation token for model {self._model}; "
                        "multi-token choice scoring is required."
                    )
                choice_token_ids[letter] = int(suffix[0])
        else:
            for letter in ["A", "B", "C", "D"]:
                variants = [
                    tokenizer.encode(letter, add_special_tokens=False),
                    tokenizer.encode(" " + letter, add_special_tokens=False),
                    tokenizer.encode("\n" + letter, add_special_tokens=False),
                ]
                token_id = None
                for ids in variants:
                    if len(ids) == 1:
                        token_id = int(ids[0])
                        break
                if token_id is None:
                    raise ValueError(f"Cannot map choice token for letter {letter} with tokenizer of model {self._model}")
                choice_token_ids[letter] = token_id

        idx = torch.tensor([choice_token_ids[k] for k in ["A", "B", "C", "D"]], device=next_logits.device)
        selected_logits = next_logits.index_select(0, idx)
        selected_probs = F.softmax(selected_logits, dim=0)

        choice_probs = {}
        for i, letter in enumerate(["A", "B", "C", "D"]):
            choice_probs[letter] = float(selected_probs[i].detach().cpu().item())

        best_letter = max(choice_probs.items(), key=lambda kv: kv[1])[0]
        best_prob = float(choice_probs[best_letter])
        if os.environ.get("FRUGALGPT_VERBOSE_MODEL_LOGS", "1").strip().lower() in {"1", "true", "yes"}:
            print(f"[LocalChat] model={self._model} choice_probs={choice_probs} best={best_letter} conf={best_prob:.4f}")
        return best_letter, best_prob, choice_probs

    def _request_format(self, context, genparams):
        req = {
            "messages": [{"content": context, "role": "user"}],
            "max_tokens": genparams.max_tokens,
            "temperature": genparams.temperature,
            "model": self._model,
        }
        return req

    def _response_format(self, response):
        result = dict()
        result["raw"] = response
        result["completion"] = response["choices"][0]["message"]["content"]
        return result

    def _get_io_tokens(self, context, completion):
        usage = completion["raw"].get("usage", {})
        tk1 = usage.get("prompt_tokens", 0)
        tk2 = usage.get("completion_tokens", 0)
        return tk1, tk2

    def _local_generate(self, prompt: str, max_tokens: int, temperature: float) -> str:
        """
        使用本地已下载模型进行推理（无 confidence）。

        - LOCAL_CHAT_DEVICE 可选: "cuda:0", "cuda:1", ..., 或 "cpu"
        - 若不设置 LOCAL_CHAT_DEVICE，则自动挑空闲最多且 >= LOCAL_CHAT_MIN_FREE_GB 的 GPU；
          不满足则回退 CPU。
        """
        print("[LocalChat] ENTER _local_generate")

        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

        model_path = "/mnt/Data/multi-agent/Llama-3.2-3B-Instruct"
        print("[LocalChat] WILL LOAD local model from:", model_path)

        env_device = os.environ.get("LOCAL_CHAT_DEVICE", "").strip()
        if env_device:
            target_device = env_device
            print("[LocalChat] target device forced by LOCAL_CHAT_DEVICE:", target_device)
        else:
            min_free_gb = float(os.environ.get("LOCAL_CHAT_MIN_FREE_GB", "8"))
            # print("[LocalChat] CUDA memory snapshot:", describe_cuda_memory())
            target_device = pick_best_cuda_device(min_free_gb=min_free_gb)
            # print("[LocalChat] target device picked automatically:", target_device, "(min_free_gb =", min_free_gb, ")")

        global _LOCAL_CHAT_MODEL, _LOCAL_CHAT_TOKENIZER, _LOCAL_CHAT_DEVICE
        try:
            _ = _LOCAL_CHAT_MODEL
        except NameError:
            _LOCAL_CHAT_MODEL = None
            _LOCAL_CHAT_TOKENIZER = None
            _LOCAL_CHAT_DEVICE = "cpu"

        if _LOCAL_CHAT_MODEL is None:
            print("[LocalChat] first time load, creating tokenizer and model ...")
            _LOCAL_CHAT_TOKENIZER = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            _LOCAL_CHAT_MODEL = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=(
                    torch.float16 if "cuda" in target_device and torch.cuda.is_available()
                    else torch.float32
                ),
            )

            try:
                if "cuda" in target_device and torch.cuda.is_available():
                    print(f"[LocalChat] trying to move model to {target_device} ...")
                    _LOCAL_CHAT_MODEL = _LOCAL_CHAT_MODEL.to(target_device)
                    _LOCAL_CHAT_DEVICE = target_device
                    print(f"[LocalChat] model moved to {target_device}")
                else:
                    _LOCAL_CHAT_MODEL = _LOCAL_CHAT_MODEL.cpu()
                    _LOCAL_CHAT_DEVICE = "cpu"
                    print("[LocalChat] using CPU (no CUDA or target=cpu)")
            except RuntimeError as e:
                print("[LocalChat] WARNING: failed to move model to", target_device, "error:", e)
                print("[LocalChat] Falling back to CPU")
                _LOCAL_CHAT_MODEL = _LOCAL_CHAT_MODEL.cpu()
                _LOCAL_CHAT_DEVICE = "cpu"

            _LOCAL_CHAT_MODEL.eval()
            print("[LocalChat] model loaded successfully on device:", _LOCAL_CHAT_DEVICE)

        tokenizer = _LOCAL_CHAT_TOKENIZER
        model = _LOCAL_CHAT_MODEL

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(_LOCAL_CHAT_DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                pad_token_id=tokenizer.eos_token_id,
            )

        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if text.startswith(prompt):
            text = text[len(prompt):]
        text = text.strip()

        print("[LocalChat] generation done, length:", len(text))
        return text

# ===========================
# Provider 映射
# ===========================
_PROVIDER_MAP = {
    "openaichat": OpenAIChatModelProvider,
}


def make_model(provider, model):
    assert provider in _PROVIDER_MAP, f"No model provider '{provider}' implemented"
    return _PROVIDER_MAP[provider](model)
