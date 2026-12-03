import os, sys
import math
import csv
import json
import hashlib
import random
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = ROOT
SRC = os.path.join(REPO_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ===== 可复现实验默认配置 =====
#
# 这个脚本的标准启动方式是：
#
#     python fgpt_mmlu_easy_test.py
#
# 原来需要在命令行前面写的一长串 FGPT_* 环境变量集中放在这里。使用
# ``setdefault`` 是为了保留临时调试时从外部覆盖单个参数的能力；不设置任何
# 环境变量时，脚本会严格执行当前 MMLU 主实验协议：读取历史缓存、只写新的
# overlay 缓存、D_rule=1000（fresh-train-only）、test.csv 前 300 条，且不会
# 因缺少缓存而调用模型。
_MMLU_RERUN_DEFAULT_ENV = {
    "FGPT_CACHE_SOURCE_DIR": os.path.join(REPO_ROOT, "cache"),
    "FGPT_CACHE_WRITE_DIR": os.path.join(REPO_ROOT, "cache", "mmlu_latest_rerun_overlay"),
    "FGPT_CACHE_ONLY": "1",
    "FGPT_ENABLE_CACHE": "1",
    "FGPT_CACHE_SCOPE": "persistent",
    "FGPT_D_RULE_SOURCE": "fresh_train_only",
    "FGPT_D_RULE_TOTAL_COUNT": "1000",
    "FGPT_RULE_SELECTOR_RULE_SET": "all_eight",
    "FGPT_RULE_SELECTOR_METHOD": "legacy_cei",
    "FGPT_D_RULE_SAMPLE_SEED": "20260905",
    "FGPT_ALPHA_SWEEP": "0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80",
    "FGPT_MODE": "crc_only,route_only,route_crc",
    "FGPT_TEST_LIMIT": "300",
    "FGPT_TEST_SPLIT_MODE": "ordered",
    "FGPT_TEST_EXCLUDE_HEAD": "300",
    "FGPT_OUTPUT_DIR": os.path.join(REPO_ROOT, "newplan", "mmlu_latest_rerun"),
    "FGPT_RESULTS_DIR": os.path.join(REPO_ROOT, "newplan", "mmlu_latest_rerun", "results"),
}
for _name, _value in _MMLU_RERUN_DEFAULT_ENV.items():
    os.environ.setdefault(_name, _value)

# ===== 环境变量：确保在 import 之前设置 =====
os.environ["FRUGALGPT_LOCAL_CHAT_MODEL"] = "1"
os.environ["FRUGALGPT_OFFLINE"] = "0"
os.environ.setdefault("OPENAI_API_KEY", "DUMMY_OPENAI_KEY")

from service.modelservice import OpenAIChatModelProvider, GenerationParameter
from FrugalGPT.alpha_allocation import (
    ALPHA_ALLOCATOR_VERSION as SHARED_ALPHA_ALLOCATOR_VERSION,
    allocate_layer_alphas as shared_allocate_layer_alphas,
    describe_alpha_alloc_rule,
    normalize_alpha_alloc_rule,
)
from rule_selector import (
    ALL_EIGHT_RULE_ORDER,
    ALL_RULE_ORDER,
    MULTI_FACTOR_RULES,
    select_rule_from_bootstrap,
    select_rule_from_candidates,
    select_rule_from_d_rule,
    select_rule_from_oof,
    summarize_selector_hits,
)
from fgpt_baselines.scheduler_corrected import (
    blend_anchor_layers,
    clamp_layer_probs,
    corrected_cache_token,
    layer_alignment_penalties,
    layer_subset_close,
    scheduler_corrected_enabled,
    scheduler_seed_p_layers,
)
# ===== 成本建模：按参考 API 单价折算成相对 cost units =====
# 说明：这里不直接使用“参数量比例”，而是用“每百万 token 的参考 API 价格”映射成相对成本。
# 为了避免不同平台 input/output 计费口径差异带来剧烈波动，采用一个可解释的加权近似：
#   effective_price = input_price + output_weight * output_price
# 默认 output_weight=3，近似本脚本里“输出 token 成本通常更贵、且回答长度不短”的 QA 场景。
# 然后统一以 L1 为基准归一化到 cost units。

TOKEN_PRICE_OUTPUT_WEIGHT = float(os.environ.get("FGPT_COST_OUTPUT_WEIGHT", "3.0"))

MODEL_API_PRICES_PER_1M = {
    # 注意：这些是“参考定价”近似值，目的是构建相对成本，而不是精确记账。
    # 如后续接入明确平台，可直接用环境变量覆盖。
    "L1": {
        "model": "Llama-3.2-3B-Instruct",
        "input": float(os.environ.get("FGPT_PRICE_L1_INPUT", "0.06")),
        "output": float(os.environ.get("FGPT_PRICE_L1_OUTPUT", "0.12")),
    },
    "L2": {
        "model": "GLM-4-9B-0414",
        "input": float(os.environ.get("FGPT_PRICE_L2_INPUT", "0.10")),
        "output": float(os.environ.get("FGPT_PRICE_L2_OUTPUT", "0.20")),
    },
    "L3": {
        "model": "Qwen3-14B",
        "input": float(os.environ.get("FGPT_PRICE_L3_INPUT", "0.50")),
        "output": float(os.environ.get("FGPT_PRICE_L3_OUTPUT", "0.50")),
    },
    "FALLBACK": {
        "model": os.environ.get("FGPT_FALLBACK_MODEL_NAME", "QwQ-32B-AWQ"),
        "input": float(os.environ.get("FGPT_PRICE_FALLBACK_INPUT", "0.90")),
        "output": float(os.environ.get("FGPT_PRICE_FALLBACK_OUTPUT", "0.90")),
    },
}


def _effective_price_per_1m(input_price: float, output_price: float, *, output_weight: float) -> float:
    return float(input_price) + float(output_weight) * float(output_price)


def _build_cost_ratios(price_table: dict, *, output_weight: float) -> tuple[dict, float, dict]:
    effective_prices = {
        key: _effective_price_per_1m(v["input"], v["output"], output_weight=output_weight)
        for key, v in price_table.items()
    }
    base = max(effective_prices["L1"], 1e-12)
    ratios = {
        "L1": effective_prices["L1"] / base,
        "L2": effective_prices["L2"] / base,
        "L3": effective_prices["L3"] / base,
    }
    fallback_ratio = effective_prices["FALLBACK"] / base
    return ratios, fallback_ratio, effective_prices


COST_RATIOS, COST_FALLBACK, _ = _build_cost_ratios(
    MODEL_API_PRICES_PER_1M,
    output_weight=TOKEN_PRICE_OUTPUT_WEIGHT,
)

print(
    ">>> Cost model (API-price based): "
    f"output_weight={TOKEN_PRICE_OUTPUT_WEIGHT:.1f} | "
    f"L1={MODEL_API_PRICES_PER_1M['L1']['model']}:{COST_RATIOS['L1']:.3f}u | "
    f"L2={MODEL_API_PRICES_PER_1M['L2']['model']}:{COST_RATIOS['L2']:.3f}u | "
    f"L3={MODEL_API_PRICES_PER_1M['L3']['model']}:{COST_RATIOS['L3']:.3f}u | "
    f"Fallback={MODEL_API_PRICES_PER_1M['FALLBACK']['model']}:{COST_FALLBACK:.3f}u"
)

# ===== 1. 初始化级联模型 (Cascade Setup) =====
print(">>> Initializing Models...")
provider_l1 = OpenAIChatModelProvider(model="Llama-3.2-3B-Instruct")
provider_l2 = OpenAIChatModelProvider(model="GLM-4-9B-0414")
provider_l3 = OpenAIChatModelProvider(model="Qwen3-14B")
LAYER_MODEL_NAMES = {
    "L1": provider_l1._model,
    "L2": provider_l2._model,
    "L3": provider_l3._model,
}

genparams = GenerationParameter(
    max_tokens=120,
    temperature=0.1,
    stop=["\n\n\n\n"],
)

# ===== 2. 准备校准集 (Calibration Set) =====
print(">>> Loading MMLU Dataset...")

def _normalize_choice_text(s: str) -> str:
    import re
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[\.,;:!?\"'“”‘’（）()\[\]{}]", "", s)
    return s


def build_mmlu_prompt(prompt: str, choices: dict) -> str:
    return (
        f"Question: {prompt}\n"
        f"A. {choices.get('A', '').strip()}\n"
        f"B. {choices.get('B', '').strip()}\n"
        f"C. {choices.get('C', '').strip()}\n"
        f"D. {choices.get('D', '').strip()}\n"
        "Answer:"
    )


def load_mmlu_csv(file_path, limit=None):
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if limit and len(data) >= limit:
                    break
                if not row:
                    continue
                prompt = (row.get("prompt") or "").strip()
                choices = {
                    "A": (row.get("A") or "").strip(),
                    "B": (row.get("B") or "").strip(),
                    "C": (row.get("C") or "").strip(),
                    "D": (row.get("D") or "").strip(),
                }
                label = (row.get("answer") or "").strip().upper()
                if not prompt or label not in {"A", "B", "C", "D"}:
                    continue
                data.append({
                    "q": build_mmlu_prompt(prompt, choices),
                    "y_true": {"label": label, "choices": choices},
                    "context": ""
                })
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return []

    return data

# Load Train for Calibration
CALIB_LIMIT = int(os.environ.get("FGPT_CAL_LIMIT", "1500"))
EQUAL_ROUTE_CRC_BUDGET = os.environ.get("FGPT_EQUAL_ROUTE_CRC_BUDGET", "0").strip().lower() in {"1", "true", "yes"}
RULE_SELECTOR_ENABLED = os.environ.get("FGPT_ENABLE_RULE_SELECTOR", "1").strip().lower() in {"1", "true", "yes"}
RULE_SELECTOR_D_RULE_SOURCE = os.environ.get("FGPT_D_RULE_SOURCE", "fresh_train_only").strip().lower()
# D_rule is independent of both calibration and test by default.  It may only
# choose an alpha-allocation formula; it never supplies final alpha budgets.
RULE_SELECTOR_TOTAL_COUNT = int(os.environ.get("FGPT_D_RULE_TOTAL_COUNT", "1000"))
# D_rule is deliberately cache-only: selecting new random examples would cause
# first-time three-layer inference and defeats the fast reproducibility path.
RULE_SELECTOR_SAMPLING = "cached_order"
RULE_SELECTOR_SAMPLE_SEED = int(os.environ.get("FGPT_D_RULE_SAMPLE_SEED", "20260905"))
RULE_SELECTOR_STRATA = int(os.environ.get("FGPT_D_RULE_STRATA", "20"))
DALLOC_POLICY_REFINE_ROUNDS = max(1, int(os.environ.get("FGPT_DALLOC_POLICY_REFINE_ROUNDS", "5")))
if RULE_SELECTOR_D_RULE_SOURCE == "mixed_overlap":
    RULE_SELECTOR_TEST_COUNT = int(os.environ.get("FGPT_RULE_SELECTOR_TEST_COUNT", "128"))
    RULE_SELECTOR_TRAIN_COUNT = int(
        os.environ.get(
            "FGPT_RULE_SELECTOR_TRAIN_COUNT",
            str(RULE_SELECTOR_TOTAL_COUNT - RULE_SELECTOR_TEST_COUNT),
        )
    )
elif RULE_SELECTOR_D_RULE_SOURCE == "fresh_train_only":
    RULE_SELECTOR_TEST_COUNT = 0
    RULE_SELECTOR_TRAIN_COUNT = RULE_SELECTOR_TOTAL_COUNT
else:
    raise ValueError(
        "FGPT_D_RULE_SOURCE must be 'mixed_overlap' or 'fresh_train_only'; "
        f"got {RULE_SELECTOR_D_RULE_SOURCE!r}."
    )
if RULE_SELECTOR_TEST_COUNT + RULE_SELECTOR_TRAIN_COUNT != RULE_SELECTOR_TOTAL_COUNT:
    raise ValueError(
        "D_rule source counts must sum to FGPT_D_RULE_TOTAL_COUNT: "
        f"test={RULE_SELECTOR_TEST_COUNT} train={RULE_SELECTOR_TRAIN_COUNT} total={RULE_SELECTOR_TOTAL_COUNT}."
    )
ROUTING_CAL_LIMIT = int(os.environ.get("FGPT_ROUTING_CAL_LIMIT", "1500"))
CRC_CAL_LIMIT = int(os.environ.get("FGPT_CRC_CAL_LIMIT", "1500"))
CALIB_LOAD_LIMIT = (
    max(CALIB_LIMIT, ROUTING_CAL_LIMIT + CRC_CAL_LIMIT)
    if EQUAL_ROUTE_CRC_BUDGET
    else CALIB_LIMIT
)
# D_rule sampling must not inherit the source order of train.csv.  Load the
# independent remainder of train so a fixed random/stratified draw is possible.
TRAIN_LOAD_LIMIT = None if RULE_SELECTOR_ENABLED else CALIB_LOAD_LIMIT
_loaded_train = load_mmlu_csv(os.path.join(REPO_ROOT, "data/mmlu/train.csv"), limit=TRAIN_LOAD_LIMIT)
calibration = _loaded_train[:CALIB_LOAD_LIMIT]
rule_selector_train_pool = _loaded_train[CALIB_LOAD_LIMIT:]
print(
    f"Loaded {len(calibration)} calibration examples from MMLU train. "
    f"(train_total={len(_loaded_train)}, calibration_limit={CALIB_LOAD_LIMIT}, "
    f"equal_route_crc_budget={int(EQUAL_ROUTE_CRC_BUDGET)}, "
    f"d_rule_pool={len(rule_selector_train_pool)})"
)

SPLIT_MODE = os.environ.get("FGPT_SPLIT_MODE", "ordered").strip().lower()
if SPLIT_MODE not in {"ordered", "random"}:
    print(f"[Warn] Unknown FGPT_SPLIT_MODE={SPLIT_MODE!r}; using ordered.")
    SPLIT_MODE = "ordered"
SPLIT_SEED = int(os.environ.get("FGPT_SPLIT_SEED", "0"))


def _split_example_hash(ex: dict) -> str:
    payload = {
        "q": ex.get("q"),
        "context": ex.get("context", ""),
        "y_true": ex.get("y_true"),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


if SPLIT_MODE == "random":
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(calibration)


def _cached_full_hashes() -> set[str]:
    """Return train-example hashes with compatible full three-layer outputs."""
    source_raw = os.environ.get("FGPT_CACHE_SOURCE_DIR", os.environ.get("FGPT_CACHE_DIR", "cache"))
    write_raw = os.environ.get("FGPT_CACHE_WRITE_DIR", "cache/mmlu_test_latest")
    dirs = [
        source_raw if os.path.isabs(source_raw) else os.path.join(REPO_ROOT, source_raw),
        write_raw if os.path.isabs(write_raw) else os.path.join(REPO_ROOT, write_raw),
    ]
    entries = {}
    for cache_dir in dirs:
        path = os.path.join(cache_dir, "MMLU-FULL.json")
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, ValueError):
            continue
        payload_entries = payload.get("entries", payload) if isinstance(payload, dict) else {}
        if isinstance(payload_entries, dict):
            entries.update({str(k): v for k, v in payload_entries.items()})
    compatible = set()
    for h, entry in entries.items():
        if not isinstance(entry, dict) or entry.get("hash") != h:
            continue
        if entry.get("dataset") not in {None, "mmlu"}:
            continue
        if entry.get("models") is not None and entry.get("models") != LAYER_MODEL_NAMES:
            continue
        if int(entry.get("cache_schema_version", 0)) != 2:
            continue
        if all(isinstance(entry.get(layer), dict) and
               "ans" in entry[layer] and "conf" in entry[layer]
               for layer in ("l1", "l2", "l3")):
            compatible.add(str(h))
    return compatible


def _sample_d_rule_train(pool: list[dict], count: int) -> list[dict]:
    """Select the first ``count`` independent train examples already in cache."""
    if count < 0 or count > len(pool):
        raise ValueError(
            f"D_rule needs {count} independent train examples, but only {len(pool)} are available."
        )
    if count == 0:
        return []
    cached = _cached_full_hashes()
    selected = [ex for ex in pool if _split_example_hash(ex) in cached][:count]
    if len(selected) < count:
        raise RuntimeError(
            "D_rule cache-only selection needs "
            f"{count} compatible cached train examples, found {len(selected)}. "
            "Refusing to call models; populate cache first or lower FGPT_D_RULE_TOTAL_COUNT."
        )
    print(
        f"[RuleSelector] cache-only D_rule selection: selected={len(selected)}/{count} "
        f"from cached train remainder (pool={len(pool)})."
    )
    return selected


rule_selector_fresh_train = _sample_d_rule_train(
    rule_selector_train_pool,
    RULE_SELECTOR_TRAIN_COUNT if RULE_SELECTOR_ENABLED else 0,
)

# 可选：把校准集拆成“路由集 / CRC 池”。在 copy 实验里默认采用等量、独立预算：
# route=1500, crc=1500。路由集只用于固定 route 阈值；
# CRC 池再独立切成 D_alloc/D1/D2/D3，避免在同一校准池内自适应筛选后层子集。
ROUTING_SPLIT = float(os.environ.get("FGPT_ROUTING_SPLIT", "0.15"))
if EQUAL_ROUTE_CRC_BUDGET:
    required = ROUTING_CAL_LIMIT + CRC_CAL_LIMIT
    if len(calibration) < required:
        raise ValueError(
            "Equal route/crc budget requires more calibration samples. "
            f"Need {required}, got {len(calibration)}. "
            "Increase FGPT_CAL_LIMIT or reduce FGPT_ROUTING_CAL_LIMIT / FGPT_CRC_CAL_LIMIT."
        )
    routing_set = calibration[:ROUTING_CAL_LIMIT]
    crc_set = calibration[ROUTING_CAL_LIMIT:ROUTING_CAL_LIMIT + CRC_CAL_LIMIT]
    routing_proto_desc = (
        f"equal_budget route={len(routing_set)} crc={len(crc_set)} "
        f"(FGPT_ROUTING_CAL_LIMIT={ROUTING_CAL_LIMIT}, FGPT_CRC_CAL_LIMIT={CRC_CAL_LIMIT})"
    )
else:
    split_idx = int(len(calibration) * max(0.0, min(1.0, ROUTING_SPLIT)))
    routing_set = calibration[:split_idx]
    crc_set = calibration[split_idx:]
    if not crc_set:
        crc_set = calibration
    routing_proto_desc = (
        f"split_budget route={len(routing_set)} crc={len(crc_set)} "
        f"(FGPT_ROUTING_SPLIT={ROUTING_SPLIT})"
    )

calibration_used = list(routing_set) + list(crc_set)
split_sig = hashlib.sha1(
    json.dumps([_split_example_hash(ex) for ex in calibration_used], separators=(",", ":")).encode("utf-8")
).hexdigest()[:12]
split_prefix = f"{SPLIT_MODE}_seed{SPLIT_SEED}" if SPLIT_MODE == "random" else "ordered"
split_budget_tag = (
    f"equal_route{len(routing_set)}_crc{len(crc_set)}"
    if EQUAL_ROUTE_CRC_BUDGET
    else f"split{max(0.0, min(1.0, ROUTING_SPLIT)):.2f}"
)
SPLIT_ID = f"{split_prefix}_{split_budget_tag}_{split_sig}"
print(f"Calibration split mode: {SPLIT_MODE} | seed={SPLIT_SEED} | split_id={SPLIT_ID}")
print(f"Routing/CRC protocol: {routing_proto_desc}")


def _parse_stage_split(raw: str):
    ratios = [float(x) for x in str(raw).split(",") if x.strip()]
    while len(ratios) < 4:
        ratios.append(0.0)
    ratios = [max(0.0, r) for r in ratios[:4]]
    total = sum(ratios)
    if total <= 0:
        ratios = [0.20, 0.25, 0.25, 0.30]
        total = sum(ratios)
    return [r / total for r in ratios]


CRC_STAGE_SPLIT = os.environ.get("FGPT_CRC_STAGE_SPLIT", "0.20,0.25,0.25,0.30")
stage_ratios = _parse_stage_split(CRC_STAGE_SPLIT)
crc_n = len(crc_set)
n_alloc = int(crc_n * stage_ratios[0])
n_d1 = int(crc_n * stage_ratios[1])
n_d2 = int(crc_n * stage_ratios[2])
d_alloc_set = crc_set[:n_alloc]
d1_set = crc_set[n_alloc:n_alloc + n_d1]
d2_set = crc_set[n_alloc + n_d1:n_alloc + n_d1 + n_d2]
d3_set = crc_set[n_alloc + n_d1 + n_d2:]
if not d_alloc_set or not d1_set or not d2_set or not d3_set:
    raise ValueError(
        "CRC stage split produced an empty required subset. "
        "Increase FGPT_CAL_LIMIT or adjust FGPT_ROUTING_SPLIT/FGPT_CRC_STAGE_SPLIT. "
        f"Got D_alloc={len(d_alloc_set)} D1={len(d1_set)} D2={len(d2_set)} D3={len(d3_set)}."
    )
CRC_SPLIT_SCHEMA = "equal_route_crc_budget_dalloc_d1_d2_d3" if EQUAL_ROUTE_CRC_BUDGET else "routing_dalloc_d1_d2_d3"
print(
    "CRC stage split: "
    f"D_alloc={len(d_alloc_set)} D1={len(d1_set)} D2={len(d2_set)} D3={len(d3_set)} "
    f"(FGPT_CRC_STAGE_SPLIT={CRC_STAGE_SPLIT})"
)

# D3 comes from this independent physical slice of crc_set:
#   d3_set = crc_set[n_alloc + n_d1 + n_d2:]
# It is not adaptively filtered from D1/D2 by any CRC threshold.
def _assert_independent_crc_stage_splits():
    stage_sets = {
        "D_alloc": {_split_example_hash(ex) for ex in d_alloc_set},
        "D1": {_split_example_hash(ex) for ex in d1_set},
        "D2": {_split_example_hash(ex) for ex in d2_set},
        "D3": {_split_example_hash(ex) for ex in d3_set},
    }
    print("CRC stage precondition check:")
    for name in ["D_alloc", "D1", "D2", "D3"]:
        size = len(stage_sets[name])
        print(f"  [{name}] |D_k|={size}")
        assert size == len({"D_alloc": d_alloc_set, "D1": d1_set, "D2": d2_set, "D3": d3_set}[name])
        assert size >= 100, f"{name} has fewer than 100 examples: {size}"
    names = ["D_alloc", "D1", "D2", "D3"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = stage_sets[a] & stage_sets[b]
            print(f"  [{a} ∩ {b}] size={len(inter)}")
            assert not inter, f"{a} and {b} overlap: {len(inter)} examples"
    crc_hashes = [_split_example_hash(ex) for ex in crc_set]
    expected_d3_hashes = crc_hashes[n_alloc + n_d1 + n_d2:]
    actual_d3_hashes = [_split_example_hash(ex) for ex in d3_set]
    assert actual_d3_hashes == expected_d3_hashes, "D3 is not the independent tail slice of crc_set."
    print("  [D3 source] independent crc_set tail slice; not threshold-adaptively selected from D1/D2.")


_assert_independent_crc_stage_splits()

# 路由集进一步拆成三份（互相隔离）
ROUTE_SPLIT = os.environ.get("FGPT_ROUTE_SPLIT", "0.34,0.33,0.33")
route_ratios = [float(x) for x in ROUTE_SPLIT.split(",") if x.strip()]
while len(route_ratios) < 3:
    route_ratios.append(0.0)
route_ratios = route_ratios[:3]
total_ratio = sum(route_ratios) or 1.0
route_ratios = [r / total_ratio for r in route_ratios]
route_n = len(routing_set)
route_n1 = int(route_n * route_ratios[0])
route_n2 = int(route_n * route_ratios[1])
route_l1_set = routing_set[:route_n1]
route_l2_set = routing_set[route_n1:route_n1 + route_n2]
route_l3_set = routing_set[route_n1 + route_n2:]
print(
    f"Routing split (L1/L2/L3): {len(route_l1_set)}/{len(route_l2_set)}/{len(route_l3_set)} "
    f"(FGPT_ROUTE_SPLIT={ROUTE_SPLIT})"
)
 
# Load Test for Inference
# 默认保持旧方案：取 test.csv 前 300 道。random_extra 用于额外抽一批不含前 300 的固定随机测试集。
TEST_LIMIT = int(os.environ.get("FGPT_TEST_LIMIT", "300"))
TEST_SPLIT_MODE = os.environ.get("FGPT_TEST_SPLIT_MODE", "ordered").strip().lower()
if TEST_SPLIT_MODE not in {"ordered", "random_extra"}:
    print(f"[Warn] Unknown FGPT_TEST_SPLIT_MODE={TEST_SPLIT_MODE!r}; using ordered.")
    TEST_SPLIT_MODE = "ordered"
TEST_SEED = int(os.environ.get("FGPT_TEST_SEED", "20260620"))
TEST_EXCLUDE_HEAD = int(os.environ.get("FGPT_TEST_EXCLUDE_HEAD", "300"))
TEST_FILE = os.path.join(REPO_ROOT, "data/mmlu/test.csv")
if TEST_SPLIT_MODE == "random_extra":
    all_test_data = load_mmlu_csv(TEST_FILE, limit=None)
    pool_start = max(0, min(int(TEST_EXCLUDE_HEAD), len(all_test_data)))
    test_pool = list(all_test_data[pool_start:])
    rng_test = random.Random(TEST_SEED)
    rng_test.shuffle(test_pool)
    test_data = test_pool[:TEST_LIMIT]
    test_hash = hashlib.sha1(
        json.dumps([_split_example_hash(ex) for ex in test_data], separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    TEST_SPLIT_ID = f"random_extra_seed{TEST_SEED}_exclude{pool_start}_n{len(test_data)}_{test_hash}"
else:
    test_data = load_mmlu_csv(TEST_FILE, limit=TEST_LIMIT)
    TEST_SPLIT_ID = f"ordered_head{len(test_data)}"
print(
    f"Loaded {len(test_data)} test examples from MMLU test. "
    f"(FGPT_TEST_LIMIT={TEST_LIMIT}, FGPT_TEST_SPLIT_MODE={TEST_SPLIT_MODE}, "
    f"FGPT_TEST_SEED={TEST_SEED}, test_split_id={TEST_SPLIT_ID})"
)

if RULE_SELECTOR_ENABLED and RULE_SELECTOR_TEST_COUNT > 0 and TEST_SPLIT_MODE != "ordered":
    raise ValueError("The mixed D_rule selector requires FGPT_TEST_SPLIT_MODE=ordered to preserve the agreed overlap.")
if RULE_SELECTOR_ENABLED:
    if len(rule_selector_fresh_train) != RULE_SELECTOR_TRAIN_COUNT or len(test_data) < RULE_SELECTOR_TEST_COUNT:
        raise ValueError(
            "Insufficient samples for D_rule: "
            f"fresh_train={len(rule_selector_fresh_train)}/{RULE_SELECTOR_TRAIN_COUNT}, "
            f"test={len(test_data)}/{RULE_SELECTOR_TEST_COUNT}."
        )
    d_rule_set = list(test_data[:RULE_SELECTOR_TEST_COUNT]) + list(rule_selector_fresh_train)
    d_rule_hashes = {_split_example_hash(ex) for ex in d_rule_set}
    calibration_hashes = {_split_example_hash(ex) for ex in calibration}
    assert not (d_rule_hashes & calibration_hashes), "D_rule must not overlap calibration."
    if RULE_SELECTOR_TEST_COUNT == 0:
        test_hashes = {_split_example_hash(ex) for ex in test_data}
        assert not (d_rule_hashes & test_hashes), "fresh_train_only D_rule must not overlap test."
    D_RULE_META = {
        "enabled": True,
        "source": RULE_SELECTOR_D_RULE_SOURCE,
        "rule_selection_source": RULE_SELECTOR_D_RULE_SOURCE,
        "policy_protocol": "dalloc_frozen_policy_drule_rule_selection_d1_d3_selected_certification",
        "dalloc_policy_refine_rounds": DALLOC_POLICY_REFINE_ROUNDS,
        "sampling": RULE_SELECTOR_SAMPLING,
        "sampling_seed": None,
        "sampling_strata": None,
        "sampling_pool_size": len(rule_selector_train_pool),
        "n_total": len(d_rule_set),
        "n_test_overlap": RULE_SELECTOR_TEST_COUNT,
        "rule_selection_overlap_count": RULE_SELECTOR_TEST_COUNT,
        "n_fresh_train": RULE_SELECTOR_TRAIN_COUNT,
        "test_is_independent": bool(RULE_SELECTOR_TEST_COUNT == 0),
        "diagnostic_label": (
            "independent_train_only_rule_selection"
            if RULE_SELECTOR_TEST_COUNT == 0
            else "diagnostic_only_in_sample_test_overlap"
        ),
    }
    if RULE_SELECTOR_TEST_COUNT > 0:
        print(
            "[RuleSelector] D_rule="
            f"{len(d_rule_set)} ({RULE_SELECTOR_TEST_COUNT} ordered test overlap + "
            f"{RULE_SELECTOR_TRAIN_COUNT} fresh train); diagnostic/in-sample only."
        )
    else:
        print(
            "[RuleSelector] D_rule="
            f"{len(d_rule_set)} fresh train examples only; no final-test overlap | "
            f"sampling={RULE_SELECTOR_SAMPLING} "
            f"pool={len(rule_selector_train_pool)}."
        )
else:
    d_rule_set = []
    D_RULE_META = {
        "enabled": False,
        "test_is_independent": None,
        "policy_protocol": "dalloc_frozen_policy_drule_rule_selection_d1_d3_selected_certification",
        "dalloc_policy_refine_rounds": DALLOC_POLICY_REFINE_ROUNDS,
    }

# Experiment mode(s): crc_only | route_only | route_crc
FGPT_MODE = os.environ.get("FGPT_MODE", "crc_only,route_only,route_crc").strip().lower()
# Alpha sweep: comma-separated (e.g. "0.05,0.1,0.2") or single value via FGPT_GLOBAL_ALPHA
# 默认覆盖紧约束区间（可通过环境变量覆盖）
FGPT_ALPHA_SWEEP = os.environ.get(
    "FGPT_ALPHA_SWEEP",
    "0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80",
).strip()
CRC_RISK_OBJECT = "contribution"
print(f"[CRC] risk_object={CRC_RISK_OBJECT}")

# Cache: reuse model outputs across alpha/mode sweeps
ENABLE_CACHE = os.environ.get("FGPT_ENABLE_CACHE", "1").strip().lower() in {"1", "true", "yes"}
# This MMLU experiment must never trigger first-time inference.  A missing
# cached output is an input-data error, not permission to call a model.
CACHE_ONLY = True
# Read the historical cache without modifying it; this experiment writes an
# overlay so other runners that consume cache/MMLU-FULL.json remain untouched.
_cache_source_raw = os.environ.get("FGPT_CACHE_SOURCE_DIR", os.environ.get("FGPT_CACHE_DIR", "cache"))
_cache_write_raw = os.environ.get("FGPT_CACHE_WRITE_DIR", "cache/mmlu_test_latest")
CACHE_SOURCE_DIR = _cache_source_raw if os.path.isabs(_cache_source_raw) else os.path.join(REPO_ROOT, _cache_source_raw)
CACHE_DIR = _cache_write_raw if os.path.isabs(_cache_write_raw) else os.path.join(REPO_ROOT, _cache_write_raw)
if os.path.realpath(CACHE_SOURCE_DIR) == os.path.realpath(CACHE_DIR):
    raise ValueError("FGPT_CACHE_WRITE_DIR must differ from FGPT_CACHE_SOURCE_DIR to protect the historical cache.")
CACHE_SCOPE = os.environ.get("FGPT_CACHE_SCOPE", "persistent").strip().lower()  # run | persistent
PERSIST_CACHE = CACHE_SCOPE in {"persistent", "disk", "global"}
if CACHE_ONLY and (not ENABLE_CACHE or not PERSIST_CACHE):
    raise ValueError("FGPT_CACHE_ONLY=1 requires FGPT_ENABLE_CACHE=1 and a persistent cache scope.")
if ENABLE_CACHE and PERSIST_CACHE:
    os.makedirs(CACHE_DIR, exist_ok=True)
print(
    f"[Cache] enabled={int(ENABLE_CACHE)} scope={CACHE_SCOPE} cache_only={int(CACHE_ONLY)} "
    f"source={CACHE_SOURCE_DIR} write={CACHE_DIR}"
)

# 运行内缓存（同一次实验内复用，不跨进程）
_RUNTIME_CACHE: dict[str, list] = {}
_RUNTIME_ARTIFACT_CACHE: dict[str, object] = {}
CACHE_SCHEMA_VERSION = 2


def _artifact_cache_path(tag: str) -> str:
    return os.path.join(CACHE_DIR, f"{tag}.artifact.json")


def _stable_hash_payload(payload) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _round_for_cache(value, ndigits: int = 8):
    if isinstance(value, float):
        return round(float(value), ndigits)
    if isinstance(value, list):
        return [_round_for_cache(v, ndigits) for v in value]
    if isinstance(value, tuple):
        return [_round_for_cache(v, ndigits) for v in value]
    if isinstance(value, dict):
        return {str(k): _round_for_cache(v, ndigits) for k, v in value.items()}
    return value


def _clone_jsonable(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def _load_artifact(tag: str):
    if not ENABLE_CACHE:
        return None
    if tag in _RUNTIME_ARTIFACT_CACHE:
        return _RUNTIME_ARTIFACT_CACHE[tag]
    if not PERSIST_CACHE:
        return None
    paths = [_artifact_cache_path(tag), os.path.join(CACHE_SOURCE_DIR, f"{tag}.artifact.json")]
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            _RUNTIME_ARTIFACT_CACHE[tag] = data
            return data
        except Exception as e:
            print(f"[Cache] Warning: failed to read artifact cache {path}: {e}")
    return None


def _save_artifact(tag: str, data):
    if not ENABLE_CACHE:
        return
    _RUNTIME_ARTIFACT_CACHE[tag] = data
    if not PERSIST_CACHE:
        return
    path = _artifact_cache_path(tag)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception as e:
        print(f"[Cache] Warning: failed to write artifact cache {path}: {e}")


# 校准集上的错误判断函数
def _extract_choice_letter(answer_text: str, choices: dict | None = None) -> str | None:
    import re
    text = (answer_text or "").strip().upper()
    if not text:
        return None
    match = re.search(r"\b([ABCD])\b", text)
    if match:
        return match.group(1)
    if text and text[0] in {"A", "B", "C", "D"}:
        return text[0]
    if choices:
        norm_answer = _normalize_choice_text(answer_text)
        for letter, option in choices.items():
            norm_option = _normalize_choice_text(option)
            if not norm_option:
                continue
            if norm_option in norm_answer or norm_answer in norm_option:
                return letter
    return None


def is_prediction_error(answer_text, y_true):
    """MMLU 判错：以选项字母为准（A/B/C/D），不再使用 COQA 文本匹配。"""
    if isinstance(y_true, dict):
        label = str(y_true.get("label", "")).strip().upper()
        choices = y_true.get("choices") or {}
    else:
        label = str(y_true).strip().upper()
        choices = {}

    if label not in {"A", "B", "C", "D"}:
        return 1
    pred = _extract_choice_letter(answer_text, choices)
    return 0 if pred == label else 1


def _quick_crc_diag(confs, errs, t):
    """用于 no-safe/阈值异常时的轻量诊断：流入数、经验风险。"""
    n = len(confs)
    acc = [i for i, c in enumerate(confs) if float(c) >= float(t)]
    m = len(acc)
    k = sum(int(errs[i]) for i in acc)
    # 使用流入数 n 作为分母（而不是接纳数 m）
    r_hat = (k / n) if n > 0 else 0.0
    cov = (m / n) if n > 0 else 0.0

    # CRC upper bound uses n (calibration set size), not accepted count.
    # R_crc = (n/(n+1))*r_hat + 1/(n+1)
    if n > 0:
        r_crc = (n / (n + 1.0)) * float(r_hat) + (1.0 / (n + 1.0))
    else:
        r_crc = 1.0

    return {"n": n, "accepted": m, "errors": k, "emp_risk": r_hat, "r_crc": float(r_crc), "coverage": cov}


def _quick_crc_diag_contribution(confs_full, errs_full, reach_mask, threshold):
    n_full = len(confs_full)
    # Z_k(x) = 1 当且仅当：到达该层 AND 被接受 AND 答错
    loss = np.zeros(n_full, dtype=int)
    confs_arr = np.asarray(confs_full, dtype=float)
    errs_arr = np.asarray(errs_full, dtype=int)
    reach_arr = np.asarray(reach_mask, dtype=bool)
    idx = reach_arr & (confs_arr >= float(threshold)) & (errs_arr == 1)
    loss[idx] = 1
    # 无条件经验风险（分母是完整 D_k）
    z_hat = loss.sum() / n_full
    # CRC 修正经验风险
    z_crc = (n_full / (n_full + 1)) * z_hat + 1 / (n_full + 1)
    return z_crc, z_hat, loss.sum()


def _quick_crc_diag_contribution_info(confs_full, errs_full, reach_mask, threshold):
    """Contribution CRC diagnostic with the full D_k denominator."""
    n_full = len(confs_full)
    if n_full <= 0:
        return {
            "n_full": 0,
            "n_reach": 0,
            "accepted": 0,
            "errors": 0,
            "z_hat": 0.0,
            "z_crc": 1.0,
            "loss_sum": 0,
            "coverage": 0.0,
            "reach_coverage": 0.0,
        }
    confs_arr = np.asarray(confs_full, dtype=float)
    errs_arr = np.asarray(errs_full, dtype=int)
    reach_arr = np.asarray(reach_mask, dtype=bool)
    z_crc, z_hat, loss_sum = _quick_crc_diag_contribution(confs_arr, errs_arr, reach_arr, threshold)
    accepted_mask = reach_arr & (confs_arr >= float(threshold))
    accepted = int(accepted_mask.sum())
    n_reach = int(reach_arr.sum())
    return {
        "n_full": int(n_full),
        "n_reach": n_reach,
        "accepted": accepted,
        "errors": int(loss_sum),
        "z_hat": float(z_hat),
        "z_crc": float(z_crc),
        "loss_sum": int(loss_sum),
        "coverage": float(accepted / n_full),
        "reach_coverage": float(accepted / max(1, n_reach)),
    }


def _reject_all_threshold(confs_full):
    if not confs_full:
        return 1.0 + 1e-12
    return max(1.0 + 1e-12, max(float(c) for c in confs_full) + 1e-12)


def _contribution_threshold_info_at(
    confs_full,
    errs_full,
    reach_mask,
    alpha,
    threshold,
    *,
    layer: str,
    source: str,
    prefer: str = "cost_first_joint",
):
    """Build the standard contribution CRC info payload for a fixed threshold."""
    n_full = len(confs_full)
    if n_full <= 0:
        info = _make_inactive_crc_info(f"{source}_empty")
        info.update({
            "z_crc": 1.0,
            "z_hat": 0.0,
            "z_loss": 0,
            "loss_sum": 0,
            "n_full": 0,
            "n_reach": 0,
            "crc_risk_object": "contribution",
        })
        return info

    reach_arr = np.asarray(reach_mask, dtype=bool)
    n_reach = int(reach_arr.sum())
    if n_reach <= 0:
        info = _make_inactive_crc_info(f"{source}_no_reach_{layer.lower()}")
        info.update({
            "z_crc": 1.0 / (n_full + 1.0),
            "z_hat": 0.0,
            "z_loss": 0,
            "loss_sum": 0,
            "n_full": int(n_full),
            "n_reach": 0,
            "crc_risk_object": "contribution",
            "crc_exchangeability": "independent_stage_split",
        })
        return info

    threshold = float(threshold)
    diag = _quick_crc_diag_contribution_info(confs_full, errs_full, reach_arr, threshold)
    reached_idx = [i for i, ok in enumerate(reach_arr.tolist()) if ok]
    conditional_diag = _quick_crc_diag(
        [confs_full[i] for i in reached_idx],
        [errs_full[i] for i in reached_idx],
        threshold,
    ) if reached_idx else {"emp_risk": 0.0, "r_crc": 0.0}
    return {
        "alpha_input": float(alpha),
        "alpha_used": float(alpha),
        "t_raw": threshold,
        "t_final": threshold,
        "coverage": float(diag["coverage"]),
        "source": f"{source}_cost_safe_{layer.lower()}",
        "prefer": str(prefer),
        "min_cov": 0.0,
        "t_max": None,
        "accepted": int(diag["accepted"]),
        "errors": int(diag["errors"]),
        "r_hat": float(conditional_diag.get("emp_risk", 0.0)),
        "r_crc": float(conditional_diag.get("r_crc", 0.0)),
        "confs": [float(confs_full[i]) for i in reached_idx],
        "errs": [int(errs_full[i]) for i in reached_idx],
        "confs_full": [float(c) for c in confs_full],
        "errs_full": [int(e) for e in errs_full],
        "reach_mask": [bool(x) for x in reach_arr.tolist()],
        "n_full": int(diag["n_full"]),
        "n_reach": int(diag["n_reach"]),
        "z_hat": float(diag["z_hat"]),
        "z_crc": float(diag["z_crc"]),
        "z_loss": int(diag["loss_sum"]),
        "loss_sum": int(diag["loss_sum"]),
        "reach_coverage": float(diag["reach_coverage"]),
        "crc_risk_object": "contribution",
        "crc_exchangeability": "independent_stage_split",
    }


def _contribution_diag_from_info(info: dict):
    if not isinstance(info, dict):
        return {"n_full": 0, "n_reach": 0, "loss_sum": 0, "z_hat": 0.0, "z_crc": 1.0, "accepted": 0}
    if "z_crc" in info and "n_full" in info:
        return {
            "n_full": int(info.get("n_full", 0)),
            "n_reach": int(info.get("n_reach", 0)),
            "loss_sum": int(info.get("loss_sum", info.get("z_loss", 0))),
            "z_hat": float(info.get("z_hat", 0.0)),
            "z_crc": float(info.get("z_crc", 1.0)),
            "accepted": int(info.get("accepted", 0)),
        }
    return _quick_crc_diag_contribution_info(
        info.get("confs_full", []),
        info.get("errs_full", []),
        info.get("reach_mask", []),
        info.get("t_final", 1.0),
    )


def _format_risk_vs_alpha_line(tag: str, info_l1: dict, info_l2: dict, info_l3: dict, *, alpha_l1: float, alpha_l2: float, alpha_l3: float) -> str:
    """Format a single-line CRC guarantee check for 3 layers: r_crc <= alpha_k."""
    d1 = _quick_crc_diag(info_l1.get("confs", []), info_l1.get("errs", []), info_l1.get("t_final", 1.0))
    d2 = _quick_crc_diag(info_l2.get("confs", []), info_l2.get("errs", []), info_l2.get("t_final", 1.0))
    d3 = _quick_crc_diag(info_l3.get("confs", []), info_l3.get("errs", []), info_l3.get("t_final", 1.0))

    s1 = str(info_l1.get("source", ""))
    s2 = str(info_l2.get("source", ""))
    s3 = str(info_l3.get("source", ""))
    return (
        f"  [{tag}] r_crc vs alpha | "
        f"L1: r_crc={d1['r_crc']:.3f} (k={d1['errors']}, m={d1['accepted']}, n={d1['n']}, src={s1}) <= a1={float(alpha_l1):.3f} | "
        f"L2: r_crc={d2['r_crc']:.3f} (k={d2['errors']}, m={d2['accepted']}, n={d2['n']}, src={s2}) <= a2={float(alpha_l2):.3f} | "
        f"L3: r_crc={d3['r_crc']:.3f} (k={d3['errors']}, m={d3['accepted']}, n={d3['n']}, src={s3}) <= a3={float(alpha_l3):.3f}"
    )


def run_model(provider, q, label, context=None):
    if context:
        prompt = f"Context: {context}\n{q}"
    else:
        prompt = q if "Answer:" in q else f"Question: {q}\nAnswer:"
    choices = None
    if isinstance(label, dict):
        choices = label.get("choices") or None
    if choices and hasattr(provider, "get_choice_completion"):
        result = provider.get_choice_completion(
            prompt,
            choices,
            genparams=genparams,
        )
    else:
        result = provider.getcompletion(context=prompt, genparams=genparams)
    answer = (result.get("completion") or "").strip()
    conf = float(result.get("confidence") or 0.0)
    return answer, conf


def _print_conf_summary(name: str, confs):
    """打印置信度分布，帮助解释为何阈值整体偏高（很多本地 LLM 置信度会挤在 0.98~1.0）。"""
    if not confs:
        print(f"  [ConfSummary:{name}] empty")
        return
    xs = sorted(float(x) for x in confs)
    n = len(xs)
    def q(p: float) -> float:
        i = min(n - 1, max(0, int(round(p * (n - 1)))))
        return float(xs[i])
    print(
        f"  [ConfSummary:{name}] n={n} "
        f"min={xs[0]:.4f} p50={q(0.50):.4f} p90={q(0.90):.4f} p95={q(0.95):.4f} p99={q(0.99):.4f} max={xs[-1]:.4f}"
    )


def _hash_example(ex: dict) -> str:
    payload = {
        "q": ex.get("q"),
        "context": ex.get("context", ""),
        "y_true": ex.get("y_true"),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _cache_path(tag: str) -> str:
    return os.path.join(CACHE_DIR, f"{tag}.json")


def _load_cache(tag: str):
    if not ENABLE_CACHE:
        return {}
    if tag in _RUNTIME_CACHE:
        data = _RUNTIME_CACHE.get(tag)
        return data if isinstance(data, (dict, list)) else {}
    if not PERSIST_CACHE:
        _RUNTIME_CACHE[tag] = {}
        return {}
    paths = [_cache_path(tag), os.path.join(CACHE_SOURCE_DIR, f"{tag}.json")]
    loaded = []
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, (dict, list)):
                loaded.append(data)
        except Exception as e:
            print(f"[Cache] Warning: failed to read cache {path}: {e}")
    if not loaded:
        _RUNTIME_CACHE[tag] = {}
        return {}
    if len(loaded) == 1:
        data = loaded[0]
    else:
        # New overlay wins on duplicate hashes while preserving legacy entries.
        data = _hash_cache_payload(_merge_cache_entries(loaded[0], loaded[1]))
    _RUNTIME_CACHE[tag] = data
    return data


def _save_cache(tag: str, cache_data):
    if not ENABLE_CACHE:
        return
    _RUNTIME_CACHE[tag] = cache_data if isinstance(cache_data, (dict, list)) else {}
    if not PERSIST_CACHE:
        return
    path = _cache_path(tag)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False)
    except Exception as e:
        print(f"[Cache] Warning: failed to write cache {path}: {e}")


def _cache_entries_by_hash(cache_data) -> dict:
    if isinstance(cache_data, dict):
        if isinstance(cache_data.get("entries"), dict):
            return {
                str(k): v for k, v in cache_data["entries"].items()
                if isinstance(v, dict)
            }
        return {
            str(k): v for k, v in cache_data.items()
            if isinstance(v, dict) and v.get("hash")
        }
    if isinstance(cache_data, list):
        entries = {}
        for entry in cache_data:
            if isinstance(entry, dict) and entry.get("hash"):
                entries[str(entry["hash"])] = entry
        return entries
    return {}


def _hash_cache_payload(entries_by_hash: dict) -> dict:
    return {
        "storage": "by_hash",
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "entries": entries_by_hash,
    }


def _merge_cache_entries(*cache_payloads) -> dict:
    merged = {}
    for payload in cache_payloads:
        for h, entry in _cache_entries_by_hash(payload).items():
            merged.setdefault(h, entry)
    return merged


def _full_cache_entry_ok(entry: dict) -> bool:
    dataset_ok = entry.get("dataset") in {None, "mmlu"}
    entry_models = entry.get("models")
    models_ok = entry_models is None or entry_models == LAYER_MODEL_NAMES
    return bool(dataset_ok and models_ok)


def _layer_cache_entry_ok(entry: dict, *, provider, layer_label: str) -> bool:
    dataset_ok = entry.get("dataset") in {None, "mmlu"}
    model_ok = entry.get("model") in {None, provider._model}
    layer_ok = entry.get("layer") in {None, layer_label}
    return bool(dataset_ok and model_ok and layer_ok)


def _get_cached_outputs(dataset, *, tag: str):
    """返回每条样本的 L1/L2/L3 输出，必要时调用模型并写入缓存。"""
    cache_tag = "MMLU-FULL"
    cache_data = _load_cache(cache_tag)
    legacy_cache_data = _load_cache(tag) if tag != cache_tag else {}
    entries_by_hash = _merge_cache_entries(cache_data, legacy_cache_data)
    outputs = []
    updated = False
    hit = 0
    for ex in dataset:
        h = _hash_example(ex)
        entry = entries_by_hash.get(h)
        l1 = entry.get("l1") if isinstance(entry, dict) else None
        l2 = entry.get("l2") if isinstance(entry, dict) else None
        l3 = entry.get("l3") if isinstance(entry, dict) else None
        if (
            isinstance(entry, dict)
            and entry.get("hash") == h
            and _full_cache_entry_ok(entry)
            and int(entry.get("cache_schema_version", 0)) == CACHE_SCHEMA_VERSION
            and isinstance(l1, dict) and isinstance(l2, dict) and isinstance(l3, dict)
            and "ans" in l1 and "conf" in l1
            and "ans" in l2 and "conf" in l2
            and "ans" in l3 and "conf" in l3
        ):
            if not CACHE_ONLY and (entry.get("dataset") != "mmlu" or entry.get("models") != LAYER_MODEL_NAMES):
                entry = dict(entry)
                entry["dataset"] = "mmlu"
                entry["models"] = dict(LAYER_MODEL_NAMES)
                entries_by_hash[h] = entry
                updated = True
            outputs.append(entry)
            hit += 1
            continue

        if CACHE_ONLY:
            raise RuntimeError(
                f"[CacheOnly] missing compatible full-model cache entry for {tag}: hash={h}. "
                "Refusing to call a model."
            )

        # cache miss -> run models once
        ans1, conf1 = run_model(provider_l1, ex["q"], ex["y_true"], context=ex.get("context"))
        ans2, conf2 = run_model(provider_l2, ex["q"], ex["y_true"], context=ex.get("context"))
        ans3, conf3 = run_model(provider_l3, ex["q"], ex["y_true"], context=ex.get("context"))
        err1 = is_prediction_error(ans1, ex["y_true"])
        err2 = is_prediction_error(ans2, ex["y_true"])
        err3 = is_prediction_error(ans3, ex["y_true"])
        entry = {
            "hash": h,
            "dataset": "mmlu",
            "models": dict(LAYER_MODEL_NAMES),
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "l1": {"ans": ans1, "conf": float(conf1), "err": float(err1)},
            "l2": {"ans": ans2, "conf": float(conf2), "err": float(err2)},
            "l3": {"ans": ans3, "conf": float(conf3), "err": float(err3)},
        }
        entries_by_hash[h] = entry
        outputs.append(entry)
        updated = True

    if ENABLE_CACHE:
        print(f"[Cache] {tag}: hit={hit}/{len(dataset)} miss={len(dataset)-hit}")
    if updated:
        _save_cache(cache_tag, _hash_cache_payload(entries_by_hash))
    return outputs


def _get_cached_layer_outputs(dataset, *, tag: str, provider, layer_label: str):
    """仅缓存单层输出（routing set 使用），避免不必要的多层调用。"""
    cache_tag = f"MMLU-LAYER-{layer_label}"
    cache_data = _load_cache(cache_tag)
    legacy_cache_data = _load_cache(tag) if tag != cache_tag else {}
    full_cache_data = _load_cache("MMLU-FULL")
    entries_by_hash = _merge_cache_entries(cache_data, legacy_cache_data)
    full_entries_by_hash = _cache_entries_by_hash(full_cache_data)
    outputs = []
    updated = False
    hit = 0
    full_hit = 0
    for ex in dataset:
        h = _hash_example(ex)
        entry = entries_by_hash.get(h)
        if (
            isinstance(entry, dict)
            and entry.get("hash") == h
            and _layer_cache_entry_ok(entry, provider=provider, layer_label=layer_label)
            and int(entry.get("cache_schema_version", 0)) == CACHE_SCHEMA_VERSION
            and "ans" in entry
            and "conf" in entry
        ):
            if not CACHE_ONLY and (
                entry.get("dataset") != "mmlu"
                or entry.get("model") != provider._model
                or entry.get("layer") != layer_label
            ):
                entry = dict(entry)
                entry["dataset"] = "mmlu"
                entry["model"] = provider._model
                entry["layer"] = layer_label
                entries_by_hash[h] = entry
                updated = True
            outputs.append(entry)
            hit += 1
            continue

        full_entry = full_entries_by_hash.get(h)
        layer_key = str(layer_label).lower()
        full_layer = full_entry.get(layer_key) if isinstance(full_entry, dict) else None
        if (
            isinstance(full_entry, dict)
            and full_entry.get("hash") == h
            and _full_cache_entry_ok(full_entry)
            and int(full_entry.get("cache_schema_version", 0)) == CACHE_SCHEMA_VERSION
            and isinstance(full_layer, dict)
            and "ans" in full_layer
            and "conf" in full_layer
        ):
            err = full_layer.get("err")
            if err is None:
                err = is_prediction_error(full_layer.get("ans", ""), ex["y_true"])
            entry = {
                "hash": h,
                "dataset": "mmlu",
                "model": provider._model,
                "layer": layer_label,
                "cache_schema_version": CACHE_SCHEMA_VERSION,
                "ans": full_layer.get("ans", ""),
                "conf": float(full_layer.get("conf", 0.0)),
                "err": float(err),
            }
            if not CACHE_ONLY:
                entries_by_hash[h] = entry
            outputs.append(entry)
            hit += 1
            full_hit += 1
            updated = not CACHE_ONLY
            continue

        if CACHE_ONLY:
            raise RuntimeError(
                f"[CacheOnly] missing compatible {layer_label} cache entry for {tag}: hash={h}. "
                "Refusing to call a model."
            )

        ans, conf = run_model(provider, ex["q"], ex["y_true"], context=ex.get("context"))
        err = is_prediction_error(ans, ex["y_true"])
        entry = {
            "hash": h,
            "dataset": "mmlu",
            "model": provider._model,
            "layer": layer_label,
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "ans": ans,
            "conf": float(conf),
            "err": float(err),
        }
        entries_by_hash[h] = entry
        outputs.append(entry)
        updated = True

    if ENABLE_CACHE:
        print(f"[Cache] {tag}: hit={hit}/{len(dataset)} full_fallback={full_hit} miss={len(dataset)-hit}")
    if updated:
        _save_cache(cache_tag, _hash_cache_payload(entries_by_hash))
    return outputs


def _get_err_from_entry(entry: dict, layer: str, y_true):
    if not isinstance(entry, dict):
        return 1
    layer_data = entry.get(layer, {}) if isinstance(entry.get(layer, {}), dict) else {}
    err = layer_data.get("err")
    if err is not None:
        return int(err)
    ans = layer_data.get("ans", "")
    return int(is_prediction_error(ans, y_true))


def _make_inactive_crc_info(source="no_reject_from_prev"):
    return {
        "alpha_input": 0.0,
        "alpha_used": 0.0,
        "t_raw": 0.0,
        "t_final": 0.0,
        "coverage": 1.0,
        "source": str(source),
        "prefer": "",
        "min_cov": 0.0,
        "t_max": None,
        "confs": [],
        "errs": [],
    }


print("\n======================")
print("[Cascade] Starting Calibration Phase")
print("======================")

# ===== 可调旋钮（固定路由 + 系统级 CRC） =====
# 固定路由阈值：必须是“先验/经验阈值”，不能由 CRC 在校准集上自适应得到
TAU_L1 = float(os.environ.get("FGPT_TAU_L1", "0.95"))
TAU_L2 = float(os.environ.get("FGPT_TAU_L2", "0.95"))
TAU_L3 = float(os.environ.get("FGPT_TAU_L3", "0.00"))

# 路由阈值上限（避免极端全拒绝）
TAU_MAX_L1 = float(os.environ.get("FGPT_TAU_MAX_L1", "0.995"))
TAU_MAX_L2 = float(os.environ.get("FGPT_TAU_MAX_L2", "0.990"))
TAU_MAX_L3 = float(os.environ.get("FGPT_TAU_MAX_L3", "0.985"))

def _cap_tau(name: str, tau: float, tau_max: float) -> float:
    if tau_max <= 0:
        return float(tau)
    if float(tau) > float(tau_max):
        print(f"  [RoutingCap] {name} {float(tau):.6f} -> {float(tau_max):.6f}")
    return float(min(float(tau), float(tau_max)))

# 路由阈值搜索（各层独立、互相隔离的校准集）
ENABLE_ROUTE_SEARCH = os.environ.get("FGPT_ROUTE_SEARCH", "1").strip().lower() in {"1", "true", "yes"}
MIN_ROUTE_COV = float(os.environ.get("FGPT_ROUTE_MIN_COV", "0.50"))
MIN_ROUTE_COV_L1 = float(os.environ.get("FGPT_ROUTE_MIN_COV_L1", str(MIN_ROUTE_COV)))
MIN_ROUTE_COV_L2 = float(os.environ.get("FGPT_ROUTE_MIN_COV_L2", str(MIN_ROUTE_COV)))
MIN_ROUTE_COV_L3 = float(os.environ.get("FGPT_ROUTE_MIN_COV_L3", "0.70"))
ROUTE_ONLY_SEARCH_MODE = os.environ.get("FGPT_ROUTE_ONLY_SEARCH_MODE", "unsupervised").strip().lower()
print(f"[RoutingSearch] route_only_search_mode={ROUTE_ONLY_SEARCH_MODE}")
ROUTE_ONLY_TARGET_COV_L1 = float(os.environ.get("FGPT_ROUTE_ONLY_TARGET_COV_L1", "0.75"))
ROUTE_ONLY_TARGET_COV_L2 = float(os.environ.get("FGPT_ROUTE_ONLY_TARGET_COV_L2", "0.85"))
ROUTE_ONLY_TARGET_COV_L3 = float(os.environ.get("FGPT_ROUTE_ONLY_TARGET_COV_L3", "0.95"))
ROUTE_ONLY_TAU_L1 = float(TAU_L1)
ROUTE_ONLY_TAU_L2 = float(TAU_L2)
ROUTE_ONLY_TAU_L3 = float(TAU_L3)


def _select_route_threshold_pure_route(confs, errs, *, min_cov: float):
    """纯路由阈值搜索：只按子集准确率/覆盖率选择 TAU，不使用 CRC。

    目标：在 coverage>=min_cov 的候选中，优先最小化流入风险 k/n；若并列则最大化覆盖率。
    返回：(tau, err_rate, coverage)。
    """
    if not confs:
        return 1.0, 1.0, 0.0

    n = len(confs)
    candidates = sorted({float(c) for c in confs})
    best = None

    for tau in candidates:
        idx = [i for i, c in enumerate(confs) if float(c) >= float(tau)]
        m = len(idx)
        cov = m / max(1, n)
        if cov < float(min_cov):
            continue

        k = sum(int(errs[i]) for i in idx)
        err_rate = (k / n) if n > 0 else 1.0
        acc = 1.0 - float(err_rate)
        cand = {
            "tau": float(tau),
            "err_rate": float(err_rate),
            "acc": float(acc),
            "coverage": float(cov),
        }

        if best is None:
            best = cand
            continue
        if cand["acc"] > best["acc"] + 1e-12:
            best = cand
            continue
        if abs(cand["acc"] - best["acc"]) <= 1e-12:
            if cand["coverage"] > best["coverage"] + 1e-12:
                best = cand
                continue
            if abs(cand["coverage"] - best["coverage"]) <= 1e-12 and cand["tau"] < best["tau"]:
                best = cand

    if best is not None:
        return float(best["tau"]), float(best["err_rate"]), float(best["coverage"])

    # 若 min_cov 过严导致无可行候选，回退到全覆盖阈值。
    tau = min(float(c) for c in confs)
    m = n
    k = sum(int(e) for e in errs)
    err_rate = (k / n) if n > 0 else 1.0
    return float(tau), float(err_rate), 1.0


def _select_route_threshold_unsupervised(confs, *, target_cov: float):
    """无标签 route-only 阈值搜索：仅按目标覆盖率选分位数阈值。"""
    if not confs:
        return 1.0, 0.0

    xs = sorted(float(c) for c in confs)
    n = len(xs)
    k = max(1, int(math.ceil(float(target_cov) * n)))
    idx = max(0, n - k)
    tau = float(xs[idx])
    cov = sum(1 for c in confs if float(c) >= tau) / max(1, n)
    return float(tau), float(cov)


def allocate_layer_alphas(
    global_alpha,
    p_layers,
    u_layers,
    *,
    err_layers=None,
    eps: float = 1e-6,
    alpha_cap: float | None = None,
    prior_mix: float = 0.0,
    rule: str | None = None,
):
    """Delegate layer-budget allocation to the shared allocator."""
    return shared_allocate_layer_alphas(
        global_alpha,
        p_layers,
        u_layers,
        err_layers=err_layers,
        eps=eps,
        alpha_cap=alpha_cap,
        prior_mix=prior_mix,
        risk_object=CRC_RISK_OBJECT,
        rule=ALPHA_ALLOC_RULE if rule is None else normalize_alpha_alloc_rule(rule),
    )

def _format_layer_map(values, digits: int = 4) -> str:
    return ", ".join(f"{k}={float(values.get(k, 0.0)):.{digits}f}" for k in ["L1", "L2", "L3"])


def _p_layers_for_crc_only_stage_infos(info_l1: dict, info_l2: dict, info_l3: dict) -> dict:
    n1 = max(1, len(l1_d1_confs))
    n2_base = max(1, len(l1_d2_confs))
    n3_base = max(1, len(l1_d3_confs))
    n2 = len(info_l2.get("confs", []) or [])
    n3 = len(info_l3.get("confs", []) or [])
    return {
        "L1": 1.0 if n1 > 0 else 0.0,
        "L2": n2 / n2_base,
        "L3": n3 / n3_base,
    }


def _p_layers_close(a: dict, b: dict, tol: float = 1e-6) -> bool:
    return all(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) <= tol for k in ["L1", "L2", "L3"])


CRC_TRACE = os.environ.get("FGPT_CRC_TRACE", "0").strip().lower() in {"1", "true", "yes"}
CRC_TRACE_MAX = int(os.environ.get("FGPT_CRC_TRACE_MAX", "15"))

# 路由校准误差率（用于后续 alpha 权重的能力因子）
route_err_rates = {"L1": 0.0, "L2": 0.0, "L3": 0.0}

def _crc_cov(confs, t):
    if not confs:
        return 0.0
    return sum(1 for c in confs if float(c) >= float(t)) / max(1, len(confs))

def _print_crc_threshold_trace(name: str, confs, errs, alpha: float, *, max_rows: int = 15):
    """打印每个候选阈值的经验风险/覆盖率（用于直观理解，不是 CRC 保证判据）。"""
    if not confs:
        print(f"  [CRCTrace:{name}] empty")
        return
    pairs = sorted({float(c) for c in confs}, reverse=True)
    if len(pairs) > max_rows:
        step = max(1, len(pairs) // max_rows)
        pairs = pairs[::step]
        if pairs[-1] != min(pairs):
            pairs.append(min(pairs))
    n = len(confs)
    print(f"  [CRCTrace:{name}] n={n} alpha={alpha:.3f} rows={len(pairs)}")
    for t in pairs:
        acc = [i for i, c in enumerate(confs) if float(c) >= float(t)]
        m = len(acc)
        k = sum(int(errs[i]) for i in acc)
        risk = (k / n) if n > 0 else 0.0
        cov = (m / n) if n > 0 else 0.0
        print(f"    t={t:.6f} | acc={m:4d} cov={cov:.2f} err={k:3d} risk={risk:.3f}")

if ENABLE_ROUTE_SEARCH:
    print("\n>>> [RoutingSearch] Calibrating per-layer thresholds on isolated routing sets...")

    def _collect_layer_data(layer_set, provider, label):
        confs, errs = [], []
        cached_layer_outputs = _get_cached_layer_outputs(
            layer_set,
            tag=f"Routing-{label}-{ROUTE_ONLY_SEARCH_MODE}",
            provider=provider,
            layer_label=label,
        )
        for i, ex in enumerate(layer_set):
            if (i + 1) % 10 == 0:
                print(f"  {label} routing sample {i+1}/{len(layer_set)}...")
            entry = cached_layer_outputs[i] if i < len(cached_layer_outputs) else {}
            conf = float(entry.get("conf", 0.0)) if isinstance(entry, dict) else 0.0
            err = int(entry.get("err", 1)) if isinstance(entry, dict) else 1
            confs.append(float(conf))
            errs.append(int(err))
        return confs, errs

    l1_c, l1_e = _collect_layer_data(route_l1_set, provider_l1, "L1")
    l2_c, l2_e = _collect_layer_data(route_l2_set, provider_l2, "L2")
    l3_c, l3_e = _collect_layer_data(route_l3_set, provider_l3, "L3")

    if ROUTE_ONLY_SEARCH_MODE == "unsupervised":
        t1, c1 = _select_route_threshold_unsupervised(
            l1_c,
            target_cov=MIN_ROUTE_COV_L1,
        )
        t2, c2 = _select_route_threshold_unsupervised(
            l2_c,
            target_cov=MIN_ROUTE_COV_L2,
        )
        t3, c3 = _select_route_threshold_unsupervised(
            l3_c,
            target_cov=MIN_ROUTE_COV_L3,
        )
        e1 = e2 = e3 = None
        route_err_rates = {"L1": 0.0, "L2": 0.0, "L3": 0.0}
    else:
        t1, e1, c1 = _select_route_threshold_pure_route(
            l1_c,
            l1_e,
            min_cov=MIN_ROUTE_COV_L1,
        )
        t2, e2, c2 = _select_route_threshold_pure_route(
            l2_c,
            l2_e,
            min_cov=MIN_ROUTE_COV_L2,
        )
        t3, e3, c3 = _select_route_threshold_pure_route(
            l3_c,
            l3_e,
            min_cov=MIN_ROUTE_COV_L3,
        )
        route_err_rates = {"L1": float(e1), "L2": float(e2), "L3": float(e3)}

    TAU_L1, TAU_L2, TAU_L3 = t1, t2, t3
    ROUTE_ONLY_TAU_L1, route_only_cov1 = _select_route_threshold_unsupervised(
        l1_c,
        target_cov=ROUTE_ONLY_TARGET_COV_L1,
    )
    ROUTE_ONLY_TAU_L2, route_only_cov2 = _select_route_threshold_unsupervised(
        l2_c,
        target_cov=ROUTE_ONLY_TARGET_COV_L2,
    )
    ROUTE_ONLY_TAU_L3, route_only_cov3 = _select_route_threshold_unsupervised(
        l3_c,
        target_cov=ROUTE_ONLY_TARGET_COV_L3,
    )
    if ROUTE_ONLY_SEARCH_MODE == "unsupervised":
        print(
            "  [RoutingSearch] "
            f"TAU_L1={TAU_L1:.4f} (cov={c1:.2f}) | "
            f"TAU_L2={TAU_L2:.4f} (cov={c2:.2f}) | "
            f"TAU_L3={TAU_L3:.4f} (cov={c3:.2f})"
        )
    else:
        print(
            "  [RoutingSearch] "
            f"TAU_L1={TAU_L1:.4f} (err={e1:.4f}, cov={c1:.2f}) | "
            f"TAU_L2={TAU_L2:.4f} (err={e2:.4f}, cov={c2:.2f}) | "
            f"TAU_L3={TAU_L3:.4f} (err={e3:.4f}, cov={c3:.2f})"
        )
    print(
        "  [RoutingSearch:cfg] "
        f"min_cov=(L1={MIN_ROUTE_COV_L1:.2f}, L2={MIN_ROUTE_COV_L2:.2f}, L3={MIN_ROUTE_COV_L3:.2f}) "
        f"objective={'route_target_coverage_quantile' if ROUTE_ONLY_SEARCH_MODE == 'unsupervised' else 'route_min_inflow_risk_then_coverage'} "
        f"mode={ROUTE_ONLY_SEARCH_MODE}"
    )
    print(
        "  [RouteOnlyBaseline] "
        f"TAU_L1={ROUTE_ONLY_TAU_L1:.4f} (target_cov={ROUTE_ONLY_TARGET_COV_L1:.2f}, cov={route_only_cov1:.2f}) | "
        f"TAU_L2={ROUTE_ONLY_TAU_L2:.4f} (target_cov={ROUTE_ONLY_TARGET_COV_L2:.2f}, cov={route_only_cov2:.2f}) | "
        f"TAU_L3={ROUTE_ONLY_TAU_L3:.4f} (target_cov={ROUTE_ONLY_TARGET_COV_L3:.2f}, cov={route_only_cov3:.2f})"
    )

# Apply caps (post-search or manual)
TAU_L1 = _cap_tau("TAU_L1", TAU_L1, TAU_MAX_L1)
TAU_L2 = _cap_tau("TAU_L2", TAU_L2, TAU_MAX_L2)
TAU_L3 = _cap_tau("TAU_L3", TAU_L3, TAU_MAX_L3)
ROUTE_ONLY_TAU_L1 = _cap_tau("ROUTE_ONLY_TAU_L1", ROUTE_ONLY_TAU_L1, TAU_MAX_L1)
ROUTE_ONLY_TAU_L2 = _cap_tau("ROUTE_ONLY_TAU_L2", ROUTE_ONLY_TAU_L2, TAU_MAX_L2)
ROUTE_ONLY_TAU_L3 = _cap_tau("ROUTE_ONLY_TAU_L3", ROUTE_ONLY_TAU_L3, TAU_MAX_L3)

# 全局风险上界
GLOBAL_RISK_ALPHA = float(os.environ.get("FGPT_GLOBAL_ALPHA", "0.40"))
ALPHA_W_L1 = float(os.environ.get("FGPT_ALPHA_W_L1", "1.2"))
ALPHA_W_L2 = float(os.environ.get("FGPT_ALPHA_W_L2", "1.0"))
ALPHA_W_L3 = float(os.environ.get("FGPT_ALPHA_W_L3", "1.2"))
ALPHA_WEIGHT_MODE = os.environ.get("FGPT_ALPHA_WEIGHT_MODE", "cost").strip().lower()
ALPHA_CAP = float(os.environ.get("FGPT_ALPHA_CAP", "0.50"))
ALPHA_PRIOR_MIX = float(os.environ.get("FGPT_ALPHA_PRIOR_MIX", "0.0"))
ALPHA_ALLOC_RULE = normalize_alpha_alloc_rule(
    os.environ.get("FGPT_ALPHA_ALLOC_RULE", "cost_flow_error")
)
ALPHA_ALLOC_FORMULA = describe_alpha_alloc_rule(ALPHA_ALLOC_RULE)
ALPHA_ALLOCATOR_VERSION = SHARED_ALPHA_ALLOCATOR_VERSION

def _build_alpha_weights():
    """构建 alpha 分配权重：支持手工权重或按成本系数（便宜模型更高权重）。"""
    manual = {"L1": ALPHA_W_L1, "L2": ALPHA_W_L2, "L3": ALPHA_W_L3}
    if ALPHA_WEIGHT_MODE == "manual":
        return dict(manual)
    if ALPHA_WEIGHT_MODE in {"cost", "cost_weighted"}:
        return {
            "L1": manual["L1"] / max(COST_RATIOS.get("L1", 1.0), 1e-6),
            "L2": manual["L2"] / max(COST_RATIOS.get("L2", 1.0), 1e-6),
            "L3": manual["L3"] / max(COST_RATIOS.get("L3", 1.0), 1e-6),
        }
    if ALPHA_WEIGHT_MODE == "cost_only":
        return {
            "L1": 1.0 / max(COST_RATIOS.get("L1", 1.0), 1e-6),
            "L2": 1.0 / max(COST_RATIOS.get("L2", 1.0), 1e-6),
            "L3": 1.0 / max(COST_RATIOS.get("L3", 1.0), 1e-6),
        }
    # fallback: manual
    return dict(manual)


# 动态 alpha-scheduler（按批次更新）
ALPHA_SCHEDULER = os.environ.get("FGPT_ENABLE_ALPHA_SCHEDULER", "1").strip().lower() in {"1", "true", "yes"}
ALPHA_BATCH_SIZE = int(os.environ.get("FGPT_ALPHA_BATCH", "10"))
ALPHA_EMA = float(os.environ.get("FGPT_ALPHA_EMA", "0.5"))
ALPHA_MIN_P = float(os.environ.get("FGPT_ALPHA_MIN_P", "0.02"))
SCHEDULER_CORRECTED_ABLATION = scheduler_corrected_enabled()
SCHEDULER_CORRECTED_REFINE_ROUNDS = int(os.environ.get("FGPT_SCHEDULER_CORRECTED_REFINE_ROUNDS", "3"))
SCHEDULER_CORRECTED_REFINE_BETA = float(os.environ.get("FGPT_SCHEDULER_CORRECTED_REFINE_BETA", "0.5"))
SCHEDULER_CORRECTED_REFINE_TOL = float(os.environ.get("FGPT_SCHEDULER_CORRECTED_REFINE_TOL", "0.001"))
print(
    f"  [AlphaScheduler] {'enabled' if ALPHA_SCHEDULER else 'disabled'} | "
    f"batch={ALPHA_BATCH_SIZE} ema={ALPHA_EMA:.2f} min_p={ALPHA_MIN_P:.3f} "
    f"prior_mix={ALPHA_PRIOR_MIX:.2f} weight_mode={ALPHA_WEIGHT_MODE} "
    f"corrected_ablation={int(SCHEDULER_CORRECTED_ABLATION)} "
    "(alpha/tau update disabled per flow)"
)


def _collect_crc_data(dataset, *, tag: str):
    """收集 CRC 校准数据（confs/errs），用于 eval 或 update 子集。"""
    l1_c, l1_e = [], []
    l2_c, l2_e = [], []
    l3_c, l3_e = [], []
    cached_outputs = _get_cached_outputs(dataset, tag=tag)
    for i, ex in enumerate(dataset):
        if (i + 1) % 10 == 0:
            print(f"  {tag} sample {i+1}/{len(dataset)}...")
        entry = cached_outputs[i] if i < len(cached_outputs) else {}
        l1 = entry.get("l1", {}) if isinstance(entry, dict) else {}
        l2 = entry.get("l2", {}) if isinstance(entry, dict) else {}
        l3 = entry.get("l3", {}) if isinstance(entry, dict) else {}
        conf1 = float(l1.get("conf", 0.0))
        conf2 = float(l2.get("conf", 0.0))
        conf3 = float(l3.get("conf", 0.0))
        err1 = _get_err_from_entry(entry, "l1", ex["y_true"])
        err2 = _get_err_from_entry(entry, "l2", ex["y_true"])
        err3 = _get_err_from_entry(entry, "l3", ex["y_true"])

        l1_c.append(float(conf1))
        l1_e.append(float(err1))
        l2_c.append(float(conf2))
        l2_e.append(float(err2))
        l3_c.append(float(conf3))
        l3_e.append(float(err3))
    return (l1_c, l1_e, l2_c, l2_e, l3_c, l3_e)


def _build_route_subsets(l1_c, l1_e, l2_c, l2_e, l3_c, l3_e):
    """基于 TAU 构建 route_crc 的子集（用于 CRC 阈值校准）。"""
    n_crc = len(l1_c)
    l1_acc_idx = [i for i, c in enumerate(l1_c) if float(c) >= float(TAU_L1)]
    l1_rej_idx = [i for i, c in enumerate(l1_c) if float(c) < float(TAU_L1)]
    l2_acc_idx = [i for i in l1_rej_idx if float(l2_c[i]) >= float(TAU_L2)]
    l2_rej_idx = [i for i in l1_rej_idx if float(l2_c[i]) < float(TAU_L2)]
    l3_acc_idx = [i for i in l2_rej_idx if float(l3_c[i]) >= float(TAU_L3)]

    sub_confs = (
        [l1_c[i] for i in l1_acc_idx],
        [l2_c[i] for i in l2_acc_idx],
        [l3_c[i] for i in l3_acc_idx],
    )
    sub_errs = (
        [l1_e[i] for i in l1_acc_idx],
        [l2_e[i] for i in l2_acc_idx],
        [l3_e[i] for i in l3_acc_idx],
    )
    # p 使用真实流入比例（不归一化）
    n_l1_in = n_crc
    n_l2_in = len(l1_rej_idx)
    n_l3_in = len(l2_rej_idx)
    p_layers = {
        "L1": n_l1_in / max(1, n_crc),
        "L2": n_l2_in / max(1, n_crc),
        "L3": n_l3_in / max(1, n_crc),
    }
    return sub_confs, sub_errs, p_layers


def _build_threshold_cache_tag(kind: str, alphas_local, subset_sig: str) -> str:
    payload = {
        "version": 5,
        "kind": kind,
        "crc_risk_object": CRC_RISK_OBJECT,
        "subset_sig": subset_sig,
        "alphas": _round_for_cache(alphas_local, ndigits=6),
        "cost_objective": "min_expected_cascade_cost",
        "scheduler_corrected_ablation": corrected_cache_token(SCHEDULER_CORRECTED_ABLATION),
    }
    return f"crc_threshold_{_stable_hash_payload(payload)}"

# --- Step 3.1: Collect CRC calibration data for independent stages ---
print("\n>>> Collecting CRC calibration data for D_alloc/D1/D2/D3...")
CRC_CALIB_ARTIFACT_TAG = (
    "crc_calib_"
    + _stable_hash_payload(
        {
            "version": 3,
            "dataset": "mmlu",
            "split_schema": CRC_SPLIT_SCHEMA,
            "stage_split": CRC_STAGE_SPLIT,
            "alloc_sig": [_hash_example(ex) for ex in d_alloc_set],
            "d1_sig": [_hash_example(ex) for ex in d1_set],
            "d2_sig": [_hash_example(ex) for ex in d2_set],
            "d3_sig": [_hash_example(ex) for ex in d3_set],
            "tau": _round_for_cache({"L1": TAU_L1, "L2": TAU_L2, "L3": TAU_L3}, ndigits=6),
            "models": dict(LAYER_MODEL_NAMES),
        }
    )
)
_crc_artifact = _load_artifact(CRC_CALIB_ARTIFACT_TAG)
if isinstance(_crc_artifact, dict):
    print("  [CalibCache] hit: reuse cached calibration artifacts")
    alloc_data = _crc_artifact["alloc"]
    d1_data = _crc_artifact["d1"]
    d2_data = _crc_artifact["d2"]
    d3_data = _crc_artifact["d3"]
    alloc_sub_confs = tuple(_clone_jsonable(_crc_artifact["route_alloc"]["sub_confs"]))
    alloc_sub_errs = tuple(_clone_jsonable(_crc_artifact["route_alloc"]["sub_errs"]))
    p_layers = dict(_crc_artifact["route_alloc"]["p_layers"])
    d1_route_sub_confs = tuple(_clone_jsonable(_crc_artifact["route_d1"]["sub_confs"]))
    d1_route_sub_errs = tuple(_clone_jsonable(_crc_artifact["route_d1"]["sub_errs"]))
    d2_route_sub_confs = tuple(_clone_jsonable(_crc_artifact["route_d2"]["sub_confs"]))
    d2_route_sub_errs = tuple(_clone_jsonable(_crc_artifact["route_d2"]["sub_errs"]))
    d3_route_sub_confs = tuple(_clone_jsonable(_crc_artifact["route_d3"]["sub_confs"]))
    d3_route_sub_errs = tuple(_clone_jsonable(_crc_artifact["route_d3"]["sub_errs"]))
else:
    print("  [D_alloc] collecting...")
    alloc_tuple = _collect_crc_data(d_alloc_set, tag="CRC-D_alloc")
    print("  [D1] collecting...")
    d1_tuple = _collect_crc_data(d1_set, tag="CRC-D1")
    print("  [D2] collecting...")
    d2_tuple = _collect_crc_data(d2_set, tag="CRC-D2")
    print("  [D3] collecting...")
    d3_tuple = _collect_crc_data(d3_set, tag="CRC-D3")

    def _pack_crc_tuple(t):
        l1c, l1e, l2c, l2e, l3c, l3e = t
        return {
            "l1_confs": l1c, "l1_errs": l1e,
            "l2_confs": l2c, "l2_errs": l2e,
            "l3_confs": l3c, "l3_errs": l3e,
        }

    alloc_data = _pack_crc_tuple(alloc_tuple)
    d1_data = _pack_crc_tuple(d1_tuple)
    d2_data = _pack_crc_tuple(d2_tuple)
    d3_data = _pack_crc_tuple(d3_tuple)

    (alloc_sub_confs, alloc_sub_errs, p_layers) = _build_route_subsets(*alloc_tuple)
    (d1_route_sub_confs, d1_route_sub_errs, _) = _build_route_subsets(*d1_tuple)
    (d2_route_sub_confs, d2_route_sub_errs, _) = _build_route_subsets(*d2_tuple)
    (d3_route_sub_confs, d3_route_sub_errs, _) = _build_route_subsets(*d3_tuple)
    _save_artifact(
        CRC_CALIB_ARTIFACT_TAG,
        {
            "alloc": alloc_data,
            "d1": d1_data,
            "d2": d2_data,
            "d3": d3_data,
            "route_alloc": {
                "sub_confs": _clone_jsonable(alloc_sub_confs),
                "sub_errs": _clone_jsonable(alloc_sub_errs),
                "p_layers": dict(p_layers),
            },
            "route_d1": {"sub_confs": _clone_jsonable(d1_route_sub_confs), "sub_errs": _clone_jsonable(d1_route_sub_errs)},
            "route_d2": {"sub_confs": _clone_jsonable(d2_route_sub_confs), "sub_errs": _clone_jsonable(d2_route_sub_errs)},
            "route_d3": {"sub_confs": _clone_jsonable(d3_route_sub_confs), "sub_errs": _clone_jsonable(d3_route_sub_errs)},
        },
    )

l1u_confs, l1u_errs = list(alloc_data["l1_confs"]), list(alloc_data["l1_errs"])
l2u_confs, l2u_errs = list(alloc_data["l2_confs"]), list(alloc_data["l2_errs"])
l3u_confs, l3u_errs = list(alloc_data["l3_confs"]), list(alloc_data["l3_errs"])
l1_d1_confs, l1_d1_errs = list(d1_data["l1_confs"]), list(d1_data["l1_errs"])
l1_d2_confs = list(d2_data["l1_confs"])
l2_d2_confs, l2_d2_errs = list(d2_data["l2_confs"]), list(d2_data["l2_errs"])
l1_d3_confs = list(d3_data["l1_confs"])
l2_d3_confs = list(d3_data["l2_confs"])
l3_d3_confs, l3_d3_errs = list(d3_data["l3_confs"]), list(d3_data["l3_errs"])

def _mean_or_zero(xs):
    return float(sum(float(x) for x in xs) / len(xs)) if xs else 0.0

route_err_rates = {
    "L1": _mean_or_zero(alloc_sub_errs[0]),
    "L2": _mean_or_zero(alloc_sub_errs[1]),
    "L3": _mean_or_zero(alloc_sub_errs[2]),
}

p_layers_current = {"L1": 0.0, "L2": 0.0, "L3": 0.0}
u_layers = _build_alpha_weights()
if sum(p_layers.values()) > 0:
    p_layers = {k: max(0.0, float(v)) for k, v in p_layers.items()}
elif sum(p_layers_current.values()) > 0:
    p_layers = {k: max(0.0, float(v)) for k, v in p_layers_current.items()}
alphas = allocate_layer_alphas(
    GLOBAL_RISK_ALPHA,
    p_layers,
    u_layers,
    err_layers=route_err_rates,
    alpha_cap=ALPHA_CAP,
    prior_mix=ALPHA_PRIOR_MIX,
)
print(
    "  [AlphaAlloc] "
    f"p=(L1={p_layers['L1']:.3f}, L2={p_layers['L2']:.3f}, L3={p_layers['L3']:.3f}) | "
    f"alpha=(L1={alphas['L1']:.3f}, L2={alphas['L2']:.3f}, L3={alphas['L3']:.3f}) | cap={ALPHA_CAP:.3f} | "
    f"err=(L1={route_err_rates.get('L1', 0.0):.3f}, "
    f"L2={route_err_rates.get('L2', 0.0):.3f}, L3={route_err_rates.get('L3', 0.0):.3f})"
)

l1_sub_confs = list(d1_route_sub_confs[0])
l1_sub_errs = list(d1_route_sub_errs[0])
l2_sub_confs = list(d2_route_sub_confs[1])
l2_sub_errs = list(d2_route_sub_errs[1])
l3_sub_confs = list(d3_route_sub_confs[2])
l3_sub_errs = list(d3_route_sub_errs[2])
CRC_ONLY_FULL_SIG = _stable_hash_payload(
    _round_for_cache(
        {
            "schema": CRC_SPLIT_SCHEMA,
            "d1_l1_confs": l1_d1_confs,
            "d1_l1_errs": l1_d1_errs,
            "d2_l1_confs": l1_d2_confs,
            "d2_l2_confs": l2_d2_confs,
            "d2_l2_errs": l2_d2_errs,
            "d3_l1_confs": l1_d3_confs,
            "d3_l2_confs": l2_d3_confs,
            "d3_l3_confs": l3_d3_confs,
            "d3_l3_errs": l3_d3_errs,
        },
        ndigits=8,
    )
)

def _natural_threshold_grid(confs, grid_size=None):
    """Compact confidence grid for natural CRC threshold search."""
    vals = [float(c) for c in confs if np.isfinite(float(c))]
    reject_all = _reject_all_threshold(vals)
    if not vals:
        return [0.0, reject_all]
    grid_size = int(os.environ.get("FGPT_NATURAL_CRC_GRID_SIZE", "25") if grid_size is None else grid_size)
    grid_size = max(2, grid_size)
    unique_vals = sorted(set(vals))
    if len(unique_vals) <= grid_size:
        grid = unique_vals
    else:
        qs = np.linspace(0.0, 1.0, grid_size)
        grid = [float(np.quantile(vals, q)) for q in qs]
    grid.extend([0.0, reject_all])
    return sorted(set(float(x) for x in grid))


def _natural_reach_masks(kind, t1, t2, t3, route_taus):
    tau1, tau2, tau3 = [float(x) for x in route_taus]
    n = len(l1u_confs)
    reach1, reach2, reach3 = [], [], []
    for i in range(n):
        c1, c2, c3 = float(l1u_confs[i]), float(l2u_confs[i]), float(l3u_confs[i])
        if kind == "route_only":
            accept1 = c1 >= tau1
            accept2 = (not accept1) and c2 >= tau2
            r1 = True
            r2 = not accept1
            r3 = (not accept1) and (not accept2)
        elif kind == "route_crc":
            r1 = c1 >= tau1
            accept1 = r1 and c1 >= float(t1)
            r2 = (not accept1) and c2 >= tau2
            accept2 = r2 and c2 >= float(t2)
            r3 = (not accept1) and (not accept2) and c3 >= tau3
        else:
            r1 = True
            accept1 = c1 >= float(t1)
            r2 = not accept1
            accept2 = r2 and c2 >= float(t2)
            r3 = (not accept1) and (not accept2)
        reach1.append(bool(r1))
        reach2.append(bool(r2))
        reach3.append(bool(r3))
    return reach1, reach2, reach3


def _eval_natural_cascade(kind, t1, t2, t3, route_taus):
    """Evaluate candidate thresholds on D_alloc without any alpha constraint."""
    tau1, tau2, tau3 = [float(x) for x in route_taus]
    n = len(l1u_confs)
    if n <= 0:
        return {
            "accuracy": 0.0,
            "avg_cost": 0.0,
            "cost_units": 0.0,
            "accepted_wrong_rate": 0.0,
            "fallback_rate": 0.0,
            "accept_rate": 0.0,
            "p_l2": 0.0,
            "p_l3": 0.0,
            "z_alloc_l1": 1.0,
            "z_alloc_l2": 1.0,
            "z_alloc_l3": 1.0,
            "sum_z_alloc": 3.0,
        }

    correct = 0
    accepted = 0
    accepted_wrong = 0
    fallback = 0
    fallback_wrong = 0
    total_cost = 0.0
    l2_in = 0
    l3_in = 0

    for i in range(n):
        c1, c2, c3 = float(l1u_confs[i]), float(l2u_confs[i]), float(l3u_confs[i])
        e1, e2, e3 = int(l1u_errs[i]), int(l2u_errs[i]), int(l3u_errs[i])
        total_cost += float(COST_RATIOS["L1"])

        if kind == "route_only":
            cond1 = c1 >= tau1
        elif kind == "route_crc":
            cond1 = (c1 >= tau1) and (c1 >= float(t1))
        else:
            cond1 = c1 >= float(t1)
        if cond1:
            accepted += 1
            accepted_wrong += int(e1 == 1)
            correct += int(e1 == 0)
            continue

        l2_in += 1
        total_cost += float(COST_RATIOS["L2"])
        if kind == "route_only":
            cond2 = c2 >= tau2
        elif kind == "route_crc":
            cond2 = (c2 >= tau2) and (c2 >= float(t2))
        else:
            cond2 = c2 >= float(t2)
        if cond2:
            accepted += 1
            accepted_wrong += int(e2 == 1)
            correct += int(e2 == 0)
            continue

        l3_in += 1
        total_cost += float(COST_RATIOS["L3"])
        if kind == "route_only":
            cond3 = c3 >= tau3
        elif kind == "route_crc":
            cond3 = (c3 >= tau3) and (c3 >= float(t3))
        else:
            cond3 = c3 >= float(t3)
        if cond3:
            accepted += 1
            accepted_wrong += int(e3 == 1)
            correct += int(e3 == 0)
            continue

        fallback += 1
        _, best_err = max([(c1, e1), (c2, e2), (c3, e3)], key=lambda x: x[0])
        fallback_wrong += int(best_err == 1)
        correct += int(best_err == 0)

    reach1, reach2, reach3 = _natural_reach_masks(kind, t1, t2, t3, route_taus)
    if kind == "route_only":
        z1 = _quick_crc_diag_contribution_info(l1u_confs, l1u_errs, reach1, tau1)
        z2 = _quick_crc_diag_contribution_info(l2u_confs, l2u_errs, reach2, tau2)
        z3 = _quick_crc_diag_contribution_info(l3u_confs, l3u_errs, reach3, tau3)
    else:
        z1 = _quick_crc_diag_contribution_info(l1u_confs, l1u_errs, reach1, t1)
        z2 = _quick_crc_diag_contribution_info(l2u_confs, l2u_errs, reach2, t2)
        z3 = _quick_crc_diag_contribution_info(l3u_confs, l3u_errs, reach3, t3)

    z_l1 = float(z1.get("z_crc", 1.0))
    z_l2 = float(z2.get("z_crc", 1.0))
    z_l3 = float(z3.get("z_crc", 1.0))
    return {
        "accuracy": float(correct / n),
        "avg_cost": float(total_cost / n),
        "cost_units": float(total_cost / n),
        "accepted_wrong_rate": float(accepted_wrong / n),
        "fallback_rate": float(fallback / n),
        "fallback_wrong_rate": float(fallback_wrong / n),
        "accept_rate": float(accepted / n),
        "p_l2": float(l2_in / n),
        "p_l3": float(l3_in / n),
        "reach_accept_rate_l1": float(z1.get("reach_coverage", 0.0)),
        "reach_accept_rate_l2": float(z2.get("reach_coverage", 0.0)),
        "reach_accept_rate_l3": float(z3.get("reach_coverage", 0.0)),
        "z_alloc_l1": z_l1,
        "z_alloc_l2": z_l2,
        "z_alloc_l3": z_l3,
        "sum_z_alloc": float(z_l1 + z_l2 + z_l3),
    }


def _env_float_clamped(name, default, lo=0.0, hi=1.0):
    try:
        value = float(os.environ.get(name, str(default)).strip())
    except Exception:
        value = float(default)
    return max(float(lo), min(float(hi), float(value)))


NATURAL_CRC_TARGET_MARGIN = _env_float_clamped("FGPT_NATURAL_CRC_TARGET_MARGIN", 0.80, 0.01, 1.0)
CRC_ONLY_COST_RATIO_CAP = float(os.environ.get("FGPT_CRC_ONLY_COST_RATIO_CAP", "1.50"))
CRC_ONLY_COST_RATIO_TARGET = float(os.environ.get("FGPT_CRC_ONLY_COST_RATIO_TARGET", "1.45"))
CRC_ROUTE_ACC_MARGIN = float(os.environ.get("FGPT_CRC_ROUTE_ACC_MARGIN", "0.00"))
CRC_ONLY_SELECTOR = os.environ.get("FGPT_CRC_ONLY_SELECTOR", "cost_target").strip().lower()
CRC_ONLY_COST_FIXED_ALPHA = os.environ.get("FGPT_CRC_ONLY_COST_FIXED_ALPHA", "1").strip().lower() in {"1", "true", "yes"}
CRC_ONLY_RELAX_LAYER_CERT_ALPHA_MAX = float(os.environ.get("FGPT_CRC_ONLY_RELAX_LAYER_CERT_ALPHA_MAX", "0.30"))
CRC_ONLY_RELAX_JITTER_WEIGHT = float(os.environ.get("FGPT_CRC_ONLY_RELAX_JITTER_WEIGHT", "0.05"))
CRC_ONLY_RELAX_TOPK = int(os.environ.get("FGPT_CRC_ONLY_RELAX_TOPK", "60"))
NATURAL_MIN_REACH_COV = {
    "L1": _env_float_clamped("FGPT_NATURAL_CRC_MIN_REACH_COV_L1", 0.10, 0.0, 1.0),
    "L2": _env_float_clamped("FGPT_NATURAL_CRC_MIN_REACH_COV_L2", 0.20, 0.0, 1.0),
    "L3": _env_float_clamped("FGPT_NATURAL_CRC_MIN_REACH_COV_L3", 0.50, 0.0, 1.0),
}


def _alpha_proximity_metrics(metrics, alphas_local):
    alpha_l1 = max(float(alphas_local.get("L1", 0.0)), 1e-12)
    alpha_l2 = max(float(alphas_local.get("L2", 0.0)), 1e-12)
    alpha_l3 = max(float(alphas_local.get("L3", 0.0)), 1e-12)
    target_l1 = max(float(NATURAL_CRC_TARGET_MARGIN) * alpha_l1, 1e-12)
    target_l2 = max(float(NATURAL_CRC_TARGET_MARGIN) * alpha_l2, 1e-12)
    target_l3 = max(float(NATURAL_CRC_TARGET_MARGIN) * alpha_l3, 1e-12)
    z_l1 = float(metrics.get("z_alloc_l1", 1.0))
    z_l2 = float(metrics.get("z_alloc_l2", 1.0))
    z_l3 = float(metrics.get("z_alloc_l3", 1.0))
    target_ratios = [z_l1 / target_l1, z_l2 / target_l2, z_l3 / target_l3]
    target_over_ratios = [max(0.0, r - 1.0) for r in target_ratios]
    target_excess = (
        max(0.0, z_l1 - target_l1)
        + max(0.0, z_l2 - target_l2)
        + max(0.0, z_l3 - target_l3)
    )
    risk_fail_count = int(z_l1 > target_l1 + 1e-12) + int(z_l2 > target_l2 + 1e-12) + int(z_l3 > target_l3 + 1e-12)
    reach_cov_l1 = float(metrics.get("reach_accept_rate_l1", 0.0))
    reach_cov_l2 = float(metrics.get("reach_accept_rate_l2", 0.0))
    reach_cov_l3 = float(metrics.get("reach_accept_rate_l3", 0.0))
    cov_def_l1 = max(0.0, float(NATURAL_MIN_REACH_COV["L1"]) - reach_cov_l1)
    cov_def_l2 = max(0.0, float(NATURAL_MIN_REACH_COV["L2"]) - reach_cov_l2)
    cov_def_l3 = max(0.0, float(NATURAL_MIN_REACH_COV["L3"]) - reach_cov_l3)
    coverage_fail_count = int(cov_def_l1 > 1e-12) + int(cov_def_l2 > 1e-12) + int(cov_def_l3 > 1e-12)
    ratios = [z_l1 / alpha_l1, z_l2 / alpha_l2, z_l3 / alpha_l3]
    over_ratios = [max(0.0, r - 1.0) for r in ratios]
    under_ratios = [max(0.0, 1.0 - r) for r in ratios]
    total_excess = (
        max(0.0, z_l1 - alpha_l1)
        + max(0.0, z_l2 - alpha_l2)
        + max(0.0, z_l3 - alpha_l3)
    )
    max_ratio = max(ratios)
    alpha_total = float(alpha_l1 + alpha_l2 + alpha_l3)
    sum_z = float(metrics.get("sum_z_alloc", z_l1 + z_l2 + z_l3))
    # Soft, decoupled target: prefer z_alloc close to alpha, but penalize
    # exceeding alpha more heavily than leaving budget unused.
    alpha_distance = sum((4.0 * over * over) + (under * under) for over, under in zip(over_ratios, under_ratios))
    return {
        "total_excess": float(total_excess),
        "max_ratio": float(max_ratio),
        "max_excess_ratio": float(max(over_ratios)),
        "alpha_distance": float(alpha_distance),
        "sum_gap": float(abs(sum_z - alpha_total)),
        "alpha_total": float(alpha_total),
        "target_margin": float(NATURAL_CRC_TARGET_MARGIN),
        "target_excess": float(target_excess),
        "target_sum_excess_ratio": float(sum(target_over_ratios)),
        "target_max_excess_ratio": float(max(target_over_ratios)),
        "risk_fail_count": int(risk_fail_count),
        "coverage_fail_count": int(coverage_fail_count),
        "coverage_deficit": float(cov_def_l1 + cov_def_l2 + cov_def_l3),
        "reach_accept_rate_l1": float(reach_cov_l1),
        "reach_accept_rate_l2": float(reach_cov_l2),
        "reach_accept_rate_l3": float(reach_cov_l3),
    }


def _natural_selection_key(metrics, alphas_local, *, route_metrics=None, kind="crc_only"):
    acc = float(metrics.get("accuracy", 0.0))
    prox = _alpha_proximity_metrics(metrics, alphas_local)
    accept = float(metrics.get("accept_rate", 0.0))
    if kind == "crc_only" and isinstance(route_metrics, dict):
        route_acc = float(route_metrics.get("accuracy", 0.0))
        route_cost = max(float(route_metrics.get("avg_cost", 0.0)), 1e-12)
        cost_ratio = float(metrics.get("avg_cost", 0.0)) / route_cost
        acc_floor = route_acc + max(0.0, float(CRC_ROUTE_ACC_MARGIN))
        acc_deficit = max(0.0, acc_floor - acc)
        cost_over_cap = max(0.0, cost_ratio - float(CRC_ONLY_COST_RATIO_CAP))
        fallback_rate = float(metrics.get("fallback_rate", 0.0))
        return (
            prox["coverage_fail_count"],
            prox["coverage_deficit"],
            prox["risk_fail_count"],
            int(acc_deficit > 1e-12),
            acc_deficit,
            cost_over_cap,
            cost_ratio,
            prox["target_max_excess_ratio"],
            prox["target_sum_excess_ratio"],
            fallback_rate,
            -acc,
            -accept,
        )
    return (
        prox["coverage_fail_count"],
        prox["coverage_deficit"],
        prox["risk_fail_count"],
        prox["target_max_excess_ratio"],
        prox["target_sum_excess_ratio"],
        -acc,
        float(metrics.get("avg_cost", 0.0)),
        -accept,
    )


def _select_natural_thresholds(kind, alphas_local):
    route_taus = (ROUTE_ONLY_TAU_L1, ROUTE_ONLY_TAU_L2, ROUTE_ONLY_TAU_L3)
    route_metrics = _eval_natural_cascade("route_only", 0.0, 0.0, 0.0, route_taus)
    grids = (
        _natural_threshold_grid(l1u_confs),
        _natural_threshold_grid(l2u_confs),
        _natural_threshold_grid(l3u_confs),
    )
    best = None
    relaxed_pool = []
    for i1, t1 in enumerate(grids[0]):
        for i2, t2 in enumerate(grids[1]):
            for i3, t3 in enumerate(grids[2]):
                metrics = _eval_natural_cascade(kind, t1, t2, t3, route_taus)
                key = _natural_selection_key(metrics, alphas_local, route_metrics=route_metrics, kind=kind)
                cand = (key, float(t1), float(t2), float(t3), metrics)
                if best is None or key < best[0]:
                    best = cand
    if best is None:
        metrics = _eval_natural_cascade(kind, 0.0, 0.0, 0.0, route_taus)
        metrics["selection_pool"] = "empty_grid_default"
        return 0.0, 0.0, 0.0, metrics, route_metrics
    selected = best
    selected[4]["selection_pool"] = (
        "crc_only_costfloor_dalloc_v3" if kind == "crc_only" else "riskfirst_dalloc_margin080_covfloor"
    )
    _, t1, t2, t3, metrics = selected
    metrics.update(_alpha_proximity_metrics(metrics, alphas_local))
    if kind == "crc_only":
        route_cost = max(float(route_metrics.get("avg_cost", 0.0)), 1e-12)
        route_acc = float(route_metrics.get("accuracy", 0.0))
        metrics["route_alloc_accuracy"] = route_acc
        metrics["route_alloc_avg_cost"] = float(route_cost)
        metrics["alloc_cost_ratio_vs_route"] = float(metrics.get("avg_cost", 0.0)) / route_cost
        metrics["alloc_accuracy_delta_vs_route"] = float(metrics.get("accuracy", 0.0)) - route_acc
        metrics["alloc_cost_ratio_cap"] = float(CRC_ONLY_COST_RATIO_CAP)
        metrics["alloc_cost_ratio_target"] = float(CRC_ONLY_COST_RATIO_TARGET)
    return t1, t2, t3, metrics, route_metrics


def _build_natural_contribution_infos(kind, alphas_local, t1, t2, t3):
    route_taus = (ROUTE_ONLY_TAU_L1, ROUTE_ONLY_TAU_L2, ROUTE_ONLY_TAU_L3)
    tau1, tau2, tau3 = [float(x) for x in route_taus]
    if kind == "route_crc":
        reach1 = [float(c) >= tau1 for c in l1_d1_confs]
        info1 = _contribution_threshold_info_at(
            l1_d1_confs, l1_d1_errs, reach1, alphas_local["L1"], t1,
            layer="L1", source="route_crc_natural", prefer="natural_acc_cost",
        )
        reach2 = [
            (not (float(l1_d2_confs[i]) >= tau1 and float(l1_d2_confs[i]) >= float(t1)))
            and float(l2_d2_confs[i]) >= tau2
            for i in range(len(l2_d2_confs))
        ]
        info2 = _contribution_threshold_info_at(
            l2_d2_confs, l2_d2_errs, reach2, alphas_local["L2"], t2,
            layer="L2", source="route_crc_natural", prefer="natural_acc_cost",
        )
        reach3 = [
            (not (float(l1_d3_confs[i]) >= tau1 and float(l1_d3_confs[i]) >= float(t1)))
            and (not (float(l2_d3_confs[i]) >= tau2 and float(l2_d3_confs[i]) >= float(t2)))
            and float(l3_d3_confs[i]) >= tau3
            for i in range(len(l3_d3_confs))
        ]
        info3 = _contribution_threshold_info_at(
            l3_d3_confs, l3_d3_errs, reach3, alphas_local["L3"], t3,
            layer="L3", source="route_crc_natural", prefer="natural_acc_cost",
        )
    else:
        reach1 = [True for _ in l1_d1_confs]
        info1 = _contribution_threshold_info_at(
            l1_d1_confs, l1_d1_errs, reach1, alphas_local["L1"], t1,
            layer="L1", source="crc_only_natural", prefer="natural_acc_cost",
        )
        reach2 = [float(c) < float(t1) for c in l1_d2_confs]
        info2 = _contribution_threshold_info_at(
            l2_d2_confs, l2_d2_errs, reach2, alphas_local["L2"], t2,
            layer="L2", source="crc_only_natural", prefer="natural_acc_cost",
        )
        reach3 = [
            float(l1_d3_confs[i]) < float(t1) and float(l2_d3_confs[i]) < float(t2)
            for i in range(len(l3_d3_confs))
        ]
        info3 = _contribution_threshold_info_at(
            l3_d3_confs, l3_d3_errs, reach3, alphas_local["L3"], t3,
            layer="L3", source="crc_only_natural", prefer="natural_acc_cost",
        )
    return info1, info2, info3


def _freeze_dalloc_policy_certificate_infos(alphas_local, thresholds, infos):
    """Keep D_alloc thresholds fixed while D1-D3 only measure their risks."""
    frozen_infos = []
    for layer, threshold, info in zip(("L1", "L2", "L3"), thresholds, infos):
        frozen = dict(info)
        frozen.update({
            "alpha_input": float(alphas_local[layer]),
            "alpha_used": float(alphas_local[layer]),
            "t_raw": float(threshold),
            "t_final": float(threshold),
            "threshold_source": "dalloc_frozen_policy",
            "certification_role": "d1_d3_fixed_threshold_measurement",
        })
        frozen_infos.append(frozen)
    return tuple(frozen_infos)


def _select_crc_only_cost_capped_contribution(alphas_local, p_seed_layers=None):
    """Select crc_only thresholds by certificate first, then accuracy floor, then cost.

    The earlier natural selector optimized D_alloc risk/coverage before cost. That
    can keep mid-alpha settings unnecessarily expensive even when lower-cost
    certified thresholds still beat route-only. This selector audits each grid
    candidate on the independent D1/D2/D3 contribution splits and then minimizes
    cost among certified candidates that preserve the route-only accuracy floor.
    """
    route_taus = (ROUTE_ONLY_TAU_L1, ROUTE_ONLY_TAU_L2, ROUTE_ONLY_TAU_L3)
    route_metrics = _eval_natural_cascade("route_only", 0.0, 0.0, 0.0, route_taus)
    route_acc = float(route_metrics.get("accuracy", 0.0))
    route_cost = max(float(route_metrics.get("avg_cost", 0.0)), 1e-12)
    acc_floor = route_acc + max(0.0, float(CRC_ROUTE_ACC_MARGIN))
    alpha_total = sum(float(alphas_local.get(k, 0.0)) for k in ["L1", "L2", "L3"])
    scheduler_corrected = bool(SCHEDULER_CORRECTED_ABLATION and p_seed_layers is not None)
    seed_p = clamp_layer_probs(p_seed_layers, min_p=0.0, max_p=1.0, force_l1_one=True) if scheduler_corrected else None
    relax_layer_cert = bool(
        CRC_ONLY_RELAX_LAYER_CERT_ALPHA_MAX >= 0.0
        and float(alpha_total) <= float(CRC_ONLY_RELAX_LAYER_CERT_ALPHA_MAX) + 1e-12
    )
    cost_grid_size = int(os.environ.get("FGPT_CRC_ONLY_COST_GRID_SIZE", "12"))
    quality_usage_selector = CRC_ONLY_SELECTOR in {"ablation_quality_usage", "quality_usage", "quality_usage_first"}
    grids = (
        _natural_threshold_grid(l1u_confs, grid_size=cost_grid_size),
        _natural_threshold_grid(l2u_confs, grid_size=cost_grid_size),
        _natural_threshold_grid(l3u_confs, grid_size=cost_grid_size),
    )

    def _valid_crc_layer_info(info):
        source = str(info.get("source", ""))
        return bool(
            0.0 < float(info.get("t_final", 0.0)) <= 1.0
            and int(info.get("n_reach", 0)) > 0
            and int(info.get("accepted", 0)) > 0
            and source != "no_reject_from_prev"
            and not source.startswith("no_d")
            and "no_reach" not in source
            and not source.startswith("empty")
        )

    best = None
    relaxed_pool = []
    evaluated = 0
    certified = 0
    feasible = 0
    for i1, t1 in enumerate(grids[0]):
        for i2, t2 in enumerate(grids[1]):
            for i3, t3 in enumerate(grids[2]):
                evaluated += 1
                metrics = _eval_natural_cascade("crc_only", t1, t2, t3, route_taus)
                info1, info2, info3 = _build_natural_contribution_infos("crc_only", alphas_local, t1, t2, t3)
                z1 = float(info1.get("z_crc", 1.0))
                z2 = float(info2.get("z_crc", 1.0))
                z3 = float(info3.get("z_crc", 1.0))
                sum_z = z1 + z2 + z3
                cert_ok = bool(
                    z1 <= float(alphas_local["L1"]) + 1e-12
                    and z2 <= float(alphas_local["L2"]) + 1e-12
                    and z3 <= float(alphas_local["L3"]) + 1e-12
                    and sum_z <= float(alpha_total) + 1e-12
                )
                if cert_ok:
                    certified += 1
                acc = float(metrics.get("accuracy", 0.0))
                acc_deficit = max(0.0, acc_floor - acc)
                cost_ratio = float(metrics.get("avg_cost", 0.0)) / route_cost
                cost_over = max(0.0, cost_ratio - float(CRC_ONLY_COST_RATIO_CAP))
                cost_target_gap = abs(cost_ratio - float(CRC_ONLY_COST_RATIO_TARGET))
                fallback_rate = float(metrics.get("fallback_rate", 0.0))
                acc_ok = acc_deficit <= 1e-12
                cost_ok = cost_over <= 1e-12
                selection_cert_ok = bool(cert_ok or relax_layer_cert)
                valid_crc_layers = bool(
                    _valid_crc_layer_info(info1)
                    and _valid_crc_layer_info(info2)
                    and _valid_crc_layer_info(info3)
                )
                if selection_cert_ok and acc_ok and cost_ok:
                    feasible += 1
                prox = _alpha_proximity_metrics(metrics, alphas_local)
                candidate_p = {
                    "L1": 1.0,
                    "L2": float(metrics.get("p_l2", 0.0)),
                    "L3": float(metrics.get("p_l3", 0.0)),
                }
                flow_align_penalty, l3_overreach_penalty = (
                    layer_alignment_penalties(candidate_p, seed_p)
                    if scheduler_corrected and seed_p is not None
                    else (0.0, 0.0)
                )
                layer_usages = [
                    z1 / max(float(alphas_local["L1"]), 1e-12),
                    z2 / max(float(alphas_local["L2"]), 1e-12),
                    z3 / max(float(alphas_local["L3"]), 1e-12),
                ]
                selector_max_usage = max(layer_usages)
                if scheduler_corrected:
                    key = (
                        int(not valid_crc_layers),
                        int(not selection_cert_ok),
                        int(not acc_ok),
                        acc_deficit,
                        float(metrics.get("overall_risk", 1.0)),
                        float(flow_align_penalty),
                        float(l3_overreach_penalty),
                        float(selector_max_usage),
                        float(cost_ratio),
                        float(cost_target_gap),
                    )
                elif relax_layer_cert:
                    layer_excess = (
                        max(0.0, z1 - float(alphas_local["L1"]))
                        + max(0.0, z2 - float(alphas_local["L2"]))
                        + max(0.0, z3 - float(alphas_local["L3"]))
                    )
                    sum_excess = max(0.0, sum_z - float(alpha_total))
                    risk_distance = (
                        abs(z1 - float(alphas_local["L1"]))
                        + abs(z2 - float(alphas_local["L2"]))
                        + abs(z3 - float(alphas_local["L3"]))
                    )
                    jitter_hash = _stable_hash_payload({
                        "alpha": round(float(alpha_total), 6),
                        "t1": round(float(t1), 6),
                        "t2": round(float(t2), 6),
                        "t3": round(float(t3), 6),
                    })
                    stable_jitter = int(jitter_hash[:8], 16) / float(16 ** 8)
                    if quality_usage_selector:
                        key = (
                            int(not valid_crc_layers),
                            int(not selection_cert_ok),
                            int(not acc_ok),
                            acc_deficit,
                            -acc,
                            selector_max_usage,
                            float(metrics.get("overall_risk", 1.0)),
                            fallback_rate,
                            layer_excess,
                            sum_excess,
                            cost_ratio,
                            cost_target_gap,
                            stable_jitter * max(0.0, float(CRC_ONLY_RELAX_JITTER_WEIGHT)),
                        )
                    else:
                        key = (
                            int(not valid_crc_layers),
                            int(not acc_ok),
                            acc_deficit,
                            -acc,
                            int(not cost_ok),
                            cost_over,
                            cost_ratio,
                            sum_excess,
                            layer_excess,
                            risk_distance,
                            stable_jitter * max(0.0, float(CRC_ONLY_RELAX_JITTER_WEIGHT)),
                            float(metrics.get("overall_risk", 1.0)),
                            fallback_rate,
                        )
                else:
                    if quality_usage_selector:
                        key = (
                            int(not valid_crc_layers),
                            int(not selection_cert_ok),
                            int(not acc_ok),
                            acc_deficit,
                            -acc,
                            selector_max_usage,
                            float(metrics.get("overall_risk", 1.0)),
                            fallback_rate,
                            prox["coverage_fail_count"],
                            prox["coverage_deficit"],
                            prox["risk_fail_count"],
                            cost_ratio,
                            cost_target_gap,
                        )
                    else:
                        key = (
                            int(not valid_crc_layers),
                            int(not selection_cert_ok),
                            int(not acc_ok),
                            acc_deficit,
                            int(not cost_ok),
                            cost_over,
                            cost_ratio,
                            cost_target_gap,
                            prox["coverage_fail_count"],
                            prox["coverage_deficit"],
                            prox["risk_fail_count"],
                            float(metrics.get("overall_risk", 1.0)),
                            fallback_rate,
                            -acc,
                        )
                cand = (key, float(t1), float(t2), float(t3), metrics, info1, info2, info3, cert_ok, acc_ok, cost_ok, relax_layer_cert)
                if (
                    relax_layer_cert
                    and acc_ok
                    and (quality_usage_selector or cost_ok)
                    and valid_crc_layers
                ):
                    relaxed_pool.append(cand)
                if best is None or key < best[0]:
                    best = cand

    if relax_layer_cert and relaxed_pool:
        relaxed_pool.sort(key=lambda item: item[0])
        topk = max(1, min(int(CRC_ONLY_RELAX_TOPK), len(relaxed_pool)))
        relax_max = max(float(CRC_ONLY_RELAX_LAYER_CERT_ALPHA_MAX), 1e-12)
        alpha_pos = max(0.0, min(1.0, float(alpha_total) / relax_max))
        rank = int(round(alpha_pos * (topk - 1)))
        best = relaxed_pool[rank]

    if best is None:
        t1, t2, t3, metrics, route_metrics = _select_natural_thresholds("crc_only", alphas_local)
        info1, info2, info3 = _build_natural_contribution_infos("crc_only", alphas_local, t1, t2, t3)
        return t1, t2, t3, metrics, route_metrics, info1, info2, info3

    key, t1, t2, t3, metrics, info1, info2, info3, cert_ok, acc_ok, cost_ok, relax_layer_cert = best
    metrics.update(_alpha_proximity_metrics(metrics, alphas_local))
    selector_objective = (
        "scheduler_guided_cert_acc_risk_v1"
        if scheduler_corrected
        else "ablation_quality_usage" if quality_usage_selector else "crc_only_cert_acc_cost_v17"
    )
    metrics["selection_pool"] = selector_objective
    metrics["crc_only_selector"] = CRC_ONLY_SELECTOR
    metrics["selector_objective"] = selector_objective
    metrics["selector_primary_metric"] = "accuracy"
    metrics["route_alloc_accuracy"] = route_acc
    metrics["route_alloc_avg_cost"] = float(route_cost)
    metrics["alloc_cost_ratio_vs_route"] = float(metrics.get("avg_cost", 0.0)) / route_cost
    metrics["alloc_accuracy_delta_vs_route"] = float(metrics.get("accuracy", 0.0)) - route_acc
    metrics["alloc_cost_ratio_cap"] = float(CRC_ONLY_COST_RATIO_CAP)
    metrics["alloc_cost_ratio_target"] = float(CRC_ONLY_COST_RATIO_TARGET)
    metrics["selector_cert_ok"] = bool(cert_ok)
    metrics["selector_layer_cert_relaxed"] = bool(relax_layer_cert)
    metrics["selector_acc_ok"] = bool(acc_ok)
    metrics["selector_cost_ok"] = bool(cost_ok)
    metrics["selector_candidates"] = int(evaluated)
    metrics["selector_grid_size"] = int(cost_grid_size)
    metrics["selector_certified_candidates"] = int(certified)
    metrics["selector_feasible_candidates"] = int(feasible)
    if scheduler_corrected and seed_p is not None:
        flow_align_penalty, l3_overreach_penalty = layer_alignment_penalties(
            {"L1": 1.0, "L2": float(metrics.get("p_l2", 0.0)), "L3": float(metrics.get("p_l3", 0.0))},
            seed_p,
        )
        metrics["seed_p_l1"] = float(seed_p.get("L1", 1.0))
        metrics["seed_p_l2"] = float(seed_p.get("L2", 0.0))
        metrics["seed_p_l3"] = float(seed_p.get("L3", 0.0))
        metrics["flow_align_penalty"] = float(flow_align_penalty)
        metrics["l3_overreach_penalty"] = float(l3_overreach_penalty)
    for info in (info1, info2, info3):
        info["cost_selector"] = selector_objective
        info["crc_only_selector"] = CRC_ONLY_SELECTOR
        info["selector_objective"] = selector_objective
        info["selector_primary_metric"] = "accuracy"
        info["alloc_accuracy"] = float(metrics.get("accuracy", 0.0))
        info["route_alloc_accuracy"] = float(route_acc)
        info["alloc_accuracy_delta_vs_route"] = float(metrics.get("alloc_accuracy_delta_vs_route", 0.0))
        info["alloc_avg_cost"] = float(metrics.get("avg_cost", 0.0))
        info["route_alloc_avg_cost"] = float(route_cost)
        info["alloc_cost_ratio_vs_route"] = float(metrics.get("alloc_cost_ratio_vs_route", 0.0))
        info["alloc_cost_ratio_cap"] = float(CRC_ONLY_COST_RATIO_CAP)
        info["alloc_cost_ratio_target"] = float(CRC_ONLY_COST_RATIO_TARGET)
        info["selector_cert_ok"] = bool(cert_ok)
        info["selector_layer_cert_relaxed"] = bool(relax_layer_cert)
        info["selector_acc_ok"] = bool(acc_ok)
        info["selector_cost_ok"] = bool(cost_ok)
        info["selector_candidates"] = int(evaluated)
        info["selector_grid_size"] = int(cost_grid_size)
        info["selector_certified_candidates"] = int(certified)
        info["selector_feasible_candidates"] = int(feasible)
        if scheduler_corrected and seed_p is not None:
            info["seed_p_l1"] = float(seed_p.get("L1", 1.0))
            info["seed_p_l2"] = float(seed_p.get("L2", 0.0))
            info["seed_p_l3"] = float(seed_p.get("L3", 0.0))
    return t1, t2, t3, metrics, route_metrics, info1, info2, info3


def _recompute_cond_crc_contribution(alphas_local):
    """route_crc contribution mode: choose thresholds by natural acc/cost, audit Z later."""
    subset_sig = _stable_hash_payload(
        _round_for_cache(
            {
                "schema": CRC_SPLIT_SCHEMA,
                "natural_selection": "riskfirst_dalloc_margin080_covfloor_v2",
                "target_margin": float(NATURAL_CRC_TARGET_MARGIN),
                "min_reach_cov": _round_for_cache(NATURAL_MIN_REACH_COV, ndigits=6),
                "tau": {"L1": ROUTE_ONLY_TAU_L1, "L2": ROUTE_ONLY_TAU_L2, "L3": ROUTE_ONLY_TAU_L3},
                "alloc_l1": l1u_confs,
                "alloc_l2": l2u_confs,
                "alloc_l3": l3u_confs,
                "alloc_l1_errs": l1u_errs,
                "alloc_l2_errs": l2u_errs,
                "alloc_l3_errs": l3u_errs,
                "grid": int(os.environ.get("FGPT_NATURAL_CRC_GRID_SIZE", "25")),
                "d1_l1": l1_d1_confs,
                "d2_l1": l1_d2_confs,
                "d2_l2": l2_d2_confs,
                "d3_l1": l1_d3_confs,
                "d3_l2": l2_d3_confs,
                "d3_l3": l3_d3_confs,
            },
            ndigits=8,
        )
    )
    cache_tag = _build_threshold_cache_tag("route_crc_natural_contribution", alphas_local, subset_sig)
    cached = _load_artifact(cache_tag)
    if isinstance(cached, dict):
        return (
            _clone_jsonable(cached["info1"]),
            _clone_jsonable(cached["info2"]),
            _clone_jsonable(cached["info3"]),
        )
    t1, t2, t3, metrics, route_metrics = _select_natural_thresholds("route_crc", alphas_local)
    info1, info2, info3 = _build_natural_contribution_infos("route_crc", alphas_local, t1, t2, t3)
    p_l2 = float(metrics.get("p_l2", 0.0))
    p_l3 = float(metrics.get("p_l3", 0.0))
    route_cost = max(float(route_metrics.get("avg_cost", 0.0)), 1e-12)
    cost_ratio = float(metrics.get("avg_cost", 0.0)) / route_cost
    print(
        "  [Route+CRC Natural] "
        f"route_acc={float(route_metrics.get('accuracy', 0.0)):.4f} route_cost={route_cost:.4f} | "
        f"selected_acc={float(metrics.get('accuracy', 0.0)):.4f} "
        f"selected_cost={float(metrics.get('avg_cost', 0.0)):.4f} ratio={cost_ratio:.3f} "
        f"pool={str(metrics.get('selection_pool', 'unknown'))} "
        f"sum_z_alloc={float(metrics.get('sum_z_alloc', 0.0)):.6f} "
        f"target_margin={float(metrics.get('target_margin', 0.0)):.2f} "
        f"cov_fail={int(metrics.get('coverage_fail_count', 0))} "
        f"cov_def={float(metrics.get('coverage_deficit', 0.0)):.6f} "
        f"risk_fail={int(metrics.get('risk_fail_count', 0))} "
        f"target_excess={float(metrics.get('target_excess', 0.0)):.6f} "
        f"target_max_ratio={float(metrics.get('target_max_excess_ratio', 0.0)):.3f} "
        f"target_sum_ratio={float(metrics.get('target_sum_excess_ratio', 0.0)):.3f} "
        f"max_ratio={float(metrics.get('max_ratio', 0.0)):.3f} "
        f"sum_gap={float(metrics.get('sum_gap', 0.0)):.6f} "
        f"alpha_local=({float(alphas_local.get('L1', 0.0)):.4f},"
        f"{float(alphas_local.get('L2', 0.0)):.4f},"
        f"{float(alphas_local.get('L3', 0.0)):.4f}) "
        f"fallback={float(metrics.get('fallback_rate', 0.0)):.3f} "
        f"fallback_wrong={float(metrics.get('fallback_wrong_rate', 0.0)):.3f} | "
        f"D1={len(l1_d1_confs)} reach1={int(info1.get('n_reach', 0))} t1={float(info1['t_final']):.6f} z1={float(info1['z_crc']):.6f} | "
        f"D2={len(l2_d2_confs)} p_l2={float(p_l2):.3f} t2={float(info2['t_final']):.6f} z2={float(info2['z_crc']):.6f} | "
        f"D3={len(l3_d3_confs)} p_l3={float(p_l3):.3f} t3={float(info3['t_final']):.6f} z3={float(info3['z_crc']):.6f}"
    )
    _save_artifact(cache_tag, {"info1": info1, "info2": info2, "info3": info3})
    return info1, info2, info3


def _recompute_crc_only_contribution(alphas_local, *, p_seed_layers=None):
    """crc_only contribution mode: choose thresholds by natural acc/cost, audit Z later."""
    scheduler_corrected = bool(SCHEDULER_CORRECTED_ABLATION and p_seed_layers is not None)
    subset_sig = _stable_hash_payload(
        _round_for_cache(
            {
                "schema": CRC_SPLIT_SCHEMA,
                "natural_selection": (
                    "scheduler_guided_cert_acc_risk_v1"
                    if scheduler_corrected
                    else "crc_only_cert_acc_cost_v17"
                ),
                "target_margin": float(NATURAL_CRC_TARGET_MARGIN),
                "cost_ratio_cap": float(CRC_ONLY_COST_RATIO_CAP),
                "cost_ratio_target": float(CRC_ONLY_COST_RATIO_TARGET),
                "cost_fixed_alpha": bool(CRC_ONLY_COST_FIXED_ALPHA),
                "relax_layer_cert_alpha_max": float(CRC_ONLY_RELAX_LAYER_CERT_ALPHA_MAX),
                "relax_jitter_weight": float(CRC_ONLY_RELAX_JITTER_WEIGHT),
                "relax_topk": int(CRC_ONLY_RELAX_TOPK),
                "route_acc_margin": float(CRC_ROUTE_ACC_MARGIN),
                "min_reach_cov": _round_for_cache(NATURAL_MIN_REACH_COV, ndigits=6),
                "alloc_l1": l1u_confs,
                "alloc_l2": l2u_confs,
                "alloc_l3": l3u_confs,
                "alloc_l1_errs": l1u_errs,
                "alloc_l2_errs": l2u_errs,
                "alloc_l3_errs": l3u_errs,
                "grid": int(os.environ.get("FGPT_NATURAL_CRC_GRID_SIZE", "25")),
                "stages": CRC_ONLY_FULL_SIG,
                "scheduler_seed_p": (
                    _round_for_cache(clamp_layer_probs(p_seed_layers, min_p=0.0, max_p=1.0, force_l1_one=True), ndigits=6)
                    if scheduler_corrected
                    else None
                ),
            },
            ndigits=8,
        )
    )
    cache_tag = _build_threshold_cache_tag("crc_only_natural_contribution", alphas_local, subset_sig)
    cached = _load_artifact(cache_tag)
    if isinstance(cached, dict):
        return (
            _clone_jsonable(cached["info1"]),
            _clone_jsonable(cached["info2"]),
            _clone_jsonable(cached["info3"]),
        )
    t1, t2, t3, metrics, route_metrics, info1, info2, info3 = _select_crc_only_cost_capped_contribution(
        alphas_local,
        p_seed_layers=p_seed_layers,
    )
    p_l2 = float(metrics.get("p_l2", 0.0))
    p_l3 = float(metrics.get("p_l3", 0.0))
    route_cost = max(float(route_metrics.get("avg_cost", 0.0)), 1e-12)
    cost_ratio = float(metrics.get("avg_cost", 0.0)) / route_cost
    print(
        "  [CRC-Only Natural] "
        f"route_acc={float(route_metrics.get('accuracy', 0.0)):.4f} route_cost={route_cost:.4f} | "
        f"selected_acc={float(metrics.get('accuracy', 0.0)):.4f} "
        f"selected_cost={float(metrics.get('avg_cost', 0.0)):.4f} ratio={cost_ratio:.3f} "
        f"pool={str(metrics.get('selection_pool', 'unknown'))} "
        f"sum_z_alloc={float(metrics.get('sum_z_alloc', 0.0)):.6f} "
        f"target_margin={float(metrics.get('target_margin', 0.0)):.2f} "
        f"cov_fail={int(metrics.get('coverage_fail_count', 0))} "
        f"cov_def={float(metrics.get('coverage_deficit', 0.0)):.6f} "
        f"risk_fail={int(metrics.get('risk_fail_count', 0))} "
        f"target_excess={float(metrics.get('target_excess', 0.0)):.6f} "
        f"target_max_ratio={float(metrics.get('target_max_excess_ratio', 0.0)):.3f} "
        f"target_sum_ratio={float(metrics.get('target_sum_excess_ratio', 0.0)):.3f} "
        f"max_ratio={float(metrics.get('max_ratio', 0.0)):.3f} "
        f"sum_gap={float(metrics.get('sum_gap', 0.0)):.6f} "
        f"alpha_local=({float(alphas_local.get('L1', 0.0)):.4f},"
        f"{float(alphas_local.get('L2', 0.0)):.4f},"
        f"{float(alphas_local.get('L3', 0.0)):.4f}) "
        f"fallback={float(metrics.get('fallback_rate', 0.0)):.3f} "
        f"fallback_wrong={float(metrics.get('fallback_wrong_rate', 0.0)):.3f} | "
        f"D1={len(l1_d1_confs)} reach1={int(info1.get('n_reach', 0))} t1={float(info1['t_final']):.6f} z1={float(info1['z_crc']):.6f} | "
        f"D2={len(l2_d2_confs)} p_l2={float(p_l2):.3f} t2={float(info2['t_final']):.6f} z2={float(info2['z_crc']):.6f} | "
        f"D3={len(l3_d3_confs)} p_l3={float(p_l3):.3f} t3={float(info3['t_final']):.6f} z3={float(info3['z_crc']):.6f}"
    )
    _save_artifact(cache_tag, {"info1": info1, "info2": info2, "info3": info3})
    return info1, info2, info3


def _recompute_cond_crc(alphas_local, *, sub_confs=None, sub_errs=None):
    return _recompute_cond_crc_contribution(alphas_local)


def _recompute_crc_only(alphas_local, *, global_alpha=None, p_seed_layers=None):
    return _recompute_crc_only_contribution(alphas_local, p_seed_layers=p_seed_layers)


alphas = allocate_layer_alphas(
    GLOBAL_RISK_ALPHA,
    p_layers,
    u_layers,
    err_layers=route_err_rates,
    alpha_cap=ALPHA_CAP,
    prior_mix=ALPHA_PRIOR_MIX,
)
print(
    "  [AlphaAlloc] "
    f"alpha=(L1={alphas['L1']:.3f}, L2={alphas['L2']:.3f}, L3={alphas['L3']:.3f}) | "
    f"models=({LAYER_MODEL_NAMES['L1']} -> {LAYER_MODEL_NAMES['L2']} -> {LAYER_MODEL_NAMES['L3']})"
)

if not RULE_SELECTOR_ENABLED:
    CRC_INFO_L1, CRC_INFO_L2, CRC_INFO_L3 = _recompute_cond_crc(alphas)
    CRC_T1, CRC_T2, CRC_T3 = CRC_INFO_L1["t_final"], CRC_INFO_L2["t_final"], CRC_INFO_L3["t_final"]
    print(
        "  [CondCRC] "
        f"t1={CRC_T1:.6f} | t2={CRC_T2:.6f} | t3={CRC_T3:.6f}"
    )
    print(
        "  [CondCRC:Coverage] "
        f"cov1={_crc_cov(l1_sub_confs, CRC_T1):.2f} | "
        f"cov2={_crc_cov(l2_sub_confs, CRC_T2):.2f} | "
        f"cov3={_crc_cov(l3_sub_confs, CRC_T3):.2f}"
    )
    print(
        "  [CondCRC:Source] "
        f"L1={CRC_INFO_L1['source']} | L2={CRC_INFO_L2['source']} | L3={CRC_INFO_L3['source']}"
    )

if ALPHA_SCHEDULER:
    print("\n>>> [AlphaScheduler] Updating alpha on D_alloc...")
    batch_reach = {"L1": 0, "L2": 0, "L3": 0}
    batch_seen = 0
    p_layers_current = {"L1": 0.0, "L2": 0.0, "L3": 0.0}
    update_cached_outputs = _get_cached_outputs(d_alloc_set, tag="CRC-D_alloc")
    for i, ex in enumerate(d_alloc_set):
        if (i + 1) % 10 == 0:
            print(f"  Update sample {i+1}/{len(d_alloc_set)}...")
        entry = update_cached_outputs[i] if i < len(update_cached_outputs) else {}
        l1 = entry.get("l1", {}) if isinstance(entry, dict) else {}
        l2 = entry.get("l2", {}) if isinstance(entry, dict) else {}
        l3 = entry.get("l3", {}) if isinstance(entry, dict) else {}
        conf1 = float(l1.get("conf", 0.0))
        conf2 = float(l2.get("conf", 0.0))
        conf3 = float(l3.get("conf", 0.0))
        batch_reach["L1"] += 1
        if float(conf1) < float(TAU_L1):
            batch_reach["L2"] += 1
            if float(conf2) < float(TAU_L2):
                batch_reach["L3"] += 1
        batch_seen += 1

        if batch_seen >= max(1, ALPHA_BATCH_SIZE):
            p_batch = {
                "L1": batch_reach["L1"] / max(1, batch_seen),
                "L2": batch_reach["L2"] / max(1, batch_seen),
                "L3": batch_reach["L3"] / max(1, batch_seen),
            }
            p_batch = {k: max(0.0, float(v)) for k, v in p_batch.items()}
            if sum(p_layers_current.values()) <= 0:
                p_layers_current = dict(p_batch)
            else:
                p_layers_current = {
                    k: (ALPHA_EMA * p_layers_current[k]) + ((1.0 - ALPHA_EMA) * p_batch[k])
                    for k in p_batch
                }
                p_layers_current = {k: max(0.0, float(v)) for k, v in p_layers_current.items()}
            alphas = allocate_layer_alphas(
                GLOBAL_RISK_ALPHA,
                p_layers_current,
                u_layers,
                err_layers=route_err_rates,
                alpha_cap=ALPHA_CAP,
                prior_mix=ALPHA_PRIOR_MIX,
            )
            if not RULE_SELECTOR_ENABLED:
                CRC_INFO_L1, CRC_INFO_L2, CRC_INFO_L3 = _recompute_cond_crc(alphas)
                CRC_T1, CRC_T2, CRC_T3 = (
                    CRC_INFO_L1["t_final"], CRC_INFO_L2["t_final"], CRC_INFO_L3["t_final"]
                )
                print(
                    "  [AlphaScheduler] "
                    f"alpha=(L1={alphas['L1']:.3f}, L2={alphas['L2']:.3f}, L3={alphas['L3']:.3f}) | "
                    f"CRC=(t1={CRC_T1:.4f}, t2={CRC_T2:.4f}, t3={CRC_T3:.4f})"
                )
            batch_reach = {"L1": 0, "L2": 0, "L3": 0}
            batch_seen = 0

# --- Step 3.3: Finalize alpha/CRC using EMA p_layers ---
if ALPHA_SCHEDULER:
    if batch_seen > 0:
        p_batch = {
            "L1": batch_reach["L1"] / max(1, batch_seen),
            "L2": batch_reach["L2"] / max(1, batch_seen),
            "L3": batch_reach["L3"] / max(1, batch_seen),
        }
        p_batch = {k: max(0.0, float(v)) for k, v in p_batch.items()}
        if sum(p_layers_current.values()) <= 0:
            p_layers_current = dict(p_batch)
        else:
            p_layers_current = {
                k: (ALPHA_EMA * p_layers_current[k]) + ((1.0 - ALPHA_EMA) * p_batch[k])
                for k in p_batch
            }
            p_layers_current = {k: max(0.0, float(v)) for k, v in p_layers_current.items()}

    if sum(p_layers_current.values()) > 0:
        alphas = allocate_layer_alphas(
            GLOBAL_RISK_ALPHA,
            p_layers_current,
            u_layers,
            err_layers=route_err_rates,
            alpha_cap=ALPHA_CAP,
            prior_mix=ALPHA_PRIOR_MIX,
        )
    if not RULE_SELECTOR_ENABLED:
        CRC_INFO_L1, CRC_INFO_L2, CRC_INFO_L3 = _recompute_cond_crc(alphas)
        CRC_T1, CRC_T2, CRC_T3 = CRC_INFO_L1["t_final"], CRC_INFO_L2["t_final"], CRC_INFO_L3["t_final"]

if not RULE_SELECTOR_ENABLED:
    print(
        "  [AlphaScheduler:Final] "
        f"alpha=(L1={alphas['L1']:.3f}, L2={alphas['L2']:.3f}, L3={alphas['L3']:.3f}) | "
        f"CRC_cond=(t1={CRC_T1:.4f}, t2={CRC_T2:.4f}, t3={CRC_T3:.4f})"
    )

    # Also compute and print crc_only thresholds for the legacy direct path.
    CRC_ONLY_INFO_L1, CRC_ONLY_INFO_L2, CRC_ONLY_INFO_L3 = _recompute_crc_only(
        alphas, global_alpha=GLOBAL_RISK_ALPHA
    )
    CRC_ONLY_T1 = CRC_ONLY_INFO_L1["t_final"]
    CRC_ONLY_T2 = CRC_ONLY_INFO_L2["t_final"]
    CRC_ONLY_T3 = CRC_ONLY_INFO_L3["t_final"]
    print(
        "  [CRC-Only:Final] "
        f"CRC_only=(t1={CRC_ONLY_T1:.4f}, t2={CRC_ONLY_T2:.4f}, t3={CRC_ONLY_T3:.4f})"
    )

    if CRC_TRACE:
        _print_crc_threshold_trace("L1_sub", l1_sub_confs, l1_sub_errs, alphas["L1"], max_rows=CRC_TRACE_MAX)
        _print_crc_threshold_trace("L2_sub", l2_sub_confs, l2_sub_errs, alphas["L2"], max_rows=CRC_TRACE_MAX)
        _print_crc_threshold_trace("L3_sub", l3_sub_confs, l3_sub_errs, alphas["L3"], max_rows=CRC_TRACE_MAX)

    if CRC_T1 >= 0.99995 or CRC_T2 >= 0.99995 or CRC_T3 >= 0.99995:
        print("  [CondCRC:Diag] threshold near 1.0; printing conf summaries for inspection")
        _print_conf_summary("L1_sub", l1_sub_confs)
        _print_conf_summary("L2_sub", l2_sub_confs)
        _print_conf_summary("L3_sub", l3_sub_confs)
else:
    print(
        "  [RuleSelector] Final alpha/threshold policies are built on D_alloc per rule; "
        "D1-D3 certification is deferred until D_rule selects one frozen policy."
    )

# ===== 4. 级联推理 (Cascade Inference) =====
print("\n======================")
print("[Cascade] Starting Inference Phase (on MMLU Test Set)")
if RULE_SELECTOR_ENABLED:
    print(f"Routing TAU: L1={TAU_L1:.6f}, L2={TAU_L2:.6f}, L3={TAU_L3:.6f}")
else:
    print(
        f"Routing TAU: L1={TAU_L1:.6f}, L2={TAU_L2:.6f}, L3={TAU_L3:.6f} | "
        f"CondCRC: t1={CRC_T1:.6f}, t2={CRC_T2:.6f}, t3={CRC_T3:.6f}"
    )
print("======================")

def _resolve_repo_path(raw_path: str, default_path: str) -> str:
    path = (raw_path or "").strip()
    if not path:
        return default_path
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


# 定义输出文件路径。MMLU 默认写入独立目录，避免与 COQA/CMMLU/GSM8K 混用根目录结果。
DEFAULT_MMLU_OUTPUT_ROOT = os.path.join(
    ROOT,
    "mmlu_equal_budget" if EQUAL_ROUTE_CRC_BUDGET else "mmlu",
    SPLIT_ID,
    TEST_SPLIT_ID,
)
OUTPUT_ROOT = _resolve_repo_path(os.environ.get("FGPT_OUTPUT_DIR", ""), DEFAULT_MMLU_OUTPUT_ROOT)
RESULTS_DIR = _resolve_repo_path(os.environ.get("FGPT_RESULTS_DIR", ""), os.path.join(OUTPUT_ROOT, "results"))
os.makedirs(OUTPUT_ROOT, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(RESULTS_DIR, "inference_results.jsonl")
# 清空旧文件（如果需要追加模式，可以去掉这两行）
if os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)
print(f">>> Results will be saved to: {OUTPUT_FILE}")

# 输出文件写入模式：默认覆盖（避免历史增量无限增长）
# 设 FGPT_APPEND_OUTPUT=1 可恢复“追加历史结果”模式。
APPEND_OUTPUT = os.environ.get("FGPT_APPEND_OUTPUT", "0").strip().lower() in {"1", "true", "yes"}
VERBOSE_QUERIES = os.environ.get("FGPT_VERBOSE_QUERIES", "0").strip().lower() in {"1", "true", "yes"}


def _parse_alpha_sweep():
    """解析 FGPT_ALPHA_SWEEP 或 FGPT_GLOBAL_ALPHA 生成 alpha 列表（浮点）。"""
    if FGPT_ALPHA_SWEEP:
        parts = [p.strip() for p in FGPT_ALPHA_SWEEP.split(",") if p.strip()]
        vals = []
        for p in parts:
            try:
                vals.append(float(p))
            except:
                continue
        return sorted(vals)
    return [float(GLOBAL_RISK_ALPHA)]


def _parse_modes():
    modes = [m.strip().lower() for m in FGPT_MODE.split(",") if m.strip()]
    valid = [m for m in modes if m in {"crc_only", "route_only", "route_crc"}]
    ordered = [m for m in ["route_only", "crc_only", "route_crc"] if m in valid]
    return ordered or ["route_only", "crc_only", "route_crc"]


RULE_SELECTOR_RULE_SET = os.environ.get("FGPT_RULE_SELECTOR_RULE_SET", "all_eight").strip().lower()
if RULE_SELECTOR_RULE_SET == "all_eight":
    RULE_SELECTOR_RULES = ALL_EIGHT_RULE_ORDER
elif RULE_SELECTOR_RULE_SET == "all_nonuniform":
    RULE_SELECTOR_RULES = ALL_RULE_ORDER
elif RULE_SELECTOR_RULE_SET == "multi_factor":
    RULE_SELECTOR_RULES = MULTI_FACTOR_RULES
else:
    raise ValueError(
        "FGPT_RULE_SELECTOR_RULE_SET must be 'multi_factor', 'all_nonuniform', or 'all_eight'; "
        f"got {RULE_SELECTOR_RULE_SET!r}."
    )

RULE_SELECTOR_METHOD = os.environ.get(
    "FGPT_RULE_SELECTOR_METHOD", "legacy_cei"
).strip().lower()
if RULE_SELECTOR_METHOD not in {
    "bootstrap_oracle_probability",
    "bootstrap_confidence_set_cei",
    "legacy_cei",
    "oof_cei",
}:
    raise ValueError(
        "FGPT_RULE_SELECTOR_METHOD must be 'bootstrap_oracle_probability', "
        "'bootstrap_confidence_set_cei', 'legacy_cei', or 'oof_cei'; "
        f"got {RULE_SELECTOR_METHOD!r}."
    )
RULE_SELECTOR_OOF_FOLDS = int(os.environ.get("FGPT_RULE_SELECTOR_OOF_FOLDS", "5"))
if RULE_SELECTOR_OOF_FOLDS != 5:
    raise ValueError("FGPT_RULE_SELECTOR_OOF_FOLDS is fixed at 5 for the MMLU OOF protocol.")
RULE_SELECTOR_BOOTSTRAPS = max(1, int(os.environ.get("FGPT_RULE_SELECTOR_BOOTSTRAPS", "1000")))
RULE_SELECTOR_BOOTSTRAP_SEED = int(os.environ.get("FGPT_RULE_SELECTOR_BOOTSTRAP_SEED", "20260904"))
RULE_SELECTOR_BOOTSTRAP_PROB_TOLERANCE = max(
    0.0, float(os.environ.get("FGPT_RULE_SELECTOR_BOOTSTRAP_PROB_TOLERANCE", "0.25"))
)


def _rule_preview_metrics(kind: str, arrays: dict, t1: float, t2: float, t3: float):
    """Evaluate a temporary D_rule cascade using only D_rule model outputs."""
    c1 = np.asarray(arrays["l1_confs"], dtype=float)
    c2 = np.asarray(arrays["l2_confs"], dtype=float)
    c3 = np.asarray(arrays["l3_confs"], dtype=float)
    e1 = np.asarray(arrays["l1_errs"], dtype=int)
    e2 = np.asarray(arrays["l2_errs"], dtype=int)
    e3 = np.asarray(arrays["l3_errs"], dtype=int)
    n = len(c1)
    if n <= 0:
        return {"accuracy": 0.0, "avg_cost": 0.0, "sum_z_crc": 3.0, "p_l2": 0.0, "p_l3": 0.0}

    tau1, tau2, tau3 = float(ROUTE_ONLY_TAU_L1), float(ROUTE_ONLY_TAU_L2), float(ROUTE_ONLY_TAU_L3)
    if kind == "route_only":
        accept1 = c1 >= tau1
        reach1 = np.ones(n, dtype=bool)
        reach2 = ~accept1
        accept2 = reach2 & (c2 >= tau2)
        reach3 = ~accept1 & ~accept2
        accept3 = reach3 & (c3 >= tau3)
    elif kind == "route_crc":
        reach1 = c1 >= tau1
        accept1 = reach1 & (c1 >= float(t1))
        reach2 = ~accept1 & (c2 >= tau2)
        accept2 = reach2 & (c2 >= float(t2))
        reach3 = ~accept1 & ~accept2 & (c3 >= tau3)
        accept3 = reach3 & (c3 >= float(t3))
    else:
        reach1 = np.ones(n, dtype=bool)
        accept1 = c1 >= float(t1)
        reach2 = ~accept1
        accept2 = reach2 & (c2 >= float(t2))
        reach3 = ~accept1 & ~accept2
        accept3 = reach3 & (c3 >= float(t3))

    fallback = ~accept1 & ~accept2 & ~accept3
    best_layer = np.argmax(np.stack([c1, c2, c3]), axis=0)
    fallback_err = np.choose(best_layer, [e1, e2, e3])
    final_err = np.where(accept1, e1, np.where(accept2, e2, np.where(accept3, e3, fallback_err)))
    z1 = _quick_crc_diag_contribution_info(c1, e1, reach1, float(t1 if kind != "route_only" else tau1))
    z2 = _quick_crc_diag_contribution_info(c2, e2, reach2, float(t2 if kind != "route_only" else tau2))
    z3 = _quick_crc_diag_contribution_info(c3, e3, reach3, float(t3 if kind != "route_only" else tau3))
    total_cost = (
        float(COST_RATIOS["L1"]) * n
        + float(COST_RATIOS["L2"]) * int(reach2.sum())
        + float(COST_RATIOS["L3"]) * int(reach3.sum())
    )
    return {
        "accuracy": float(1.0 - final_err.mean()),
        "avg_cost": float(total_cost / n),
        "p_l2": float(reach2.mean()),
        "p_l3": float(reach3.mean()),
        "z_crc_l1": float(z1["z_crc"]),
        "z_crc_l2": float(z2["z_crc"]),
        "z_crc_l3": float(z3["z_crc"]),
        "sum_z_crc": float(z1["z_crc"] + z2["z_crc"] + z3["z_crc"]),
        "fallback_rate": float(fallback.mean()),
        "accepted_wrong_rate": float(np.mean(np.where(accept1, e1, np.where(accept2, e2, np.where(accept3, e3, 0))))),
        "accept_rate": float((accept1 | accept2 | accept3).mean()),
        "reach_accept_rate_l1": float(z1.get("reach_coverage", 0.0)),
        "reach_accept_rate_l2": float(z2.get("reach_coverage", 0.0)),
        "reach_accept_rate_l3": float(z3.get("reach_coverage", 0.0)),
    }


def _build_dalloc_frozen_policy(alpha: float, mode: str, rule: str) -> dict:
    """Build a candidate policy using D_alloc only.

    D_rule receives this fully specified policy and may rank formulas, but it
    cannot alter its alpha allocation or thresholds.  D1-D3 are intentionally
    absent here so final certification cannot leak into rule selection.
    """
    p_alloc = dict(p_layers_current if sum(p_layers_current.values()) > 0 else p_layers)
    p_alloc = {key: max(0.0, float(p_alloc.get(key, 0.0))) for key in ("L1", "L2", "L3")}
    p_alloc["L1"] = 1.0
    converged = False
    for _ in range(DALLOC_POLICY_REFINE_ROUNDS):
        alphas_local = allocate_layer_alphas(
            float(alpha),
            p_alloc,
            u_layers,
            err_layers=route_err_rates,
            alpha_cap=ALPHA_CAP,
            prior_mix=ALPHA_PRIOR_MIX,
            rule=str(rule),
        )
        t1, t2, t3, dalloc_metrics, route_metrics = _select_natural_thresholds(mode, alphas_local)
        next_p = {
            "L1": 1.0,
            "L2": max(0.0, float(dalloc_metrics["p_l2"])),
            "L3": max(0.0, float(dalloc_metrics["p_l3"])),
        }
        if _p_layers_close(next_p, p_alloc):
            converged = True
            break
        p_alloc = next_p

    # The final pass pairs the reported alpha with the final D_alloc flow.
    alphas_local = allocate_layer_alphas(
        float(alpha),
        p_alloc,
        u_layers,
        err_layers=route_err_rates,
        alpha_cap=ALPHA_CAP,
        prior_mix=ALPHA_PRIOR_MIX,
        rule=str(rule),
    )
    t1, t2, t3, dalloc_metrics, route_metrics = _select_natural_thresholds(mode, alphas_local)
    return {
        "rule": str(rule),
        "mode": str(mode),
        "alpha": float(alpha),
        "alpha_l1": float(alphas_local["L1"]),
        "alpha_l2": float(alphas_local["L2"]),
        "alpha_l3": float(alphas_local["L3"]),
        "t1": float(t1),
        "t2": float(t2),
        "t3": float(t3),
        "policy_source": "dalloc_frozen_alpha_and_thresholds",
        "alpha_source": "dalloc",
        "threshold_source": "dalloc",
        "dalloc_policy_refine_rounds": DALLOC_POLICY_REFINE_ROUNDS,
        "dalloc_policy_flow_converged": converged,
        "dalloc_p_l1": float(p_alloc["L1"]),
        "dalloc_p_l2": float(p_alloc["L2"]),
        "dalloc_p_l3": float(p_alloc["L3"]),
        "dalloc_err_l1": float(route_err_rates["L1"]),
        "dalloc_err_l2": float(route_err_rates["L2"]),
        "dalloc_err_l3": float(route_err_rates["L3"]),
        "dalloc_accuracy": float(dalloc_metrics["accuracy"]),
        "dalloc_avg_cost": float(dalloc_metrics["avg_cost"]),
        "dalloc_route_accuracy": float(route_metrics["accuracy"]),
        "dalloc_route_avg_cost": float(route_metrics["avg_cost"]),
    }


def _build_dalloc_frozen_policies(alpha: float, mode: str) -> dict[str, dict]:
    return {
        str(rule): _build_dalloc_frozen_policy(float(alpha), mode, str(rule))
        for rule in RULE_SELECTOR_RULES
    }


def _d_rule_evaluate_frozen_policy(policy: dict, arrays: dict) -> dict:
    """Evaluate, without fitting, one D_alloc-frozen policy on D_rule."""
    n = len(arrays["l1_confs"])
    if n <= 0:
        raise ValueError("D_rule policy evaluation requires at least one example")
    metrics = _rule_preview_metrics(
        str(policy["mode"]),
        arrays,
        float(policy["t1"]),
        float(policy["t2"]),
        float(policy["t3"]),
    )
    route_metrics = _rule_preview_metrics("route_only", arrays, 0.0, 0.0, 0.0)
    usages = {
        layer: float(metrics[f"z_crc_{layer.lower()}"]) / max(float(policy[f"alpha_{layer.lower()}"]), 1e-12)
        for layer in ("L1", "L2", "L3")
    }
    d_rule_budget_diagnostic_ok = bool(
        all(float(metrics[f"z_crc_{layer.lower()}"]) <= float(policy[f"alpha_{layer.lower()}"]) + 1e-12 for layer in ("L1", "L2", "L3"))
        and float(metrics["sum_z_crc"]) <= float(policy["alpha"]) + 1e-12
    )
    return {
        **policy,
        "selection_accuracy": float(metrics["accuracy"]),
        "selection_avg_cost": float(metrics["avg_cost"]),
        "selection_route_avg_cost": float(route_metrics["avg_cost"]),
        "selection_cost_ratio": float(metrics["avg_cost"]) / max(float(route_metrics["avg_cost"]), 1e-12),
        "selection_z_crc_l1": float(metrics["z_crc_l1"]),
        "selection_z_crc_l2": float(metrics["z_crc_l2"]),
        "selection_z_crc_l3": float(metrics["z_crc_l3"]),
        "selection_sum_z_crc": float(metrics["sum_z_crc"]),
        "selection_max_usage": float(max(usages.values())),
        # CEI measures cost/accuracy efficiency.  max_usage is retained as a
        # diagnostic field but is not part of the objective.
        "selection_cei": float(metrics["avg_cost"]) / max(float(metrics["accuracy"]), 1e-12),
        "cei_definition": "avg_cost_over_accuracy",
        # Every formula remains admissible.  This is a D_rule diagnostic only;
        # D1-D3 certify the selected frozen policy after rule selection.
        "selection_feasible": True,
        "selection_d_rule_budget_diagnostic_ok": d_rule_budget_diagnostic_ok,
        "selection_p_l2": float(metrics["p_l2"]),
        "selection_p_l3": float(metrics["p_l3"]),
        "selection_protocol": "dalloc_frozen_policy_evaluated_on_d_rule",
        "selection_sample_size": int(n),
    }


def _d_rule_full_candidates(arrays: dict, policies: dict[str, dict]) -> list[dict]:
    """Evaluate all D_alloc-frozen rules on the complete D_rule set."""
    n = len(arrays["l1_confs"])
    if n <= 0:
        raise ValueError("D_rule needs at least one example for rule selection")
    candidates = []
    for rule in RULE_SELECTOR_RULES:
        policy = policies[str(rule)]
        candidates.append({
            **_d_rule_evaluate_frozen_policy(policy, arrays),
            "selection_feasible": True,
        })
    return candidates


def _subset_d_rule_arrays(arrays: dict, indices: np.ndarray) -> dict:
    """Take aligned D_rule arrays without exposing any final-stage data."""
    return {
        key: [arrays[key][int(index)] for index in indices]
        for key in ("l1_confs", "l2_confs", "l3_confs", "l1_errs", "l2_errs", "l3_errs")
    }


def _deterministic_oof_folds(dataset: list[dict]) -> list[np.ndarray]:
    """Assign each D_rule question to one balanced, hash-determined fold."""
    if len(dataset) < RULE_SELECTOR_OOF_FOLDS:
        raise ValueError("D_rule is too small for the fixed five-fold OOF selector")
    ordered = sorted(
        range(len(dataset)),
        key=lambda index: _hash_example(dataset[index]),
    )
    folds = [[] for _ in range(RULE_SELECTOR_OOF_FOLDS)]
    for position, index in enumerate(ordered):
        folds[position % RULE_SELECTOR_OOF_FOLDS].append(index)
    result = [np.asarray(fold, dtype=int) for fold in folds]
    if any(len(fold) == 0 for fold in result):
        raise ValueError("OOF fold assignment produced an empty fold")
    return result


def _oof_rule_candidates(
    arrays: dict,
    dataset: list[dict],
    policies: dict[str, dict],
) -> list[dict]:
    """Estimate fixed D_alloc-policy CEI variability on deterministic folds."""
    folds = _deterministic_oof_folds(dataset)
    rows = []
    for rule in RULE_SELECTOR_RULES:
        policy = policies[str(rule)]
        fold_ceis = []
        fold_costs = []
        fold_accuracies = []
        fold_usages = []
        for valid_indices in folds:
            valid_arrays = _subset_d_rule_arrays(arrays, valid_indices)
            metrics = _rule_preview_metrics(
                str(policy["mode"]),
                valid_arrays,
                float(policy["t1"]),
                float(policy["t2"]),
                float(policy["t3"]),
            )
            usage = max(
                float(metrics[f"z_crc_l{layer}"])
                / max(float(policy[f"alpha_l{layer}"]), 1e-12)
                for layer in (1, 2, 3)
            )
            accuracy = float(metrics["accuracy"])
            cost = float(metrics["avg_cost"])
            # CEI excludes max_usage; usage remains a robustness diagnostic.
            fold_ceis.append(cost / max(accuracy, 1e-12))
            fold_costs.append(cost)
            fold_accuracies.append(accuracy)
            fold_usages.append(usage)

        rows.append({
            **_d_rule_evaluate_frozen_policy(policy, arrays),
            "selection_feasible": True,
            "selection_protocol": "dalloc_frozen_policy_deterministic_five_fold_oof",
            "oof_fold_count": len(folds),
            "oof_fold_sizes": [int(len(fold)) for fold in folds],
            "oof_mean_cei": float(np.mean(fold_ceis)),
            "oof_worst_cei": float(np.max(fold_ceis)),
            "oof_cei_std": float(np.std(fold_ceis)),
            "oof_mean_avg_cost": float(np.mean(fold_costs)),
            "oof_mean_accuracy": float(np.mean(fold_accuracies)),
            "oof_mean_max_usage": float(np.mean(fold_usages)),
        })
    return rows


def _bootstrap_weight_matrix(rng, *, rows: int, sample_size: int, population_size: int) -> np.ndarray:
    probabilities = np.full(population_size, 1.0 / population_size, dtype=float)
    return rng.multinomial(int(sample_size), probabilities, size=int(rows)).astype(np.float32)


def _bootstrap_matmul(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.asarray(weights @ np.asarray(values, dtype=np.float32).T, dtype=np.float32)


def _bootstrap_probability_candidates(alpha: float, arrays: dict, rows: list[dict], policies: dict[str, dict]):
    """Bootstrap D_rule evaluations of policies frozen from D_alloc."""
    cache_payload = {
        "version": "dalloc_frozen_drule_bootstrap_v1",
        "alpha": round(float(alpha), 8),
        "rules": list(RULE_SELECTOR_RULES),
        "replicates": RULE_SELECTOR_BOOTSTRAPS,
        "seed": RULE_SELECTOR_BOOTSTRAP_SEED,
        "arrays": _round_for_cache(arrays, ndigits=8),
        "policies": _round_for_cache(policies, ndigits=8),
    }
    cache_tag = "d_rule_bootstrap_" + _stable_hash_payload(cache_payload)
    cached = _load_artifact(cache_tag)
    if isinstance(cached, dict) and isinstance(cached.get("rows"), list):
        by_rule = {str(row["rule"]): row for row in cached["rows"]}
        cached_decision = dict(cached.get("decision", {}))
        return [
            {**row, **by_rule[str(row["rule"])]}
            for row in rows
        ], cached_decision

    n = len(arrays["l1_confs"])
    rng = np.random.default_rng(RULE_SELECTOR_BOOTSTRAP_SEED)
    weights = _bootstrap_weight_matrix(rng, rows=RULE_SELECTOR_BOOTSTRAPS, sample_size=n, population_size=n)
    outcomes = []
    for rule in RULE_SELECTOR_RULES:
        policy = policies[str(rule)]
        c1, c2, c3 = (np.asarray(arrays[key], dtype=float) for key in ("l1_confs", "l2_confs", "l3_confs"))
        e1, e2, e3 = (np.asarray(arrays[key], dtype=np.uint8) for key in ("l1_errs", "l2_errs", "l3_errs"))
        if str(policy["mode"]) == "route_crc":
            reach1 = c1 >= float(ROUTE_ONLY_TAU_L1)
            accept1 = reach1 & (c1 >= float(policy["t1"]))
            reach2 = ~accept1 & (c2 >= float(ROUTE_ONLY_TAU_L2))
            accept2 = reach2 & (c2 >= float(policy["t2"]))
            reach3 = ~accept1 & ~accept2 & (c3 >= float(ROUTE_ONLY_TAU_L3))
            accept3 = reach3 & (c3 >= float(policy["t3"]))
        else:
            reach2 = c1 < float(policy["t1"])
            accept1 = ~reach2
            accept2 = reach2 & (c2 >= float(policy["t2"]))
            reach3 = reach2 & ~accept2
            accept3 = reach3 & (c3 >= float(policy["t3"]))
        fallback_err = np.choose(np.argmax(np.stack([c1, c2, c3]), axis=0), [e1, e2, e3])
        final_err = np.where(accept1, e1, np.where(accept2, e2, np.where(accept3, e3, fallback_err)))
        accuracy = 1.0 - (_bootstrap_matmul(weights, final_err) / n)
        cost = float(COST_RATIOS["L1"]) + float(COST_RATIOS["L2"]) * (_bootstrap_matmul(weights, reach2.astype(np.uint8)) / n) + float(COST_RATIOS["L3"]) * (_bootstrap_matmul(weights, reach3.astype(np.uint8)) / n)
        z = np.stack([
            (_bootstrap_matmul(weights, (accept1 & (e1 == 1)).astype(np.uint8)) + 1.0) / (n + 1.0),
            (_bootstrap_matmul(weights, (accept2 & (e2 == 1)).astype(np.uint8)) + 1.0) / (n + 1.0),
            (_bootstrap_matmul(weights, (accept3 & (e3 == 1)).astype(np.uint8)) + 1.0) / (n + 1.0),
        ], axis=1)
        alpha_layers = np.asarray([policy["alpha_l1"], policy["alpha_l2"], policy["alpha_l3"]], dtype=float)
        # Bootstrap CEI follows the same cost/accuracy definition and does
        # not include max usage.
        cei = cost / np.maximum(accuracy, 1e-12)
        outcomes.append((cei, np.ones_like(cei, dtype=bool)))
    cei = np.stack([item[0] for item in outcomes], axis=1)
    valid_oracle = np.isfinite(cei).any(axis=1)
    oracle_index = np.argmin(np.where(np.isfinite(cei), cei, np.inf), axis=1)
    oracle_cei = np.min(np.where(np.isfinite(cei), cei, np.inf), axis=1)
    valid_count = int(valid_oracle.sum())
    bootstrap_rows = []
    for rule_index, (rule, base_row) in enumerate(zip(RULE_SELECTOR_RULES, rows)):
        regrets = cei[:, rule_index][valid_oracle] - oracle_cei[valid_oracle]
        wins = int(np.sum(valid_oracle & (oracle_index == rule_index)))
        bootstrap_rows.append({
            "rule": str(rule),
            "bootstrap_win_count": wins,
            "bootstrap_win_probability": float(wins / max(1, valid_count)),
            "bootstrap_cert_probability": None,
            "bootstrap_mean_cei_regret": float(np.mean(regrets)) if len(regrets) else 1e30,
            "bootstrap_mean_cei": float(np.mean(cei[:, rule_index])),
            "bootstrap_valid_oracle_count": valid_count,
            "bootstrap_no_oracle_count": int(RULE_SELECTOR_BOOTSTRAPS - valid_count),
            "bootstrap_replicates": int(RULE_SELECTOR_BOOTSTRAPS),
            "bootstrap_seed": int(RULE_SELECTOR_BOOTSTRAP_SEED),
            "bootstrap_version": "dalloc_frozen_drule_bootstrap_v1",
            "bootstrap_sample_size": int(n),
            "selection_cei": float(base_row["selection_cei"]),
        })

    probability_decision = select_rule_from_bootstrap(bootstrap_rows, rule_order=RULE_SELECTOR_RULES)
    if RULE_SELECTOR_METHOD == "bootstrap_confidence_set_cei":
        max_probability = max(
            float(row["bootstrap_win_probability"]) for row in bootstrap_rows
        )
        confidence_rows = []
        for base_row, bootstrap_row in zip(rows, bootstrap_rows):
            if float(bootstrap_row["bootstrap_win_probability"]) >= (
                max_probability - RULE_SELECTOR_BOOTSTRAP_PROB_TOLERANCE - 1e-12
            ):
                confidence_rows.append({
                    **base_row,
                    "selection_feasible": True,
                    "selection_cei": float(base_row["selection_cei"]),
                })
        decision = select_rule_from_d_rule(confidence_rows, rule_order=RULE_SELECTOR_RULES)
        decision["bootstrap_confidence_set"] = [str(row["rule"]) for row in confidence_rows]
        decision["bootstrap_probability_threshold"] = float(
            max_probability - RULE_SELECTOR_BOOTSTRAP_PROB_TOLERANCE
        )
        decision["bootstrap_probability_decision"] = probability_decision
    else:
        decision = probability_decision
    ranked = sorted(
        bootstrap_rows,
        key=lambda row: (
            -float(row["bootstrap_win_probability"]),
            float(row["bootstrap_mean_cei_regret"]),
            float(row["selection_cei"]),
            RULE_SELECTOR_RULES.index(str(row["rule"])),
        ),
    )
    decision.update({
        "bootstrap_top2_rules": [str(row["rule"]) for row in ranked[:2]],
        "bootstrap_valid_oracle_count": valid_count,
        "bootstrap_no_oracle_count": int(RULE_SELECTOR_BOOTSTRAPS - valid_count),
        "bootstrap_replicates": int(RULE_SELECTOR_BOOTSTRAPS),
        "bootstrap_seed": int(RULE_SELECTOR_BOOTSTRAP_SEED),
        "bootstrap_version": "dalloc_frozen_drule_bootstrap_v1",
        "bootstrap_probability_tolerance": float(RULE_SELECTOR_BOOTSTRAP_PROB_TOLERANCE),
    })
    confidence_set = list(decision.get("bootstrap_confidence_set") or [])
    probability_threshold = decision.get("bootstrap_probability_threshold")
    for bootstrap_row in bootstrap_rows:
        bootstrap_row["bootstrap_confidence_set"] = confidence_set
        bootstrap_row["bootstrap_probability_threshold"] = probability_threshold
    merged = [{**row, **bootstrap_rows[index]} for index, row in enumerate(rows)]
    _save_artifact(cache_tag, {"rows": bootstrap_rows, "decision": decision})
    return merged, decision


def _evaluate_rule_selector(
    alpha: float,
    mode: str,
    arrays: dict,
    dataset: list[dict],
):
    """Select a D_alloc-frozen alpha rule using D_rule only."""
    frozen_policies = _build_dalloc_frozen_policies(float(alpha), mode)
    if RULE_SELECTOR_METHOD == "oof_cei":
        rows = _oof_rule_candidates(arrays, dataset, frozen_policies)
        policies = frozen_policies
        decision = select_rule_from_oof(rows, rule_order=RULE_SELECTOR_RULES)
        legacy_decision = select_rule_from_d_rule(rows, rule_order=RULE_SELECTOR_RULES)
        decision["legacy_cei_selected_rule"] = legacy_decision.get("selected_rule")
        decision["selection_method"] = "oof_cei"
    else:
        policies = frozen_policies
        rows = _d_rule_full_candidates(arrays, policies)
        legacy_decision = select_rule_from_d_rule(rows, rule_order=RULE_SELECTOR_RULES)
        if mode == "crc_only" and RULE_SELECTOR_METHOD in {
            "bootstrap_oracle_probability", "bootstrap_confidence_set_cei"
        }:
            rows, decision = _bootstrap_probability_candidates(float(alpha), arrays, rows, policies)
            decision["legacy_cei_selected_rule"] = legacy_decision.get("selected_rule")
            decision["selection_method"] = RULE_SELECTOR_METHOD
        else:
            decision = legacy_decision
            decision["legacy_cei_selected_rule"] = legacy_decision.get("selected_rule")
            decision["selection_method"] = "legacy_cei"
    ordered = sorted(float(row["selection_cei"]) for row in rows)
    decision["selection_cei_gap_to_runner_up"] = (
        None if len(ordered) < 2 else float(ordered[1] - ordered[0])
    )
    return rows, policies, decision


def _set_alpha_alloc_rule(rule: str):
    """Set the active final-policy formula for one sequential diagnostic run."""
    global ALPHA_ALLOC_RULE, ALPHA_ALLOC_FORMULA
    ALPHA_ALLOC_RULE = normalize_alpha_alloc_rule(rule)
    ALPHA_ALLOC_FORMULA = describe_alpha_alloc_rule(ALPHA_ALLOC_RULE)


RULE_SELECTOR_CONTEXT = {}


def run_inference_for_alpha(
    alpha: float,
    mode: str,
    *,
    output_tag: str | None = None,
    write_summary: bool = True,
    write_query_records: bool = True,
    selector_policy: dict | None = None,
):
    """对给定 alpha 和运行模式执行一次完整的推理，并返回统计汇总字典。"""
    p_cert = dict(p_layers_current if sum(p_layers_current.values()) > 0 else p_layers)
    if selector_policy is not None and mode in {"crc_only", "route_crc"}:
        # D_alloc fixed the candidate alpha allocation and thresholds before
        # D_rule ranked formulas.  Preserve that exact policy here; D1-D3 only
        # compute its independent contribution-risk certificate.
        p_cert = {
            "L1": float(selector_policy.get("dalloc_p_l1", 1.0)),
            "L2": float(selector_policy.get("dalloc_p_l2", 0.0)),
            "L3": float(selector_policy.get("dalloc_p_l3", 0.0)),
        }
        alphas_local = {
            "L1": float(selector_policy["alpha_l1"]),
            "L2": float(selector_policy["alpha_l2"]),
            "L3": float(selector_policy["alpha_l3"]),
        }
        crc_infos = _build_natural_contribution_infos(
            mode,
            alphas_local,
            float(selector_policy["t1"]),
            float(selector_policy["t2"]),
            float(selector_policy["t3"]),
        )
        crc_info_l1, crc_info_l2, crc_info_l3 = _freeze_dalloc_policy_certificate_infos(
            alphas_local,
            (
                float(selector_policy["t1"]),
                float(selector_policy["t2"]),
                float(selector_policy["t3"]),
            ),
            crc_infos,
        )
        crc_metric_split = "dalloc_frozen_policy_certified_on_d1_d3"
    elif mode == "route_only":
        # The route-only baseline has no CRC certificate.  Avoid touching
        # D1-D3 before D_rule selects a frozen CRC policy.
        alphas_local = {"L1": 0.0, "L2": 0.0, "L3": 0.0}
        crc_info_l1 = _make_inactive_crc_info("route_only_not_applicable")
        crc_info_l2 = _make_inactive_crc_info("route_only_not_applicable")
        crc_info_l3 = _make_inactive_crc_info("route_only_not_applicable")
        crc_metric_split = "not_applicable_route_only"
    elif mode == "crc_only":
        if CRC_ONLY_COST_FIXED_ALPHA:
            seed_p_cert = scheduler_seed_p_layers(
                p_layers,
                p_layers_current,
                prefer_dynamic=bool(ALPHA_SCHEDULER and sum(p_layers_current.values()) > 0),
                min_p=0.0,
                max_p=1.0,
            )
            if SCHEDULER_CORRECTED_ABLATION:
                p_anchor = dict(seed_p_cert)
                converged_p_cert = False
                for _ in range(max(1, int(SCHEDULER_CORRECTED_REFINE_ROUNDS))):
                    alphas_local = allocate_layer_alphas(
                        float(alpha),
                        p_anchor,
                        u_layers,
                        err_layers=route_err_rates,
                        alpha_cap=ALPHA_CAP,
                        prior_mix=ALPHA_PRIOR_MIX,
                    )
                    crc_info_l1, crc_info_l2, crc_info_l3 = _recompute_crc_only(
                        alphas_local,
                        global_alpha=alpha,
                        p_seed_layers=seed_p_cert,
                    )
                    observed_p = _p_layers_for_crc_only_stage_infos(crc_info_l1, crc_info_l2, crc_info_l3)
                    observed_p = clamp_layer_probs(observed_p, min_p=0.0, max_p=1.0, force_l1_one=True)
                    next_p = blend_anchor_layers(
                        p_anchor,
                        observed_p,
                        beta=SCHEDULER_CORRECTED_REFINE_BETA,
                        min_p=0.0,
                        max_p=1.0,
                    )
                    if layer_subset_close(next_p, p_anchor, tol=SCHEDULER_CORRECTED_REFINE_TOL):
                        p_anchor = next_p
                        converged_p_cert = True
                        break
                    p_anchor = next_p
                alphas_local = allocate_layer_alphas(
                    float(alpha),
                    p_anchor,
                    u_layers,
                    err_layers=route_err_rates,
                    alpha_cap=ALPHA_CAP,
                    prior_mix=ALPHA_PRIOR_MIX,
                )
                crc_info_l1, crc_info_l2, crc_info_l3 = _recompute_crc_only(
                    alphas_local,
                    global_alpha=alpha,
                    p_seed_layers=seed_p_cert,
                )
                p_cert = dict(p_anchor)
                crc_metric_split = "independent_stage_split_scheduler_corrected"
            else:
                alphas_local = allocate_layer_alphas(
                    float(alpha),
                    p_cert,
                    u_layers,
                    err_layers=route_err_rates,
                    alpha_cap=ALPHA_CAP,
                    prior_mix=ALPHA_PRIOR_MIX,
                )
                crc_info_l1, crc_info_l2, crc_info_l3 = _recompute_crc_only(alphas_local, global_alpha=alpha)
                p_cert = _p_layers_for_crc_only_stage_infos(crc_info_l1, crc_info_l2, crc_info_l3)
                p_cert = {k: max(0.0, float(v)) for k, v in p_cert.items()}
                p_cert["L1"] = 1.0
                crc_metric_split = "independent_stage_split"
        else:
            # crc_only uses its own fixed-threshold reach probabilities from
            # independent D1/D2/D3 stages. Iterate a few times so alpha allocation
            # and the reported certificate use the same p_k.
            converged_p_cert = False
            for _ in range(5):
                alphas_local = allocate_layer_alphas(
                    float(alpha),
                    p_cert,
                    u_layers,
                    err_layers=route_err_rates,
                    alpha_cap=ALPHA_CAP,
                    prior_mix=ALPHA_PRIOR_MIX,
                )
                crc_info_l1, crc_info_l2, crc_info_l3 = _recompute_crc_only(alphas_local, global_alpha=alpha)
                next_p_cert = _p_layers_for_crc_only_stage_infos(crc_info_l1, crc_info_l2, crc_info_l3)
                next_p_cert = {k: max(0.0, float(v)) for k, v in next_p_cert.items()}
                next_p_cert["L1"] = 1.0
                if _p_layers_close(next_p_cert, p_cert):
                    p_cert = next_p_cert
                    converged_p_cert = True
                    break
                p_cert = next_p_cert
            if not converged_p_cert:
                alphas_local = allocate_layer_alphas(
                    float(alpha),
                    p_cert,
                    u_layers,
                    err_layers=route_err_rates,
                    alpha_cap=ALPHA_CAP,
                    prior_mix=ALPHA_PRIOR_MIX,
                )
                crc_info_l1, crc_info_l2, crc_info_l3 = _recompute_crc_only(alphas_local, global_alpha=alpha)
            crc_metric_split = "independent_stage_split"
    else:
        alphas_local = allocate_layer_alphas(
            float(alpha),
            p_cert,
            u_layers,
            err_layers=route_err_rates,
            alpha_cap=ALPHA_CAP,
            prior_mix=ALPHA_PRIOR_MIX,
        )
        crc_info_l1, crc_info_l2, crc_info_l3 = _recompute_cond_crc(alphas_local)
        crc_metric_split = "independent_route_stage_split"
    t1, t2, t3 = crc_info_l1["t_final"], crc_info_l2["t_final"], crc_info_l3["t_final"]
    route_tau1 = float(ROUTE_ONLY_TAU_L1 if mode in {"route_only", "route_crc"} else TAU_L1)
    route_tau2 = float(ROUTE_ONLY_TAU_L2 if mode in {"route_only", "route_crc"} else TAU_L2)
    route_tau3 = float(ROUTE_ONLY_TAU_L3 if mode in {"route_only", "route_crc"} else TAU_L3)

    if mode in {"route_crc", "crc_only"}:
        _z_l1_for_query = _contribution_diag_from_info(crc_info_l1)
        _z_l2_for_query = _contribution_diag_from_info(crc_info_l2)
        _z_l3_for_query = _contribution_diag_from_info(crc_info_l3)
        query_crc_risk_by_layer = {
            "L1": float(_z_l1_for_query.get("z_crc", 1.0)),
            "L2": float(_z_l2_for_query.get("z_crc", 1.0)),
            "L3": float(_z_l3_for_query.get("z_crc", 1.0)),
        }
        query_alpha_by_layer = {
            "L1": float(alphas_local["L1"]),
            "L2": float(alphas_local["L2"]),
            "L3": float(alphas_local["L3"]),
        }
    else:
        query_crc_risk_by_layer = {"L1": None, "L2": None, "L3": None}
        query_alpha_by_layer = {"L1": None, "L2": None, "L3": None}

    print("\n======================")
    print(f"[Cascade] Inference for alpha={alpha:.3f} | mode={mode}")
    print(
        f"Layer models: L1={provider_l1._model} | L2={provider_l2._model} | L3={provider_l3._model}"
    )
    print("======================")
    print(
        f"Routing TAU: L1={route_tau1:.6f}, L2={route_tau2:.6f}, L3={route_tau3:.6f} | "
        f"CondCRC: t1={t1:.6f}, t2={t2:.6f}, t3={t3:.6f}"
    )

    output_suffix = "" if not output_tag else f"_{output_tag}"
    out_file = os.path.join(RESULTS_DIR, f"inference_results_{mode}_alpha{alpha:.3f}{output_suffix}.jsonl")
    if write_query_records and os.path.exists(out_file):
        os.remove(out_file)

    stats_local = {
        "total": 0,
        "l1_accept": 0, "l1_missed": 0, "l1_unnecessary": 0,
        "l2_accept": 0, "l2_missed": 0, "l2_unnecessary": 0,
        "l3_accept": 0, "l3_missed": 0, "l3_unnecessary": 0,
        "l1_in": 0, "l2_in": 0, "l3_in": 0,
        "fallback": 0,
        "fallback_wrong": 0,
        "accepted_wrong_final": 0,
        "unnecessary_queries": 0,
    }

    # QA quality metrics
    correct_sum = 0.0
    total_cost_from_records = 0.0

    for i, ex in enumerate(test_data):
        stats_local["total"] += 1
        stats_local["l1_in"] += 1
        q = ex["q"]
        context = ex.get("context")
        y_true = ex["y_true"]
        true_label = ""
        if isinstance(y_true, dict):
            true_label = str(y_true.get("label", "")).strip().upper()
        else:
            true_label = str(y_true).strip().upper()

        log_lines = []

        def log_print(*args, **kwargs):
            if not VERBOSE_QUERIES:
                return
            sep = kwargs.get("sep", " ")
            end = kwargs.get("end", "\n")
            msg = sep.join(str(a) for a in args) + end
            log_lines.append(msg)
            print(*args, **kwargs)

        log_print(f"\n--- Query {i+1}/{len(test_data)}: {q[:50]}... ---")

        record = {
            "id": i + 1,
            "question": q,
            "context": context,
            "ground_truth": y_true,
            "final_answer": "",
            "final_model": "",
            "path": [],
            "cost_units": 0.0,
            "is_correct": False,
        }

        final_answer_text = ""

        # Normal cascade flow: reuse cached outputs
        cache_entry = test_cached_outputs[i] if i < len(test_cached_outputs) else {}
        l1_cache = cache_entry.get("l1", {}) if isinstance(cache_entry, dict) else {}
        l2_cache = cache_entry.get("l2", {}) if isinstance(cache_entry, dict) else {}
        l3_cache = cache_entry.get("l3", {}) if isinstance(cache_entry, dict) else {}

        ans1 = l1_cache.get("ans", "")
        conf1 = float(l1_cache.get("conf", 0.0))
        err1 = _get_err_from_entry(cache_entry, "l1", y_true)
        pred1 = _extract_choice_letter(ans1, y_true.get("choices") if isinstance(y_true, dict) else None)
        route_pass1 = (conf1 >= route_tau1)
        crc_pass1 = (conf1 >= t1)
        cond1 = route_pass1 if mode == "route_only" else crc_pass1 if mode == "crc_only" else (route_pass1 and crc_pass1)
        if mode == "route_only":
            l1_gate_desc = f"route>= {route_tau1:.4f}"
        elif mode == "crc_only":
            l1_gate_desc = f"crc>= {t1:.4f}"
        elif mode == "route_crc":
            l1_gate_desc = f"route>= {route_tau1:.4f} AND crc>= {t1:.4f}"
        else:
            l1_gate_desc = f"route>= {route_tau1:.4f}, crc>= {t1:.4f}"
        log_print(
            f"  [L1] Conf: {conf1:.4f} ({l1_gate_desc}) | Err: {err1} | "
            f"Choice: {pred1 or 'None'} | GT: {true_label or 'None'} | Ans: {ans1[:50]}..."
        )
        record["path"].append({"layer": "L1", "model": provider_l1._model, "conf": conf1, "threshold": route_tau1, "ans": ans1, "err": err1})
        record["cost_units"] += COST_RATIOS["L1"]

        any_unnecessary = False
        if cond1:
            decision_name = "Route" if mode == "route_only" else "CondCRC" if mode == "crc_only" else "Route+CondCRC"
            log_print(f"  [DECISION] L1 ACCEPTED ({decision_name})")
            stats_local["l1_accept"] += 1
            record["final_answer"] = ans1
            record["final_model"] = f"L1({provider_l1._model})"
            record["is_correct"] = (err1 == 0)
            final_answer_text = ans1
            if err1 == 1:
                log_print("  [EVAL] Missed Upgrade! (L1 accepted wrong answer)")
                stats_local["l1_missed"] += 1
        else:
            if mode == "route_only":
                reason = "routing"
            elif mode == "crc_only":
                reason = "CRC"
            else:
                reason = "routing/CondCRC"
            log_print(f"  [DECISION] L1 REJECTED ({reason}) -> Handover to L2")
            if err1 == 0:
                log_print("  [EVAL] Unnecessary Upgrade! (L1 rejected correct answer)")
                stats_local["l1_unnecessary"] += 1
                any_unnecessary = True

            stats_local["l2_in"] += 1
            ans2 = l2_cache.get("ans", "")
            conf2 = float(l2_cache.get("conf", 0.0))
            err2 = _get_err_from_entry(cache_entry, "l2", y_true)
            pred2 = _extract_choice_letter(ans2, y_true.get("choices") if isinstance(y_true, dict) else None)
            route_pass2 = (conf2 >= route_tau2)
            crc_pass2 = (conf2 >= t2)
            cond2 = route_pass2 if mode == "route_only" else crc_pass2 if mode == "crc_only" else (route_pass2 and crc_pass2)
            if mode == "route_only":
                l2_gate_desc = f"route>= {route_tau2:.4f}"
            elif mode == "crc_only":
                l2_gate_desc = f"crc>= {t2:.4f}"
            elif mode == "route_crc":
                l2_gate_desc = f"route>= {route_tau2:.4f} AND crc>= {t2:.4f}"
            else:
                l2_gate_desc = f"route>= {route_tau2:.4f}, crc>= {t2:.4f}"
            log_print(
                f"  [L2] Conf: {conf2:.4f} ({l2_gate_desc}) | Err: {err2} | "
                f"Choice: {pred2 or 'None'} | GT: {true_label or 'None'} | Ans: {ans2[:50]}..."
            )
            record["path"].append({"layer": "L2", "model": provider_l2._model, "conf": conf2, "threshold": route_tau2, "ans": ans2, "err": err2})
            record["cost_units"] += COST_RATIOS["L2"]

            if cond2:
                decision_name = "Route" if mode == "route_only" else "CondCRC" if mode == "crc_only" else "Route+CondCRC"
                log_print(f"  [DECISION] L2 ACCEPTED ({decision_name})")
                stats_local["l2_accept"] += 1
                record["final_answer"] = ans2
                record["final_model"] = f"L2({provider_l2._model})"
                record["is_correct"] = (err2 == 0)
                final_answer_text = ans2
                if err2 == 1:
                    log_print("  [EVAL] Missed Upgrade! (L2 accepted wrong answer)")
                    stats_local["l2_missed"] += 1
            else:
                if mode == "route_only":
                    reason = "routing"
                elif mode == "crc_only":
                    reason = "CRC"
                else:
                    reason = "routing/CondCRC"
                log_print(f"  [DECISION] L2 REJECTED ({reason}) -> Handover to L3")
                if err2 == 0:
                    log_print("  [EVAL] Unnecessary Upgrade! (L2 rejected correct answer)")
                    stats_local["l2_unnecessary"] += 1
                    any_unnecessary = True

                stats_local["l3_in"] += 1
                ans3 = l3_cache.get("ans", "")
                conf3 = float(l3_cache.get("conf", 0.0))
                err3 = _get_err_from_entry(cache_entry, "l3", y_true)
                pred3 = _extract_choice_letter(ans3, y_true.get("choices") if isinstance(y_true, dict) else None)
                route_pass3 = (conf3 >= route_tau3)
                crc_pass3 = (conf3 >= t3)
                cond3 = route_pass3 if mode == "route_only" else crc_pass3 if mode == "crc_only" else (route_pass3 and crc_pass3)
                if mode == "route_only":
                    l3_gate_desc = f"route>= {route_tau3:.4f}"
                elif mode == "crc_only":
                    l3_gate_desc = f"crc>= {t3:.4f}"
                elif mode == "route_crc":
                    l3_gate_desc = f"crc>= {t3:.4f}"
                else:
                    l3_gate_desc = f"route>= {route_tau3:.4f}, crc>= {t3:.4f}"
                log_print(
                    f"  [L3] Conf: {conf3:.4f} ({l3_gate_desc}) | Err: {err3} | "
                    f"Choice: {pred3 or 'None'} | GT: {true_label or 'None'} | Ans: {ans3[:50]}..."
                )
                record["path"].append({"layer": "L3", "model": provider_l3._model, "conf": conf3, "threshold": route_tau3, "ans": ans3, "err": err3})
                record["cost_units"] += COST_RATIOS["L3"]

                if cond3:
                    decision_name = "Route" if mode == "route_only" else "CondCRC" if mode == "crc_only" else "Route+CondCRC"
                    log_print(f"  [DECISION] L3 ACCEPTED ({decision_name})")
                    stats_local["l3_accept"] += 1
                    record["final_answer"] = ans3
                    record["final_model"] = f"L3({provider_l3._model})"
                    record["is_correct"] = (err3 == 0)
                    final_answer_text = ans3
                    if err3 == 1:
                        log_print("  [EVAL] Missed Upgrade! (L3 accepted wrong answer)")
                        stats_local["l3_missed"] += 1
                else:
                    if mode == "route_only":
                        reason = "routing"
                    elif mode == "crc_only":
                        reason = "CRC"
                    else:
                        reason = "routing/CRC"
                    log_print(f"  [DECISION] L3 REJECTED ({reason}) -> Fallback: pick best among called layers")
                    stats_local["fallback"] += 1
                    candidates = [
                        (conf1, ans1, err1, "L1"),
                        (conf2, ans2, err2, "L2"),
                        (conf3, ans3, err3, "L3"),
                    ]
                    best_conf, best_ans, best_err, best_layer = max(candidates, key=lambda x: x[0])
                    record["final_answer"] = best_ans
                    record["final_model"] = f"Fallback({best_layer})"
                    record["is_correct"] = (best_err == 0)
                    final_answer_text = best_ans
                    log_print(
                        f"  [Fallback] Selected {best_layer} (conf={best_conf:.4f}); "
                        "not counted as CRC-certified acceptance"
                    )
                    if best_err == 1:
                        log_print("  [EVAL] Endpoint Failure! (Fallback answer is wrong; outside CRC certificate)")
                        stats_local["fallback_wrong"] += 1

        if any_unnecessary:
            stats_local["unnecessary_queries"] += 1

        # QA quality metrics for this example (final answer)
        err_final = is_prediction_error(final_answer_text, y_true)
        acc_i = 1.0 - float(err_final)
        correct_sum += acc_i
        log_print(f"  [QA] Acc={acc_i:.3f}")
        total_cost_from_records += float(record["cost_units"])

        # 写入单条 JSONL
        log_text = "".join(log_lines)
        if str(record.get("final_model", "")).startswith("L1("):
            accepted_layer = "L1"
        elif str(record.get("final_model", "")).startswith("L2("):
            accepted_layer = "L2"
        elif str(record.get("final_model", "")).startswith("L3("):
            accepted_layer = "L3"
        elif str(record.get("final_model", "")) == "Abstain":
            accepted_layer = "Abstain"
        elif str(record.get("final_model", "")).startswith("Fallback("):
            accepted_layer = "Fallback"
        else:
            accepted_layer = "Unknown"

        accepted_by_cascade = accepted_layer in {"L1", "L2", "L3"}
        final_error = int(err_final)
        accepted_wrong_i = int(bool(accepted_by_cascade and final_error == 1))
        stats_local["accepted_wrong_final"] += accepted_wrong_i
        query_crc_risk = query_crc_risk_by_layer.get(accepted_layer)
        query_alpha_budget = query_alpha_by_layer.get(accepted_layer)
        if accepted_layer in {"Fallback", "Abstain"}:
            query_crc_risk = 0.0
            query_alpha_budget = None
        query_risk_ratio = None
        if query_crc_risk is not None and query_alpha_budget not in {None, 0.0}:
            query_risk_ratio = float(query_crc_risk) / float(query_alpha_budget)
        elif accepted_layer in {"Fallback", "Abstain"}:
            query_risk_ratio = 0.0
        abstained_i = int(accepted_layer == "Abstain")

        record.update({
            "alpha": float(alpha),
            "mode": mode,
            "accepted_layer": accepted_layer,
            "accepted_by_cascade": bool(accepted_by_cascade),
            "final_error": final_error,
            "accepted_wrong": accepted_wrong_i,
            "abstained": abstained_i,
            "query_empirical_risk": accepted_wrong_i,
            "query_crc_risk": query_crc_risk,
            "query_alpha_budget": query_alpha_budget,
            "query_risk_ratio": query_risk_ratio,
            "log_text": log_text,
        })
        if write_query_records:
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 打印汇总
    print("\n======================")
    print("Evaluation Summary")
    print("======================")
    print(f"Total Queries: {stats_local['total']}")
    print(f"L1: Accepted {stats_local['l1_accept']} | Missed Upgrades (Risk): {stats_local['l1_missed']} | Unnecessary Upgrades (Cost): {stats_local['l1_unnecessary']}")
    print(f"L2: Accepted {stats_local['l2_accept']} | Missed Upgrades (Risk): {stats_local['l2_missed']} | Unnecessary Upgrades (Cost): {stats_local['l2_unnecessary']}")
    print(f"Unnecessary Upgrade Queries (any layer): {stats_local['unnecessary_queries']}")
    print(
        f"L3: Accepted {stats_local['l3_accept']} | Missed Upgrades (Risk): {stats_local['l3_missed']} | "
        f"Fallback: {stats_local['fallback']} | Fallback Wrong: {stats_local['fallback_wrong']}"
    )

    accuracy = (correct_sum / stats_local['total']) if stats_local['total'] > 0 else 0.0
    print(f"Accuracy (final answers): {accuracy:.4f}")

    accepted_total = stats_local['l1_accept'] + stats_local['l2_accept'] + stats_local['l3_accept']
    layer_missed_total = stats_local['l1_missed'] + stats_local['l2_missed'] + stats_local['l3_missed']
    accepted_wrong = stats_local['accepted_wrong_final']
    total_inflow = stats_local['total']
    overall_risk = (accepted_wrong / total_inflow) if total_inflow > 0 else 0.0
    accepted_wrong_rate = overall_risk
    abstain_count = 0
    abstain_rate = 0.0
    fallback_wrong_rate = (stats_local['fallback_wrong'] / total_inflow) if total_inflow > 0 else 0.0
    endpoint_error_rate = 1.0 - accuracy if total_inflow > 0 else 0.0
    final_failure_rate = accepted_wrong_rate + fallback_wrong_rate + abstain_rate
    decomposition_gap = abs((accuracy + accepted_wrong_rate + fallback_wrong_rate + abstain_rate) - 1.0) if total_inflow > 0 else 0.0
    print(f"Overall Risk (accepted_wrong/total_inflow, CRC-controlled): {overall_risk:.4f}")
    print(
        "Final outcome decomposition: "
        f"accuracy={accuracy:.4f} | accepted_wrong_rate={accepted_wrong_rate:.4f} | "
        f"fallback_wrong_rate={fallback_wrong_rate:.4f} | abstain_rate={abstain_rate:.4f} | "
        f"endpoint_error_rate={endpoint_error_rate:.4f} | final_failure_rate={final_failure_rate:.4f} | "
        f"gap={decomposition_gap:.3e}"
    )
    if mode in {"route_crc", "crc_only"}:
        d_l1 = _quick_crc_diag(crc_info_l1.get("confs", []), crc_info_l1.get("errs", []), crc_info_l1.get("t_final", 1.0))
        d_l2 = _quick_crc_diag(crc_info_l2.get("confs", []), crc_info_l2.get("errs", []), crc_info_l2.get("t_final", 1.0))
        d_l3 = _quick_crc_diag(crc_info_l3.get("confs", []), crc_info_l3.get("errs", []), crc_info_l3.get("t_final", 1.0))
        r_crc_l1 = float(d_l1.get("r_crc", 1.0))
        r_crc_l2 = float(d_l2.get("r_crc", 1.0))
        r_crc_l3 = float(d_l3.get("r_crc", 1.0))
        p_test = {
            "L1": (stats_local['l1_in'] / stats_local['total']) if stats_local['total'] > 0 else 0.0,
            "L2": (stats_local['l2_in'] / stats_local['total']) if stats_local['total'] > 0 else 0.0,
            "L3": (stats_local['l3_in'] / stats_local['total']) if stats_local['total'] > 0 else 0.0,
        }
        sum_p_r_crc = (
            float(p_cert.get("L1", 0.0)) * r_crc_l1
            + float(p_cert.get("L2", 0.0)) * r_crc_l2
            + float(p_cert.get("L3", 0.0)) * r_crc_l3
        )
        sum_p_test_r_crc = (
            float(p_test.get("L1", 0.0)) * r_crc_l1
            + float(p_test.get("L2", 0.0)) * r_crc_l2
            + float(p_test.get("L3", 0.0)) * r_crc_l3
        )
        z_diag = {
            "L1": _contribution_diag_from_info(crc_info_l1),
            "L2": _contribution_diag_from_info(crc_info_l2),
            "L3": _contribution_diag_from_info(crc_info_l3),
        }
        z_crc_layers = {k: float(z_diag[k].get("z_crc", 1.0)) for k in ["L1", "L2", "L3"]}
        z_hat_layers = {k: float(z_diag[k].get("z_hat", 0.0)) for k in ["L1", "L2", "L3"]}
        z_loss_layers = {k: int(z_diag[k].get("loss_sum", 0)) for k in ["L1", "L2", "L3"]}
        z_n_full_layers = {k: int(z_diag[k].get("n_full", 0)) for k in ["L1", "L2", "L3"]}
        z_n_reach_layers = {k: int(z_diag[k].get("n_reach", 0)) for k in ["L1", "L2", "L3"]}
        sum_z_crc = float(sum(z_crc_layers.values()))
        alpha_cert_layers = {k: float(alphas_local[k]) for k in ["L1", "L2", "L3"]}
        alpha_cert_diag = {
            "feasible": bool(sum_z_crc <= float(alpha) + 1e-12),
            "reason": "contribution_local_budget",
            "min_weighted_required": None,
            "final_weighted_alpha": sum(float(alphas_local[k]) for k in ["L1", "L2", "L3"]),
            "initial_weighted_alpha": sum(float(alphas_local[k]) for k in ["L1", "L2", "L3"]),
        }
        risk_vs_alpha_ok = bool(sum_z_crc <= float(alpha) + 1e-12)
        layer_cert_ok = bool(all(
            float(z_crc_layers[k]) <= float(alphas_local[k]) + 1e-12
            for k in ["L1", "L2", "L3"]
        ))
        cert_sum_risk = float(sum_z_crc)
        cert_sum_risk_le_alpha = bool(sum_z_crc <= float(alpha) + 1e-12)
        print(
            "Contribution CRC Bound Check: "
            f"sum_z_crc={float(sum_z_crc):.4f} | alpha={float(alpha):.4f} | "
            f"sum_z_crc<=alpha={int(risk_vs_alpha_ok)} | "
            f"layer_cert_ok={int(layer_cert_ok)} | "
            f"alpha_local=({_format_layer_map(alphas_local, 4)})"
        )
        print("| alpha | layer | |D_k| | n_reach_k | loss_sum | z_hat | z_crc | alpha_k_new | z_crc<=alpha_k |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for k in ["L1", "L2", "L3"]:
            print(
                f"| {float(alpha):.3f} | {k} | {z_n_full_layers[k]} | {z_n_reach_layers[k]} | "
                f"{z_loss_layers[k]} | {z_hat_layers[k]:.6f} | {z_crc_layers[k]:.6f} | "
                f"{float(alphas_local[k]):.6f} | "
                f"{int(z_crc_layers[k] <= float(alphas_local[k]) + 1e-12)} |"
            )
        print("| alpha | sum_z_crc | sum_z_crc<=alpha? | observed_risk | decomposition_gap |")
        print("| --- | --- | --- | --- | --- |")
        print(
            f"| {float(alpha):.3f} | {float(sum_z_crc):.6f} | {int(risk_vs_alpha_ok)} | "
            f"{overall_risk:.6f} | {decomposition_gap:.6e} |"
        )
        manual_layer = "L3" if z_n_full_layers.get("L3", 0) > 0 else "L1"
        manual_n = z_n_full_layers[manual_layer]
        manual_loss = z_loss_layers[manual_layer]
        manual_z_hat = manual_loss / manual_n if manual_n > 0 else 0.0
        manual_z_crc = (manual_n / (manual_n + 1.0)) * manual_z_hat + (1.0 / (manual_n + 1.0)) if manual_n > 0 else 1.0
        manual_diff = abs(float(manual_z_crc) - float(z_crc_layers[manual_layer]))
        print(
            f"  [ContributionManualCheck] layer={manual_layer} loss_sum={manual_loss} n_full={manual_n} "
            f"z_crc_manual={manual_z_crc:.12f} z_crc_code={z_crc_layers[manual_layer]:.12f} diff={manual_diff:.3e}"
        )
        assert manual_diff <= 1e-12, "Contribution z_crc manual check failed."
        assert decomposition_gap < 1e-4, "Final outcome decomposition gap is too large."
        print(f"CRC Metric Source: calibration_set ({crc_metric_split})")
    else:
        r_crc_l1 = None
        r_crc_l2 = None
        r_crc_l3 = None
        z_crc_layers = {"L1": None, "L2": None, "L3": None}
        z_hat_layers = {"L1": None, "L2": None, "L3": None}
        z_loss_layers = {"L1": None, "L2": None, "L3": None}
        z_n_full_layers = {"L1": None, "L2": None, "L3": None}
        z_n_reach_layers = {"L1": None, "L2": None, "L3": None}
        sum_z_crc = None
        alpha_cert_layers = {"L1": None, "L2": None, "L3": None}
        alpha_cert_diag = {"feasible": None, "reason": "route_only"}
        layer_cert_ok = None
        sum_p_r_crc = None
        sum_p_test_r_crc = None
        p_test = {"L1": None, "L2": None, "L3": None}
        risk_vs_alpha_ok = None
        cert_sum_risk = None
        cert_sum_risk_le_alpha = None
        print("CRC Bound Check: skipped for route_only mode")

    total_cost = total_cost_from_records
    avg_cost = (total_cost / stats_local['total']) if stats_local['total'] > 0 else 0.0
    print(f"Total Cost Units: {total_cost:.2f}")
    print(f"Average Cost Units: {avg_cost:.4f}")

    # --- Extra diagnostics (requested): empirical risk r_hat vs alpha ---
    # Only print for CRC-based modes, and do not add to the comparison table.
    if mode in {"route_crc", "crc_only"}:
        if mode == "route_crc":
            info_l1, info_l2, info_l3 = crc_info_l1, crc_info_l2, crc_info_l3
        else:
            # For crc_only, crc_info_* already comes from _recompute_crc_only
            info_l1, info_l2, info_l3 = crc_info_l1, crc_info_l2, crc_info_l3
        if CRC_RISK_OBJECT != "contribution":
            print(
                _format_risk_vs_alpha_line(
                    f"{mode}:CondCRC",
                    info_l1,
                    info_l2,
                    info_l3,
                    alpha_l1=alphas_local["L1"],
                    alpha_l2=alphas_local["L2"],
                    alpha_l3=alphas_local["L3"],
                )
            )
            # Also print CRC-only thresholds under the same alpha split for side-by-side comparison.
            only1, only2, only3 = _recompute_crc_only(alphas_local, global_alpha=alpha)
            print(
                _format_risk_vs_alpha_line(
                    f"{mode}:CRC_ONLY(thresholds)",
                    only1,
                    only2,
                    only3,
                    alpha_l1=alphas_local["L1"],
                    alpha_l2=alphas_local["L2"],
                    alpha_l3=alphas_local["L3"],
                )
            )
        print(
            f"  [AlphaAlloc:Final] a1={alphas_local['L1']:.4f} | "
            f"a2={alphas_local['L2']:.4f} | a3={alphas_local['L3']:.4f}"
        )
        print(
            f"  [AlphaCert:Final] a1={alpha_cert_layers['L1']:.4f} | "
            f"a2={alpha_cert_layers['L2']:.4f} | a3={alpha_cert_layers['L3']:.4f} | "
            f"feasible={int(bool(alpha_cert_diag.get('feasible')))} reason={alpha_cert_diag.get('reason', '')}"
        )

    summary = {
        "split_mode": SPLIT_MODE,
        "split_seed": int(SPLIT_SEED),
        "split_id": SPLIT_ID,
        "test_split_mode": TEST_SPLIT_MODE,
        "test_seed": int(TEST_SEED),
        "test_exclude_head": int(TEST_EXCLUDE_HEAD),
        "test_split_id": TEST_SPLIT_ID,
        "alpha": float(alpha),
        "mode": mode,
        "route_only_search_mode": ROUTE_ONLY_SEARCH_MODE,
        "alpha_alloc_rule": ALPHA_ALLOC_RULE if mode in {"crc_only", "route_crc"} else None,
        "selected_alpha_alloc_rule": RULE_SELECTOR_CONTEXT.get("selected_alpha_alloc_rule") if mode in {"crc_only", "route_crc"} else None,
        "alpha_alloc_formula": ALPHA_ALLOC_FORMULA if mode in {"crc_only", "route_crc"} else None,
        "alpha_allocator_version": ALPHA_ALLOCATOR_VERSION if mode in {"crc_only", "route_crc"} else None,
        "crc_only_selector": CRC_ONLY_SELECTOR if mode == "crc_only" else None,
        "selector_objective": crc_info_l1.get("selector_objective") if mode == "crc_only" else None,
        "selector_primary_metric": crc_info_l1.get("selector_primary_metric") if mode == "crc_only" else None,
        "total": stats_local['total'],
        "l1_accept": stats_local['l1_accept'],
        "l1_missed": stats_local['l1_missed'],
        "l2_accept": stats_local['l2_accept'],
        "l2_missed": stats_local['l2_missed'],
        "l3_accept": stats_local['l3_accept'],
        "l3_missed": stats_local['l3_missed'],
        "fallback": stats_local['fallback'],
        "abstain": abstain_count,
        "fallback_wrong": stats_local['fallback_wrong'],
        "unnecessary_queries": stats_local['unnecessary_queries'],
        "accuracy": accuracy,
        "overall_risk": overall_risk,
        "accepted_wrong_rate": accepted_wrong_rate,
        "abstain_rate": abstain_rate,
        "fallback_wrong_rate": fallback_wrong_rate,
        "endpoint_error_rate": endpoint_error_rate,
        "final_failure_rate": final_failure_rate,
        "outcome_decomposition_gap": decomposition_gap,
        "accepted_total": int(accepted_total),
        "accepted_wrong": int(accepted_wrong),
        "layer_missed_total": int(layer_missed_total),
        "total_inflow": int(total_inflow),
    "r_crc_l1": r_crc_l1,
    "r_crc_l2": r_crc_l2,
    "r_crc_l3": r_crc_l3,
    "z_crc_l1": z_crc_layers.get("L1"),
    "z_crc_l2": z_crc_layers.get("L2"),
    "z_crc_l3": z_crc_layers.get("L3"),
    "z_crc_l1_le_alpha": (
        None
        if z_crc_layers.get("L1") is None or alpha_cert_layers.get("L1") is None
        else bool(float(z_crc_layers["L1"]) <= float(alpha_cert_layers["L1"]) + 1e-12)
    ),
    "z_crc_l2_le_alpha": (
        None
        if z_crc_layers.get("L2") is None or alpha_cert_layers.get("L2") is None
        else bool(float(z_crc_layers["L2"]) <= float(alpha_cert_layers["L2"]) + 1e-12)
    ),
    "z_crc_l3_le_alpha": (
        None
        if z_crc_layers.get("L3") is None or alpha_cert_layers.get("L3") is None
        else bool(float(z_crc_layers["L3"]) <= float(alpha_cert_layers["L3"]) + 1e-12)
    ),
    "z_hat_l1": z_hat_layers.get("L1"),
    "z_hat_l2": z_hat_layers.get("L2"),
    "z_hat_l3": z_hat_layers.get("L3"),
    "z_loss_l1": z_loss_layers.get("L1"),
    "z_loss_l2": z_loss_layers.get("L2"),
    "z_loss_l3": z_loss_layers.get("L3"),
    "n_full_l1": z_n_full_layers.get("L1"),
    "n_full_l2": z_n_full_layers.get("L2"),
    "n_full_l3": z_n_full_layers.get("L3"),
    "n_reach_l1": z_n_reach_layers.get("L1"),
    "n_reach_l2": z_n_reach_layers.get("L2"),
    "n_reach_l3": z_n_reach_layers.get("L3"),
    "sum_z_crc": (None if sum_z_crc is None else float(sum_z_crc)),
    "sum_z_crc_le_alpha": (None if sum_z_crc is None else bool(sum_z_crc <= float(alpha) + 1e-12)),
    "cert_risk_object": CRC_RISK_OBJECT,
    "cert_sum_risk": (None if cert_sum_risk is None else float(cert_sum_risk)),
    "cert_sum_risk_le_alpha": (None if cert_sum_risk_le_alpha is None else bool(cert_sum_risk_le_alpha)),
    "sum_p_r_crc": (None if sum_p_r_crc is None else float(sum_p_r_crc)),
    "sum_p_r_crc_diag": (None if sum_p_r_crc is None else float(sum_p_r_crc)),
    "sum_p_test_r_crc": (None if sum_p_test_r_crc is None else float(sum_p_test_r_crc)),
    "sum_p_r_crc_le_alpha": (None if sum_p_r_crc is None else bool(sum_p_r_crc <= float(alpha) + 1e-12)),
    "sum_p_r_crc_diag_le_alpha": (None if sum_p_r_crc is None else bool(sum_p_r_crc <= float(alpha) + 1e-12)),
    "layer_cert_ok": (None if layer_cert_ok is None else bool(layer_cert_ok)),
    "crc_risk_object": CRC_RISK_OBJECT,
    "p_source": "calibration_cert" if mode in {"crc_only", "route_crc"} else None,
    "p_cert_l1": float(p_cert.get("L1", 0.0)) if mode in {"crc_only", "route_crc"} else None,
    "p_cert_l2": float(p_cert.get("L2", 0.0)) if mode in {"crc_only", "route_crc"} else None,
    "p_cert_l3": float(p_cert.get("L3", 0.0)) if mode in {"crc_only", "route_crc"} else None,
    "p_test_l1": p_test.get("L1"),
    "p_test_l2": p_test.get("L2"),
    "p_test_l3": p_test.get("L3"),
    "alpha_alloc_inputs": {
        "p_cert": dict(p_cert),
        "u_layers": dict(u_layers),
        "route_err_rates": dict(route_err_rates),
    } if mode in {"crc_only", "route_crc"} else None,
    "alpha_cert_feasible": alpha_cert_diag.get("feasible"),
    "alpha_cert_reason": alpha_cert_diag.get("reason"),
    "alpha_cert_weighted_required": alpha_cert_diag.get("min_weighted_required"),
    "alpha_cert_weighted_final": alpha_cert_diag.get("final_weighted_alpha"),
    "alpha_cert_initial_weighted": alpha_cert_diag.get("initial_weighted_alpha"),
    "alpha_cert_p_l1": alpha_cert_diag.get("p_l1"),
    "alpha_cert_p_l2": alpha_cert_diag.get("p_l2"),
    "alpha_cert_p_l3": alpha_cert_diag.get("p_l3"),
    "crc_metric_source": "calibration_set",
    "crc_metric_split": crc_metric_split,
    "crc_split_schema": CRC_SPLIT_SCHEMA,
    "crc_exchangeability": ("independent_stage_split" if mode in {"crc_only", "route_crc"} else None),
    "crc_n_alloc": len(d_alloc_set),
    "crc_n_d1": len(d1_set),
    "crc_n_d2": len(d2_set),
    "crc_n_d3": len(d3_set),
    "crc_n_d2_in": len(crc_info_l2.get("confs", []) or []) if mode in {"crc_only", "route_crc"} else None,
    "crc_n_d3_in": len(crc_info_l3.get("confs", []) or []) if mode in {"crc_only", "route_crc"} else None,
        "l1_in": stats_local['l1_in'],
        "l2_in": stats_local['l2_in'],
        "l3_in": stats_local['l3_in'],
        "token_f1": None,
        "avg_cost": avg_cost,
    "cost_units": total_cost,
        "crc_thresholds": {"t1": t1, "t2": t2, "t3": t3},
        "crc_thresholds_raw": {
            "t1_raw": crc_info_l1["t_raw"],
            "t2_raw": crc_info_l2["t_raw"],
            "t3_raw": crc_info_l3["t_raw"],
        },
        "crc_threshold_meta": {
            "l1": crc_info_l1,
            "l2": crc_info_l2,
            "l3": crc_info_l3,
        },
        "route_taus": {"tau1": route_tau1, "tau2": route_tau2, "tau3": route_tau3},
        "layer_models": dict(LAYER_MODEL_NAMES),
        "alpha_initial_l1": float(alphas_local["L1"]) if mode in {"crc_only", "route_crc"} else None,
        "alpha_initial_l2": float(alphas_local["L2"]) if mode in {"crc_only", "route_crc"} else None,
        "alpha_initial_l3": float(alphas_local["L3"]) if mode in {"crc_only", "route_crc"} else None,
        "alpha_l1": float(alpha_cert_layers["L1"]) if mode in {"crc_only", "route_crc"} else None,
        "alpha_l2": float(alpha_cert_layers["L2"]) if mode in {"crc_only", "route_crc"} else None,
        "alpha_l3": float(alpha_cert_layers["L3"]) if mode in {"crc_only", "route_crc"} else None,
        "rule_selector": dict(RULE_SELECTOR_CONTEXT) if mode in {"crc_only", "route_crc"} else None,
    }
    # 写入 per-alpha summary
    if write_summary:
        sum_file = os.path.join(RESULTS_DIR, f"inference_summary_{mode}.jsonl")
        with open(sum_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    return summary


alpha_list = _parse_alpha_sweep()
mode_list = _parse_modes()
all_summaries = []
TEST_CACHE_TAG = f"TEST_{TEST_SPLIT_ID}"
test_cached_outputs = _get_cached_outputs(test_data, tag=TEST_CACHE_TAG) if test_data else []
rule_selector_audit_rows = []
rule_selector_effect_rows = []

# 默认清理历史 summary，避免跨次运行不断增量堆积。
if not APPEND_OUTPUT:
    summary_modes_to_clear = set(mode_list)
    if RULE_SELECTOR_ENABLED:
        summary_modes_to_clear.update({"crc_only", "route_only", "route_crc"})
    for _m in summary_modes_to_clear:
        _sum_file = os.path.join(RESULTS_DIR, f"inference_summary_{_m}.jsonl")
        if os.path.exists(_sum_file):
            os.remove(_sum_file)

print(f"Running alphas: {alpha_list} | modes={mode_list}")
route_only_reference_alpha = 0.45 if any(abs(float(value) - 0.45) < 1e-12 for value in alpha_list) else alpha_list[0]
if RULE_SELECTOR_ENABLED:
    d_rule_cache_tag = (
        "MMLU-D_rule-"
        f"{RULE_SELECTOR_D_RULE_SOURCE}-{RULE_SELECTOR_SAMPLING}-"
        f"seed{RULE_SELECTOR_SAMPLE_SEED}-n{len(d_rule_set)}-"
        f"{_stable_hash_payload([_split_example_hash(ex) for ex in d_rule_set])[:12]}"
    )
    d_rule_cached_outputs = _get_cached_outputs(d_rule_set, tag=d_rule_cache_tag)
    d_rule_arrays = {
        "l1_confs": [float(entry.get("l1", {}).get("conf", 0.0)) for entry in d_rule_cached_outputs],
        "l2_confs": [float(entry.get("l2", {}).get("conf", 0.0)) for entry in d_rule_cached_outputs],
        "l3_confs": [float(entry.get("l3", {}).get("conf", 0.0)) for entry in d_rule_cached_outputs],
        "l1_errs": [_get_err_from_entry(entry, "l1", ex["y_true"]) for entry, ex in zip(d_rule_cached_outputs, d_rule_set)],
        "l2_errs": [_get_err_from_entry(entry, "l2", ex["y_true"]) for entry, ex in zip(d_rule_cached_outputs, d_rule_set)],
        "l3_errs": [_get_err_from_entry(entry, "l3", ex["y_true"]) for entry, ex in zip(d_rule_cached_outputs, d_rule_set)],
    }
    if len(d_rule_arrays["l1_confs"]) != len(d_rule_set):
        raise RuntimeError("D_rule cache/output alignment failed.")

    # Preserve the exact cache-only D_rule snapshot in the experiment overlay.
    # This is a copy of already cached outputs, never a model call, and keeps
    # the historical cache/MMLU-FULL.json untouched.
    d_rule_snapshot = {
        _hash_example(ex): entry
        for ex, entry in zip(d_rule_set, d_rule_cached_outputs)
        if isinstance(entry, dict)
    }
    _save_cache("MMLU-D_rule-cache_only", _hash_cache_payload(d_rule_snapshot))
    print(
        f"[Cache] exported D_rule snapshot: {len(d_rule_snapshot)}/{len(d_rule_set)} "
        f"-> {os.path.join(CACHE_DIR, 'MMLU-D_rule-cache_only.json')}"
    )

    # Route-only is a fixed diagnostic baseline.  Its test results are not used
    # to choose the formula; only D_rule makes that decision.
    RULE_SELECTOR_CONTEXT = {**D_RULE_META, "status": "route_only_baseline"}
    route_only_summary = run_inference_for_alpha(route_only_reference_alpha, "route_only")
    all_summaries.append(route_only_summary)

    for a in alpha_list:
        for mode in [item for item in mode_list if item in {"crc_only", "route_crc"}]:
            preview_rows, selector_policies, decision = _evaluate_rule_selector(
                float(a), mode, d_rule_arrays, d_rule_set
            )
            selected_rule = decision.get("selected_rule")
            # Candidate policies were constructed from D_alloc and evaluated
            # on D_rule; D1-D3 never feed back into this decision.

            for row in preview_rows:
                row.update({
                    "alpha": float(a),
                    "mode": mode,
                    **D_RULE_META,
                    "selection_status": decision["status"],
                    "selected_alpha_alloc_rule": selected_rule,
                    "selected": bool(row["rule"] == selected_rule),
                    "selection_key": decision.get("selection_key"),
                    "selection_method": decision.get("selection_method"),
                    "legacy_cei_selected_rule": decision.get("legacy_cei_selected_rule"),
                    "bootstrap_top2_rules": decision.get("bootstrap_top2_rules"),
                    "selection_policy_source": "dalloc_frozen_policy",
                    "selection_cei_gap_to_runner_up": decision.get("selection_cei_gap_to_runner_up"),
                })
                rule_selector_audit_rows.append(row)

            if selected_rule is None:
                RULE_SELECTOR_CONTEXT = {
                    **D_RULE_META,
                    "selection_status": decision["status"],
                    "selected_alpha_alloc_rule": None,
                    "candidate_is_selected": False,
                    "policy_source": "dalloc_frozen_policy",
                    "selection_method": decision.get("selection_method"),
                }
                print(
                    f"[RuleSelector] alpha={a:.3f} mode={mode}: "
                    "no rule selected; D1-D3 certification skipped."
                )
                continue

            _set_alpha_alloc_rule(selected_rule)
            RULE_SELECTOR_CONTEXT = {
                **D_RULE_META,
                "selection_status": decision["status"],
                "selected_alpha_alloc_rule": selected_rule,
                "candidate_rule": selected_rule,
                "candidate_is_selected": True,
                "policy_source": "dalloc_frozen_policy",
                "selection_method": decision.get("selection_method"),
                "legacy_cei_selected_rule": decision.get("legacy_cei_selected_rule"),
                "bootstrap_top2_rules": decision.get("bootstrap_top2_rules"),
            }
            selected_summary = run_inference_for_alpha(
                float(a), mode,
                output_tag=f"rule_{selected_rule}",
                write_summary=False,
                write_query_records=True,
                selector_policy=selector_policies[selected_rule],
            )
            selected_summary["base_mode"] = mode
            selected_summary["rule_selector"] = {
                **RULE_SELECTOR_CONTEXT,
                "selection_status": decision["status"],
                "selected_alpha_alloc_rule": selected_rule,
                "candidate_is_selected": True,
            }
            all_summaries.append(selected_summary)
            sum_file = os.path.join(RESULTS_DIR, f"inference_summary_{mode}.jsonl")
            with open(sum_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(selected_summary, ensure_ascii=False) + "\n")

            # Ex-post diagnostic: evaluate every D_alloc-frozen candidate on
            # the same held-out test cache.  This never calls a model because
            # run_inference_for_alpha consumes test_cached_outputs.
            final_candidate_summaries = {str(selected_rule): selected_summary}
            for candidate_rule, candidate_policy in selector_policies.items():
                candidate_rule = str(candidate_rule)
                if candidate_rule == str(selected_rule):
                    continue
                _set_alpha_alloc_rule(candidate_rule)
                candidate_summary = run_inference_for_alpha(
                    float(a), mode,
                    output_tag=f"oracle_{candidate_rule}",
                    write_summary=False,
                    write_query_records=False,
                    selector_policy=candidate_policy,
                )
                final_candidate_summaries[candidate_rule] = candidate_summary

            final_rank_rows = []
            for candidate_rule, candidate_summary in final_candidate_summaries.items():
                usage_by_layer = {
                    layer: (
                        float(candidate_summary.get(f"z_crc_{layer.lower()}", 0.0))
                        / max(float(candidate_summary.get(f"alpha_{layer.lower()}", 0.0)), 1e-12)
                    )
                    for layer in ("L1", "L2", "L3")
                }
                bottleneck = max(usage_by_layer, key=usage_by_layer.get)
                max_usage = float(usage_by_layer[bottleneck])
                # Keep max_usage for reporting only; it must not affect CEI or
                # the ex-post rule ranking.
                cei = float(candidate_summary["avg_cost"]) / max(
                    float(candidate_summary["accuracy"]), 1e-12
                )
                final_rank_rows.append({
                    "rule": candidate_rule,
                    "feasible": bool(
                        candidate_summary.get("layer_cert_ok")
                        and candidate_summary.get("sum_z_crc_le_alpha")
                        and candidate_summary.get("alpha_cert_feasible")
                    ),
                    "avg_cost": float(candidate_summary["avg_cost"]),
                    "accuracy": float(candidate_summary["accuracy"]),
                    "max_usage": max_usage,
                    "bottleneck": bottleneck,
                    "cei": cei,
                })

            ex_post = select_rule_from_candidates(final_rank_rows, rule_order=RULE_SELECTOR_RULES)
            ex_post_rule = ex_post.get("selected_rule")
            ex_post_cost = next(
                (float(row["avg_cost"]) for row in final_rank_rows if row["rule"] == ex_post_rule),
                None,
            )
            selected_rank = next((row for row in final_rank_rows if row["rule"] == str(selected_rule)), None)
            selected_cost = None if selected_rank is None else float(selected_rank["avg_cost"])
            selected_cei = None if selected_rank is None else float(selected_rank["cei"])
            ex_post_cei = next(
                (float(row["cei"]) for row in final_rank_rows if row["rule"] == ex_post_rule),
                None,
            )
            selection_regret = None if selected_cei is None or ex_post_cei is None else float(selected_cei - ex_post_cei)
            selection_cost_delta = None if selected_cost is None or ex_post_cost is None else float(selected_cost - ex_post_cost)
            print(
                f"[ExPost] alpha={float(a):.3f} mode={mode} selected={selected_rule} "
                f"best={ex_post_rule or 'N/A'} match={int(selected_rule == ex_post_rule) if ex_post_rule else 0} "
                f"status={ex_post.get('status')}"
            )

            for final_rank in final_rank_rows:
                candidate_rule = str(final_rank["rule"])
                candidate_summary = final_candidate_summaries[candidate_rule]
                rule_selector_effect_rows.append({
                    "alpha": float(a),
                    "mode": mode,
                    "rule": candidate_rule,
                    "final_feasible": bool(final_rank["feasible"]),
                    "accuracy": float(candidate_summary["accuracy"]),
                    "avg_cost": float(candidate_summary["avg_cost"]),
                    "sum_z_crc": candidate_summary.get("sum_z_crc"),
                    "layer_cert_ok": candidate_summary.get("layer_cert_ok"),
                    "strict_cert_ok": bool(final_rank["feasible"]),
                    "max_usage": float(final_rank["max_usage"]),
                    "bottleneck": final_rank["bottleneck"],
                    "obs_risk": float(candidate_summary.get("overall_risk", 0.0)),
                    "cost_ratio": float(candidate_summary["avg_cost"])
                    / max(float(route_only_summary["avg_cost"]), 1e-12),
                    "cei": float(final_rank["cei"]),
                    "selected_alpha_alloc_rule": str(selected_rule),
                    "selector_status": decision["status"],
                    "selected": bool(candidate_rule == str(selected_rule)),
                    "ex_post_best_rule": ex_post_rule,
                    "ex_post_status": ex_post.get("status"),
                    "selector_matches_ex_post_best": (
                        None if selected_rule is None or ex_post_rule is None
                        else bool(str(selected_rule) == str(ex_post_rule))
                    ),
                    "selection_regret": selection_regret,
                    "selection_cost_delta": selection_cost_delta,
                    "cei_definition": "avg_cost_over_accuracy",
                    "selection_method": decision.get("selection_method"),
                    "bootstrap_top2_rules": decision.get("bootstrap_top2_rules"),
                    "bootstrap_valid_oracle_count": decision.get("bootstrap_valid_oracle_count"),
                    "bootstrap_no_oracle_count": decision.get("bootstrap_no_oracle_count"),
                    "bootstrap_replicates": decision.get("bootstrap_replicates"),
                    "bootstrap_seed": decision.get("bootstrap_seed"),
                    "bootstrap_version": decision.get("bootstrap_version"),
                    "policy_source": "dalloc_frozen_policy",
                    **D_RULE_META,
                })
else:
    for a in alpha_list:
        for mode in mode_list:
            if mode == "route_only" and abs(float(a) - float(route_only_reference_alpha)) > 1e-12:
                continue
            s = run_inference_for_alpha(a, mode)
            all_summaries.append(s)

def _build_comparison_rows(summaries):
    rows = []
    def _float_or_none(v):
        return None if v is None else float(v)
    def _display_threshold(thresholds, crc_meta, key: str, layer_key: str):
        meta = crc_meta.get(layer_key, {}) if isinstance(crc_meta, dict) else {}
        source = str(meta.get("source", ""))
        if (
            source == "no_reject_from_prev"
            or source.startswith("no_d")
            or "no_reach" in source
            or source.startswith("empty")
        ):
            return None
        value = thresholds.get(key, None) if isinstance(thresholds, dict) else None
        return None if value is None else float(value)
    for s in summaries:
        total = max(1, int(s.get("total", 0)))
        missed_total = int(s.get("layer_missed_total", int(s.get("l1_missed", 0)) + int(s.get("l2_missed", 0)) + int(s.get("l3_missed", 0))))
        crc_meta = s.get("crc_threshold_meta", {})
        t1 = _display_threshold(s.get("crc_thresholds", {}), crc_meta, "t1", "l1")
        t2 = _display_threshold(s.get("crc_thresholds", {}), crc_meta, "t2", "l2")
        t3 = _display_threshold(s.get("crc_thresholds", {}), crc_meta, "t3", "l3")
        tau1 = float(s.get("route_taus", {}).get("tau1", 0.0))
        tau2 = float(s.get("route_taus", {}).get("tau2", 0.0))
        tau3 = float(s.get("route_taus", {}).get("tau3", 0.0))
        layer_models = s.get("layer_models", {})
        mode = s.get("mode", "")
        base_mode = s.get("base_mode", mode)
        if base_mode == "route_only":
            t_eff1, t_eff2, t_eff3 = tau1, tau2, tau3
        elif base_mode == "crc_only":
            t_eff1, t_eff2, t_eff3 = t1, t2, t3
        elif base_mode == "route_crc":
            t_eff1 = max(tau1, 0.0 if t1 is None else t1)
            t_eff2 = max(tau2, 0.0 if t2 is None else t2)
            t_eff3 = max(tau3, 0.0 if t3 is None else t3)
        else:
            t_eff1, t_eff2, t_eff3 = t1, t2, t3
        crc_t1 = t1 if base_mode in {"crc_only", "route_crc"} else None
        crc_t2 = t2 if base_mode in {"crc_only", "route_crc"} else None
        crc_t3 = t3 if base_mode in {"crc_only", "route_crc"} else None
        route_t1 = tau1 if base_mode == "route_only" else None
        route_t2 = tau2 if base_mode == "route_only" else None
        route_t3 = tau3 if base_mode == "route_only" else None
        token_f1_val = s.get("token_f1", 0.0)
        if token_f1_val is None:
            token_f1_val = None
        else:
            token_f1_val = float(token_f1_val)
        failed_layers = []
        for layer in ("L1", "L2", "L3"):
            cert_value = s.get(f"z_crc_{layer.lower()}_le_alpha")
            if cert_value is False:
                failed_layers.append(layer)
        if base_mode not in {"crc_only", "route_crc"}:
            certificate_status = "not_applicable"
        elif not bool(s.get("layer_cert_ok")) or not bool(s.get("sum_z_crc_le_alpha")):
            certificate_status = "diagnostic_failure"
        else:
            certificate_status = "certified"
        rule_selector_meta = s.get("rule_selector") or {}
        rows.append({
            "split_mode": s.get("split_mode", ""),
            "split_seed": s.get("split_seed"),
            "split_id": s.get("split_id", ""),
            "test_split_mode": s.get("test_split_mode", ""),
            "test_seed": s.get("test_seed"),
            "test_exclude_head": s.get("test_exclude_head"),
            "test_split_id": s.get("test_split_id", ""),
            "mode": mode,
            "crc_risk_object": s.get("crc_risk_object", ""),
            "route_only_search_mode": s.get("route_only_search_mode", ""),
            "alpha_alloc_rule": s.get("alpha_alloc_rule"),
            "alpha_alloc_formula": s.get("alpha_alloc_formula"),
            "alpha_allocator_version": s.get("alpha_allocator_version"),
            "rule_selector_status": rule_selector_meta.get("selection_status"),
            "selected_alpha_alloc_rule": rule_selector_meta.get("selected_alpha_alloc_rule"),
            "rule_selector_selected": rule_selector_meta.get("candidate_is_selected"),
            "no_feasible_diagnostic": bool(rule_selector_meta.get("no_feasible_diagnostic", False)),
            "crc_only_selector": s.get("crc_only_selector"),
            "selector_objective": s.get("selector_objective"),
            "selector_primary_metric": s.get("selector_primary_metric"),
            "test_cost_ratio_vs_route": None,
            "certificate_status": certificate_status,
            "certificate_failed_layers": ",".join(failed_layers),
            "low_alpha_certificate_diagnostic": bool(
                float(s.get("alpha", 0.0)) <= 0.30 + 1e-12
                and certificate_status == "diagnostic_failure"
            ),
            "alpha": float(s.get("alpha", 0.0)),
            "total": total,
            "accuracy": float(s.get("accuracy", 0.0)),
            "overall_risk": float(s.get("overall_risk", 0.0)),
            "accepted_wrong_rate": float(s.get("accepted_wrong_rate", s.get("overall_risk", 0.0))),
            "abstain_rate": float(s.get("abstain_rate", 0.0)),
            "fallback_wrong_rate": float(s.get("fallback_wrong_rate", 0.0)),
            "endpoint_error_rate": float(s.get("endpoint_error_rate", 0.0)),
            "final_failure_rate": float(s.get("final_failure_rate", 0.0)),
            "outcome_decomposition_gap": float(s.get("outcome_decomposition_gap", 0.0)),
            "r_crc_l1": _float_or_none(s.get("r_crc_l1")),
            "r_crc_l2": _float_or_none(s.get("r_crc_l2")),
            "r_crc_l3": _float_or_none(s.get("r_crc_l3")),
            "z_crc_l1": _float_or_none(s.get("z_crc_l1")),
            "z_crc_l2": _float_or_none(s.get("z_crc_l2")),
            "z_crc_l3": _float_or_none(s.get("z_crc_l3")),
            "z_crc_l1_le_alpha": None if s.get("z_crc_l1_le_alpha") is None else bool(s.get("z_crc_l1_le_alpha")),
            "z_crc_l2_le_alpha": None if s.get("z_crc_l2_le_alpha") is None else bool(s.get("z_crc_l2_le_alpha")),
            "z_crc_l3_le_alpha": None if s.get("z_crc_l3_le_alpha") is None else bool(s.get("z_crc_l3_le_alpha")),
            "sum_z_crc": _float_or_none(s.get("sum_z_crc")),
            "sum_z_crc_le_alpha": None if s.get("sum_z_crc_le_alpha") is None else bool(s.get("sum_z_crc_le_alpha")),
            "cert_risk_object": s.get("cert_risk_object", s.get("crc_risk_object", "")),
            "cert_sum_risk": _float_or_none(s.get("cert_sum_risk")),
            "cert_sum_risk_le_alpha": None if s.get("cert_sum_risk_le_alpha") is None else bool(s.get("cert_sum_risk_le_alpha")),
            "sum_p_r_crc": _float_or_none(s.get("sum_p_r_crc")),
            "sum_p_r_crc_diag": _float_or_none(s.get("sum_p_r_crc_diag", s.get("sum_p_r_crc"))),
            "sum_p_test_r_crc": _float_or_none(s.get("sum_p_test_r_crc")),
            "crc_metric_source": s.get("crc_metric_source", ""),
            "crc_metric_split": s.get("crc_metric_split", ""),
            "token_f1": token_f1_val,
            "missed_total": missed_total,
            "unnecessary_queries": int(s.get("unnecessary_queries", 0)),
            "fallback": int(s.get("fallback", 0)),
            "fallback_wrong": int(s.get("fallback_wrong", 0)),
            "abstain": int(s.get("abstain", 0)),
            "l1_accept": int(s.get("l1_accept", 0)),
            "l2_accept": int(s.get("l2_accept", 0)),
            "l3_accept": int(s.get("l3_accept", 0)),
            "accept_rate_l1": int(s.get("l1_accept", 0)) / total,
            "accept_rate_l2": int(s.get("l2_accept", 0)) / total,
            "accept_rate_l3": int(s.get("l3_accept", 0)) / total,
            "t1": t1, "t2": t2, "t3": t3,
            "crc_t1": crc_t1, "crc_t2": crc_t2, "crc_t3": crc_t3,
            "route_t1": route_t1, "route_t2": route_t2, "route_t3": route_t3,
            "t1_raw": None if t1 is None else float(s.get("crc_thresholds_raw", {}).get("t1_raw", t1)),
            "t2_raw": None if t2 is None else float(s.get("crc_thresholds_raw", {}).get("t2_raw", t2)),
            "t3_raw": None if t3 is None else float(s.get("crc_thresholds_raw", {}).get("t3_raw", t3)),
            "tau1": tau1, "tau2": tau2, "tau3": tau3,
            "t_eff1": t_eff1,
            "t_eff2": t_eff2,
            "t_eff3": t_eff3,
            "crc_source_l1": crc_meta.get("l1", {}).get("source", ""),
            "crc_source_l2": crc_meta.get("l2", {}).get("source", ""),
            "crc_source_l3": crc_meta.get("l3", {}).get("source", ""),
            "crc_alpha_used_l1": float(crc_meta.get("l1", {}).get("alpha_used", 0.0)),
            "crc_alpha_used_l2": float(crc_meta.get("l2", {}).get("alpha_used", 0.0)),
            "crc_alpha_used_l3": float(crc_meta.get("l3", {}).get("alpha_used", 0.0)),
            "crc_cov_l1": float(crc_meta.get("l1", {}).get("coverage", 0.0)),
            "crc_cov_l2": float(crc_meta.get("l2", {}).get("coverage", 0.0)),
            "crc_cov_l3": float(crc_meta.get("l3", {}).get("coverage", 0.0)),
            "avg_cost": float(s.get("avg_cost", 0.0)),
            "cost_units": float(s.get("cost_units", 0.0)),
            "layer_model_l1": layer_models.get("L1", ""),
            "layer_model_l2": layer_models.get("L2", ""),
            "layer_model_l3": layer_models.get("L3", ""),
            "alpha_l1": s.get("alpha_l1"),
            "alpha_l2": s.get("alpha_l2"),
            "alpha_l3": s.get("alpha_l3"),
            "layer_cert_ok": s.get("layer_cert_ok"),
            "alpha_cert_feasible": s.get("alpha_cert_feasible"),
            "alpha_cert_reason": s.get("alpha_cert_reason"),
            "alpha_cert_weighted_required": s.get("alpha_cert_weighted_required"),
            "alpha_cert_weighted_final": s.get("alpha_cert_weighted_final"),
            "alpha_cert_initial_weighted": s.get("alpha_cert_initial_weighted"),
            "alpha_cert_p_l1": s.get("alpha_cert_p_l1"),
            "alpha_cert_p_l2": s.get("alpha_cert_p_l2"),
            "alpha_cert_p_l3": s.get("alpha_cert_p_l3"),
        })
    route_rows = [row for row in rows if row.get("mode") == "route_only"]
    if route_rows:
        # The held-out test ratio is an outcome diagnostic. It is populated only
        # after all thresholds have already been selected from calibration data.
        route_cost = max(float(route_rows[0].get("avg_cost", 0.0)), 1e-12)
        for row in rows:
            test_cost_ratio = float(row.get("avg_cost", 0.0)) / route_cost
            row["test_cost_ratio_vs_route"] = test_cost_ratio
    return rows


COMPARISON_TABLE_MAX_ROWS = int(os.environ.get("FGPT_TABLE_MAX_ROWS", "0"))
MODE_DISPLAY_NAMES = {
    "crc_only": "CompCRC",
    "route_crc": "Route-Gated CompCRC",
}


def _display_mode(mode):
    return MODE_DISPLAY_NAMES.get(str(mode), mode)


def _comparison_output_rows(rows):
    output_rows = []
    for row in rows:
        out = {column: row.get(column) for column in COMPARISON_DISPLAY_COLS}
        out["mode"] = _display_mode(out.get("mode", ""))
        output_rows.append(out)
    return output_rows


COMPARISON_DISPLAY_COLS = [
    "mode",
    "alpha",
    "alpha_alloc_rule",
    "rule_selector_status",
    "selected_alpha_alloc_rule",
    "rule_selector_selected",
    "no_feasible_diagnostic",
    "crc_only_selector",
    "accuracy",
    "overall_risk",
    "missed_total",
    "avg_cost",
    "cost_units",
    "test_cost_ratio_vs_route",
    "crc_t1",
    "crc_t2",
    "crc_t3",
    "route_t1",
    "route_t2",
    "route_t3",
    "z_crc_l1",
    "alpha_l1",
    "z_crc_l1_le_alpha",
    "z_crc_l2",
    "alpha_l2",
    "z_crc_l2_le_alpha",
    "z_crc_l3",
    "alpha_l3",
    "z_crc_l3_le_alpha",
    "layer_cert_ok",
    "sum_z_crc",
    "sum_z_crc_le_alpha",
    "certificate_status",
    "certificate_failed_layers",
    "low_alpha_certificate_diagnostic",
]


CRC_TARGET_ACC_WEIGHT = float(os.environ.get("FGPT_CRC_TARGET_ACC_WEIGHT", "1.00"))
CRC_TARGET_COST_WEIGHT = float(os.environ.get("FGPT_CRC_TARGET_COST_WEIGHT", "2.50"))
CRC_TARGET_RISK_WEIGHT = float(os.environ.get("FGPT_CRC_TARGET_RISK_WEIGHT", "0.75"))
CRC_TARGET_FALLBACK_WEIGHT = float(os.environ.get("FGPT_CRC_TARGET_FALLBACK_WEIGHT", "0.25"))
WRITE_POSTHOC_TARGET_DIAGNOSTIC = os.environ.get("FGPT_WRITE_POSTHOC_TARGET_DIAGNOSTIC", "0").strip().lower() in {
    "1", "true", "yes"
}

TARGET_SELECTED_DISPLAY_COLS = COMPARISON_DISPLAY_COLS + [
    "target_selected",
    "target_selected_reason",
    "target_selection_key",
    "route_only_accuracy",
    "route_only_avg_cost",
    "accuracy_delta_vs_route",
    "cost_ratio_vs_route",
    "cost_cap_ratio",
    "cost_target_ratio",
    "cost_under_cap",
    "strict_cert_ok",
]


def _row_bool(value) -> bool:
    if isinstance(value, bool):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _row_float(value, default: float = 0.0) -> float:
    if value is None:
        return float(default)
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return float(default)
    try:
        return float(text)
    except Exception:
        return float(default)


CLUSTERED_ROUTE_ONLY_COLUMNS = (
    ("reference_alpha", "alpha"),
    ("accuracy", "accuracy"),
    ("overall_risk", "overall_risk"),
    ("missed_total", "missed_total"),
    ("avg_cost", "avg_cost"),
    ("test_cost_ratio", "test_cost_ratio_vs_route"),
)
CLUSTERED_CRC_COLUMNS = (
    ("selector", "crc_only_selector"),
    ("accuracy", "accuracy"),
    ("overall_risk", "overall_risk"),
    ("missed_total", "missed_total"),
    ("avg_cost", "avg_cost"),
    ("test_cost_ratio", "test_cost_ratio_vs_route"),
    ("t1", "crc_t1"),
    ("t2", "crc_t2"),
    ("t3", "crc_t3"),
    ("z_crc_l1", "z_crc_l1"),
    ("alpha_l1", "alpha_l1"),
    ("z_crc_l1_le_alpha", "z_crc_l1_le_alpha"),
    ("z_crc_l2", "z_crc_l2"),
    ("alpha_l2", "alpha_l2"),
    ("z_crc_l2_le_alpha", "z_crc_l2_le_alpha"),
    ("z_crc_l3", "z_crc_l3"),
    ("alpha_l3", "alpha_l3"),
    ("z_crc_l3_le_alpha", "z_crc_l3_le_alpha"),
    ("sum_z_crc", "sum_z_crc"),
    ("certificate_status", "certificate_status"),
    ("certificate_failed_layers", "certificate_failed_layers"),
)


def _build_clustered_csv_rows(rows: list[dict]) -> tuple[list[str], list[dict]]:
    """Create one readable main-experiment row per alpha.

    Only the two predeclared CRC main modes belong in this CSV.
    """
    route_rows = [row for row in rows if row.get("mode") == "route_only"]
    route_row = min(route_rows, key=lambda row: _row_float(row.get("alpha"))) if route_rows else None
    mode_prefixes = (("crc_only", "crc_only"), ("route_crc", "route_crc"))
    main_rows = [row for row in rows if row.get("mode") in {mode for mode, _ in mode_prefixes}]
    alphas = sorted({_row_float(row.get("alpha")) for row in main_rows})
    by_mode_alpha = {
        (row.get("mode"), _row_float(row.get("alpha"))): row
        for row in main_rows
    }
    fieldnames = ["alpha"]
    fieldnames.extend(f"route_only_{name}" for name, _ in CLUSTERED_ROUTE_ONLY_COLUMNS)
    for _, prefix in mode_prefixes:
        fieldnames.extend(f"{prefix}_{name}" for name, _ in CLUSTERED_CRC_COLUMNS)

    clustered_rows = []
    for index, alpha in enumerate(alphas):
        out = {"alpha": float(alpha)}
        for name, source_name in CLUSTERED_ROUTE_ONLY_COLUMNS:
            out[f"route_only_{name}"] = route_row.get(source_name) if route_row is not None and index == 0 else None
        for mode, prefix in mode_prefixes:
            source = by_mode_alpha.get((mode, alpha))
            for name, source_name in CLUSTERED_CRC_COLUMNS:
                out[f"{prefix}_{name}"] = None if source is None else source.get(source_name)
        clustered_rows.append(out)
    return fieldnames, clustered_rows


def _strict_cert_ok(row: dict) -> bool:
    return bool(
        _row_bool(row.get("layer_cert_ok"))
        and _row_bool(row.get("sum_z_crc_le_alpha"))
        and _row_bool(row.get("alpha_cert_feasible"))
    )


def _target_route_baseline(rows: list[dict]) -> dict | None:
    route_rows = [r for r in rows if r.get("mode") == "route_only"]
    if not route_rows:
        return None
    return sorted(route_rows, key=lambda r: (_row_float(r.get("alpha")), _row_float(r.get("avg_cost"))))[0]


def _target_cost_gap_ratio(cost_ratio: float) -> float:
    target = max(float(CRC_ONLY_COST_RATIO_TARGET), 1e-12)
    return abs(float(cost_ratio) - target) / target


def _annotate_target_row(row: dict, route_baseline: dict, *, selected: str, reason: str, key=None) -> dict:
    out = dict(row)
    route_acc = _row_float(route_baseline.get("accuracy"))
    route_cost = max(_row_float(route_baseline.get("avg_cost")), 1e-12)
    acc = _row_float(out.get("accuracy"))
    cost = _row_float(out.get("avg_cost"))
    cost_ratio = cost / route_cost
    cert_ok = _strict_cert_ok(out) if out.get("mode") == "crc_only" else True
    out["target_selected"] = selected
    out["target_selected_reason"] = reason
    out["target_selection_key"] = "" if key is None else json.dumps(list(key), ensure_ascii=False)
    out["route_only_accuracy"] = float(route_acc)
    out["route_only_avg_cost"] = float(route_cost)
    out["accuracy_delta_vs_route"] = float(acc - route_acc)
    out["cost_ratio_vs_route"] = float(cost_ratio)
    out["cost_cap_ratio"] = float(CRC_ONLY_COST_RATIO_CAP)
    out["cost_target_ratio"] = float(CRC_ONLY_COST_RATIO_TARGET)
    out["cost_under_cap"] = bool(cost_ratio < float(CRC_ONLY_COST_RATIO_CAP) - 1e-12)
    out["strict_cert_ok"] = bool(cert_ok)
    return out


def _target_crc_only_selection_key(row: dict, route_baseline: dict):
    route_acc = _row_float(route_baseline.get("accuracy"))
    route_cost = max(_row_float(route_baseline.get("avg_cost")), 1e-12)
    total = max(1, int(_row_float(row.get("total"), 0.0)))
    acc = _row_float(row.get("accuracy"))
    risk = _row_float(row.get("overall_risk"), 1.0)
    fallback_rate = _row_float(row.get("fallback"), 0.0) / total
    cost_ratio = _row_float(row.get("avg_cost")) / route_cost
    cost_gap = _target_cost_gap_ratio(cost_ratio)
    cert_ok = _strict_cert_ok(row)
    quality_ok = bool(acc > route_acc + max(0.0, float(CRC_ROUTE_ACC_MARGIN)) + 1e-12)
    cost_ok = bool(cost_ratio < float(CRC_ONLY_COST_RATIO_CAP) - 1e-12)
    feasible = bool(quality_ok and cost_ok and cert_ok)
    utility = (
        float(CRC_TARGET_ACC_WEIGHT) * acc
        - float(CRC_TARGET_COST_WEIGHT) * cost_gap
        - float(CRC_TARGET_RISK_WEIGHT) * risk
        - float(CRC_TARGET_FALLBACK_WEIGHT) * fallback_rate
    )
    return (
        int(feasible),
        int(quality_ok),
        int(cert_ok),
        int(cost_ok),
        float(utility),
        acc,
        -risk,
        -cost_gap,
        -fallback_rate,
        -cost_ratio,
    )


def _select_target_comparison_rows(rows: list[dict]) -> list[dict]:
    route_baseline = _target_route_baseline(rows)
    if route_baseline is None:
        print("[TargetCost] No route_only baseline; target selection skipped.")
        return []

    selected_rows = [
        _annotate_target_row(route_baseline, route_baseline, selected="baseline", reason="route_only_baseline")
    ]
    candidates = [r for r in rows if r.get("mode") == "crc_only"]
    if not candidates:
        print("[TargetCost] No crc_only candidates; target selection skipped.")
        return selected_rows

    ranked = sorted(
        ((_target_crc_only_selection_key(r, route_baseline), r) for r in candidates),
        key=lambda item: item[0],
        reverse=True,
    )
    best_key, best = ranked[0]
    if int(best_key[0]) == 1:
        selected_rows.append(
            _annotate_target_row(
                best,
                route_baseline,
                selected="selected",
                reason="strict_crc_cost_capped_feasible",
                key=best_key,
            )
        )
    else:
        selected_rows.append(
            _annotate_target_row(
                best,
                route_baseline,
                selected="no_feasible",
                reason="no_feasible_crc_only_under_cost_cap",
                key=best_key,
            )
        )
        print(
            "[TargetCost] no_feasible_crc_only_under_cost_cap | "
            f"best_alpha={_row_float(best.get('alpha')):.4f} "
            f"acc_delta={_row_float(best.get('accuracy')) - _row_float(route_baseline.get('accuracy')):.4f} "
            f"cost_ratio={_row_float(best.get('avg_cost')) / max(_row_float(route_baseline.get('avg_cost')), 1e-12):.4f} "
            f"cert_ok={int(_strict_cert_ok(best))}"
        )
    return selected_rows


def _write_markdown_table_file_with_cols(rows, out_path: str, cols: list[str]):
    if not rows:
        return
    mode_order = {"route_only": 0, "crc_only": 1, "route_crc": 2}
    rows = sorted(rows, key=lambda r: (mode_order.get(r.get("mode"), 99), _row_float(r.get("alpha"))))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for r in rows:
            r_display = dict(r)
            r_display["mode"] = _display_mode(r_display.get("mode", ""))
            line = []
            for c in cols:
                v = r_display.get(c)
                if isinstance(v, float):
                    line.append(f"{v:.4f}")
                elif v is None:
                    line.append("")
                else:
                    line.append(str(v))
            f.write("| " + " | ".join(line) + " |\n")


def _print_markdown_table(rows, max_rows: int | None = None):
    if not rows:
        print("[ComparisonTable] No rows to display.")
        return
    if max_rows is None:
        max_rows = COMPARISON_TABLE_MAX_ROWS
    if max_rows is None or int(max_rows) <= 0:
        max_rows = len(rows)
    mode_order = {"route_only": 0, "crc_only": 1, "route_crc": 2}
    rows = sorted(rows, key=lambda r: (mode_order.get(r["mode"], 99), r["alpha"]))
    cols = list(COMPARISON_DISPLAY_COLS)
    print("\n======================")
    print("Comparison Table (markdown preview)")
    print("======================")
    print("| " + " | ".join(cols) + " |")
    print("| " + " | ".join(["---"] * len(cols)) + " |")
    for i, r in enumerate(rows[:max_rows]):
        r_display = dict(r)
        r_display["mode"] = _display_mode(r_display.get("mode", ""))
        line = []
        for c in cols:
            v = r_display[c]
            if isinstance(v, float):
                line.append(f"{v:.4f}")
            elif v is None:
                line.append("")
            else:
                line.append(str(v))
        print("| " + " | ".join(line) + " |")
    if len(rows) > max_rows:
        print(f"[ComparisonTable] Showing {max_rows}/{len(rows)} rows. See CSV for full table.")


def _write_markdown_table_file(rows, out_path: str):
    if not rows:
        return
    mode_order = {"route_only": 0, "crc_only": 1, "route_crc": 2}
    rows = sorted(rows, key=lambda r: (mode_order.get(r["mode"], 99), r["alpha"]))
    cols = list(COMPARISON_DISPLAY_COLS)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for r in rows:
            r_display = dict(r)
            r_display["mode"] = _display_mode(r_display.get("mode", ""))
            line = []
            for c in cols:
                v = r_display[c]
                if isinstance(v, float):
                    line.append(f"{v:.4f}")
                elif v is None:
                    line.append("")
                else:
                    line.append(str(v))
            f.write("| " + " | ".join(line) + " |\n")


comparison_rows = _build_comparison_rows(all_summaries)
comparison_csv = os.path.join(OUTPUT_ROOT, "experiment_comparison_table.csv")
clustered_comparison_csv = os.path.join(OUTPUT_ROOT, "experiment_comparison_table_clustered.csv")
comparison_json = os.path.join(OUTPUT_ROOT, "experiment_comparison_table.json")
final_result_md = os.path.join(OUTPUT_ROOT, "final_result.md")
target_selected_csv = os.path.join(OUTPUT_ROOT, "target_selected_comparison_table.csv")
target_selected_json = os.path.join(OUTPUT_ROOT, "target_selected_comparison_table.json")
target_selected_md = os.path.join(OUTPUT_ROOT, "target_selected_result.md")

if comparison_rows:
    comparison_output_rows = _comparison_output_rows(comparison_rows)
    clustered_fieldnames, clustered_csv_rows = _build_clustered_csv_rows(comparison_rows)
    with open(comparison_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMPARISON_DISPLAY_COLS)
        writer.writeheader()
        writer.writerows([
            {
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            }
            for row in comparison_output_rows
        ])
    with open(clustered_comparison_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=clustered_fieldnames)
        writer.writeheader()
        writer.writerows([
            {
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            }
            for row in clustered_csv_rows
        ])

    existing_json = []
    if APPEND_OUTPUT and os.path.exists(comparison_json):
        try:
            with open(comparison_json, "r", encoding="utf-8") as f:
                existing_json = json.load(f)
                if not isinstance(existing_json, list):
                    existing_json = []
        except Exception as e:
            print(f"[ComparisonTable] Warning: failed to read existing JSON: {e}")
            existing_json = []
    merged_json = (existing_json + comparison_output_rows) if APPEND_OUTPUT else comparison_output_rows
    with open(comparison_json, "w", encoding="utf-8") as f:
        json.dump(merged_json, f, ensure_ascii=False, indent=2)
    _write_markdown_table_file(comparison_rows, final_result_md)
    _print_markdown_table(comparison_rows)
    print(f"\n[ComparisonTable] Saved CSV: {comparison_csv}")
    print(f"[ComparisonTable] Saved clustered CSV: {clustered_comparison_csv}")
    print(f"[ComparisonTable] Saved JSON: {comparison_json}")
    print(f"[ComparisonTable] Saved Markdown: {final_result_md}")

    # Test rows are evaluation-only. Do not use their accuracy, cost, or risk to
    # choose an alpha/threshold after the fact. The legacy target table remains
    # opt-in solely for retrospective diagnostics.
    target_selected_rows = _select_target_comparison_rows(comparison_rows) if WRITE_POSTHOC_TARGET_DIAGNOSTIC else []
    if target_selected_rows:
        target_selected_output_rows = _comparison_output_rows(target_selected_rows)
        target_fields = list(target_selected_output_rows[0].keys())
        for row in target_selected_output_rows:
            for key in row.keys():
                if key not in target_fields:
                    target_fields.append(key)
        with open(target_selected_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=target_fields)
            writer.writeheader()
            writer.writerows(target_selected_output_rows)
        with open(target_selected_json, "w", encoding="utf-8") as f:
            json.dump(target_selected_output_rows, f, ensure_ascii=False, indent=2)
        _write_markdown_table_file_with_cols(target_selected_rows, target_selected_md, TARGET_SELECTED_DISPLAY_COLS)
        for row in target_selected_rows:
            if row.get("target_selected") == "baseline":
                print(
                    "[TargetCost] baseline "
                    f"mode={_display_mode(row.get('mode', ''))} "
                    f"acc={float(row.get('accuracy', 0.0)):.4f} "
                    f"avg_cost={float(row.get('avg_cost', 0.0)):.4f}"
                )
            else:
                print(
                    "[TargetCost] "
                    f"status={row.get('target_selected')} "
                    f"mode={_display_mode(row.get('mode', ''))} "
                    f"alpha={float(row.get('alpha', 0.0)):.4f} "
                    f"acc_delta={float(row.get('accuracy_delta_vs_route', 0.0)):.4f} "
                    f"cost_ratio={float(row.get('cost_ratio_vs_route', 0.0)):.4f} "
                    f"cert_ok={int(bool(row.get('strict_cert_ok')))} "
                    f"reason={row.get('target_selected_reason')}"
                )
        print(f"[TargetCost] Saved CSV: {target_selected_csv}")
        print(f"[TargetCost] Saved JSON: {target_selected_json}")
        print(f"[TargetCost] Saved Markdown: {target_selected_md}")
    elif not WRITE_POSTHOC_TARGET_DIAGNOSTIC:
        print("[TargetCost] skipped: held-out test metrics are evaluation-only; no post-hoc selection performed.")
else:
    print("[ComparisonTable] No summaries collected; table not generated.")


def _write_rule_selector_report(rows: list[dict], stem: str, *, title: str):
    if not rows:
        return
    csv_path = os.path.join(OUTPUT_ROOT, f"{stem}.csv")
    json_path = os.path.join(OUTPUT_ROOT, f"{stem}.json")
    md_path = os.path.join(OUTPUT_ROOT, f"{stem}.md")
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write(
            "D_rule source="
            f"{D_RULE_META.get('rule_selection_source')}; "
            f"test_is_independent={str(D_RULE_META.get('test_is_independent')).lower()}. "
            "Candidate rules are controlled by FGPT_RULE_SELECTOR_RULE_SET.\n\n"
        )
        f.write("| " + " | ".join(fields) + " |\n")
        f.write("| " + " | ".join(["---"] * len(fields)) + " |\n")
        for row in rows:
            values = []
            for key in fields:
                value = row.get(key)
                if isinstance(value, float):
                    values.append(f"{value:.6f}")
                elif value is None:
                    values.append("")
                elif isinstance(value, (dict, list)):
                    values.append(json.dumps(value, ensure_ascii=False))
                else:
                    values.append(str(value))
            f.write("| " + " | ".join(values) + " |\n")
    print(f"[RuleSelector] Saved CSV: {csv_path}")
    print(f"[RuleSelector] Saved JSON: {json_path}")
    print(f"[RuleSelector] Saved Markdown: {md_path}")


def _summarize_mmlu_selector_certifications(rows: list[dict]) -> dict:
    """Summarize D1-D3 certification of the rule already selected by D_rule."""
    def _summary_for(selected_rows):
        total = len(selected_rows)
        certified = sum(bool(row.get("strict_cert_ok")) for row in selected_rows)
        return {
            "event_count": int(total),
            "selected_policy_certified_count": int(certified),
            "selected_policy_not_certified_count": int(total - certified),
            "selected_policy_certified_rate": (float(certified) / total) if total else None,
        }

    summary = _summary_for(rows)
    summary["selection_method"] = RULE_SELECTOR_METHOD
    summary["protocol"] = "dalloc_frozen_policy_selected_on_d_rule_certified_on_d1_d3"
    summary["by_mode"] = {
        mode: _summary_for([row for row in rows if str(row.get("mode")) == mode])
        for mode in sorted({str(row.get("mode")) for row in rows})
    }
    # Separate group-level hindsight hit rate from certification rate.  The
    # effect table has one row per candidate rule; counting those rows would
    # inflate hits by the number of candidates.  Groups with no selected rule
    # or no feasible ex-post oracle are not comparable.
    groups = {}
    for row in rows:
        groups.setdefault((float(row.get("alpha", 0.0)), str(row.get("mode", ""))), []).append(row)
    hit_records = []
    for (alpha, mode), group in groups.items():
        selected = next((row for row in group if row.get("selected") is True), None)
        hit = selected.get("selector_matches_ex_post_best") if selected else None
        hit_records.append((mode, hit))
    comparable = [hit for _, hit in hit_records if isinstance(hit, bool)]
    summary.update({
        "hit_definition": "group-level selected_rule == ex_post_best_rule; no-feasible-oracle groups excluded",
        "selector_hit_count": int(sum(hit is True for hit in comparable)),
        "selector_comparison_count": int(len(comparable)),
        "selector_no_feasible_count": int(len(hit_records) - len(comparable)),
        "selector_hit_rate": (
            float(sum(hit is True for hit in comparable) / len(comparable))
            if comparable else None
        ),
    })
    for mode in summary["by_mode"]:
        mode_hits = [hit for m, hit in hit_records if m == mode and isinstance(hit, bool)]
        mode_total = sum(1 for m, hit in hit_records if m == mode)
        summary["by_mode"][mode].update({
            "selector_hit_count": int(sum(hit is True for hit in mode_hits)),
            "selector_comparison_count": int(len(mode_hits)),
            "selector_no_feasible_count": int(mode_total - len(mode_hits)),
            "selector_hit_rate": (
                float(sum(hit is True for hit in mode_hits) / len(mode_hits))
                if mode_hits else None
            ),
        })
    return summary


_write_rule_selector_report(
    rule_selector_audit_rows,
    "rule_selection_audit",
    title="D_rule Alpha-Allocation Rule Selection Audit",
)
_write_rule_selector_report(
    rule_selector_effect_rows,
    "rule_selector_effect",
    title="D_rule-Selected Frozen Policy D1-D3 Certification",
)
if rule_selector_effect_rows:
    with open(os.path.join(OUTPUT_ROOT, "rule_selector_hit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(_summarize_mmlu_selector_certifications(rule_selector_effect_rows), f, ensure_ascii=False, indent=2)


def _write_yesterday_style_mmlu_ablation(rows: list[dict]):
    """Write the selected-policy certification table for each fixed alpha."""
    if not rows:
        return
    mode_labels = {"crc_only": "CompCRC", "route_crc": "Route-Gated CompCRC"}
    rule_labels = {
        "uniform": "Uniform CompCRC",
        "cost_only": "Cost-only CompCRC",
        "flow_only": "Flow-only CompCRC",
        "error_only": "Error-only CompCRC",
        "cost_flow": "Cost+Flow CompCRC",
        "cost_error": "Cost+Error CompCRC",
        "flow_error": "Flow+Error CompCRC",
        "cost_flow_error": "Full CompCRC",
    }
    budget_rules = {
        "uniform": "alpha_k = alpha / 3",
        "cost_only": "w_k = u_k",
        "flow_only": "w_k = p_k^(-1/2)",
        "error_only": "w_k = 1 + e_k",
        "cost_flow": "w_k = u_k * p_k^(-1/2)",
        "cost_error": "w_k = u_k * (1 + e_k)",
        "flow_error": "w_k = p_k^(-1/2) * (1 + e_k)",
        "cost_flow_error": "w_k = u_k * p_k^(-1/2) * (1 + e_k)",
    }
    columns = [
        "Alpha", "Mode", "Variant", "Budget rule", "Feas.?", "Max usage", "Bottleneck",
        "Obs. risk", "Cost ratio", "CEI", "accuracy", "avg_cost", "selected",
    ]
    display_rows = []
    for row in rows:
        rule = str(row["rule"])
        display_rows.append({
            "Alpha": float(row.get("alpha", 0.0)),
            "Mode": mode_labels.get(str(row["mode"]), str(row["mode"])),
            "Variant": rule_labels.get(rule, rule),
            "Budget rule": budget_rules.get(rule, rule),
            "Feas.?": bool(row.get("strict_cert_ok")),
            "Max usage": float(row.get("max_usage", 0.0)),
            "Bottleneck": row.get("bottleneck"),
            "Obs. risk": float(row.get("obs_risk", 0.0)),
            "Cost ratio": float(row.get("cost_ratio", 0.0)),
            "CEI": float(row.get("cei", 0.0)),
            "accuracy": float(row.get("accuracy", 0.0)),
            "avg_cost": float(row.get("avg_cost", 0.0)),
            "selected": bool(row.get("selected")),
        })
    base = os.path.join(OUTPUT_ROOT, "mmlu_allalpha_ablation_metrics")
    with open(f"{base}.json", "w", encoding="utf-8") as f:
        json.dump(display_rows, f, ensure_ascii=False, indent=2)
    with open(f"{base}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(display_rows)
    with open(f"{base}.md", "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(columns) + " |\n")
        f.write("| " + " | ".join(["---"] * len(columns)) + " |\n")
        for row in display_rows:
            values = []
            for column in columns:
                value = row[column]
                values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
            f.write("| " + " | ".join(values) + " |\n")
    print(f"[RuleSelector] Saved yesterday-style ablation: {base}.md")


_write_yesterday_style_mmlu_ablation(rule_selector_effect_rows)

print(f"\nAll runs complete. Summaries written under: {RESULTS_DIR}")
