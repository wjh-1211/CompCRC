# CompCRC

## 本地 Route-only 测试

在项目根目录的终端执行一条命令，不需要启动额外服务或设置 PYTHONPATH：

```bash
python scripts/run_route_only.py
```

默认使用注册的 Llama-3.2-3B-Instruct、GLM-4-9B-0414、Qwen3-14B，对 MMLU 的 **12 条 D_route + 6 条 Test** 做真实模型连通测试。三个模型统一要求只输出一个大写选项字母 A/B/C/D，不解释、不带选项文本或Markdown。当前提示词为 `mmlu-choice-prompt-v2`，解析器为 `choice-parser-v2`；明确的加粗答案可解析，多选冲突仍拒绝，达到120token上限的截断置信度仍为0。每次先固定样本、检查共享缓存，仅为缺失输出加载对应模型并生成，整层命中则跳过权重加载；随后冻结 Route-only 阈值并评估。三层输出通过预计算或缓存准备，策略调用成本只按路由到达层计费。

共享缓存固定放在 `cache/compcrc/`，供三个数据集的 Route-only、CompCRC、Route-gated CRC 共用：

```text
cache/compcrc/
├── mmlu/
│   ├── samples/    # 被抽中的题目、选项、标签和来源
│   └── outputs/    # 按模型/生成协议保存逐题原文、token概率和完成状态
├── gsm8k/
│   ├── samples/
│   └── outputs/
└── hellaswag/
    ├── samples/
    └── outputs/
```

缓存身份包含数据集/题目、模型文件身份、prompt/template、生成参数/seed、解析与confidence版本及概率来源；不包含方法名、alpha、阈值或split，同协议输出可跨方法复用。每条生成完成立即原子保存，中断后只补缺失；修改模型、prompt或生成协议会重新生成对应输出。本次提示词/解析版本升级使三层旧缓存全部失效，旧日志也不能重新导入；用原命令启动即可按新协议重新推理，不需手工删缓存。先固定数据划分，再查缓存，缓存命中不影响抽样。当前测试入口过去留下的JSONL会核验完整元数据后导入，不导入legacy缓存或证据不足的记录。

终端显示命中/待生成数。报告的 `precompute_calls` 是本次新生成次数，`precompute_outputs` 是准备好的总输出数，`cache_hits` 是复用数；`policy_calls` 和策略成本仍按模拟路由到达层统计。缓存目录由Git忽略，属于需要保留的推理资产；`tests/`保存验证报告，`results/`仍只保存主实验结果。当前已接通MMLU Route-only；GSM8K/HellaSwag适配器及CompCRC/Route-gated CRC入口尚待开发，届时必须复用 `runtime/output_cache.py`，不各自建立缓存。

设置集中在 [config/compcrc/route_only_local.json](config/compcrc/route_only_local.json)：`route_samples`、`test_samples` 控制测试数量；需要测试完整规模时改为 1500、300，启动命令不变。每次加载模型前自动查询所有可见 GPU，按 safetensors 权重体积选择安全预算足够的最少卡数，优先使用可用显存最多的一张卡，单卡不足时自动组合多卡。`gpu_memory_gib` 默认 18，是每卡使用上限；`gpu_reserve_gib` 默认 2，是每卡为生成及运行时保留的显存；实际每卡预算取“上限”和“当前空闲量减余量”的较小值。全部卡的预算仍不足时，使用显式配置的 `cpu_memory_gib=128` 进行 CPU 卸载，因此推理可能较慢。无需填写 GPU 编号，`CUDA_VISIBLE_DEVICES` 可限制参与分配的卡，报告中的编号是进程可见的逻辑编号。终端和每层报告的 `gpu_allocation` / `device_map` 记录显存快照、所选卡和实际映射。权重体积是容量估计，2 GiB 余量不是任意长度输入的显存保证；其他进程在检查后抢占显存仍可能 OOM，当前不会在生成中途静默迁移。程序不停止其他任务、不替换模型。

终端显示各模型进度和最终指标。每次运行的 `report.json`、`generations.jsonl` 在 `tests/route_only_local/<run_id>/`：前者 `status=COMPLETED` 表示流程完成，并列出各层到达/接受数、解析失败、截断、准确率和成本；后者保留原文、token 概率及完成原因。若失败或 Ctrl+C，报告记为 FAILED/INTERRUPTED，可据此定位，修复后重新执行同一命令。COMPLETED 仅表示执行完成；若置信度全零，应检查解析/截断，不能据此认定路由有效。

该入口使用显式测试 seed=101 和 tokenizer chat template（关闭支持该选项模型的 thinking），不冻结论文正式种子或生成协议；即使数量设为 1500/300，仍属于手动测试。正式主实验配置 `mmlu.json` 不变，`results/` 继续只留主实验结果。已完成受控单测和本地 tokenizer/template 检查，**真实模型实验由用户自行启动；已有部分真实输出已校验导入缓存，完整实验尚待验证**。当前环境已安装 torch、transformers、accelerate；三模型路径统一来自 model_registry。

## 开发时从这里读取

1. [AGENTS.md](AGENTS.md)：开发规范，每次开发前读取。
2. [TASKS.md](TASKS.md)：当前任务、模块顺序与详细计划入口。
3. [TASKS_ARCHIVE.md](TASKS_ARCHIVE.md)：已完成交付及验证边界。
4. [DEVELOPMENT_PROGRESS.md](DEVELOPMENT_PROGRESS.md)：自测与用户验收两列进度。
5. 当前模块的 [tasks/](tasks/00_计划总则.md) 计划及相关设计文档；一次只推进当前模块。

## 文件分类

| 位置 | 用途 |
| --- | --- |
| 根目录上述文件 | 开发入口、规范、计划、归档、进度 |
| [docs/design/](docs/design/README.md) | 算法主文档、实验设计、主流程图 |
| [docs/development/](docs/development/CRC开发指导.md) | CRC开发指导 |
| [docs/crc.md](docs/crc.md) | 当前CRC公共接口说明 |
| [tasks/](tasks/00_计划总则.md) | 各模块详细开发计划 |
| src/compcrc/ | 公共导出与共享配置；具体模块按以下职责分目录 |
| src/compcrc/core/ | CRC 统计、路由、阶段统计、阈值搜索与认证 |
| src/compcrc/execution/ | 级联轨迹、成本、末端回退与离线模拟 |
| src/compcrc/baselines/ | Route-only 等独立基线 |
| src/compcrc/datasets/ | 样本协议、数据适配与划分 manifest |
| src/compcrc/scoring/ | 答案解析与置信度计算 |
| src/compcrc/runtime/ | 本地模型加载、生成及运行编排 |
| src/service/ | 保留复用的模型服务 |
| config/compcrc/ | 新框架模型注册与后续实验配置 |
| config/serviceinfo.json、serviceidmap.json | 当前保留的共享服务配置 |
| [legacy/](legacy/README.md) | 收纳的旧代码及旧提示词，按Task选取思路或迁移必要实现 |
| data/、cache/ | 原始数据和缓存，不随代码分类移动 |
| scripts/ | 本地 Route-only 手动测试、来源盘点与模块自测等辅助脚本，非正式主实验入口 |
| tests/ | 本地回归测试与小型自测报告，Git忽略；大临时文件测后清理 |
| results/ | 主实验结果，禁止混入模块自测产物 |

旧代码收纳不等于CMP-33最终退役，也不构成已通过验收的新实现。当前CMP-A与CMP-B已开发并自测，按进度看板逐模块用户验收。三个同名数据集新入口尚未实现。

Python 自动生成的 `__pycache__/` 和 `.pyc` 是字节码缓存，用于减少再次导入时的编译开销，不属于源码或实验结果，已由 Git 忽略。可以删除，后续运行会重新生成；设置 `PYTHONDONTWRITEBYTECODE=1` 可禁止写入。
