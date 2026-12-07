# CompCRC

## GSM8K：标准实验与 RQ1–RQ4 启动

在仓库根目录运行。先使用当前默认配置 `config/compcrc/gsm8k.json` 生成标准实验参考：

```bash
python gsm8k.py
```

然后按需运行 RQ1–RQ4，每行均可单独复制：

```bash
python gsm8k.py --experiment rq1
python gsm8k.py --experiment rq2
python gsm8k.py --experiment rq3
python gsm8k.py --experiment rq4
```

若要从标准实验开始依次运行全部实验，复制这一行；任何一步失败都会停止后续步骤：

```bash
python gsm8k.py && python gsm8k.py --experiment rq1 && python gsm8k.py --experiment rq2 && python gsm8k.py --experiment rq3 && python gsm8k.py --experiment rq4
```

RQ1 比较各方法整体表现；RQ2 展示阶段风险；RQ3 对比主方法选中规则与 Uniform；RQ4 扫描预算网格。RQ1 自动匹配当前配置、manifest 和选择协议一致的标准结果，无需手填参考路径；配置或协议变化后，先重新运行 `python gsm8k.py`。RQ2–RQ4 使用配置中的固定网格，无需额外指定 `--alpha`。

所有命令复用共享推理缓存，缺失预测时加载模型补齐；数据和模型须已按配置准备。终端会打印指标与具体产物目录，结果保存到 `results/compcrc/gsm8k/<standard或rq1–rq4>/<run_id>/`。

GSM8K 的 Route-only 在 D_route 上选择 L1 阈值：以配置中的分位数策略作参考，保留 L2/L3 阈值，允许完整级联准确率最多下降1.5个百分点，再选成本最低者；同成本优先准确率高、阈值小。枚举实际置信度取值，接受率由数据决定。选择只使用 D_route 的预测和正确性，不使用 Test 或 CompCRC 的测试排名。配置位于 `config/compcrc/gsm8k.json`，当前方法为 `l1_accuracy_retention_min_cost_v1`。

`python gsm8k.py` 会按当前代码重新构建、选择和认证标准实验策略。两种 CRC 方法始终使用原分位数路由作为内部参考；调整后的 Route-only 仅用于基线评估及成本归一化，不传入候选构建、D_rule 筛选或 Route-Gated 门控。此前的 `route_only_comparison` 是冻结历史 CRC 策略的单独对比，不作为 RQ1 的标准参考。

## MMLU 与 HellaSwag：RQ1–RQ4 实验启动

在仓库根目录运行以下命令。每条命令只指定数据集入口和实验名，不需要手动填写配置、manifest、outputs、alpha 或运行编号。程序使用当前默认实验配置、固定数据划分和共享推理缓存；缓存中缺少预测时会正常加载注册模型并补齐。

MMLU 默认使用 `config/compcrc/mmlu_research.json`；HellaSwag 使用 `config/compcrc/hellaswag.json`。两份配置均固定 generation/split seed、prompt/template、数据来源、模型注册、风险预算和 RQ4 网格。模型目录及数据文件须已按配置准备。

将下面整个代码块一次复制到仓库根目录的终端，即可串行启动两个数据集的全部实验：先生成标准参考，再依次运行各自的 RQ1–RQ4。命令用 `&&` 连接，任何一步报错或中断都会停止后续步骤。

```bash
python mmlu.py && python mmlu.py --experiment rq1 && python mmlu.py --experiment rq2 && python mmlu.py --experiment rq3 && python mmlu.py --experiment rq4


python hellaswag.py && python hellaswag.py --experiment rq1 && python hellaswag.py --experiment rq2 && python hellaswag.py --experiment rq3 && python hellaswag.py --experiment rq4
```

RQ1 比较 α=0.45 时各方法的整体表现；RQ2 展示固定工作点的逐层风险；RQ3 比较主方法选中规则与固定 Uniform；RQ4 扫描配置中的预算网格。单独重跑某个实验时，可以复制上面对应的一行，去掉末尾的 `&&` 后执行。

RQ1 会自动绑定最近一次**配置、manifest 和当前选择协议均匹配**的标准运行；找不到匹配结果时会明确提示先运行对应数据集的标准命令，不会拿旧配置结果顶替。修改配置或选择协议后，按“标准实验 → RQ1 → RQ2–RQ4”的顺序重新运行。RQ2–RQ4 使用配置中预先固定的工作点，不应另加 `--alpha`。

每次运行会打印指标摘要和产物目录，完整报告写入 `results/compcrc/<数据集>/<实验>/<run_id>/`。RQ4 使用13个预算点。认证未通过的点会如实标为 NC/拒答，不会伪装成部署成功；命令能生成与当前配置、数据和模型输出对应的实验结果，但不保证每个风险点都通过认证。
