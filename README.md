# CompCRC

CompCRC 的公开实验入口。命令均在项目根目录执行。

## 安装与准备

```bash
python -m pip install -e .
```

仓库提供三个入口和对应配置：

| 数据集 | 入口 | 默认配置 |
| --- | --- | --- |
| MMLU | `mmlu.py` | `config/compcrc/mmlu_research.json` |
| GSM8K | `gsm8k.py` | `config/compcrc/gsm8k.json` |
| HellaSwag | `hellaswag.py` | `config/compcrc/hellaswag.json` |

数据文件和模型权重需要自行准备，并按配置文件和 `config/compcrc/model_registry.json` 设置路径。运行资源设置见 `config/compcrc/local_runtime.json`。

检查入口：

```bash
python mmlu.py --help
python gsm8k.py --help
python hellaswag.py --help
```

## 运行实验

每个数据集先运行 `standard`，再运行 `rq1`、`rq2`、`rq3`、`rq4`。RQ1 会自动寻找配置和数据划分一致的 standard 结果；配置改变后需要重新运行 standard。RQ2–RQ4 使用配置中的固定工作点，不需要额外传入 `--alpha`。

### MMLU

```bash
python mmlu.py --experiment standard
python mmlu.py --experiment rq1
python mmlu.py --experiment rq2
python mmlu.py --experiment rq3
python mmlu.py --experiment rq4
```

```bash
python mmlu.py && python mmlu.py --experiment rq1 && python mmlu.py --experiment rq2 && python mmlu.py --experiment rq3 && python mmlu.py --experiment rq4
```

### GSM8K

```bash
python gsm8k.py --experiment standard
python gsm8k.py --experiment rq1
python gsm8k.py --experiment rq2
python gsm8k.py --experiment rq3
python gsm8k.py --experiment rq4
```

```bash
python gsm8k.py && python gsm8k.py --experiment rq1 && python gsm8k.py --experiment rq2 && python gsm8k.py --experiment rq3 && python gsm8k.py --experiment rq4
```

### HellaSwag

```bash
python hellaswag.py --experiment standard
python hellaswag.py --experiment rq1
python hellaswag.py --experiment rq2
python hellaswag.py --experiment rq3
python hellaswag.py --experiment rq4
```

```bash
python hellaswag.py && python hellaswag.py --experiment rq1 && python hellaswag.py --experiment rq2 && python hellaswag.py --experiment rq3 && python hellaswag.py --experiment rq4
```
