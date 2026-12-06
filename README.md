# CompCRC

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
