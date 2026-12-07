# SwaT 逐题评测结果

统一评测包含 76 个实验条件、247,214 条预测。同一题在不同模型、协议或复测中各有一条记录。每个条件的样本数、质量均值、token 合计、推理耗时合计（毫秒）和通信量合计（字节）见 [totals.csv](totals.csv)。

按 `directory` 打开对应的条件目录。[M3 HumanEval 逐题明细](04-SwaT-MathQA-Code/full_hotp3_gsm8k_humaneval_p4_v1/m3_qwen3_4b_to_qwen3_0.6b/humaneval/P4/per_question.csv) 可以直接用表格软件查看。原始预测、参考答案、评分与分阶段计量保存在同目录的 `predictions.jsonl.gz`，解压后与原运行文件逐字节一致。原评测器的配置和统计保存在 `summary.json`。

例如，从仓库根目录读取 HumanEval/79 的原始记录：

```bash
gzip -dc "results/04-SwaT-MathQA-Code/full_hotp3_gsm8k_humaneval_p4_v1/m3_qwen3_4b_to_qwen3_0.6b/humaneval/P4/predictions.jsonl.gz" | jq 'select(.record_id | endswith("HumanEval/79"))'
```

## 计量口径

逐题 CSV 中的 `exact_match`、`f1`、`pass_at_1` 采用 0–1 分制，空格表示该题不使用这项指标。`total_tokens` 为发送端输入、接收端实际输入和接收端生成三个计数之和。跨模型计数保留各自分词器的口径。

- 三列 token 分别取自 `sender_transferred_prefix_tokens`、`receiver_suffix_prompt_tokens`、`receiver_output_tokens`。接收端通过 KV 接手的前缀长度另存于 `receiver_rendered_prefix_tokens`。
- 逐题 `inference_wall_ms` 取自 `timing_ms.end_to_end_inference_wall_ms`。通信量取自 `communication_bytes.logical_transmission_bytes`，包含该条件传送的 KV、相应 AM 附加数据及元数据。
- 01–04 目录覆盖原始 SwaT、AM 两档及 10,000 query 复测、SwaT-Code 和 SwaT-MathQA-Code。SwaT-Code 的早期 M1 HumanEval 单独列出。读取 AM 的 `directory` 可区分同一协议的两档预算。

原始统一评测和诊断结果均来自本地迁移包 `SwaT/<实验目录>/results/`。

汇总的耗时是各题本地推理计时之和。多卡并行的作业起止时间、质量评分耗时和假设带宽下的网络传输耗时不计入此列。通信量使用评测器的逻辑载荷字节数。每个条件独立求和。

## 后续诊断实验

05–08 目录保存计划交接与提示对齐、局部 KV 与约束替换、AIME/MATH 难度测试、HumanEval 转换器改进。逐题 JSON 沿用原编号，包含输出 token ID、判分或各干预分支。每组的 `per_question.csv` 可直接定位题号和分支。[查看第 79 题全部 KV 干预输出](06-机制定位/局部替换KV/m3_humaneval_mixed_kv_v1/humaneval/79.json)。

[诊断计量汇总](diagnostic_totals.csv) 的每行对应一个目录中的一个条件，`n` 为该分支的实际记录数。只对有记录的项目求和。输出 token 取自原计数或答案 ID 序列长度。`receiver_cache_bytes` 单列为接收端 KV 字节，`sender_decode_seconds` 单列为计划生成耗时。原实验没有测量的完整推理耗时或逻辑通信量留空。AIME 的 reference 与 MATH 的各 shard 均保留其原有分组；[MATH L4/L5 全集总量](07-数学难度/MATH/m3_math_l45_v1/dataset_totals.csv) 按方法合并两个分片的 400 个唯一题号。

V7 复用经参数一致性核验的 V2 逐题记录。V9 的选定模型通过 70/164 题。V10 保存数据与教师核验，尚无独立评测。[V9 原始汇总](08-HumanEval转换器改进/V09-4B教师程序蒸馏/m3_strong_code_teacher_v9/summary.json)。

从仓库根目录运行 `python tools/verify_results.py`，可核对统一评测的每条预测、逐题 CSV、质量均值与条件总量。

[三种完整 KV 方法的跨任务质量对比](../docs/experiments/子问题四_三种SwaT方法与T2T基线_全数据集质量对比.md) · [HumanEval 各轮实验报告](../docs/experiments/子问题四_SwaT-MathQA-Code与T2T的HumanEval差距定位实验设计.md)。
