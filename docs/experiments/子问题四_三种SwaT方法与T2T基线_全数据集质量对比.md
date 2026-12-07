# 三种 SwaT 转换器与 T2T 基线的任务质量

每格按 **M1 / M2 / M3** 排列，单位为 **%**。三个方向依次为 Qwen3 的 **0.6B → 1.7B**、**0.6B → 4B**、**4B → 0.6B**。三个 SwaT 方法均使用完整 KV Cache。

| 方法 | GSM8K/P4 · EM | HotpotQA/P3 · EM | HotpotQA/P3 · F1 | HumanEval/P4 · pass@1 |
|---|---:|---:|---:|---:|
| SwaT | 30.93 / 68.61 / 37.45 | 36.85 / 46.21 / 40.25 | 50.11 / 60.92 / 54.41 | 0.00 / 0.00 / 0.61 |
| SwaT-Code | 17.36 / 9.93 / 9.40 | 35.84 / 41.82 / 36.04 | 49.29 / 55.76 / 50.17 | 33.54 / 45.12 / 15.85 |
| SwaT-MathQA-Code | 56.86 / 78.47 / 37.98 | 40.15 / 46.11 / 41.40 | 54.38 / 61.17 / 55.35 | 21.95 / 30.49 / 23.17 |
| T2T（基线） | 31.16 / 71.11 / 26.31 | 35.64 / 36.41 / 40.22 | 48.16 / 49.92 / 57.20 | 40.85 / 48.78 / 47.56 |

GSM8K 统计 1,319 题的最终答案准确率，HumanEval 统计 164 题的单次生成测试通过率。HotpotQA 同时报告答案完全匹配率（EM）和词级 F1。三个 SwaT 方法使用相同的 5,918 道 bridge 题，T2T 使用 7,345 题，跨方法比较 HotpotQA 时需考虑样本范围差异。

三个 SwaT 方法的数值按逐题预测复算，并与各条件汇总核对。T2T 取更新版报告表 1 的去格式后评分。[SwaT 评测](../../results/01-原始SwaT/swat_full_cache_no_am_v1) · [SwaT-Code 评测](../../results/03-SwaT-Code/full_shared_tasks_code_adaptation_v1) · [SwaT-MathQA-Code 评测](../../results/04-SwaT-MathQA-Code/full_hotp3_gsm8k_humaneval_p4_v1) · T2T 基线表 1（原实验路径 `./t2t基线测试结果(更新).pdf`）
