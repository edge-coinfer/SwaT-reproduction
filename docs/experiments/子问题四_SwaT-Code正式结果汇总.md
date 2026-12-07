# 子问题四：SwaT-Code 正式结果汇总

> 更新日期：2026-11-21（UTC+8）
> 数据来源：`/mnt/hd2/lewis/SwaT-Code/evaluations/full_shared_tasks_code_adaptation_v1` 下 24 个正式评测条件的 `summary.json` 与 `predictions.jsonl`。
> 本文只整理从原版 SwaT Phase 2 最终权重继续进行代码域适配得到的 SwaT-Code，不混入原版 SwaT、SwaT+AM、Dense、LCF、LCF-X 或 T2T 结果。评测时 AM 关闭，发送完整 Receiver-format KV Cache。

## 1. 结果范围与完整性

### 1.1 模型组

| 模型组 | Sender | Receiver |
|---|---|---|
| M1 | Qwen3-0.6B | Qwen3-1.7B |
| M2 | Qwen3-0.6B | Qwen3-4B |
| M3 | Qwen3-4B | Qwen3-0.6B |

### 1.2 完成情况

| 方法 | 每个模型组的条件 | 每个模型组样本数 | 三组总样本数 | 状态 |
|---|---:|---:|---:|---|
| SwaT-Code（AM 关闭） | 8 个：GSM8K P1/P4、HotpotQA P1/P2/P3/P4、HumanEval P1/P4 | 26,619 | 79,857 | 全部完成 |

完整性核对结果如下：

- 24 个条件均存在 `summary.json` 和 `predictions.jsonl`，每项的 `completed_rows` 均等于 `expected_rows`，逐样本文件行数也一致。
- 共核对 79,857 条正式预测；所有条件的终止计数之和与完成条数一致，没有错误终止。
- GSM8K 每个模型组为 `2 × 1,319` 条；HumanEval 为 `2 × 164` 条。
- HotpotQA P1/P3/P4 各 5,918 条；P2 各 5,899 条，另有 19 条不满足互补证据协议的样本按预定规则排除。
- 三组代码适配训练均保存了 step-4000 最终 checkpoint；全量评测在 2026-11-15 01:18（UTC+8）记录 `completed pairs=M1,M2,M3 conditions_per_pair=8`。
- `status/M2.json` 和 `status/M3.json` 中的 `training_complete_pending_full_evaluation` 是正式评测启动前遗留的旧状态；后续全局完成标记和 24 份完整结果证明评测已完成。

### 1.3 协议

| 协议 | Sender 初始输入 | SwaT 转换后 Receiver 继续处理的内容 | 测试范围 |
|---|---|---|---|
| P1：共享完整输入 | 完整问题与上下文 | SwaT Cache 接管相同完整输入，只追加 generation prompt，避免 Receiver 重复 Prefill | 三个数据集 |
| P2：互补证据 | 问题、一个支持段落和四个干扰段落 | 在转换 Cache 后 Prefill Receiver 侧的问题、另一支持段落和四个干扰段落 | HotpotQA |
| P3：完整证据在上游 | 完整问题与全部证据 | 在转换 Cache 后再次 Prefill Receiver 本地问题 | HotpotQA |
| P4：完整任务只在上游 | 完整任务 | 转换 Cache 后只追加不含题目信息的 generation prompt | 三个数据集 |

SwaT-Code 沿用原版 SwaT 的 Cache takeover 语义。P1 与 P4 对 GSM8K、HumanEval 实际提供相同的信息内容，HotpotQA P1/P4 也走相同的完整转换前缀，因此质量逐样本一致；P2/P3 才包含额外 Receiver 本地 suffix Prefill。

## 2. 代码适配配置与转换器规模

### 2.1 训练方式

- SwaT-Code 不是重新从头训练 Renderer，而是分别从 M1/M2/M3 原版 SwaT Phase 2 的 step-24000 最终权重继续训练。
- 每组执行 4,000 个代码域 CE 更新，学习率保持 `3e-6`，constant scheduler、warmup 50 steps，batch size 1。
- 训练数据为 MBPP `full/train` 的 373 条样本，以及使用 seed 44 确定性选出的 7,500 条 CodeAlpaca-20k Python 样本，共 7,873 条候选训练记录。
- 代码适配阶段只使用代码 CE batch，`dense_batch_fraction=0`；没有混入原始数学、问答或 dense text continuation batch。因此该实验检验的是代码域专项继续训练，而不是保持原始任务分布的多域联合训练。
- HumanEval 没有用于训练。数据构建时排除了与 HumanEval prompt/标准解答完全匹配的样本，以及定义任一 HumanEval entry-point 名称的代码；共排除 297 个疑似重合候选。
- 训练边界为 context 512、trace 1,792 tokens；全量审计得到代码样本最大 context 389、decode 1,749、总长 1,779，因此这些边界没有截断实际训练样本，也没有通过减少 KV 长度来规避显存占用。
- Renderer 架构、Sender/Receiver 冻结策略和 Cache 转换实现均与原版 SwaT 相同；M1/M2/M3 的 block 数分别为 7/9/7。
- 三组均在同一张 NVIDIA GeForce RTX 3090 上串行训练和测试，没有设置 CUDA 硬显存比例上限。

### 2.2 参数量、权重与完成时间

参数量使用十进制量级，`1 M = 10^6` 个参数；文件大小使用十进制 MB/GB。可训练总量只统计 SwaT Renderer，不计冻结的 Sender/Receiver。Receiver embedding 虽然冻结，但按当前实现需要部署在上游，因此单独列出。

| 模型组 | 可训练 Renderer | 上游额外冻结 Receiver embedding | Renderer 运行时 FP32 权重 | 含训练状态的 checkpoint | 代码适配完成时间 |
|---|---:|---:|---:|---:|---|
| M1 | 237.04 M | 311.16 M | 948.14 MB | 2.845 GB | 2026-11-14 11:42 |
| M2 | 287.91 M | 388.96 M | 1.152 GB | 3.455 GB | 2026-11-14 12:19 |
| M3 | 252.76 M | 155.58 M | 1.011 GB | 3.033 GB | 2026-11-14 12:40 |

代码适配没有改变 Renderer 架构和参数量。独立迁移仓库中的推理权重已剔除 Adam、scheduler 等训练状态，但保留全部 Renderer 参数。

## 3. 指标、单位与耗时口径

### 3.1 质量与置信区间

- GSM8K 使用最终答案 Exact Match；HotpotQA 使用 Answer EM 与 token F1；HumanEval 使用独立执行得到的 pass@1。
- 表中方括号为逐样本 95% 置信区间。二值 EM/pass@1 使用 Wilson 区间，HotpotQA F1 使用样本均值的正态近似区间并截断到 `[0, 1]`。
- 原版差值使用绝对百分点（pp），即 `SwaT-Code - 原版 SwaT`，不是相对百分比变化。

### 3.2 通信量

- “平均通信量”采用 `logical_transmission_bytes`，等于完整 BF16 Receiver-format KV Cache 加约 190 bytes 的 JSON 元数据。
- AM 在本轮关闭，`am_auxiliary_bytes=0`；没有选择、池化或压缩 KV 条目。
- 通信量使用十进制单位：`1 MB = 10^6 bytes`、`1 GB = 10^9 bytes`。
- SwaT-Code 只改变 Renderer 权重，不改变 Cache 形状，因此同一模型组、数据集和协议的通信量与原版 SwaT 完全相同。

### 3.3 分项耗时

耗时沿用原版汇总文档的三段 wall-time 口径：

1. **上游** = 提示组装/分词 + Sender prefill；
2. **转换** = Sender Cache flatten/必要搬运 + SwaT Renderer 转换及 Receiver Cache 构造；
3. **下游** = Receiver 本地 suffix/generation prompt prefill + Receiver decode；
4. **合计计算耗时** = 上游 + 转换 + 下游。

质量评分和网络传输时间均不加入计算耗时。小于 1 秒的耗时显示为 ms，达到或超过 1 秒的耗时显示为 s。由于代码适配会改变输出内容和输出 token 数，下游 decode 时间不应被解释为相同工作量下的纯速度变化。

### 3.4 测量环境

- 设备：NVIDIA GeForce RTX 3090；batch size 1。
- Sender/Receiver 权重按 BF16 加载；Renderer 参数以 FP32 加载，在转换前向中使用 BF16 autocast。
- Greedy decoding，`enable_thinking=False`；使用与原版 SwaT 相同的冻结提示词模板。
- GSM8K/HumanEval 最大生成 512 tokens，HotpotQA 最大生成 64 tokens；转换前缀最大长度为 8,192 tokens。
- 上游、转换和下游在同一张 GPU 上顺序执行；未包含真实跨机网络传输。

## 4. SwaT-Code（不加 AM）正式结果

| 组 | 数据集/协议 | 样本 | 质量（均值，95% CI） | 平均通信量 | 平均计算耗时（上游 + 转换 + 下游 = 合计） |
|---|---|---:|---|---:|---:|
| M1 | GSM8K/P1 | 1,319 | EM 17.36% [15.41, 19.50] | 14.830 MB | 27.17 ms + 24.52 ms + 1.51 s = 1.56 s |
| M1 | GSM8K/P4 | 1,319 | EM 17.36% [15.41, 19.50] | 14.830 MB | 26.45 ms + 24.07 ms + 1.49 s = 1.54 s |
| M1 | HotpotQA/P1 | 5,918 | EM 25.21% [24.12, 26.33]; F1 35.73% [34.62, 36.83] | 175.685 MB | 67.73 ms + 38.65 ms + 158.68 ms = 265.06 ms |
| M1 | HotpotQA/P2 | 5,899 | EM 36.06% [34.84, 37.29]; F1 49.36% [48.22, 50.50] | 94.547 MB | 39.66 ms + 26.41 ms + 217.37 ms = 283.44 ms |
| M1 | HotpotQA/P3 | 5,918 | EM 35.84% [34.63, 37.07]; F1 49.29% [48.15, 50.43] | 175.685 MB | 68.43 ms + 38.77 ms + 162.65 ms = 269.85 ms |
| M1 | HotpotQA/P4 | 5,918 | EM 25.21% [24.12, 26.33]; F1 35.73% [34.62, 36.83] | 175.685 MB | 69.43 ms + 39.10 ms + 163.55 ms = 272.07 ms |
| M1 | HumanEval/P1 | 164 | pass@1 33.54% [26.76, 41.07] | 27.092 MB | 42.68 ms + 25.67 ms + 3.39 s = 3.46 s |
| M1 | HumanEval/P4 | 164 | pass@1 33.54% [26.76, 41.07] | 27.092 MB | 42.42 ms + 25.73 ms + 3.34 s = 3.41 s |
| M2 | GSM8K/P1 | 1,319 | EM 9.93% [8.43, 11.66] | 19.067 MB | 26.49 ms + 27.74 ms + 1.71 s = 1.76 s |
| M2 | GSM8K/P4 | 1,319 | EM 9.93% [8.43, 11.66] | 19.067 MB | 25.29 ms + 27.05 ms + 1.69 s = 1.74 s |
| M2 | HotpotQA/P1 | 5,918 | EM 26.65% [25.54, 27.79]; F1 37.78% [36.67, 38.89] | 225.881 MB | 68.51 ms + 45.85 ms + 226.43 ms = 340.79 ms |
| M2 | HotpotQA/P2 | 5,899 | EM 40.07% [38.83, 41.33]; F1 53.57% [52.44, 54.71] | 121.561 MB | 39.66 ms + 30.46 ms + 335.52 ms = 405.64 ms |
| M2 | HotpotQA/P3 | 5,918 | EM 41.82% [40.57, 43.08]; F1 55.76% [54.63, 56.89] | 225.881 MB | 70.78 ms + 47.00 ms + 202.01 ms = 319.79 ms |
| M2 | HotpotQA/P4 | 5,918 | EM 26.65% [25.54, 27.79]; F1 37.78% [36.67, 38.89] | 225.881 MB | 75.06 ms + 49.97 ms + 240.80 ms = 365.83 ms |
| M2 | HumanEval/P1 | 164 | pass@1 45.12% [37.70, 52.76] | 34.833 MB | 39.70 ms + 29.99 ms + 3.29 s = 3.36 s |
| M2 | HumanEval/P4 | 164 | pass@1 45.12% [37.70, 52.76] | 34.833 MB | 42.56 ms + 29.99 ms + 3.13 s = 3.21 s |
| M3 | GSM8K/P1 | 1,319 | EM 9.40% [7.94, 11.10] | 14.830 MB | 37.87 ms + 26.43 ms + 1.09 s = 1.16 s |
| M3 | GSM8K/P4 | 1,319 | EM 9.40% [7.94, 11.10] | 14.830 MB | 37.08 ms + 25.89 ms + 1.07 s = 1.14 s |
| M3 | HotpotQA/P1 | 5,918 | EM 22.10% [21.06, 23.18]; F1 33.88% [32.83, 34.93] | 175.685 MB | 284.53 ms + 46.69 ms + 301.91 ms = 633.13 ms |
| M3 | HotpotQA/P2 | 5,899 | EM 26.72% [25.60, 27.86]; F1 39.53% [38.43, 40.63] | 94.547 MB | 169.27 ms + 33.85 ms + 244.17 ms = 447.30 ms |
| M3 | HotpotQA/P3 | 5,918 | EM 36.04% [34.83, 37.27]; F1 50.17% [49.05, 51.30] | 175.685 MB | 301.14 ms + 49.24 ms + 195.88 ms = 546.26 ms |
| M3 | HotpotQA/P4 | 5,918 | EM 22.10% [21.06, 23.18]; F1 33.88% [32.83, 34.93] | 175.685 MB | 304.68 ms + 49.87 ms + 320.10 ms = 674.64 ms |
| M3 | HumanEval/P1 | 164 | pass@1 15.85% [11.05, 22.22] | 27.092 MB | 65.29 ms + 30.45 ms + 4.22 s = 4.31 s |
| M3 | HumanEval/P4 | 164 | pass@1 15.85% [11.05, 22.22] | 27.092 MB | 63.27 ms + 28.15 ms + 3.97 s = 4.06 s |

## 5. 与原版 SwaT 的同条件质量对比

下表使用相同模型、数据集、样本、协议、提示词、生成参数和 RTX 3090 测量环境。P1/P4 在当前 SwaT 实现中质量相同，因此合并展示。差值为 SwaT-Code 相对原版 SwaT 的绝对百分点变化。

| 组 | 数据集/协议 | 原版 SwaT → SwaT-Code（绝对变化） |
|---|---|---|
| M1 | GSM8K/P1/P4 | EM 30.93% → 17.36%（-13.57 pp） |
| M1 | HotpotQA/P1/P4 | EM 13.23% → 25.21%（+11.98 pp）；F1 19.50% → 35.73%（+16.23 pp） |
| M1 | HotpotQA/P2 | EM 33.84% → 36.06%（+2.22 pp）；F1 46.63% → 49.36%（+2.73 pp） |
| M1 | HotpotQA/P3 | EM 36.85% → 35.84%（-1.01 pp）；F1 50.11% → 49.29%（-0.82 pp） |
| M1 | HumanEval/P1/P4 | pass@1 0.00% → 33.54%（+33.54 pp） |
| M2 | GSM8K/P1/P4 | EM 68.61% → 9.93%（-58.68 pp） |
| M2 | HotpotQA/P1/P4 | EM 25.31% → 26.65%（+1.33 pp）；F1 35.01% → 37.78%（+2.77 pp） |
| M2 | HotpotQA/P2 | EM 43.40% → 40.07%（-3.32 pp）；F1 57.57% → 53.57%（-4.00 pp） |
| M2 | HotpotQA/P3 | EM 46.21% → 41.82%（-4.39 pp）；F1 60.92% → 55.76%（-5.16 pp） |
| M2 | HumanEval/P1/P4 | pass@1 0.00% → 45.12%（+45.12 pp） |
| M3 | GSM8K/P1/P4 | EM 37.45% → 9.40%（-28.05 pp） |
| M3 | HotpotQA/P1/P4 | EM 23.00% → 22.10%（-0.90 pp）；F1 31.77% → 33.88%（+2.11 pp） |
| M3 | HotpotQA/P2 | EM 28.17% → 26.72%（-1.46 pp）；F1 39.90% → 39.53%（-0.37 pp） |
| M3 | HotpotQA/P3 | EM 40.25% → 36.04%（-4.21 pp）；F1 54.41% → 50.17%（-4.24 pp） |
| M3 | HumanEval/P1/P4 | pass@1 0.61% → 15.85%（+15.24 pp） |

## 6. 主要观察

1. **代码训练显著修复了 HumanEval。** M1/M2/M3 的 pass@1 从 0.00%/0.00%/0.61% 提升至 33.54%/45.12%/15.85%。HumanEval 没有直接进入训练，且数据构建排除了可检测的 prompt、答案与 entry-point 重合，因此结果支持“原版低代码质量主要受训练域缺失影响”，也说明 SwaT 的 Cache 转换结构本身并非完全不能支持代码生成。
2. **改善伴随明显的数学能力遗忘。** GSM8K 分别下降 13.57、58.68 和 28.05 pp；M2 从原版最好的 68.61% 降至 9.93%，退化最严重。4,000 步全部使用代码 CE，未混入原始 GSM8K 轨迹或通用文本回放，因此这是代码专项继续训练的域迁移与灾难性遗忘权衡，不能当作无损增强版本。
3. **HotpotQA 的变化比 GSM8K 温和，但并非一致提升。** M1 的 P1/P4 F1 提升 16.23 pp、P2 提升 2.73 pp，P3 基本持平；M2 的 P1/P4 略升而 P2/P3 下降 4–5 pp；M3 多数变化在约 -4.24 至 +2.11 pp。代码域训练没有统一破坏上下文问答，但效果依赖模型方向和协议。
4. **M2 在代码任务上最好，却也发生最大数学退化。** M2 HumanEval 达 45.12%，高于 M1 的 33.54% 和 M3 的 15.85%；同时 GSM8K 下降 58.68 pp。这表明更大的 Receiver 能利用代码域 Renderer，但专项权重更新也更强地改写了原先用于数学轨迹转换的表示。
5. **通信量没有因代码适配改变。** SwaT-Code 仍传输完整 Receiver-format KV，平均通信量为 14.830–225.881 MB；代码适配只更新 Renderer 数值，不改变 KV 层数、形状、精度和协议输入长度。若要降低长上下文网络成本，仍需启用并单独评估 AM。
6. **P1/P4 质量相同仍是协议实现结果。** 这两条路径对当前数据集使用相同的完整转换前缀并由 Cache takeover 避免重复 Prefill，不能将相同质量解释为模型对缺失问题文本的自然鲁棒性。
7. **下游耗时变化主要受生成长度影响。** HumanEval 质量提高后，模型生成了更多可执行的完整代码，M1/M2/M3 下游均值约为 3.1–4.2 s，明显高于原版大量快速失败的结果；这不是 Renderer 转换速度下降。转换阶段仍约为 24.07–49.97 ms。
8. **当前实验回答了“训练域是否是关键因素”，但不是最终多任务方案。** 结果证明加入代码数据能够大幅改善代码生成，同时也显示纯代码继续训练会损害数学能力。若后续追求泛用性，需要采用代码、数学、问答和 dense text 的混合回放，而不是继续增加纯代码步数。

## 7. 结果、权重与配置位置

- 正式评测根目录：`/mnt/hd2/lewis/SwaT-Code/evaluations/full_shared_tasks_code_adaptation_v1`
- 全局评测状态：`/mnt/hd2/lewis/SwaT-Code/status/full_evaluation.status`
- 三组训练输出：`/mnt/hd2/lewis/SwaT-Code/outputs`
- 每组最终训练 checkpoint：`m{1,2,3}_*/stage2_code_adaptation/exit-checkpoint-4000/renderer.pt`
- 代码数据清单与防泄漏记录：`/mnt/hd2/lewis/SwaT-Code/data/data_manifest.json`
- 每组实际训练配方：`/mnt/hd2/lewis/SwaT-Code/configs/M{1,2,3}_recipe.json`
- 长度审计：`/mnt/hd2/lewis/SwaT-Code/manifests/receiver_length_audit.json`
- 独立迁移仓库：`/mnt/hd2/lewis/ReproductionGitRepositories/SwaT-Reproduction`
- 仓库内推理权重：`weights/swat-code/M{1,2,3}/renderer.pt`
- 固定提示词包：`/home/lewis/DenseLatentCommunication/提示词模板.zip`

逐样本生成文本、质量、HumanEval 执行结果、输入/输出 token 数、Cache 字节数、Cache 形状、终止原因、各阶段 CUDA/wall 时间和峰值显存均保存在各条件的 `predictions.jsonl`。均值、P50、P95、范围、置信区间、软件环境和部署参数保存在对应 `summary.json`。本文只对正式完成结果做只读统计，没有启动、停止或修改任何 GPU 训练/测评进程。
