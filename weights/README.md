# SwaT 转换器权重

[实验对应表](experiments.json) 将每个模型组、计划或改进版本映射到可加载的 LFS 文件；[权重清单](manifest.json) 给出来源、字节数、SHA-256、dtype 和加载 API。

- 原始三组 renderer 含阶段一初始化和阶段二评测权重。AM 另含 M1、M2、M3 的 Query Transfer。
- SwaT-Code、SwaT-MathQA-Code 各有三组正式权重。计划交接、提示对齐和 AIME 续训各自保留选用的模型。
- HumanEval V1–V9 各有选定 renderer。V7 与 V2 参数相同，文件保留各自的运行元数据。V10 指向 V2 父权重。
- V3、V4、V8 的拟合参数和 V4、V6、V7 的末步训练参数单独列在 `components`，可用 `torch.load(..., weights_only=True, map_location="cpu")` 读取。末步参数供检查和研究，评测使用 `models.selected`。

导出时保留原精度及推理元数据；已有独立推理文件按原字节保存。含优化器的训练包仅剥离训练状态。克隆后使用 `git lfs pull` 下载实体，再运行 `python tools/verify_included_weights.py` 核对 SHA-256。
