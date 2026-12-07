# SwaT 后续训练与复评

仓库内的 `run.sh` 使用已发布的转换器、实验脚本和参考输出。克隆后执行以下命令核对本地权重。

```bash
git lfs pull
./run.sh list
./run.sh check --sha256
```

## 运行环境与复评

将 `SWAT_REPLAY_ASSETS` 指向 SwaT 迁移包的 `support/`，也可以将所需外部资产按相同相对路径放入仓库的 `reproduction/local-assets/`。启动器从仓库挂载源码、转换器和归档结果。外部环境和测试输入按下列路径提供。

| 外部资产（相对资产根目录） | 用途 |
| --- | --- |
| `workspace/SwaTReproduction/env3.10`、`workspace/SwaTReproduction/models/qwen` | Python 环境和 Qwen3 冻结基座 |
| `runtime/c2c` | HumanEval 隔离执行器的 Python 环境 |
| `workspace/Subproblem4UnifiedReproduction/{data,datasets}` | 统一测试集和原始任务数据 |
| `workspace/SwaT-MathQA-Code/data` | AIME 与 MATH 数据 |
| `workspace/SwaTReproduction/datasets`、`workspace/huggingface-cache/datasets`、`workspace/SwaT-Code/data` 和各原始方向的 `traces/` | 训练配方用到的样本 |
| `workspace/SwaT-MathQA-Code/outputs/m3_strong_code_teacher_v9/teacher` 与 `m3_mutation_distill_v7/validation_sender`（同一 outputs 下） | V9 训练教师轨迹和留出集缓存 |

在支持用户命名空间和 bubblewrap 的 Linux x86-64 机器上运行。CPU 冒烟检查使用真实 M3 权重及独立评分器，GPU 生成需要 NVIDIA BF16 设备。输出目录应为空。

```bash
export SWAT_REPLAY_ASSETS=/path/to/SwaT/support
./run.sh smoke
./run.sh eval v9 --task 79 --gpu 0 --out runs/v9-79
./run.sh train balanced --model M3 --prepare-only --out runs/balanced-recipe
./run.sh train v9 --prepare-only --out runs/v9-recipe
```

`eval` 可选原始、AM、Code、MathQA-Code、计划、提示对齐、机制诊断、数学难度或 V1–V9。AM 可用 `--variant medium512`、`extreme512` 或 `medium10000`。原始统一协议可用 `--condition gsm8k:P4` 限定；`--all` 可重跑所选实验的完整测试。V10 保存准备脚本和父权重。

原始训练、评测、评分及选点脚本保留运行时使用的布局和校验逻辑。带预约及队列管理的历史脚本依赖原机器的资源调度服务。独立启动器在只读挂载中运行，并将新输出写入指定目录。[MathQA-Code 脚本](../../variants/SwaT-MathQA-Code/scripts/) · [训练配置](../../variants/SwaT-MathQA-Code/configs/) · [选点和配方](../../variants/SwaT-MathQA-Code/recipes/) · [实验与权重](../../weights/experiments.json)。
