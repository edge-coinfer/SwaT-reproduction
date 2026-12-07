"""Run the frozen native 4B evaluation procedure with the M3 receiver weights."""
import argparse
from pathlib import Path

import evaluate_aime as aime
import evaluate_aime_direct_4b as direct


OUT = aime.EVAL / "direct_0_6b"
LARGE = aime.EVAL / "direct_4b"
LABELS = {
    "direct_0_6b": "Qwen3-0.6B 直接作答",
    "direct_4b": "Qwen3-4B 直接作答",
    "t2t": "T2T（4B → 0.6B）",
    "old_swat": "原 MathQA-Code（4B → 0.6B）",
    "aime_swat": "加入 AIME 后重训的 MathQA-Code（4B → 0.6B）",
}


def metrics(rows):
    return dict(n=len(rows), correct=sum(row["score"]["correct"] for row in rows),
                cutoff=sum(row["finish_reason"] != "eos" for row in rows),
                unparsed=sum(row["score"]["extracted"] is None for row in rows))


def summarize(tasks, small_sig, large_sig):
    rows = {name: [] for name in LABELS}
    shared_sig = aime.digest(aime.EVAL / "verified-inputs.json")
    for i, task in enumerate(tasks):
        for name, folder, signature in (("direct_0_6b", OUT, small_sig), ("direct_4b", LARGE, large_sig)):
            row = aime.read(folder / "tasks" / f"{i}.json")
            direct.validate(row, task, signature)
            assert row["index"] == i and row["year"] == task["year"]
            rows[name].append(row)
        prior = aime.read(aime.EVAL / "aime" / f"{i}.json")
        aime.check_row(prior, task, shared_sig, aime.METHODS)
        for name in aime.METHODS:
            rows[name].append(prior[name])

    counts = {name: metrics(results) for name, results in rows.items()}
    correct = {name: {task["id"] for task, row in zip(tasks, results) if row["score"]["correct"]}
               for name, results in rows.items()}
    small = correct["direct_0_6b"]
    paired = {name: dict(small_only=sorted(small - others), other_only=sorted(others - small),
                         both=sorted(small & others), neither=len(tasks)-len(small | others))
              for name, others in correct.items() if name != "direct_0_6b"}
    years = {year: metrics([r for r in rows["direct_0_6b"] if r["year"] == year]) for year in range(2022, 2026)}
    summary = dict(methods=counts, paired=paired, direct_by_year=years, signature=small_sig)

    lines = ["# Qwen3-0.6B 独立作答 AIME", "",
             "M3 下游 Qwen3-0.6B 直接读取完整原题。与 4B 独立作答逐题使用相同的输入 token、贪心解码和末行整数评分，关闭 thinking，每题最多生成 2,048 token。2022–2025 年每年 30 题。", "",
             "| 方法 | 答对 / 总数 | 准确率 | 达到上限 | 末行无法解析 |", "|---|---:|---:|---:|---:|"]
    for name, s in counts.items():
        lines.append(f"| {LABELS[name]} | {s['correct']}/{s['n']} | {100*s['correct']/s['n']:.2f}% | {s['cutoff']} | {s['unparsed']} |")
    lines.extend(["", "| 0.6B 独答的对照组 | 仅 0.6B 独答正确 | 仅对照正确 | 双方都正确 | 双方都错 |",
                  "|---|---:|---:|---:|---:|"])
    for name, p in paired.items():
        lines.append(f"| {LABELS[name]} | {len(p['small_only'])} | {len(p['other_only'])} | {len(p['both'])} | {p['neither']} |")
    lines.extend(["", "逐年计数与分歧题号见 [summary.json](./summary.json)，每题的预测与终止原因见[逐题记录](./tasks/)。"])
    (OUT / "结果对比.md").write_text("\n".join(lines) + "\n")
    aime.h.atomic_json(OUT / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    opts = parser.parse_args()
    # Bind the two run-specific constants used by the frozen direct evaluator.
    direct.MODEL = Path(aime.ARGS["receiver_model"])
    direct.OUT = OUT
    tasks, tokenizer, prompts, config = direct.prepare()
    large_cfg = aime.read(LARGE / "config.json")
    assert config["model"] == aime.ARGS["receiver_model"] and config["model"] != large_cfg["model"]
    assert {k:v for k,v in config.items() if k not in ("model","model_config_sha256")} == {
        k:v for k,v in large_cfg.items() if k not in ("model","model_config_sha256")}
    config["driver_sha256"] = aime.digest(Path(__file__))
    cfgpath = OUT / "config.json"
    if cfgpath.exists() and aime.read(cfgpath) != config:
        raise RuntimeError("Existing 0.6B run has a different configuration")
    aime.h.atomic_json(cfgpath, config)
    signature = direct.sha(config)
    if not opts.prepare:
        direct.run(tasks, tokenizer, prompts, signature)
        summarize(tasks, signature, direct.sha(large_cfg))


if __name__ == "__main__":
    main()
