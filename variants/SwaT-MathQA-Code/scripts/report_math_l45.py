"""Report the paired L4/L5 benchmark using the original integer and blinded review rules."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import math_l45_calibration as run
import math_calibration_metrics as metrics
import review_math_calibration as review
from run_pair import atomic_json

OUT = run.OUT
DECISIONS = OUT / "terminal_answer_review.json"


def answers():
    import hashlib
    cfg = run.read(OUT / "config.json")
    signature = hashlib.sha256(json.dumps(cfg,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    questions = run.rows()
    assert run.sha(run.SAMPLE) == cfg["signature_inputs"]["sample_sha256"]
    for shard in range(run.WORKERS):
        indices = run.shard_indices(shard,len(questions))
        folder = run.shard_dir(shard)
        manifest = folder / "global_indices.json"
        if manifest.exists():
            assert run.read(manifest) == indices
        for local, index in enumerate(indices):
            task = questions[index]
            group = {}
            for method in metrics.METHODS:
                path = folder / method / f"{local}.json"
                if not path.exists():
                    continue
                cell = run.read(path)
                assert (cell["signature"],cell["index"],cell["id"],cell["gold"]) == (signature,local,task["id"],task["gold"])
                assert cell["extracted"] == metrics.extract(cell["prediction"])
                assert cell["correct"] == (cell["extracted"] == task["gold"])
                assert cell["finish_reason"] in ("eos","limit") and 0 <= cell["tokens"] <= cfg["receiver_limit"]
                assert cell["finish_reason"] != "limit" or cell["tokens"] == cfg["receiver_limit"]
                if method == "t2t":
                    up = run.read(folder/"sender"/f"{local}.json")
                    assert (up["id"],up["index"],up["signature"]) == (task["id"],local,signature)
                    assert all(cell["sender"][k] == up[k] for k in ("prediction","tokens","finish_reason"))
                group[method] = cell
            yield task,group


def missing(rows):
    entries = {}
    for task,group in rows:
        for cell in group.values():
            if cell["finish_reason"] == "eos" and cell["extracted"] is None:
                key = review.token(task["question"],cell)
                pair = (task["question"],cell["prediction"])
                assert entries.setdefault(key,pair) == pair
    return entries


def summarize(rows, decisions):
    rng = np.random.default_rng(44)
    full = []
    for task, group in rows:
        assert len(group) == len(metrics.METHODS)
        row = dict(id=task["id"],level=task["level"],subject=task["subject"])
        for method,cell in group.items():
            if decisions is not None and cell["finish_reason"] == "eos" and cell["extracted"] is None:
                value = decisions[review.token(task["question"],cell)]
                cell = dict(cell,extracted=value,correct=value == task["gold"])
            row[method] = cell
        full.append(row)
    def group_stats(subset):
        pair,draws = metrics.paired(subset,rng)
        return dict(methods={m:metrics.counts(subset,m) for m in metrics.METHODS},paired=pair),draws
    levels, draws, subjects = {},{},{}
    for level in run.LEVELS:
        selected=[r for r in full if r["level"] == level]
        assert len(selected)==200
        levels[level], draws[level] = group_stats(selected)
        for subject in run.SUBJECTS:
            part=[r for r in selected if r["subject"] == subject]
            assert len(part)==100
            subjects[f"L{level}/{subject}"]=group_stats(part)[0]
    level_delta = levels[5]["paired"]["delta_pp"] - levels[4]["paired"]["delta_pp"]
    return dict(levels=levels,subjects=subjects,overall=group_stats(full)[0],
                L5_minus_L4_delta_pp=level_delta, L5_minus_L4_ci95_pp=np.quantile(draws[5]-draws[4],[.025,.975]).tolist(),
                n=len(full),sender_cutoffs=sum(r["t2t"]["sender"]["finish_reason"]!="eos" for r in full))


def render(raw, corrected):
    lines=["# M3 在 MATH Level 4 和 Level 5 上的同题对比","",
           "两档各 200 题，每档预备代数和代数各 100 题。沿用上一轮的整数答案、无 Asymptote 图形、按题面去重和固定随机种子的规则，从官方训练集独立留出。三种方法使用相同 400 道题。M3 为 Qwen3-4B → Qwen3-0.6B，SwaT 使用原 MathQA-Code 第 24,000 步权重、上游只 prefill、完整 KV、关闭 AM。T2T 使用 P4 文本交接，0.6B 独答直接读原题。沿用关闭 thinking、贪心解码、上游 4,096 和下游 2,048 token 的预算。",""]
    for title,data in (("预设自动评分",raw),("明确最终整数的盲态复核",corrected)):
        if data is None:
            continue
        lines.extend([f"## {title}",""])
        if title.startswith("明确"):
            lines.extend(["仅对正常结束且原规则未提取到整数的回答，隐藏方法和标准答案，由同一助手按原题单位复核明确给出的最终整数。分数变化衡量答案提取的影响。",""])
        lines.extend(["| 难度 | T2T | SwaT-MathQA-Code | 0.6B 独答 | SwaT − T2T（百分点） | 配对 95% 区间 | 仅 SwaT 对 | 仅 T2T 对 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for label,g in [*[(f"Level {lv}",v) for lv,v in data["levels"].items()],("合计",data["overall"])]:
            pair=g["paired"]
            scores=[f"{v['correct']}/{v['n']}（{v['correct']/v['n']:.1%}）" for v in g["methods"].values()]
            lo,hi=pair["ci95_pp"]
            lines.append("| "+" | ".join([label,*scores,f"{pair['delta_pp']:+.1f}",f"[{lo:+.1f}, {hi:+.1f}]",str(len(pair["swat_only"])),str(len(pair["t2t_only"]))])+" |")
        a,b=data["L5_minus_L4_ci95_pp"]
        lines.extend(["",f"从 L4 到 L5，SwaT 相对 T2T 的差值变化为 {data['L5_minus_L4_delta_pp']:+.1f} 个百分点（分层配对 95% 区间 [{a:+.1f}, {b:+.1f}]）。区间使用按难度及学科分层的 20,000 次逐题配对 bootstrap。",""])
    if corrected is not None:
        lines.extend(["## 复核后各学科表现","","| 难度与学科 | T2T | SwaT-MathQA-Code | 0.6B 独答 |","|---|---:|---:|---:|"])
        for k,g in corrected["subjects"].items():
            level,sub=k.split("/")
            lines.append("| "+" | ".join([level+(" 预备代数" if sub=="prealgebra" else " 代数"),*[f"{v['correct']}/{v['n']}" for v in g["methods"].values()]])+" |")
        lines.extend(["","## 生成预算与答案提取","","| 难度 | 方法 | 达到下游生成上限 | 自动评分未提取整数 | 复核后仍未提取整数 |","|---|---|---:|---:|---:|"])
        for level,g in corrected["levels"].items():
            for method,values in g["methods"].items():
                lines.append(f"| L{level} | {metrics.LABELS[method]} | {values['cutoff']} | {raw['levels'][level]['methods'][method]['unparsed']} | {values['unparsed']} |")
        lines.extend(["",f"T2T 上游达到生成上限的有 {corrected['sender_cutoffs']}/{corrected['n']} 题。盲态复核共判读 {corrected['reviewed_unique_outputs']} 份去重后的回答。",""])
    lines.extend(["[抽样清单](../../data/math_l45_v1/calibration_holdout.jsonl) · [抽样规则及可用题量](../../data/math_l45_v1/manifest.json) · [原协议与模型配置](./config.json) · [分层与配对统计](./summary.json) · [L1–3 结果](../m3_math_calibration_v1/结果对比.md)"])
    if corrected is not None:
        lines.extend(["","[复核后统计](./review_summary.json) · [逐份盲审决定](./terminal_answer_review.json)"])
    (OUT/"结果对比.md").write_text("\n".join(lines)+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pending",type=int)
    p.add_argument("--detail")
    p.add_argument("--save",nargs="+")
    p.add_argument("--finish", action="store_true")
    p.add_argument("--raw",action="store_true")
    args=p.parse_args()
    rows=list(answers())
    entries=missing(rows)
    decisions=run.read(DECISIONS) if DECISIONS.exists() else {}
    assert set(decisions)<=set(entries)
    if args.save:
        for item in args.save:
            key,value=item.split("=")
            key=next(k for k in entries if k==key or k.startswith(key) and sum(j.startswith(key) for j in entries)==1)
            value = None if value=="null" else int(value)
            assert key not in decisions or decisions[key]==value
            decisions[key]=value
        atomic_json(DECISIONS,decisions)
    if args.detail:
        key=next(k for k in entries if k.startswith(args.detail))
        print(*entries[key],sep="\n")
    elif args.raw or args.finish:
        raw=summarize(rows,None)
        atomic_json(OUT/"summary.json",raw)
        corr=None
        if args.finish:
            assert set(entries)==set(decisions)
            corr=summarize(rows,decisions)
            corr.update(rule=review.RULE,reviewed_unique_outputs=len(decisions))
            atomic_json(OUT/"review_summary.json",corr)
        render(raw,corr)
    elif args.pending is not None:
        pending=sorted(entries.keys()-decisions.keys())
        print("pending",len(pending),"reviewed",len(decisions))
        for key in pending[:args.pending]:
            q,ans=entries[key]
            print(key[:9],q[-63:].replace("\n"," "),repr(ans.rstrip()[-240:]))
    else:
        print("results",dict(Counter(m for _,g in rows for m in g)),"pending",len(entries.keys()-decisions.keys()))

if __name__=="__main__":
    main()
