"""Publish the HumanEval mixed-KV results as completed per-task records arrive."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]/"evaluations/m3_humaneval_mixed_kv_v1"
OUTPUT=ROOT/"实验结果.md"
def read(p):
    return json.loads(p.read_text())

def render():
    complete=(ROOT/"summary.json").is_file()
    summary=read(ROOT/"summary.json") if complete else {}
    now=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%m 月 %d 日 %H:%M")
    lines=["# M3 HumanEval 双向局部 KV 替换结果", "",
        f"截至北京时间 {now}，"+("两阶段逐题结果已通过调度汇总校验。" if complete else "以下为已完成全部预定条件的题目，中途统计随题目组成变化。"),
        "上下游为 Qwen3-4B → Qwen3-0.6B。N 表示同前缀上 0.6B 原生 KV，C 表示转换后的 KV。每次替换同时保留其余原始前缀，并从交接点重新计算相同的下游后缀。"]
    for phase,folder,title,total in [("short","short","旧短计划的分歧题",45),("aligned","humaneval","对齐提示后 44 题组的实际前缀",164)]:
        rows=[read(p) for p in sorted((ROOT/folder).glob("[0-9]*.json"))]
        lines+=["",f"## {title}","","已完成 **%d/%d** 题。"%(len(rows),total)]
        if not rows:
            continue
        lines+=["","| 受测前缀 | 整题通过 | 额外规则断言通过 | 空白输出数 |","|---|---:|---:|---:|"]
        conditions={"native":"全原生 N","converted":"全转换 C","C_target":"C 中把目标语句换为 N","C_control":"C 中把等长固定提示位置换为 N",
           "C_turn":"C 中把等长同回合对照换为 N","N_target":"N 中把目标语句换为 C","N_control":"N 中把等长固定提示位置换为 C",
           "N_turn":"N 中把等长同回合对照换为 C"}
        for group,label in conditions.items():
            cells=[r["groups"][group] for r in rows if group in r["groups"]]
            sub=[c["rule_test"] for c in cells if "rule_test" in c]
            lines.append(f"| {label} | {sum(int(c['execution']['pass@1']) for c in cells)}/{len(cells)} | {sum(int(c['pass@1']) for c in sub)}/{len(sub)} | {sum(not c['prediction'].strip() for c in cells)} |")
        lines+=["","| 原生与转换的同题结果 | 题数 | 替换失败一方的目标区域后整题改对 | 换等长固定提示后整题改对 | 仅目标替换改对的题号 |",
            "|---|---:|---:|---:|---|"]
        for source,donor,tag in [("converted","native","C"),("native","converted","N")]:
            bucket=[r for r in rows if r["groups"][source]["execution"]["pass@1"]==0 and r["groups"][donor]["execution"]["pass@1"]==1]
            recovered=lambda k:{r['task_id'] for r in bucket if r["groups"][tag+"_"+k]["execution"]["pass@1"]==1}
            target,control=recovered("target"),recovered("control")
            which=", ".join(str(i) for i in sorted(int(t.split('/')[-1]) for t in target-control)) or "—"
            lines.append(f"| {'仅 N 通过' if tag=='C' else '仅 C 通过'} | {len(bucket)} | {len(target)} | {len(control)} | {which} |")
        for key in ("native","converted"):
            replay=[r["groups"][key] for r in rows if "historical_ids_match" in r["groups"][key]]
            if replay:lines+=["",f"{key} 原条件的重放答案与历史 token 逐一相同的题数为 {sum(g['historical_ids_match'] for g in replay)}/{len(replay)}。"]
        if complete:
            pairs=summary["phases"][phase]["paired"]
            for tag in ("C","N"):
                for region,description in [("control","等长固定提示"),("turn","同回合等长片段")]:
                    st=pairs[tag+"_target_minus_"+tag+"_"+region]
                    lines+=["",f"{tag} 底座中，目标替换相对{description}替换的整题通过率差为 {st['delta_pp']:+.2f} 个百分点（同一批 {st['n']} 题），按题配对 bootstrap 95% 区间 [{st['ci95_pp'][0]:+.2f}, {st['ci95_pp'][1]:+.2f}]。"]
        example=next((r for r in rows if r["task_id"]=="HumanEval/79"),None)
        if example:
            lines+=["","### HumanEval/79 的首尾标记规则","","额外断言用输入 6 检查返回字符串首尾均有 db。对数优势取固定代码前缀下两个指定候选在首个分歧 token 的 logit 差。正值表示更偏向以引号起笔的候选，只代表这个解码位置。",
                "","| 条件 | 整题 / 标记断言 | 候选对数优势 |","|---|---|---:|"]
            for k,g in example["groups"].items():
                lines.append(f"| {conditions.get(k,k)} | {int(g['execution']['pass@1'])} / {int(g['rule_test']['pass@1'])} | {g['preference']['log_odds']:+.2f} |")
    lines+=["","旧组 45 题入选条件是两个纯来源此前结果不同。新组保留完整 164 题。自动选取的目标语句用于筛查，因果解释需要结合逐题原文、对照区域和独立断言。同回合等长片段可能也含任务信息，固定提示位置的 KV 同样可能受前文影响。[预先冻结的替换位置](./regions.json) · [预约状态](./queue/status.json)"]
    if complete: lines+=["","[完整配对统计与改对、改错题号](./summary.json)"]
    tmp=OUTPUT.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines)+"\n");tmp.replace(OUTPUT)
    return complete

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--watch",action="store_true");args=parser.parse_args()
    with (ROOT/"queue/report.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not render() and args.watch:
            time.sleep(30)
