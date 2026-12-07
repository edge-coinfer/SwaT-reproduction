"""Audit integer answers missed by the frozen parser, before comparing them to gold."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

import math_calibration_metrics as m
from run_pair import atomic_json

RULE = ("Retain the frozen score whenever it extracted an integer. For previously unparsed completed responses, "
        "record a clearly stated final integer in the question's units, including the right-hand result of a final equation, "
        "an explicit answer followed by a consistent restatement, or an unambiguous final sentence. Do not solve the question, "
        "pick intermediate numbers, or convert units. Record null for conflicting or noninteger answers and for unparsed cutoffs.")
DECISIONS=m.OUT/"terminal_answer_review.json"


def load_tasks():
    return [json.loads(line) for line in (m.DATA/"calibration_holdout.jsonl").read_text().splitlines()]


def token(question,record):
    return hashlib.sha256(json.dumps([question,record["prediction"],record["finish_reason"]],
                          ensure_ascii=False).encode()).hexdigest()[:16]


def inventory(tasks):
    callbacks={}
    for name in m.METHODS:
        for f in (m.OUT/name).glob("*.json"):
            record=m.read(f)
            if record["extracted"] is not None:
                continue
            task=tasks[record["index"]]
            key=token(task["question"],record)
            entry=(task["question"],record["prediction"],record["finish_reason"])
            if key in callbacks:
                assert callbacks[key]==entry
            callbacks[key]=entry
    return callbacks


def confirm(tasks,entries,decisions):
    assert set(decisions)=={k for k,(_,_,reason) in entries.items() if reason=="eos"}
    summary=m.read(m.OUT/"summary.json")
    rows=[]
    for i,task in enumerate(tasks):
        row=dict(id=task["id"],level=task["level"],subject=task["subject"])
        for name in m.METHODS:
            rec=m.read(m.OUT/name/f"{i}.json")
            if rec["extracted"] is None and rec["finish_reason"]=="eos":
                value=decisions[token(task["question"],rec)]
                assert value is None or type(value) is int
                rec.update(extracted=value,correct=value==task["gold"])
            row[name]=rec
        rows.append(row)
    rng=np.random.default_rng(44)
    def stats(sub):
        paired,draws=m.paired(sub,rng)
        return dict(methods={method:m.counts(sub,method) for method in m.METHODS},paired=paired),draws
    levels,draws,subjects={},{},{}
    for level in (1,2,3):
        sub=[r for r in rows if r['level']==level]
        levels[level],draws[level]=stats(sub)
        for subject in ('prealgebra','algebra'):
            subjects[f"L{level}/{subject}"]=stats([r for r in sub if r['subject']==subject])[0]
    overall=stats(rows)[0]
    diff=levels[3]['paired']['delta_pp']-levels[1]['paired']['delta_pp']
    interval=np.quantile(draws[3]-draws[1],[.025,.975]).tolist()
    audit=dict(rule=RULE,original_run=summary["signature"],reviewed_unique_outputs=len(decisions),
               levels=levels,subjects=subjects,overall=overall,L3_minus_L1_delta_pp=diff,L3_minus_L1_ci95_pp=interval)
    atomic_json(m.OUT/'review_summary.json',audit)
    lines=["## 明确整数答案的复核","","保留预先固定的自动分数。针对未提取出整数且已正常结束的回答，按题面和原始回答复核。复核界面隐藏方法名和标准答案。只补录回答明确声明的最终整数，包含带单位的陈述和终式等号右端，不取中间步骤中的数字。未读出整数且达到上限的回答维持原判。这项补充复核由同一助手逐条判读。","",
           "| 难度 | T2T 答对 | 原 MathQA-Code 答对 | 0.6B 独答答对 | SwaT − T2T（百分点） | 95% 配对区间 | 仅 SwaT 对 | 仅 T2T 对 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,group in [(f"Level {lv}",v) for lv,v in levels.items()]+[("合计",overall)]:
        pair=group["paired"]
        lo,hi=pair["ci95_pp"]
        lines.append("| "+" | ".join([name,*[f"{group['methods'][k]['correct']}/{group['methods'][k]['n']}" for k in m.METHODS],
            f"{pair['delta_pp']:+.1f}",f"[{lo:+.1f}, {hi:+.1f}]",str(len(pair["swat_only"])),str(len(pair["t2t_only"]))])+" |")
    lines.extend(["","| 复核后的学科分项 | T2T | 原 MathQA-Code | 0.6B 独答 |","|---|---:|---:|---:|"])
    for name,group in subjects.items():
        level,subject=name.split("/")
        label="预备代数" if subject=="prealgebra" else "代数"
        lines.append("| "+" | ".join([f"{level} {label}",*[f"{group['methods'][k]['correct']}/25" for k in m.METHODS]])+" |")
    lines.extend(["",f"从 L1 到 L3，SwaT 相对 T2T 的差值变化为 {diff:+.1f} 个百分点，分层 bootstrap 95% 区间为 [{interval[0]:+.1f}, {interval[1]:+.1f}]。","",
                  "[复核统计与分歧题号](./review_summary.json) · [逐条补录决定](./terminal_answer_review.json)"])
    report=m.OUT/"结果对比.md"
    original=report.read_text().split("\n## 明确整数答案的复核")[0]
    report.write_text(original.rstrip()+"\n\n"+"\n".join(lines)+"\n")


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--detail')
    ap.add_argument('--limit',type=int,default=25)
    ap.add_argument('--save',nargs='*',help='key=integer or key=null')
    ap.add_argument('--final',action='store_true')
    args=ap.parse_args()
    tasks=load_tasks()
    entries=inventory(tasks)
    decisions=m.read(DECISIONS) if DECISIONS.exists() else {}
    if args.save:
        for item in args.save:
            k,v=item.split('=',1)
            assert k in entries and entries[k][2]=="eos"
            value=None if v=='null' else int(v)
            if k in decisions:
                assert value==decisions[k]
            decisions[k]=value
        atomic_json(DECISIONS,decisions)
    if args.final:
        confirm(tasks,entries,decisions)
    elif args.detail:
        print(entries[args.detail])
    else:
        pending=sorted(k for k,v in entries.items() if k not in decisions and v[2]=="eos")
        print("open",len(pending),"reviewed",len(decisions))
        for k in pending[:args.limit]:
            q,out,_=entries[k]
            print(k,'Q:',q[-115:].replace('\n',' '),'A:',repr(out[-230:]))
