"""Gold-independent terminal integer extraction and paired calibration statistics."""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"evaluations/m3_math_calibration_v1"
DATA = ROOT/"data/math_calibration_v1"
METHODS = ("t2t", "old_swat", "direct_0_6b")
LABELS = {"t2t":"T2T","old_swat":"原 MathQA-Code","direct_0_6b":"0.6B 直接作答"}
INT = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.0+)?"
UNIT = r"(?:\s+(?:units?|ways?|degrees?|dollars?|cents?|minutes?|hours?|days?|years?|inches|feet|meters?|cm|mm|km|percent))?"
CONCLUSION = re.compile(r"(?:^|\n)\s*(?:thus|therefore|hence|so|in conclusion)\b[^\n.!?]*?\b(?:is|are|equals)\s+("+INT+r")"+UNIT+r"\s*[.!。]*\s*\Z",re.I)
BOX = re.compile(r"\\boxed\s*\{\s*(?:\\(?:text|mathrm)\{\s*)?("+INT+r")\s*\}?\s*\}\s*[.!。]*\s*\Z", re.S)
LABEL = r"(?:\#{4}\s*|(?:\b(?:the\s+)?(?:final\s+)?answer)\s*(?::\s*|=\s*|is\s*:?\s*))"
LABELED = re.compile(LABEL+r"("+INT+r")"+UNIT+r"\s*[.!。]*\s*\Z", re.I)
PLAIN = re.compile(r"("+INT+r")\s*[.!。]*\s*\Z")
EQUATION = re.compile(LABEL+r"[^\n#=:]*=\s*("+INT+r")\s*[.!。]*\s*\Z", re.I)


def extract(text):
    s=text.strip().replace("−","-").replace("**","").replace("__","").replace("`","")
    for delimiter in ("$",r"\[",r"\]",r"\(",r"\)"):
        s=s.replace(delimiter,"")
    s=s.replace(r"\,","").replace(r"\!","").strip()
    match=BOX.search(s) or LABELED.search(s) or EQUATION.search(s) or CONCLUSION.search(s)
    if not match:
        lines=[line.strip() for line in s.splitlines() if line.strip()]
        match=PLAIN.fullmatch(lines[-1]) if lines else None
    return int(match[1].replace(",","").split(".")[0]) if match else None


def check_extractor():
    cases={r"#### -10":-10,"Therefore, it is\n$$\n\\boxed{ -2,340 }\n$$":-2340,
           "Work\n### Final Answer:\n+12345.00":12345,"Hence the answer is $-2$.":-2,
           "Thus, the total is 12 dollars.":12, "Therefore, the result is 2 or 7.":None, "#### 5 + 10 = 15":15,"tested 2 and then 5":None,"#### 3/5":None,
           r"The final answer is $3.5$.":None,r"The answer is \boxed{\frac{8}{2}}":None,
           "#### 5\nActually the answer is 6.":6,"No final answer":None,"0":0}
    for s,wanted in cases.items():
        assert extract(s)==wanted,(s,wanted,extract(s))


def read(path):
    return json.loads(path.read_text())


def counts(subset, method):
    records=[r[method] for r in subset]
    return dict(n=len(records),correct=sum(r["correct"] for r in records),
                unparsed=sum(r["extracted"] is None for r in records),
                cutoff=sum(r["finish_reason"]!="eos" for r in records))


def paired(subset,rng):
    groups={}
    for r in subset:
        groups.setdefault((r["level"],r["subject"]),[]).append(r)
    draws=np.zeros(20000)
    for group in groups.values():
        delta=np.array([int(r["old_swat"]["correct"])-int(r["t2t"]["correct"]) for r in group])
        draws+=rng.choice(delta,(20000,len(delta)),replace=True).sum(axis=1)
    draws=draws*100/len(subset)
    s={r["id"] for r in subset if r["old_swat"]["correct"]}
    t={r["id"] for r in subset if r["t2t"]["correct"]}
    return dict(swat_only=sorted(s-t),t2t_only=sorted(t-s),both=sorted(s&t),neither=len(subset)-len(s|t),
                delta_pp=100*(len(s)-len(t))/len(subset),ci95_pp=np.quantile(draws,[.025,.975]).tolist()),draws


def summarize(tasks,signature):
    check_extractor()
    rows=[]
    for i,r in enumerate(tasks):
        out=dict(r)
        for method in METHODS:
            cell=read(OUT/method/f"{i}.json")
            assert (cell["id"],cell["index"],cell["signature"],cell["gold"])==(r["id"],i,signature,r["gold"])
            assert cell["extracted"]==extract(cell["prediction"])
            assert cell["correct"]==(cell["extracted"]==r["gold"])
            assert cell["finish_reason"] in ("limit","eos") and 0<=cell["tokens"]<=2048
            assert cell["finish_reason"]=="eos" or cell["tokens"]==2048
            if method=="t2t":
                assert cell["sender"]["finish_reason"] in ("limit","eos")
            out[method]=cell
        rows.append(out)
    rng=np.random.default_rng(44)
    def group(subset):
        pair,draws=paired(subset,rng)
        return dict(methods={m:counts(subset,m) for m in METHODS},paired=pair),draws
    summary=dict(signature=signature,levels={},subjects={},methods={m:counts(rows,m) for m in METHODS},
                 sender_cutoffs=sum(r["t2t"]["sender"]["finish_reason"]!="eos" for r in rows))
    bootstrap={}
    for lv in (1,2,3):
        subset=[r for r in rows if r["level"]==lv]
        assert len(subset)==50
        summary["levels"][lv],bootstrap[lv]=group(subset)
        for subject in ("prealgebra","algebra"):
            sliced=[r for r in subset if r["subject"]==subject]
            assert len(sliced)==25
            summary["subjects"][f"L{lv}/{subject}"]=group(sliced)[0]
    summary["overall_paired"]=paired(rows,rng)[0]
    summary["L3_minus_L1_delta_pp"]=summary["levels"][3]["paired"]["delta_pp"]-summary["levels"][1]["paired"]["delta_pp"]
    summary["L3_minus_L1_ci95_pp"]=np.quantile(bootstrap[3]-bootstrap[1],[.025,.975]).tolist()
    lines=["# M3 在 MATH 三档难度上的校准结果","",
           "在固定的 150 道官方训练集留出题上测评。每档各有 25 道预备代数、25 道代数题。SwaT 使用原 MathQA-Code 转换器，只对题面做 prefill，传完整 KV。T2T 由 4B 生成复述与方法提示，0.6B 根据文本作答。独答组由同一 0.6B 直接读题。三组均关闭 thinking，贪心生成，下游最多 2,048 token，T2T 上游最多 4,096 token。","",
           "| 难度 | T2T | 原 MathQA-Code | 0.6B 独答 | SwaT − T2T（百分点） | 配对 95% 区间（百分点） | 仅 SwaT 对 | 仅 T2T 对 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def main_row(label,values,pair):
        scores=[f"{values[m]['correct']}/{values[m]['n']}（{100*values[m]['correct']/values[m]['n']:.1f}%）" for m in METHODS]
        a,b=pair["ci95_pp"]
        return "| "+" | ".join([label,*scores,f"{pair['delta_pp']:+.1f}",f"[{a:+.1f}, {b:+.1f}]",
                                str(len(pair["swat_only"])),str(len(pair["t2t_only"]))])+" |"
    for level,part in summary["levels"].items():
        lines.append(main_row(f"Level {level}",part["methods"],part["paired"]))
    lines.append(main_row("合计",summary["methods"],summary["overall_paired"]))
    lines.extend(["","| 学科与难度 | T2T 答对 | 原 MathQA-Code 答对 | 0.6B 独答答对 | 分母 |",
                  "|---|---:|---:|---:|---:|"])
    for key,part in summary["subjects"].items():
        level,subject=key.split("/")
        label="预备代数" if subject=="prealgebra" else "代数"
        lines.append("| "+" | ".join([f"{level} {label}",*[str(part["methods"][m]["correct"]) for m in METHODS],"25"])+" |")
    lines.extend(["","| 难度 | 方法 | 达到输出上限 | 未提取到最终整数 |","|---|---|---:|---:|"])
    for level,part in summary["levels"].items():
        for m,s in part["methods"].items():
            lines.append(f"| L{level} | {LABELS[m]} | {s['cutoff']} | {s['unparsed']} |")
    lines.extend(["","按预先固定的整数规则计分，接受末尾明确的答案标记、方框、独立整数、带答案标记的算式结果和明确总结句中的整数；支持正负号、多位整数、千位分隔和跨行 LaTeX 方框。未提取出整数计为错。区间为按学科及难度分层、同题配对的 20,000 次 bootstrap 百分位区间。","",
                  "[配对题号与统计](./summary.json) · [校准题清单](../../data/math_calibration_v1/calibration_holdout.jsonl) · [本次配置](./config.json)"])
    (OUT/"结果对比.md").write_text("\n".join(lines)+"\n")
    return summary
