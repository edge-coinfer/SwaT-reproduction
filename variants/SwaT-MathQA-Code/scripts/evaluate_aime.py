"""Paired P4 AIME exact match. References are resumable independently of training."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

import evaluate_plan_handoff as h
from train_aime import DATA, EVAL, FINAL, ORIGINAL, OUT
sys.path.insert(0, "/home/lewis/Subproblem4UnifiedReproduction/scripts")
import evaluate_swat_unified_no_am as swat
from src import protocols
from src.runtime import render

CONFIG = h.T2T / "configs"
os.environ["T2T_EXPERIMENT_FILE"] = str(CONFIG / "experiment.json")
PROMPTS = json.loads((CONFIG/"prompts.json").read_text())
TASK = swat.load_prompt_bundle(swat.DEFAULT_PROMPT_ZIP)["per_task"]["gsm8k"]
CONDITION = next(c for c in json.loads((CONFIG/"experiment.json").read_text())["conditions"]
                 if c["condition_id"]=="M3__gsm8k__P4__sender_restated_q")
ARGS = json.loads((ORIGINAL/"args.json").read_text())
OLD = ORIGINAL/"exit-checkpoint-24000/renderer.pt"
RECEIVER_LIMIT, SENDER_LIMIT = 2048, 4096
METHODS = ("t2t","old_swat","aime_swat")


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(text, gold):
    # Only an explicit final line or stand-alone final integer can supply the answer.
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    line=lines[-1] if lines else ""
    strict=bool(re.fullmatch(r"#### [0-9]{1,3}",line))
    cleaned=line.replace("**","").strip().strip(".").strip()
    cleaned=re.sub(r"^(?:####\s*|(?:the\s+)?(?:final\s+)?answer\s*(?:is\s+|[:=]\s*))","",cleaned,flags=re.I)
    cleaned=cleaned.strip().strip("$").strip()
    match=re.fullmatch(r"(?:\\boxed\{\s*([0-9]{1,3})\s*\}|([0-9]{1,3}))(?:\.0+)?",cleaned)
    number=int(next(n for n in match.groups() if n is not None)) if match else None
    return dict(extracted=number,correct=number==gold,strict_format=strict)


def inputs(row):
    public,_=protocols.adapt("gsm8k",{"question":row["question"],"_id":row["id"]},0)
    t2t=protocols.inputs(public,CONDITION,PROMPTS)
    left,_=swat.protocol_views(dict(q=row["question"],all_evidence=[]),"P4",TASK["p0"])
    messages=[dict(role="system",content=TASK["receiver_system"]),dict(role="user",content=left+"\n\n"+TASK["receiver_task"])]
    return t2t,messages


def verify(rows):
    manifest=read(DATA/"manifest.json")
    for file in ("train.jsonl","test.jsonl"):
        assert digest(DATA/file)==manifest["sha256"][file]
    assert len(rows)==manifest["held_out"]==120
    assert all(TASK[k]==v for k,v in PROMPTS["per_task"]["gsm8k"].items())
    toks=[h.load_tokenizer(Path(ARGS[k])) for k in ("sender_model","receiver_model")]
    for r in rows:
        prep, msgs=inputs(r)
        assert prep["receiver_prefix_messages"][1]["content"]==TASK["p0"]
        for tok in toks:
            assert len(render(tok,msgs)["input_token_ids"])<8192
        assert len(render(toks[0],prep["sender_messages"])["input_token_ids"])+SENDER_LIMIT<8192
    assert score("work 432\n#### 004",4)["correct"] and score("So the difference was 4.",4)["extracted"] is None
    assert score("Answer: $\\boxed{042}$.",42)["correct"]
    return dict(held_out=len(rows),test_sha256=digest(DATA/"test.jsonl"),train_sha256=digest(DATA/"train.jsonl"),
                evaluator_sha256=digest(Path(__file__)),prompts_sha256=digest(CONFIG/"prompts.json"),
                swat_generator_sha256=digest(Path(swat.__file__)),old_checkpoint=[str(OLD),OLD.stat().st_size,OLD.stat().st_mtime_ns],
                sender_limit=SENDER_LIMIT,receiver_limit=RECEIVER_LIMIT,models=[ARGS["sender_model"],ARGS["receiver_model"]])


def native(model,tok,messages,limit,prefix=None):
    request=render(tok,messages,prefix)
    ids,boundary=request["input_token_ids"],request["boundary"]
    if len(ids)+limit>model.config.max_position_embeddings:
        raise ValueError("Generation exceeds context budget")
    cache=None
    if boundary:
        cache=h.forward(model,ids[:boundary],None).past_key_values
    first=h.forward(model,ids[boundary:],cache)
    eos=model.generation_config.eos_token_id
    output,_,reason=h.greedy(model,first,set(eos if isinstance(eos,list) else [eos]),limit)
    return dict(prediction=tok.decode(output,skip_special_tokens=True),tokens=len(output),finish_reason=reason)


def t2t_answer(models,toks,prep,row):
    upstream=native(models[0],toks[0],prep["sender_messages"],SENDER_LIMIT)
    wire,_=protocols.pack(CONDITION,row["id"],upstream["prediction"])
    result=native(models[1],toks[1],protocols.receiver_messages(prep,wire),RECEIVER_LIMIT,prep["receiver_prefix_messages"])
    result["sender"]=upstream
    return result


def cache_answer(renderer,meta,models,toks,msgs):
    result=swat.generate_one(renderer=renderer,renderer_payload=meta,sender_model=models[0],receiver_model=models[1],
        sender_tokenizer=toks[0],receiver_tokenizer=toks[1],sender_messages=msgs,receiver_suffix_messages=None,
        max_length=8192,max_new_tokens=RECEIVER_LIMIT,device="cuda:0")
    return dict(prediction=result["prediction"],tokens=result["token_counts"]["receiver_output_tokens"],
                finish_reason=result["finish_reason"],sender_generated_tokens=0)


def check_row(row,task,sig,methods):
    if row["id"]!=task["id"] or row["signature"]!=sig or row["gold"]!=task["gold"]:
        raise ValueError("Stale AIME row")
    for method in methods:
        result=row[method]
        if result["score"]!=score(result["prediction"],task["gold"]):
            raise ValueError("Inconsistent recorded exact match")


@torch.inference_mode()
def work(args,rows,sig):
    if time.time()>=args.end-180:
        return
    if "RTX PRO 6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Unexpected GPU")
    dirs=[Path(ARGS[k]) for k in ("sender_model","receiver_model")]
    toks=[h.load_tokenizer(p) for p in dirs]
    models=[h.load_model(p,torch.bfloat16,"cuda:0") for p in dirs]
    if any(m.config._attn_implementation!="sdpa" for m in models):
        raise RuntimeError("Expected SDPA backend")
    ckpt=OLD if args.reference else FINAL
    renderer,payload=h.load_renderer_checkpoint(ckpt,"cuda:0")
    meta=dict(position_mode=payload["position_mode"],args={"causal_cross_attention":payload["args"]["causal_cross_attention"]})
    del payload
    ckpt_stat=[ckpt.stat().st_size,ckpt.stat().st_mtime_ns]
    folder=EVAL/("reference" if args.reference else "aime")
    folder.mkdir(exist_ok=True)
    for i,task in enumerate(rows):
        if i%args.shards!=args.shard:
            continue
        dest=folder/f"{i}.json"
        methods=METHODS[:2] if args.reference else METHODS
        if dest.exists():
            prev=read(dest)
            check_row(prev,task,sig,methods)
            assert prev["checkpoint_stat"]==ckpt_stat
            continue
        if time.time()>=args.end-180:
            break
        prep,msgs=inputs(task)
        if args.reference:
            rec=dict(id=task["id"],gold=task["gold"],year=task["year"],signature=sig)
            rec["t2t"]=t2t_answer(models,toks,prep,task)
            rec["old_swat"]=cache_answer(renderer,meta,models,toks,msgs)
        else:
            rec=read(EVAL/"reference"/f"{i}.json")
            check_row(rec,task,sig,METHODS[:2])
            if rec["checkpoint_stat"]!=[OLD.stat().st_size,OLD.stat().st_mtime_ns]:
                raise ValueError("Reference checkpoint mismatch")
            rec["aime_swat"]=cache_answer(renderer,meta,models,toks,msgs)
        for method in methods:
            rec[method]["score"]=score(rec[method]["prediction"],task["gold"])
        rec["checkpoint_stat"]=ckpt_stat
        check_row(rec,task,sig,methods)
        h.atomic_json(dest,rec)
        print(task["id"],{m:rec[m]["score"]["extracted"] for m in methods},flush=True)


def summarize(tasks,sig):
    rows=[]
    for i,task in enumerate(tasks):
        row=read(EVAL/"aime"/f"{i}.json")
        check_row(row,task,sig,METHODS)
        assert row["checkpoint_stat"]==[FINAL.stat().st_size,FINAL.stat().st_mtime_ns]
        rows.append(row)
    def counts(sub):
        return {m:dict(correct=sum(r[m]["score"]["correct"] for r in sub),total=len(sub),
                       unparsed=sum(r[m]["score"]["extracted"] is None for r in sub),
                       cutoff=sum(r[m]["finish_reason"]!="eos" for r in sub),
                       strict_format=sum(r[m]["score"]["strict_format"] for r in sub)) for m in METHODS}
    rng=np.random.default_rng(44)
    paired={}
    for other in METHODS[:2]:
        delta=np.array([int(r["aime_swat"]["score"]["correct"])-int(r[other]["score"]["correct"]) for r in rows])
        ci=np.quantile(rng.choice(delta,size=(20000,len(delta)),replace=True).mean(axis=1)*100,[.025,.975])
        paired[other]=dict(delta_pp=round(float(delta.mean()*100),3),ci95_pp=ci.tolist(),
                           both=sum(r["aime_swat"]["score"]["correct"] and r[other]["score"]["correct"] for r in rows),
                           neither=sum(not r["aime_swat"]["score"]["correct"] and not r[other]["score"]["correct"] for r in rows),
                           gained=[r["id"] for r,v in zip(rows,delta) if v==1],lost=[r["id"] for r,v in zip(rows,delta) if v==-1])
    summary=dict(n=len(rows),methods=counts(rows),by_year={y:counts([r for r in rows if r["year"]==y]) for y in range(2022,2026)},
                 t2t_sender_cutoff=sum(r["t2t"]["sender"]["finish_reason"]!="eos" for r in rows),paired=paired,signature=sig)
    labels={"t2t":"T2T","old_swat":"原 MathQA-Code","aime_swat":"加入 AIME 后重训"}
    lines=["# M3 在 AIME 上的 P4 结果","","| 方法 | 答对 / 总题数 | EM | 答案无法解析 | 下游达到生成上限 |","|---|---:|---:|---:|---:|"]
    for m,stats in summary["methods"].items():
        n=stats["correct"]
        lines.append(f"| {labels[m]} | {n}/{len(rows)} | {100*n/len(rows):.2f}% | {stats['unparsed']} | {stats['cutoff']} |")
    lines+=["","| 重训 SwaT 对照 | 仅重训正确 | 仅对照正确 | EM 差（百分点）| 配对 bootstrap 95% 区间 |","|---|---:|---:|---:|---:|"]
    for m,v in paired.items():
        lines.append(f"| {labels[m]} | {len(v['gained'])} | {len(v['lost'])} | {v['delta_pp']:+.2f} | [{v['ci95_pp'][0]:.2f}, {v['ci95_pp'][1]:.2f}] |")
    lines+=["","逐年得分、格式与截断统计、逐题翻转名单见 [summary.json](./summary.json)。"]
    (EVAL/"结果对比.md").write_text("\n".join(lines)+"\n")
    h.atomic_json(EVAL/"summary.json",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--reference",action="store_true")
    parser.add_argument("--summarize",action="store_true")
    parser.add_argument("--end",type=float,default=float("inf"))
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args=parser.parse_args()
    tasks=[json.loads(line) for line in (DATA/"test.jsonl").read_text().splitlines()]
    marker=EVAL/"verified-inputs.json"
    if args.verify:
        h.atomic_json(marker,verify(tasks))
    else:
        spec=read(marker)
        assert spec["evaluator_sha256"]==digest(Path(__file__)) and spec["test_sha256"]==digest(DATA/"test.jsonl")
        signature=digest(marker)
        if args.summarize:
            summarize(tasks,signature)
        else:
            work(args,tasks,signature)
