"""Evaluate the selected M3 renderers, committing each paired question atomically."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import evaluate_plan_handoff as h

sys.path.insert(0, "/home/lewis/Subproblem4UnifiedReproduction/scripts")
import evaluate_swat_unified_no_am as original

TRAIN = h.ROOT / "outputs/m3_plan_continuation_v1"
OUT = h.ROOT / "evaluations/m3_plan_continuation_v1"
COUNTS = {"humaneval": 164, "gsm8k": 1319, "hotpotqa": 5918}
BRANCHES = ("empty", "plan")
MODES = {"humaneval": ("empty", "plan", "original"), "gsm8k": ("original",), "hotpotqa": ("original",)}


def path_for(ds, index):
    return OUT / ds / f"{index}.json"


def validate_row(row, ds, idx, record_id, signature):
    if (row["dataset"],row["index"],row["record_id"],row["signature"]) != (ds,idx,record_id,signature):
        raise ValueError("Mismatched evaluation record")
    for mode in MODES[ds]:
        for branch in BRANCHES:
            item = row["modes"][mode][branch]
            metrics = item["metrics"]
            keys = {"humaneval": ("pass_at_1",), "gsm8k": ("exact_match",), "hotpotqa": ("exact_match","f1")}[ds]
            if any(not 0 <= metrics[key] <= 1 for key in keys):
                raise ValueError("Invalid evaluation score")


def original_answer(model, metadata, sender, receiver, tok, record, ds, task):
    protocol = "P3" if ds == "hotpotqa" else "P4"
    left, right = original.protocol_views(record, protocol, task["p0"])
    def messages(content):
        return [{"role":"system","content":task["receiver_system"]},
                {"role":"user","content":content+"\n\n"+task["receiver_task"]}]
    generated = original.generate_one(
        renderer=model, renderer_payload=metadata, sender_model=sender, receiver_model=receiver,
        sender_tokenizer=tok, receiver_tokenizer=tok, sender_messages=messages(left),
        receiver_suffix_messages=messages(right) if protocol=="P3" else None,
        max_length=8192,max_new_tokens=original.TASK_MAX_NEW_TOKENS[ds],device="cuda:0")
    return {"prediction":generated["prediction"],"finish_reason":generated["finish_reason"],
            "tokens":generated["token_counts"]["receiver_output_tokens"]}


def matched_answers(record, index, task, models, sender, receiver, tok):
    previous = json.loads((h.RESULTS/"tasks"/f"{index}.json").read_text())
    prefix, virtual, limits, close, suffix = h.transcript(tok, record["q"], task)
    if (previous["task_id"],previous["common_prefix_ids"],previous["assistant_close_ids"],
            previous["receiver_local_suffix_ids"]) != (record["task_id"],prefix,close,suffix):
        raise ValueError("The saved task's actual token sequence must match the current input")
    output = {}
    for mode in ("empty","plan"):
        extra = previous["conditions"][mode]["inserted_ids"]
        base = h.forward(sender,prefix,h.full_sender_cache()).past_key_values
        for token in extra:
            base = h.forward(sender,[token],base).past_key_values
        source = h.forward(sender,close,base).past_key_values
        output[mode] = {}
        for branch, model in models.items():
            cache,_ = h.convert(sender,receiver,model,source,prefix+extra+close,virtual,limits)
            first = h.forward(receiver,suffix,cache)
            answer_ids,_,reason = h.greedy(receiver, first, h.eos_ids(tok), h.ANSWER_LIMIT)
            text = tok.decode(answer_ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            output[mode][branch] = {"prediction":text,"answer_ids":answer_ids,"tokens":len(answer_ids),"finish_reason":reason}
    return output


def signature_for(selection):
    checkpoints = {k: Path(p) for k,p in selection["checkpoints"].items()}
    spec = {"selection":selection,"checkpoints":{k:[p.stat().st_size,p.stat().st_mtime_ns] for k,p in checkpoints.items()},
            "saved_plans_config":json.loads((h.RESULTS/"config.json").read_text()),
            "evaluator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def work(args):
    if time.time()>=args.end-180:
        return 75
    if "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise RuntimeError("Incorrect evaluation GPU")
    selection = ({"checkpoints":{b:str(h.CHECKPOINT) for b in BRANCHES}} if args.smoke
                 else json.loads((TRAIN/"selected.json").read_text()))
    if not args.smoke and json.loads((TRAIN/"status.json").read_text())["state"]!="completed":
        raise RuntimeError("Checkpoint selection is not final")
    signature = signature_for(selection)
    h.isolation.RUNTIME=Path("/mnt/hd/lewis/conda-envs/c2c")
    os.environ["T2T_HUMANEVAL_HELPER"]=str(h.T2T/"third_party/humaneval_execution.py")
    probe=h.isolation.probe()
    if not probe.get("passed"):
        raise RuntimeError(probe)
    models, metadata, paths = {}, {}, {}
    for branch,path in selection["checkpoints"].items():
        if path not in paths:
            model, info = h.load_renderer_checkpoint(Path(path),"cuda:0")
            paths[path] = model, {"position_mode":info["position_mode"],"args":{"causal_cross_attention":info["args"]["causal_cross_attention"]}}
            sender_path, receiver_path = Path(info["sender_model"]),Path(info["receiver_model"])
            del info
        models[branch], metadata[branch] = paths[path]
    tok=h.load_tokenizer(sender_path)
    sender=h.load_model(sender_path,torch.bfloat16,"cuda:0")
    receiver=h.load_model(receiver_path,torch.bfloat16,"cuda:0")
    tasks=original.load_prompt_bundle(original.DEFAULT_PROMPT_ZIP)["per_task"]
    for ds,count in COUNTS.items():
        if not args.smoke:
            (OUT/ds).mkdir(parents=True,exist_ok=True)
        seen=0
        for i,record in enumerate(original.records_for(ds)):
            seen+=1
            if i%args.shards!=args.shard: continue
            dest=path_for(ds,i)
            if dest.exists() and not args.smoke:
                validate_row(json.loads(dest.read_text()),ds,i,record["record_id"],signature)
                continue
            if time.time()>=args.end-180: return 75
            modes=matched_answers(record,i,tasks[ds],models,sender,receiver,tok) if ds=="humaneval" else {}
            modes["original"]={b:original_answer(models[b],metadata[b],sender,receiver,tok,record,ds,tasks[ds]) for b in BRANCHES}
            for answers in modes.values():
                for result in answers.values():
                    if ds=="humaneval":
                        execution=h.score(record,record["q"],result["prediction"],probe)
                        result.update(metrics={"pass_at_1":execution["pass@1"]},execution=execution)
                    else:
                        result["metrics"],_=original.score_prediction(ds,result["prediction"],record)
            row=dict(dataset=ds,index=i,record_id=record["record_id"],signature=signature,modes=modes)
            validate_row(row,ds,i,record["record_id"],signature)
            if args.smoke:
                print("smoke",ds,record["record_id"],{m:{b:a["metrics"] for b,a in cells.items()} for m,cells in modes.items()},flush=True)
                break
            h.atomic_json(dest,row)
        if not args.smoke and seen!=count:
            raise RuntimeError(f"{ds}: expected {count} records, found {seen}")
    return 0


def summarize():
    selection=json.loads((TRAIN/"selected.json").read_text())
    signature=signature_for(selection)
    summary={"selected_step":selection["step"],"datasets":{}}
    distributions={}
    for ds,count in COUNTS.items():
        acc={}
        for i,record in enumerate(original.records_for(ds)):
            row=json.loads(path_for(ds,i).read_text())
            validate_row(row,ds,i,record["record_id"],signature)
            for mode,cells in row["modes"].items():
                for b,answer in cells.items():
                    for name,v in answer["metrics"].items():
                        if name in ("pass_at_1","f1","exact_match"):
                            acc.setdefault((mode,b,name),[]).append(v)
        if not acc or any(len(x)!=count for x in acc.values()):raise RuntimeError(f"Incomplete {ds}")
        summary["datasets"][ds]={"rows":count,"means":{".".join(k):float(np.mean(a)) for k,a in acc.items()}}
        if ds=="humaneval":distributions=acc
    def paired(a):
        boot=np.random.default_rng(42).choice(a,(10000,len(a))).mean(axis=1)
        return dict(delta_pp=float(100*a.mean()),ci95_pp=(100*np.quantile(boot,[.025,.975])).tolist())
    def scores(mode,branch):
        return np.asarray(distributions[mode,branch,"pass_at_1"])
    gap=scores("plan","plan")-scores("plan","empty")
    summary["same_plan_new_minus_control"]={**paired(gap),"gained":int((gap==1).sum()),"lost":int((gap==-1).sum())}
    summary["plan_specific_interaction"]=paired(gap-scores("empty","plan")+scores("empty","empty"))
    h.atomic_json(OUT/"summary.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=3)
    p.add_argument("--end",type=float,default=0)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--summarize",action="store_true")
    a=p.parse_args()
    if not 0<=a.shard<a.shards:p.error("invalid shard")
    if a.summarize:summarize()
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/("smoke.lock" if a.smoke else f"worker_{a.shard}.lock")).open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sys.exit(work(a))
