"""Repeat all three HumanEval conditions on the selected prompt-adapted M3 renderers."""

import argparse
import fcntl
import time
from pathlib import Path

import numpy as np
import torch

import evaluate_t2t_prompts_kv as ev
import t2t_prompt_followup as flow


OUT = flow.RETEST
GROUPS = flow.RETEST_GROUPS
read, write = flow.read, flow.write


def experiment():
    flow.require_trigger()
    first,prompts,first_id = ev.load_inputs()
    training=read(flow.TRAINING/"status.json")
    selection=read(flow.TRAINING/"selected.json")
    if (training["state"]!="completed" or training["step"]!=training["target"] or training["selected"]!=selection
            or selection["step"]<=0 or selection["training_manifest"]!=flow.digest(read(flow.TRAINING/"manifest.json"))):
        raise ValueError("Expected final, held-out-selected trained checkpoints")
    weights={b:Path(selection["checkpoints"][b]) for b in ("prefill","decode")}
    for b,p in weights.items():
        if p != flow.TRAINING/f"checkpoint-{selection['step']}"/b/"renderer.pt":
            raise ValueError("Unexpected renderer for retest")
    spec=dict(first=first_id,first_summary=flow.digest(read(flow.FIRST/"summary.json")),
              groups=list(GROUPS),selection=selection,prompts=first["prompts_digest"],
              sender="actual first-round generated token IDs replayed in order, including EOS",
              weights={b:dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for b,p in weights.items()},
              runner=ev.sha(Path(__file__)))
    path=OUT/"manifest.json"
    if path.exists() and read(path)!=spec:
        raise ValueError("Retest manifest changed")
    write(path,spec)
    return prompts,first_id,flow.digest(spec),selection


def before(index,prompt,first_id):
    row=read(flow.FIRST/"humaneval"/f"{index}.json")
    ev.verify_row(row,prompt,first_id)
    return row


def verify(row,original,prompt,signature):
    if (row["task_id"]!=prompt["task_id"] or row["manifest"]!=signature
            or row["source_ids_digest"]!=flow.digest(original["sender_generated_ids"])
            or set(row["groups"])!=set(GROUPS)):
        raise ValueError("Unmatched retest row")
    for old,new in zip(ev.GROUPS,GROUPS):
        actual=row["groups"][new]
        ref=original["groups"][old]
        if (actual["transferred_tokens"]!=ref["transferred_tokens"]
                or actual["receiver_cache_bytes"]!=ref["receiver_cache_bytes"]
                or actual["execution"]["pass@1"] not in (0,1)
                or len(actual["answer_ids"])>ev.h.ANSWER_LIMIT):
            raise ValueError(f"Invalid retest condition {new}")


@torch.inference_mode()
def worker(shard,shards,end):
    deadline=end-180
    if time.time()>=deadline:
        return 75
    if "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise RuntimeError("Wrong retest GPU")
    prompts,first_id,signature,selection=experiment()
    nets={}
    for branch,path in selection["checkpoints"].items():
        net,meta=ev.h.load_renderer_checkpoint(Path(path),"cuda:0")
        if (meta["branch"]!=branch or meta["step"]!=selection["step"] or meta["run_signature"]!=selection["training_manifest"]
                or Path(meta["sender_model"])!=ev.MODELS/"Qwen3-4B" or Path(meta["receiver_model"])!=ev.MODELS/"Qwen3-0.6B"
                or net.token_alignment!="native" or not meta["args"]["causal_cross_attention"]):
            raise ValueError("Foreign retest renderer")
        nets[branch]=net.eval().requires_grad_(False)
        del meta
    tok=ev.h.load_tokenizer(ev.MODELS/"Qwen3-0.6B")
    sender=ev.h.load_model(ev.MODELS/"Qwen3-4B",torch.bfloat16,"cuda:0")
    receiver=ev.h.load_model(ev.MODELS/"Qwen3-0.6B",torch.bfloat16,"cuda:0")
    probe=ev.isolation_probe()
    for i,record in enumerate(ev.records()):
        if i%shards!=shard:
            continue
        prompt=prompts[i]
        reference=before(i,prompt,first_id)
        path=OUT/"humaneval"/f"{i}.json"
        if path.exists():
            verify(read(path),reference,prompt,signature)
            continue
        if time.time()>=deadline:
            return 75
        prefix=prompt["sender_ids"]
        extra=reference["sender_generated_ids"]
        row=dict(task_id=record["task_id"],manifest=signature,source_ids_digest=flow.digest(extra),groups={})
        source=ev.h.forward(sender,prefix,ev.h.full_sender_cache()).past_key_values
        row["groups"][GROUPS[0]]=ev.answer(nets["prefill"],sender,receiver,tok,source,prefix,prompt,record,probe)
        for j,token in enumerate(extra):
            if j%32==0 and time.time()>=deadline:
                return 75
            source=ev.h.forward(sender,[token],source).past_key_values
        for group,branch in zip(GROUPS[1:],("prefill","decode")):
            if time.time()>=deadline:
                return 75
            row["groups"][group]=ev.answer(nets[branch],sender,receiver,tok,source,prefix+extra,prompt,record,probe)
        verify(row,reference,prompt,signature)
        write(path,row)
        print(f'Completed retest for {row["task_id"]}',flush=True)
    return 0


def paired(a,b):
    delta=np.array(a)-np.array(b)
    samples=np.random.default_rng(42).choice(delta,(10000,len(delta))).mean(axis=1)
    return dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()),delta_pp=float(delta.mean()*100),
                ci95_pp=(100*np.quantile(samples,[.025,.975])).tolist())


def summarize():
    prompts,first_id,signature,sel=experiment()
    new={g:[] for g in GROUPS}
    old={g:[] for g in ev.GROUPS}
    for i,prompt in enumerate(prompts):
        ref=before(i,prompt,first_id)
        row=read(OUT/"humaneval"/f"{i}.json")
        verify(row,ref,prompt,signature)
        for records,groups,values in ((row,GROUPS,new),(ref,ev.GROUPS,old)):
            for g in groups:
                values[g].append(int(records["groups"][g]["execution"]["pass@1"]))
    summary=dict(tasks=flow.TOTAL,manifest=signature,selected_step=sel["step"],
                 groups={g:dict(passed=sum(v),tasks=len(v),pass_at_1=sum(v)/len(v)) for g,v in new.items()},
                 change_from_first={g:paired(new[g],old[k]) for g,k in zip(GROUPS,ev.GROUPS)},
                 within_retest={f"{g}_minus_{k}":paired(new[g],new[k])
                                for g,k in ((GROUPS[1],GROUPS[0]),(GROUPS[2],GROUPS[1]),(GROUPS[2],GROUPS[0]))})
    flow.scores(summary,GROUPS)
    write(OUT/"summary.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summarize",action="store_true")
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=3)
    p.add_argument("--end",type=float,default=0)
    a=p.parse_args()
    if not 0<=a.shard<a.shards:
        p.error("invalid shard")
    if a.summarize:
        summarize()
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/f"worker_{a.shard}.lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise SystemExit(worker(a.shard,a.shards,a.end))
