"""Paired M3 P4 calibration on an untouched stratified sample of the MATH training split."""
import argparse
import collections
import json
import os
from pathlib import Path

import torch
from transformers import GenerationConfig

import evaluate_aime as base
import math_calibration_metrics as metrics
from evaluate_aime_direct_4b import sha
from multiagent.evaluation.utils import _generate_batch

OUT, DATA = metrics.OUT, metrics.DATA
BATCH = 24


def setup():
    metrics.check_extractor()
    manifest=metrics.read(DATA/"manifest.json")
    sample=DATA/"calibration_holdout.jsonl"
    assert manifest["source_split"]=="train" and base.digest(sample)==manifest["sample_sha256"]
    tasks=[json.loads(line) for line in sample.read_text().splitlines()]
    strata=collections.Counter((r["level"],r["subject"]) for r in tasks)
    assert strata=={(level,subject):25 for level in (1,2,3) for subject in ("prealgebra","algebra")}
    assert len(set(r["question_key"] for r in tasks))==150
    previous=base.read(base.EVAL/"verified-inputs.json")
    assert base.digest(Path(base.__file__))==previous["evaluator_sha256"]
    assert [str(base.OLD),base.OLD.stat().st_size,base.OLD.stat().st_mtime_ns]==previous["old_checkpoint"]
    paths=[Path(base.ARGS[key]) for key in ("sender_model","receiver_model")]
    toks=[base.h.load_tokenizer(p) for p in paths]
    preps=[base.inputs(row) for row in tasks]
    for tok in toks:
        tok.padding_side="left"
    for row,(t2t,solver) in zip(tasks,preps):
        assert row["question"] in solver[-1]["content"] and row["question"] in t2t["sender_messages"][-1]["content"]
        assert t2t["receiver_prefix_messages"][-1]["content"]==base.TASK["p0"]
        assert all(len(base.render(tok,solver)["input_token_ids"])<8192 for tok in toks)
    cfg=dict(signature_inputs=dict(sample_sha256=manifest["sample_sha256"],script_sha256=base.digest(Path(__file__)),
              scorer_sha256=base.digest(Path(metrics.__file__)),reference_evaluator=previous["evaluator_sha256"],
              swat_source_sha256=base.digest(Path(base.swat.__file__)),checkpoint=previous["old_checkpoint"],
              prompts_sha256=base.digest(base.CONFIG/"prompts.json"),models=[str(p) for p in paths]),
             sender_limit=base.SENDER_LIMIT,receiver_limit=base.RECEIVER_LIMIT,batch=BATCH,
             thinking=False,greedy=True,precision="bfloat16",attention="sdpa",
             swat="original MathQA-Code 24000, original serial no-AM complete prefill KV",
             t2t="P4 sender restatement and hint, serial split-prefill receiver",
             native="M3 receiver reads original full task",
             score="terminal signed integer, supports marked answers, terminal boxes, standalone integers and explicit conclusions")
    if (OUT/"config.json").exists() and base.read(OUT/"config.json")!=cfg:
        raise RuntimeError("Existing run signature differs")
    base.h.atomic_json(OUT/"config.json",cfg)
    return tasks,preps,paths,toks,sha(cfg)


def native_batch(model,tok,messages,limit):
    requests=[base.render(tok,msg)["input_token_ids"] for msg in messages]
    encoded=tok.pad({"input_ids":requests},padding=True,return_tensors="pt").to("cuda:0")
    width=encoded.input_ids.shape[1]
    assert width+limit<=model.config.max_position_embeddings
    for tokens,mask,original in zip(encoded.input_ids.cpu(),encoded.attention_mask.cpu(),requests):
        assert tokens[mask.bool()].tolist()==original
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    generation=GenerationConfig(max_new_tokens=limit,do_sample=False,num_beams=1,use_cache=True,
               disable_compile=True,bos_token_id=tok.bos_token_id,pad_token_id=tok.pad_token_id,
               eos_token_id=sorted(stops),cache_implementation="dynamic")
    outputs=model.generate(**encoded,generation_config=generation)[:,width:].tolist()
    ans=[]
    for raw in outputs:
        end=next((i for i,num in enumerate(raw) if num in stops),len(raw))
        ans.append(dict(prediction=tok.decode(raw[:end],skip_special_tokens=True),
                        finish_reason="eos" if end<len(raw) else "limit",tokens=end))
    return ans


@torch.inference_mode()
def evaluate(tasks,preps,paths,toks,sig):
    if torch.cuda.device_count()!=1 or "RTX PRO 6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Unexpected GPU")
    models=[base.h.load_model(path,torch.bfloat16,"cuda:0") for path in paths]
    assert all(m.config._attn_implementation=="sdpa" for m in models)
    renderer,payload=base.h.load_renderer_checkpoint(base.OLD,"cuda:0")
    meta=dict(position_mode=payload["position_mode"],args={"causal_cross_attention":payload["args"]["causal_cross_attention"]})
    del payload
    for name in ("sender",*metrics.METHODS):
        (OUT/name).mkdir(exist_ok=True)
    def pending(method,indices):
        missing=[]
        for i in indices:
            f=OUT/method/f"{i}.json"
            if not f.exists():
                missing.append(i)
            else:
                row=base.read(f)
                assert (row["id"],row["index"],row["signature"])==(tasks[i]["id"],i,sig)
        return missing
    def save(method,i,result):
        row=tasks[i]
        if result["finish_reason"]=="cutoff":
            result["finish_reason"]="limit"
        if method!="sender":
            value=metrics.extract(result["prediction"])
            result.update(extracted=value,correct=value==row["gold"],gold=row["gold"])
        result.update(index=i,id=row["id"],signature=sig)
        base.h.atomic_json(OUT/method/f"{i}.json",result)
    for start in range(0,len(tasks),BATCH):
        batch=list(range(start,min(start+BATCH,len(tasks))))
        for name in ("sender","direct_0_6b"):
            indices=pending(name,batch)
            if not indices:
                continue
            if name=="sender":
                callback=lambda chunk:native_batch(models[0],toks[0],[preps[i][0]["sender_messages"] for i in chunk],base.SENDER_LIMIT)
            else:
                callback=lambda chunk:native_batch(models[1],toks[1],[preps[i][1] for i in chunk],base.RECEIVER_LIMIT)
            results=_generate_batch(callback,indices)
            assert len(results)==len(indices)
            for i,r in zip(indices,results):
                save(name,i,r)
            print(name,start+len(batch),flush=True)
        for i in pending("t2t",batch):
            prep,_=preps[i]
            sender=base.read(OUT/"sender"/f"{i}.json")
            wire,_=base.protocols.pack(base.CONDITION,tasks[i]["id"],sender["prediction"])
            solver=base.protocols.receiver_messages(prep,wire)
            result=base.native(models[1],toks[1],solver,base.RECEIVER_LIMIT,prep["receiver_prefix_messages"])
            result["sender"]={k:sender[k] for k in ("prediction","tokens","finish_reason")}
            save("t2t",i,result)
        for i in pending("old_swat",batch):
            _,messages=preps[i]
            save("old_swat",i,base.cache_answer(renderer,meta,models,toks,messages))
        print("paired",start+len(batch),"/",len(tasks),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    tasks,preps,paths,toks,sig=setup()
    if not args.prepare:
        evaluate(tasks,preps,paths,toks,sig)
        summary=metrics.summarize(tasks,sig)
        base.h.atomic_json(OUT/"summary.json",summary)
