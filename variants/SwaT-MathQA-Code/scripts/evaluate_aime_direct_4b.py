"""Native Qwen3-4B on the same held-out AIME questions and final-answer budget as M3."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import GenerationConfig

import evaluate_aime as aime
from multiagent.evaluation.utils import _generate_batch

OUT = aime.EVAL / "direct_4b"
MODEL = Path(aime.ARGS["sender_model"])
BATCH = 24


def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def prepare():
    verified=aime.read(aime.EVAL/"verified-inputs.json")
    assert verified["test_sha256"]==aime.digest(aime.DATA/"test.jsonl")
    assert verified["evaluator_sha256"]==aime.digest(Path(aime.__file__))
    tasks=[json.loads(line) for line in (aime.DATA/"test.jsonl").read_text().splitlines()]
    tok=aime.h.load_tokenizer(MODEL)
    tok.padding_side="left"
    prompts=[]
    for row in tasks:
        _,msg=aime.inputs(row)
        assert row["question"] in msg[1]["content"] and len(msg)==2
        ids=aime.render(tok,msg)["input_token_ids"]
        prompts.append(ids)
    assert len({r["id"] for r in tasks})==len(tasks)==120
    config=dict(model=str(MODEL),test_sha256=verified["test_sha256"],scorer_sha256=verified["evaluator_sha256"],
                prompt_token_sha256=sha(prompts),direct_script_sha256=aime.digest(Path(__file__)),enable_thinking=False,
                decoding="greedy",max_new_tokens=aime.RECEIVER_LIMIT,precision="bfloat16",attention="sdpa",
                batch_size=BATCH,model_config_sha256=aime.digest(MODEL/"config.json"))
    return tasks, tok, prompts, config


def validate(row,task,signature):
    assert (row["id"],row["gold"],row["signature"])==(task["id"],task["gold"],signature)
    assert row["score"]==aime.score(row["prediction"],task["gold"])
    assert row["finish_reason"] in {"eos","limit"} and 0<=row["tokens"]<=aime.RECEIVER_LIMIT
    assert row["finish_reason"]!="limit" or row["tokens"]==aime.RECEIVER_LIMIT


@torch.inference_mode()
def run(tasks,tok,prompts,signature):
    if torch.cuda.device_count()!=1 or "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected the dedicated PRO 6000")
    model=aime.h.load_model(MODEL,torch.bfloat16,"cuda:0")
    assert model.config._attn_implementation=="sdpa"
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    gen=GenerationConfig(do_sample=False,num_beams=1,use_cache=True,disable_compile=True,
                         max_new_tokens=aime.RECEIVER_LIMIT,eos_token_id=list(sorted(stops)),
                         pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,cache_implementation="dynamic")
    def generate(indices):
        ids=[prompts[i] for i in indices]
        encoded=tok.pad({"input_ids":ids},padding=True,return_tensors="pt").to("cuda:0")
        width=encoded.input_ids.shape[1]
        assert width+aime.RECEIVER_LIMIT<=model.config.max_position_embeddings
        for tokens,mask,true_ids in zip(encoded.input_ids.cpu(),encoded.attention_mask.cpu(),ids):
            assert tokens[mask.bool()].tolist()==true_ids
        decoded=model.generate(**encoded,generation_config=gen)[:,width:].tolist()
        records=[]
        for index,raw in zip(indices,decoded):
            end=next((j for j,t in enumerate(raw) if t in stops),len(raw))
            output=tok.decode(raw[:end],skip_special_tokens=True)
            task=tasks[index]
            result=dict(id=task["id"],index=index,year=task["year"],gold=task["gold"],signature=signature,
                        prompt_tokens=len(prompts[index]),prediction=output,tokens=end,
                        finish_reason="eos" if end<len(raw) else "limit",score=aime.score(output,task["gold"]))
            validate(result,task,signature)
            records.append(result)
        return records

    folder=OUT/"tasks"
    folder.mkdir(exist_ok=True)
    pending=[]
    for i,task in enumerate(tasks):
        path=folder/f"{i}.json"
        if path.exists():
            validate(aime.read(path),task,signature)
        else:
            pending.append(i)
    # Each full batch contains questions from all four exam years.
    pending.sort(key=lambda i:(i%30,i//30))
    for offset in range(0,len(pending),BATCH):
        subset=pending[offset:offset+BATCH]
        for result in _generate_batch(generate,subset):
            aime.h.atomic_json(folder/f"{result['index']}.json",result)
        print("saved",offset+len(subset),"/",len(pending),flush=True)


def summarize(tasks,signature):
    groups={"direct_4b":[],**{m:[] for m in aime.METHODS}}
    for i,task in enumerate(tasks):
        result=aime.read(OUT/"tasks"/f"{i}.json")
        validate(result,task,signature)
        groups["direct_4b"].append(result)
        prior=aime.read(aime.EVAL/"aime"/f"{i}.json")
        aime.check_row(prior,task,aime.digest(aime.EVAL/"verified-inputs.json"),aime.METHODS)
        for method in aime.METHODS:
            groups[method].append(prior[method])
    def count(rows):
        return dict(n=len(rows),correct=sum(r["score"]["correct"] for r in rows),
                    unparsed=sum(r["score"]["extracted"] is None for r in rows),
                    cutoff=sum(r["finish_reason"]!="eos" for r in rows))
    methods={name:count(rs) for name,rs in groups.items()}
    correct={name:{t["id"] for t,r in zip(tasks,rs) if r["score"]["correct"]} for name,rs in groups.items()}
    paired={name:dict(direct_only=sorted(correct["direct_4b"]-correct[name]),other_only=sorted(correct[name]-correct["direct_4b"]),
                      both=sorted(correct["direct_4b"]&correct[name])) for name in aime.METHODS}
    yearly={year:count([r for r in groups["direct_4b"] if r["year"]==year]) for year in range(2022,2026)}
    summary=dict(methods=methods,paired=paired,direct_by_year=yearly,signature=signature)
    labels={"direct_4b":"原生 Qwen3-4B 直接作答","t2t":"T2T（4B → 0.6B）","old_swat":"原 MathQA-Code（4B → 0.6B）",
            "aime_swat":"加入 AIME 后重训（4B → 0.6B）"}
    lines=["# Qwen3-4B 直接作答 AIME","",
           "使用原 M3 的上游 Qwen3-4B 权重，直接输入完整原题。沿用数学作答提示与末行整数评分，关闭 thinking，贪心生成，每题最多 2,048 token。三组协作结果取自相同的 120 道题。","",
           "| 方法 | 答对 / 总题数 | 准确率 | 达到上限 | 末行无法解析 |","|---|---:|---:|---:|---:|"]
    for m,s in methods.items():
        lines.append(f"| {labels[m]} | {s['correct']}/{s['n']} | {100*s['correct']/s['n']:.2f}% | {s['cutoff']} | {s['unparsed']} |")
    p=paired["t2t"]
    lines.extend(["",f"与 T2T 逐题比较，只有 4B 直接作答正确的有 {len(p['direct_only'])} 题，只有 T2T 正确的有 {len(p['other_only'])} 题，两者都正确的有 {len(p['both'])} 题。","","[题号与年度统计](./summary.json) · [逐题输出](./tasks/)"])
    (OUT/"结果对比.md").write_text("\n".join(lines)+"\n")
    aime.h.atomic_json(OUT/"summary.json",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    opts=parser.parse_args()
    tasks,tok,prompts,config=prepare()
    cfgpath=OUT/"config.json"
    if not cfgpath.exists():
        aime.h.atomic_json(cfgpath,config)
    elif config!=aime.read(cfgpath):
        raise RuntimeError("Run configuration differs from existing results")
    if not opts.prepare:
        run(tasks,tok,prompts,sha(config))
        summarize(tasks,sha(config))
