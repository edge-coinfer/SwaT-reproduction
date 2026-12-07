"""HumanEval bidirectional receiver-space KV interventions with frozen coordinates."""
import argparse
import fcntl
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import prepare_mixed_kv as setup
from prepare_mixed_kv import OUT, ev, h, flow, read, write

def assemble(base, donor, cfg, positions=(), layers=None, components="KV"):
    count=cfg.num_hidden_layers
    pairs=[]
    selected=set(range(count) if layers is None else layers)
    idx=torch.tensor(positions,dtype=torch.long,device=base[0][0].device)
    for layer,(home,away) in enumerate(zip(base,donor)):
        result=[]
        for component,original,replacement in zip("KV",home,away):
            if original.shape!=replacement.shape:
                raise ValueError("Unaligned cache shapes")
            value=original
            if positions and component in components and layer in selected:
                value=original.index_copy(2,idx,replacement.index_select(2,idx))
            result.append(value)
        pairs.append(tuple(result))
    if len(pairs)!=count:
        raise ValueError("Wrong receiver layer count")
    return h.tuple_to_dynamic_cache(pairs,cfg)

def variants(regions,index,layer_count):
    yield "native","N",[],None,"KV"
    yield "converted","C",[],None,"KV"
    if not regions:
        return
    for home in ("C","N"):
        for area in ("target","control","turn"):
            if regions[area]:
                yield f"{home}_{area}",home,regions[area],None,"KV"
        if index==79:
            # Identical-source sham, K vs V, and disjoint layer blocks chosen in advance.
            yield f"{home}_sham",home,regions["target"],None,"same"
            for component in "KV":
                yield f"{home}_target_{component}",home,regions["target"],None,component
            for k,ls in enumerate(np.array_split(np.arange(layer_count),3)):
                yield f"{home}_target_block{k+1}",home,regions["target"],list(map(int,ls)),"KV"

def pools(sender,receiver,renderer,source,extra,close,virtual,causal):
    ids=source+extra+close
    old=h.forward(sender,source,h.full_sender_cache()).past_key_values
    for token in extra:
        old=h.forward(sender,[token],old).past_key_values
    if close:
        old=h.forward(sender,close,old).past_key_values
    converted,_=h.convert(sender,receiver,renderer,old,ids,virtual,causal)
    native=h.forward(receiver,ids,h.full_sender_cache()).past_key_values
    return {k:[h.cache_layer(obj,i) for i in range(receiver.config.num_hidden_layers)] for k,obj in [("C",converted),("N",native)]}

def label_check(record):
    custom=dict(record,test="def check(candidate):\n    "+setup.TARGET_TESTS[int(record["task_id"].split("/")[-1])])
    return custom

def rule_preference(receiver,tok,start,suffix):
    # Tokenize complete alternatives; teacher-force their actual common code prefix.
    options=[tok.encode(s,add_special_tokens=False) for s in ['    return "db" + bin(decimal)[2:] + "db"', '    return bin(decimal)']]
    shared=0
    while options[0][shared]==options[1][shared]:
        shared+=1
    out=h.forward(receiver,suffix+options[0][:shared],start)
    a,b=options[0][shared],options[1][shared]
    logits=out.logits[0,-1].float()
    return dict(shared_ids=options[0][:shared], marked_id=a, bare_id=b, log_odds=float((logits[a]-logits[b]).item()))

def capture(receiver,tok,renderer_pools,variant,suffix,stops,record,probe,index):
    _,home,positions,layers,components=variant
    base=renderer_pools[home]
    donor=base if components=="same" else renderer_pools["N" if home=="C" else "C"]
    def fresh():
        return assemble(base,donor,receiver.config,positions,layers,"KV" if components=="same" else components)
    first=h.forward(receiver,suffix,fresh())
    ids,_,reason=h.greedy(receiver,first,stops,h.ANSWER_LIMIT)
    prediction=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    question=h.source_prompt(record)
    res=dict(answer_ids=ids,prediction=prediction,finish_reason=reason,execution=h.score(record,question,prediction,probe))
    if index in setup.TARGET_TESTS:
        res["rule_test"]=h.score(label_check(record),question,prediction,probe)
    if index==79:
        res["preference"]=rule_preference(receiver,tok,fresh(),suffix)
    return res

def paths(phase,index):
    directory=OUT/("humaneval" if phase=="aligned" else "short")
    return directory/f"{index}.json",OUT/"partial"/phase/f"{index}.json"

def verified(path,signature,meta,index):
    row=read(path)
    expected={v[0] for v in variants(meta["regions"],index,28)}
    if (row["manifest"]!=signature or row["task_id"]!=f"HumanEval/{index}" or set(row["groups"])!=expected
        or any(g["execution"]["pass@1"] not in (0,1) for g in row["groups"].values())):
        raise ValueError(f"Incomplete or stale result {path}")
    return row

@torch.inference_mode()
def worker(shard,shards,end):
    if "RTX PRO 6000" not in torch.cuda.get_device_name() or torch.cuda.device_count()!=1:
        raise RuntimeError("Expected exclusive visible PRO 6000")
    manifest=read(OUT/"manifest.json")
    signature=flow.digest(manifest)
    regions=read(OUT/"regions.json")
    if manifest["regions"]!=flow.digest(regions) or manifest["runner"]!=ev.sha(Path(__file__)) or manifest["preparation"]!=ev.sha(Path(setup.__file__)):
        raise ValueError("Frozen mixed KV protocol differs")
    prompts=read(flow.FIRST/"prompts.json")
    records=ev.records()
    tok=h.load_tokenizer(ev.MODELS/"Qwen3-0.6B")
    probe=ev.isolation_probe()
    sender=h.load_model(ev.MODELS/"Qwen3-4B",torch.bfloat16,"cuda:0")
    receiver=h.load_model(ev.MODELS/"Qwen3-0.6B",torch.bfloat16,"cuda:0")
    if receiver.config.num_hidden_layers!=28:
        raise ValueError("Wrong receiver architecture")
    task=read(h.T2T/"configs/prompts.json")["per_task"]["humaneval"]
    for phase,branch in [("short","plan"),("aligned","prefill")]:
        path=manifest["old_selection" if phase=="short" else "aligned_selection"]["checkpoints"][branch]
        renderer,details=h.load_renderer_checkpoint(Path(path),"cuda:0")
        if renderer.token_alignment!="native" or not details["args"]["causal_cross_attention"]:
            raise ValueError("Wrong renderer alignment")
        del details
        renderer.eval().requires_grad_(False)
        indices=sorted(map(int,regions[phase]),key=lambda i:(i!=79,i))
        for i in indices:
            if i%shards!=shard:
                continue
            meta=regions[phase][str(i)]
            dest,part=paths(phase,i)
            if dest.exists():
                verified(dest,signature,meta,i)
                continue
            if time.time()>end-180:
                return 75
            old,n,c,up,cur=setup.history(i)
            if phase=="short":
                prefix,virtual,causal,close,suffix=h.transcript(tok,h.source_prompt(records[i]),task)
                extra=old["conditions"]["plan"]["inserted_ids"]
                assert prefix==old["common_prefix_ids"] and close==old["assistant_close_ids"] and suffix==old["receiver_local_suffix_ids"]
                refs={"converted":c,"native":n}
                stops=h.eos_ids(tok)
            else:
                pp=prompts[i]
                prefix,extra,close,suffix=pp["sender_ids"],up["sender_generated_ids"],[],pp["receiver_ids"]
                virtual,causal=pp["virtual"],pp["causal"]
                refs={"converted":cur}
                stops=ev.stop_ids(receiver)
            frozen=[n["answer_ids"],c["answer_ids"]] if phase=="short" else cur["answer_ids"]
            assert (flow.digest(prefix)==meta["prefix_digest"] and flow.digest(extra)==meta["generation_digest"]
                    and flow.digest(frozen)==meta["source_output_digest"])
            row=read(part) if part.exists() else dict(manifest=signature,task_id=records[i]["task_id"],phase=phase,groups={})
            if row["manifest"]!=signature or row["task_id"]!=records[i]["task_id"]:
                raise ValueError("Foreign partial result")
            cache=pools(sender,receiver,renderer,prefix,extra,close,virtual,causal)
            if i in (58,79,122):
                # Same segmented prefill before and after importing the native KV.
                continuation=tok.encode("    return value\n"*5,add_special_tokens=False)[:32]
                native=h.forward(receiver,prefix+extra+close,h.full_sender_cache()).past_key_values
                test_ids=h.input_ids(suffix+continuation)
                a=receiver(input_ids=test_ids,past_key_values=native,use_cache=True).logits
                b=receiver(input_ids=test_ids,past_key_values=assemble(cache["N"],cache["N"],receiver.config),use_cache=True).logits
                row["native_import_max_abs"]=float((a-b).abs().max())
                if row["native_import_max_abs"]!=0:
                    raise ValueError("Native import changed segmented logits")
                del a,b,native
            for variant in variants(meta["regions"],i,28):
                name=variant[0]
                if name in row["groups"]:
                    continue
                if time.time()>end-150:
                    return 75
                res=capture(receiver,tok,cache,variant,suffix,stops,records[i],probe,i)
                if name in refs:
                    res["historical_ids_match"]=res["answer_ids"]==refs[name]["answer_ids"]
                    res["historical_pass"]=refs[name]["execution"]["pass@1"]
                if name.endswith("_sham"):
                    pure=row["groups"]["native" if variant[1]=="N" else "converted"]
                    if pure["answer_ids"]!=res["answer_ids"]:
                        raise ValueError("Sham replacement changed answer IDs")
                row["groups"][name]=res
                write(part,row)
            write(dest,row)
            verified(dest,signature,meta,i)
            part.unlink(missing_ok=True)
            print(f"completed {phase} HumanEval/{i}",flush=True)
            del cache
        del renderer
    return 0

def summarize():
    signature=flow.digest(read(OUT/"manifest.json")); regions=read(OUT/"regions.json")
    summary=dict(manifest=signature,phases={})
    for phase,records in regions.items():
        rows=[verified(paths(phase,int(i))[0],signature,m,int(i)) for i,m in records.items()]
        names=sorted(set().union(*(r["groups"] for r in rows)))
        totals={}
        for name in names:
            cells=[r["groups"][name] for r in rows if name in r["groups"]]
            totals[name]=dict(passed=int(sum(v["execution"]["pass@1"] for v in cells)),tasks=len(cells),
                rule_passed=int(sum(v["rule_test"]["pass@1"] for v in cells if "rule_test" in v)),
                rule_tasks=sum("rule_test" in v for v in cells))
        paired={}
        for home,pure in [("C","converted"),("N","native")]:
            for area in ("target","control","turn"):
                a=home+"_"+area
                for b in ([pure,home+"_control",home+"_turn"] if area=="target" else [pure]):
                    use=[r for r in rows if a in r["groups"] and b in r["groups"]]
                    if not use:continue
                    dif=np.array([int(r["groups"][a]["execution"]["pass@1"])-int(r["groups"][b]["execution"]["pass@1"]) for r in use])
                    boot=np.random.default_rng(42).choice(dif,(10000,len(use))).mean(1)
                    paired[f"{a}_minus_{b}"]=dict(n=len(use),gained=[r["task_id"] for r,d in zip(use,dif) if d>0],
                        lost=[r["task_id"] for r,d in zip(use,dif) if d<0],delta_pp=float(100*dif.mean()),
                        ci95_pp=(100*np.quantile(boot,[.025,.975])).tolist())
        counts=Counter((int(r["groups"]["native"]["execution"]["pass@1"]),int(r["groups"]["converted"]["execution"]["pass@1"])) for r in rows)
        replay={n:sum(g["historical_ids_match"] for r in rows if "historical_ids_match" in (g:=r["groups"][n])) for n in ("native","converted")}
        summary["phases"][phase]=dict(tasks=len(rows),groups=totals,paired=paired,
            endpoint_counts={f"N{n}C{c}":counts[n,c] for n in (0,1) for c in (0,1)},historical_ids_matches=replay)
    write(OUT/"summary.json",summary)

if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--shard",type=int,default=0);parser.add_argument("--shards",type=int,default=3)
    parser.add_argument("--end",type=float);parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    if args.summarize:
        summarize()
    else:
        with (OUT/"queue"/f"shard_{args.shard}.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise SystemExit(worker(args.shard,args.shards,args.end))
