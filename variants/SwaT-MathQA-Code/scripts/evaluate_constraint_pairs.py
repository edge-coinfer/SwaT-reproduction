"""Paired constraint readout, free execution and cross-rule KV transplants on M3/P4."""
import argparse
import ast
import json
import os
from pathlib import Path

import torch

import evaluate_mixed_kv as mixed
from evaluate_mixed_kv import ev, flow, h

OUT = h.ROOT / "evaluations/m3_constraint_pairs_v1"
BOOK_GPU = "GPU-df73fd69-fe53-fbe1-54eb-d824ebe66761"
CONTROLLED_LIMIT = 512
NATURAL_LIMIT = 2048
AREAS = ("analysis", "analysis_control", "all_mentions", "mentions_control")


def span_ids(text, offsets, phrase):
    start = text.index(phrase)
    if text.count(phrase) != 1:
        raise ValueError(f"Ambiguous span {phrase}")
    end = start + len(phrase)
    return [i for i, (a, b) in enumerate(offsets) if a < end and b > start]


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def make_side(tok, cfg, side, previous, original):
    rule = cfg["rule"][side]
    example = cfg["example"][side]
    question = f"def {cfg['signature']}:\n    \"\"\"{cfg['intro']}\n    {rule}\n    {example}\n    \"\"\"\n"
    messages = [dict(m) for m in previous["sender_messages"]]
    assert messages[1]["content"].count(original) == 1
    messages[1]["content"] = messages[1]["content"].replace(original, question)
    rendered = ev.runtime.render(tok, messages)
    enc = tok(rendered["rendered_prompt"], add_special_tokens=False, return_offsets_mapping=True)
    source = rendered["input_token_ids"]
    assert source == enc["input_ids"]
    offsets = enc["offset_mapping"]
    prompt_spans = [span_ids(rendered["rendered_prompt"], offsets, t) for t in (rule, example)]
    # Explicitly teacher-force the same analyst wording in each pair. Only the rule and
    # its stated example change. A separate arm samples the upstream analyst freely.
    task_part = "<TASK>\n" + question + "</TASK>\n\n"
    analysis = "<ANALYSIS>\n" + cfg["implementation"] + "\n" + rule + "\n</ANALYSIS>"
    transcript = task_part + analysis
    extra = tok(transcript, add_special_tokens=False, return_offsets_mapping=True)
    sep = len(task_part)
    def locate(t, section):
        a = transcript.index(t, 0 if section == 'task' else sep)
        b = a + len(t)
        return [len(source) + i for i,(l,r) in enumerate(extra["offset_mapping"]) if l < b and r > a]
    mentions = prompt_spans + [locate(t, "task") for t in (rule, example)] + [locate(rule, "analysis")]
    assert all(mentions)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    assert eos in tok.all_special_ids
    local = previous["receiver_ids"]
    recv = [dict(m) for m in previous["receiver_messages"]]
    text = recv[-1]["content"]
    pos = text.index("Complete the original Python function prefix.")
    recv[-1]["content"] = text[:pos] + cfg["witness"] + " Output only the answer."
    direct = ev.runtime.render(tok, recv)["input_token_ids"]
    return dict(question=question, prompt=rendered["rendered_prompt"], source=source,
                virtual=h.virtual_positions(offsets, offsets, [0,len(rendered["rendered_prompt"])], [0,len(rendered["rendered_prompt"])], "interp").tolist(),
                causal=h.cross_causal_limits(offsets, offsets, [0,len(rendered["rendered_prompt"])], [0,len(rendered["rendered_prompt"])]).tolist(),
                transcript=transcript, extra=extra["input_ids"]+[eos], spans=mentions,
                local=local, direct=direct)


def controls(selected, forbidden, length):
    candidates = [p for p in range(length) if p not in forbidden]
    nearest = sorted(candidates, key=lambda x: (min(abs(x-y) for y in selected), x))
    return sorted(nearest[:len(selected)])


def prepare():
    tok = h.load_tokenizer(ev.MODELS/"Qwen3-0.6B")
    contract_file = OUT/"contracts.json"
    pairs = ev.read(contract_file)
    historical = ev.read(flow.FIRST/"prompts.json")
    records = ev.records()
    prepared = {}
    for cfg in pairs:
        i=cfg["id"]
        sides=[make_side(tok, cfg, side, historical[i], h.source_prompt(records[i])) for side in (0,1)]
        a,b=sides
        if a['spans'] != b['spans'] or len(a['source'])!=len(b['source']) or len(a['extra'])!=len(b['extra']):
            raise ValueError((i,'unaligned',[(len(t['source']),len(t['extra']),[(min(z),max(z)) for z in t['spans']]) for t in sides]))
        ids=[s['source']+s['extra'] for s in sides]
        diff={j for j,(x,y) in enumerate(zip(*ids)) if x!=y}
        all_pos=sorted(set().union(*a["spans"]))
        target=a["spans"][-1]
        assert diff.issubset(all_pos) and all(diff.intersection(z) for z in a['spans'])
        areas=dict(analysis=target,all_mentions=all_pos)
        for name,area,src in [('analysis_control',target,range(len(a['source']),len(ids[0]))),('mentions_control',all_pos,range(len(ids[0])))]:
            # Controls use the same token IDs in A and B and cannot overlap text naming the rule.
            forbid=set(all_pos) | (set(range(len(ids[0])))-set(src))
            areas[name]=controls(area,forbid,len(ids[0]))
            assert len(areas[name])==len(area) and not set(areas[name]) & forbid
        assert a["direct"]==b["direct"] and a["local"]==b["local"] and tuple(a['local'])==tuple(historical[30]['receiver_ids'])
        prepared[str(i)]=dict(sides=sides,areas=areas,different_positions=sorted(diff))
    ckpt=Path(ev.read(mixed.OUT/'manifest.json')['aligned_selection']['checkpoints']['prefill'])
    manifest=dict(contracts_sha=ev.sha(contract_file),runner_sha=ev.sha(Path(__file__)),
                  tokens_sha=flow.digest(prepared),checkpoint=str(ckpt),historical_group="aligned 44/164, decode_prefill_trained",
                  checkpoint_sha256=ev.sha(ckpt),template="m3_t2t_prompts_kv_v1",precision="BF16",receiver_budget=CONTROLLED_LIMIT,
                  upstream_natural_budget=NATURAL_LIMIT,primary="B minus A first divergent code token logit. Bidirectional success requires A < 0 and B > 0.",
                  full_likelihood="Also save the summed log probabilities after the shared candidate prefix. Candidate lengths may differ.",
                  repeats="One greedy generation per condition. A,B each have their own rule and executable tests.",
                  sources={"N":"Qwen3-0.6B native","C":"Qwen3-4B through frozen renderer"})
    for dest, obj in [(OUT/'inputs.json',prepared),(OUT/'protocol.json',manifest)]:
        if dest.exists() and ev.read(dest)!=obj:
            raise ValueError(f"protocol changed at {dest}")
        flow.write(dest,obj)
    print("Frozen paired inputs", [(k,len(x['areas']['analysis']),len(x['areas']['all_mentions'])) for k,x in prepared.items()],flush=True)


def variants():
    items=[]
    for s in 'AB':
        other='B' if s=='A' else 'A'
        for typ in 'NC':
            base=typ+s
            items.append((base,base,'pure'))
            items.append((base,base,'identity'))
            for area in AREAS:
                for donor in [typ+other,('C' if typ=='N' else 'N')+s,('C' if typ=='N' else 'N')+other]:
                    items.append((base,donor,area))
    return items


def cache_batch(pools,variants,areas,cfg):
    result=[]
    for layer in range(cfg.num_hidden_layers):
        pair=[]
        for comp in (0,1):
            blocks=[]
            for base,donor,area in variants:
                ref=pools[base][layer][comp]
                if area!='pure':
                    ix=areas['analysis' if area=='identity' else area]
                    ref=ref.index_copy(2,ix,pools[donor][layer][comp].index_select(2,ix))
                blocks.append(ref)
            pair.append(torch.cat(blocks,dim=0))
        result.append(pair)
    return h.tuple_to_dynamic_cache(result,cfg)


def token_matrix(ids, batch):
    return h.input_ids(ids).expand(batch,-1).contiguous()


def preferences(model, tok, fresh, batch, header, options):
    ids=[encode(tok,s) for s in options]
    split=0
    while split<min(map(len,ids)) and ids[0][split]==ids[1][split]:
        split+=1
    assert split<min(map(len,ids))
    prefix=header+ids[0][:split]
    logits=model(input_ids=token_matrix(prefix,batch),past_key_values=fresh(),use_cache=True,logits_to_keep=1).logits[:,-1].float()
    first=(logits[:,ids[1][split]]-logits[:,ids[0][split]]).tolist()
    logprobs=[]
    for candidate in ids:
        tail=candidate[split:]
        ll=logits.log_softmax(-1)[:,tail[0]]
        if len(tail)>1:
            inputs=prefix+tail[:-1]
            pred=model(input_ids=token_matrix(inputs,batch),past_key_values=fresh(),use_cache=True,logits_to_keep=len(tail)-1).logits.float().log_softmax(-1)
            labels=token_matrix(tail[1:],batch).unsqueeze(-1)
            ll=ll+pred.gather(-1,labels).squeeze(-1).sum(-1)
        logprobs.append(ll)
    margin=(logprobs[1]-logprobs[0]).tolist()
    return [dict(first_B_minus_A=f,sequence_B_minus_A=m) for f,m in zip(first,margin)]


def generate(model,tok,fresh,batch,header):
    stop=ev.stop_ids(model)
    out=model(input_ids=token_matrix(header,batch),past_key_values=fresh(),use_cache=True,logits_to_keep=1)
    rows=[[] for _ in range(batch)]
    done=[False]*batch
    for _ in range(CONTROLLED_LIMIT):
        next_ids=out.logits[:,-1].argmax(-1)
        for n,t in enumerate(next_ids.tolist()):
            if not done[n]:
                if t in stop: done[n]=True
                else: rows[n].append(t)
        if all(done):break
        out=model(input_ids=next_ids[:,None],past_key_values=out.past_key_values,use_cache=True,logits_to_keep=1)
    return [(tok.decode(r,skip_special_tokens=True,clean_up_tokenization_spaces=False),r,'eos' if d else 'limit') for r,d in zip(rows,done)]


def checks(cfg,pred,question,probe,seen):
    key=(question,pred)
    if key in seen:return seen[key]
    name=cfg['signature'].split('(')[0]
    full, witness = {}, {}
    witness_index = 1 if cfg['id'] in (15,79) else 0
    assert cfg['cases'][witness_index][1] != cfg['cases'][witness_index][2]
    for b,label in enumerate('AB',start=1):
        lines = []
        for row in cfg['cases']:
            args = ast.literal_eval(row[0])
            assert isinstance(args, tuple)
            lines.append(f"    assert candidate(*{args!r}) == {row[b]!r}")
        for output, selected in ((full, lines), (witness, [lines[witness_index]])):
            record = dict(entry_point=name, test="def check(candidate):\n"+"\n".join(selected))
            output[label] = h.score(record, question, pred, probe)
    seen[key] = full, witness
    return full, witness


def evaluate_block(model,tok,pools,group,indices,side,cfg,probe,seen):
    def fresh(): return cache_batch(pools,group,indices,model.config)
    batch=len(group)
    code=preferences(model,tok,fresh,batch,side['local'],cfg['code'])
    direct=preferences(model,tok,fresh,batch,side['direct'],cfg['answers'])
    generated=generate(model,tok,fresh,batch,side['local'])
    rows=[]
    for (base,donor,area),c,d,(pred,ids,reason) in zip(group,code,direct,generated):
        full, witness = checks(cfg,pred,side['question'],probe,seen)
        rows.append(dict(base=base,donor=donor,area=area,code=c,direct=d,prediction=pred,answer_ids=ids,finish=reason,
                         execution=full,witness=witness))
    return rows


def natural_pools(sender,receiver,renderer,tok,side):
    src=side['source']
    out=h.forward(sender,src,h.full_sender_cache())
    extra=[]
    for _ in range(NATURAL_LIMIT):
        t=int(out.logits[0,-1].argmax())
        extra.append(t)
        out=h.forward(sender,[t],out.past_key_values)
        if t in ev.stop_ids(sender):break
    ids=src+extra
    converted,_=h.convert(sender,receiver,renderer,out.past_key_values,ids,side['virtual'],side['causal'])
    native=h.forward(receiver,ids,h.full_sender_cache()).past_key_values
    pools={k:[h.cache_layer(v,i) for i in range(receiver.config.num_hidden_layers)] for k,v in [('N',native),('C',converted)]}
    return pools, dict(ids=extra,text=tok.decode(extra,skip_special_tokens=True),finish='eos' if extra[-1] in ev.stop_ids(sender) else 'limit')


@torch.inference_mode()
def run(batch_size):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=BOOK_GPU or 'PRO 6000' not in torch.cuda.get_device_name():
        raise RuntimeError("Unexpected reserved device")
    inputs=ev.read(OUT/'inputs.json');manifest=ev.read(OUT/'protocol.json')
    signature=flow.digest(manifest)
    assert manifest['tokens_sha']==flow.digest(inputs) and ev.sha(Path(__file__))==manifest['runner_sha']
    assert ev.sha(OUT/'contracts.json')==manifest['contracts_sha']
    tok=h.load_tokenizer(ev.MODELS/'Qwen3-0.6B')
    probe=ev.isolation_probe()
    sender=h.load_model(ev.MODELS/'Qwen3-4B',torch.bfloat16,'cuda')
    receiver=h.load_model(ev.MODELS/'Qwen3-0.6B',torch.bfloat16,'cuda')
    renderer,payload=h.load_renderer_checkpoint(Path(manifest['checkpoint']),'cuda')
    assert renderer.token_alignment=='native' and payload['args']['causal_cross_attention']
    del payload
    renderer.eval().requires_grad_(False)
    for cfg in ev.read(OUT/'contracts.json'):
        i=cfg['id'];data=inputs[str(i)]; sides=data['sides'];seen={}
        dest=OUT/'tasks'/f"{i}.json"
        if dest.exists():
            assert ev.read(dest)['protocol']==signature
            continue
        pools={}
        for s,side in zip('AB',sides):
            pc=mixed.pools(sender,receiver,renderer,side['source'],side['extra'],[],side['virtual'],side['causal'])
            pools.update({k+s:v for k,v in pc.items()})
        indices={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in data['areas'].items()}
        results=[]
        for s,side in zip('AB',sides):
            vs=[v for v in variants() if v[0][-1]==s]
            for start in range(0,len(vs),batch_size):
                results.extend(evaluate_block(receiver,tok,pools,vs[start:start+batch_size],indices,side,cfg,probe,seen))
        for r in [r for r in results if r['area']=='identity']:
            pure=next(p for p in results if p['base']==r['base'] and p['area']=='pure')
            assert r['answer_ids']==pure['answer_ids'] and r['code']==pure['code'] and r['direct']==pure['direct'],(i,r['base'])
        del pools,pc
        natural={}
        for s,side in zip('AB',sides):
            pc,msg=natural_pools(sender,receiver,renderer,tok,side)
            nat={k+s:v for k,v in pc.items()}
            nr=evaluate_block(receiver,tok,nat,[(k+s,k+s,'pure') for k in 'NC'],{},side,cfg,probe,seen)
            natural[s]=dict(analyst=msg,readouts=nr)
            del nat,pc
        assert len(results)==56 and all(sum(x['pass@1'] for x in r['execution'].values())<=1 for r in results)
        flow.write(dest,dict(id=i,protocol=signature,controlled=results,natural=natural))
        print('Completed pair',i,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','run'])
    parser.add_argument('--batch-size',type=int,default=14)
    args=parser.parse_args()
    if args.mode=='prepare': prepare()
    else: run(args.batch_size)
