"""Portable inference entry points. Reuse the archived generation and scoring implementations."""
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path('/mnt/hd2/lewis')
MQ = ROOT/'SwaT-MathQA-Code'
EVAL = MQ/'evaluations'
DEST = Path('/output')
CAT = json.loads(Path('/swat-catalog.json').read_text())
REQ = json.loads((DEST/'request.json').read_text())
ITEM = CAT[REQ['method']]
NET = ROOT/Path(REQ['path']).relative_to('workspace')
sys.path.insert(0,str(MQ/'scripts'))

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)

def choose(available, default=None):
    ids=list(available)
    if REQ['task'] is not None:
        if REQ['task'] not in ids:raise ValueError(f"题号不在此条件中：{REQ['task']}")
        return [REQ['task']]
    if REQ['all']:return ids
    if REQ['limit'] is not None:return ids[:REQ['limit']]
    return [default] if default in ids else ids[:1]

def variant(default,choices):
    value=REQ['variant'] or default
    if value not in choices:raise ValueError(f"可用变体：{', '.join(choices)}")
    return value

def unified():
    am=ITEM['kind']=='am'
    pair=REQ['model']
    command=[sys.executable,'/home/lewis/Subproblem4UnifiedReproduction/scripts/evaluate_swat_unified_no_am.py',
             '--pair',pair,'--checkpoint',str(NET),'--output-root',str(DEST)]
    if am:
        mode=variant('medium512',('medium512','extreme512','medium10000'))
        gpu=os.getenv('CUDA_VISIBLE_DEVICES') or '0'
        if ',' in gpu:raise ValueError('AM 请用 --gpu 指定一张卡')
        q=ROOT/Path(ITEM['models'][pair+'-query']).relative_to('workspace')
        label='extreme_low' if mode=='extreme512' else 'medium'
        command.extend(['--am-target-ratio','0.03125' if mode=='extreme512' else '0.25',
                        '--am-query-samples','10000' if mode=='medium10000' else '512',
                        '--am-budget-label',label,'--am-query-transfer',str(q),
                        '--am-physical-gpu',gpu,'--am-required-gpu-substring',torch.cuda.get_device_name(0)])
        if pair=='M2':
            budget=ROOT/'SwaTReproduction/multiagent/model/head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json'
            command.extend(['--am-head-budget-mode','precomputed','--am-head-budget-path',str(budget)])
        conditions=REQ['condition'] or ['gsm8k:P4','hotpotqa:P3']
    else:
        variant('default',('default',))
        dataset=ROOT/Path(ITEM['results'][0]).relative_to('workspace')
        run=next(dataset.glob(pair.lower()+'_qwen*'))
        archived=sorted({f'{f.parent.parent.name}:{f.parent.name}' for f in run.glob('*/*/summary.json')})
        if not archived:raise FileNotFoundError(f'无协议结果：{run}')
        conditions=REQ['condition'] or archived
    for cond in conditions:command.extend(['--only-condition',cond])
    if not REQ['all']:command.extend(['--limit',str(REQ['limit'] or 1)])
    subprocess.run(command,check=True)

def load_models():
    import evaluate_t2t_prompts_kv as ev
    h=ev.h
    tokenizer=h.load_tokenizer(ev.MODELS/'Qwen3-0.6B')
    sender=h.load_model(ev.MODELS/'Qwen3-4B',torch.bfloat16,'cuda')
    receiver=h.load_model(ev.MODELS/'Qwen3-0.6B',torch.bfloat16,'cuda')
    net,payload=h.load_renderer_checkpoint(NET,'cuda')
    assert net.token_alignment=='native' and payload['args']['causal_cross_attention']
    net.eval().requires_grad_(False)
    return ev,net,sender,receiver,tokenizer

def handoff():
    ev,net,sender,receiver,tok=load_models()
    h=ev.h;probe=ev.isolation_probe();records=ev.records()
    prompts=read(ev.OUT/'prompts.json')
    import prepare_mixed_kv as setup
    import evaluate_mixed_kv as mix
    kind=ITEM['kind'];model=REQ['model']
    if kind=='mixed':
        mode=variant(model,(model,))
        regions=read(mix.OUT/'regions.json')[mode]
        task_ids=choose(sorted(map(int,regions)),79)
    elif kind=='plan':
        mode=variant('plan',('empty','plan','neutral'))
        task_ids=choose(range(len(records)),79)
    elif kind=='distill':
        mode=variant('decode',('decode',))
        task_ids=choose(range(len(records)),79)
    else:
        mode=variant('decode',('decode','prefill'))
        task_ids=choose(range(len(records)),79)
    scores=[]
    for i in task_ids:
        cfg=prompts[i];record=records[i]
        short=kind=='plan' or (kind=='mixed' and mode=='short')
        if short:
            prev=read(h.RESULTS/'tasks'/f'{i}.json')
            text=read(h.T2T/'configs/prompts.json')['per_task']['humaneval']
            prefix,virtual,causal,close,suffix=h.transcript(tok,h.source_prompt(record),text)
            assert [prefix,close,suffix]==[prev[k] for k in ('common_prefix_ids','assistant_close_ids','receiver_local_suffix_ids')]
            extra=prev['conditions']['plan' if kind=='mixed' else mode]['inserted_ids']
            stops=h.eos_ids(tok)
        else:
            prefix,virtual,causal,suffix= [cfg[k] for k in ('sender_ids','virtual','causal','receiver_ids')]
            stored=read(ev.OUT/'humaneval'/f'{i}.json')
            extra=[] if mode=='prefill' else stored['sender_generated_ids']
            close=[];stops=ev.stop_ids(receiver)
        if kind=='mixed':
            rr=regions[str(i)];assert setup.flow.digest(prefix)==rr['prefix_digest'] and setup.flow.digest(extra)==rr['generation_digest']
            pools=mix.pools(sender,receiver,net,prefix,extra,close,virtual,causal)
            groups={v[0]:mix.capture(receiver,tok,pools,v,suffix,stops,record,probe,i) for v in mix.variants(rr['regions'],i,receiver.config.num_hidden_layers)}
            archived=read(mix.OUT/('short' if short else 'humaneval')/f'{i}.json')['groups']
            row=dict(groups=groups,ids_match_archive={k:v['answer_ids']==archived[k]['answer_ids'] for k,v in groups.items()})
        else:
            src=h.forward(sender,prefix,h.full_sender_cache()).past_key_values
            for token in extra:src=h.forward(sender,[token],src).past_key_values
            if close:src=h.forward(sender,close,src).past_key_values
            kv,_=h.convert(sender,receiver,net,src,prefix+extra+close,virtual,causal)
            first=h.forward(receiver,suffix,kv)
            ids,_,reason=h.greedy(receiver,first,stops,h.ANSWER_LIMIT)
            answer=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            grade=h.score(record,h.source_prompt(record),answer,probe)
            row=dict(answer_ids=ids,prediction=answer,execution=grade,finish_reason=reason)
            reference=None
            if kind=='distill':
                name=Path(ITEM['results'][0]).name if REQ['method']!='v7' else 'm3_docstring_distill_v2'
                reference=read(EVAL/name/'tasks'/f'{i}.json')['student']['answer_ids']
            elif kind=='plan':
                if model=='original':reference=prev['conditions'][mode]['answer_ids']
                elif mode in ('empty','plan'):
                    reference=read(EVAL/'m3_plan_continuation_v1/humaneval'/f'{i}.json')['modes'][mode][model]['answer_ids']
            elif kind=='aligned':
                group={('prefill','original'):'prefill_original',('decode','original'):'decode_original',
                       ('decode','old_plan'):'decode_continued'}.get((mode,model))
                if group:reference=stored['groups'][group]['answer_ids']
                else:
                    group={('prefill','prefill'):'prefill_prefill_trained',('decode','prefill'):'decode_prefill_trained',
                           ('decode','decode'):'decode_decode_trained'}.get((mode,model))
                    if group:reference=read(EVAL/'m3_t2t_prompts_kv_retest_v1/humaneval'/f'{i}.json')['groups'][group]['answer_ids']
            if reference is not None:row['ids_match_archive']=ids==reference
            scores.append(grade['pass@1'])
        row['task_id']=record['task_id'];write(DEST/'tasks'/f'{i}.json',row)
    write(DEST/'summary.json',dict(tasks=len(task_ids),passed=sum(scores) if scores else None,variant=mode,model=model))

def constraints():
    import evaluate_constraint_pairs as cp
    ev,net,sender,receiver,tok=load_models();probe=ev.isolation_probe()
    variant('all',('all',))
    inputs=read(cp.OUT/'inputs.json');cfgs={v['id']:v for v in read(cp.OUT/'contracts.json')}
    ids=choose(cfgs,30)
    for i in ids:
        cfg=cfgs[i];data=inputs[str(i)];sides=data['sides'];seen={};pools={}
        for s,side in zip('AB',sides):
            p=cp.mixed.pools(sender,receiver,net,side['source'],side['extra'],[],side['virtual'],side['causal'])
            pools.update({k+s:v for k,v in p.items()})
        indices={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in data['areas'].items()}
        controlled=[]
        for s,side in zip('AB',sides):
            vs=[v for v in cp.variants() if v[0][-1]==s]
            for start in range(0,len(vs),14):
                controlled.extend(cp.evaluate_block(receiver,tok,pools,vs[start:start+14],indices,side,cfg,probe,seen))
        del pools,p
        natural={}
        for s,side in zip('AB',sides):
            p,msg=cp.natural_pools(sender,receiver,net,tok,side)
            nr=cp.evaluate_block(receiver,tok,{k+s:v for k,v in p.items()},[(k+s,k+s,'pure') for k in 'NC'],{},side,cfg,probe,seen)
            natural[s]=dict(analyst=msg,readouts=nr)
        assert len(controlled)==56
        write(DEST/'tasks'/f'{i}.json',dict(id=i,controlled=controlled,natural=natural))
    write(DEST/'summary.json',dict(pairs=len(ids),controlled_per_pair=56,free_analysis_per_pair=4))

def maths():
    import evaluate_aime as a
    import math_calibration_metrics as metric
    is_aime=REQ['method']=='aime'
    if is_aime:
        mode=variant('aime',('aime',));path=a.DATA/'test.jsonl'
    else:
        mode=variant('l123',('l123','l45'))
        path=MQ/'data'/('math_calibration_v1' if mode=='l123' else 'math_l45_v1')/'calibration_holdout.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    paths=[Path(a.ARGS[k]) for k in ('sender_model','receiver_model')]
    toks=[a.h.load_tokenizer(p) for p in paths]
    models=[a.h.load_model(p,torch.bfloat16,'cuda:0') for p in paths]
    renderer,meta=a.h.load_renderer_checkpoint(NET,'cuda:0')
    scores=[]
    for i in choose(range(len(rows)),0):
        r=rows[i];_,messages=a.inputs(r)
        result=a.cache_answer(renderer,meta,models,toks,messages)
        score=a.score(result['prediction'],r['gold']) if is_aime else {'extracted':metric.extract(result['prediction'])}
        score['correct']=score['extracted']==r['gold'];scores.append(score['correct'])
        write(DEST/'tasks'/f'{i}.json',dict(id=r['id'],gold=r['gold'],score=score,**result))
    write(DEST/'summary.json',dict(tasks=len(scores),correct=sum(scores),split=mode))

if __name__=='__main__':
    if not torch.cuda.is_available():raise SystemExit('生成答案需要 CUDA。CPU 安装核验请用 run.sh smoke。')
    write(DEST/'device.json',dict(name=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda))
    handlers=dict(unified=unified,am=unified,plan=handoff,aligned=handoff,mixed=handoff,
                  distill=handoff,constraint=constraints,math=maths)
    with torch.inference_mode():handlers[ITEM['kind']]()
