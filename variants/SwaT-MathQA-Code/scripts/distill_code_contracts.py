"""Distill receiver attention on example-rich contracts, gold code and student-generated histories."""
import argparse
import collections
import copy
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import distill_native_receiver as first
import prepare_docstring_distill as data_recipe
from distill_native_receiver import ev,flow,h,mixed,read,write

OUT=data_recipe.OUT
EVAL=h.ROOT/'evaluations/m3_docstring_distill_v2'
POINTS=data_recipe.SCHEDULE
SEED=data_recipe.SEED


def prepare():
    source=read(OUT/'contracts.json')
    parent=read(first.TRAIN/'selected/verification.json')
    manifest=dict(contracts_sha=flow.digest(source),parent=parent,steps=list(POINTS),seed=SEED,
                  runner_sha=ev.sha(Path(__file__)),teacher_runner_sha=ev.sha(Path(__file__).with_name('docstring_trajectories.py')),
                  preparation_sha=ev.sha(Path(data_recipe.__file__)),first_protocol=read(first.TRAIN/'complete.json')['protocol'],
                  objective='native KL plus head-normalized attention output, KV and final hidden alignment. Full reference-body CE on gold format paths. Native, student and reference continuation histories.',
                  learning_rate=7e-6,attention_weight=.30,kv_weight=.30,hidden_weight=.05,
                  gold_ce_weight=.25,attention_layers=[3,7,11,15,19,23,27],
                  selection='Passed original withheld assertions on the 48 example-rich MBPP validation problems; tie-break by native trajectory KL, then earlier step.')
    if (OUT/'protocol.json').exists() and read(OUT/'protocol.json')!=manifest:raise ValueError('Conflicting protocol')
    write(OUT/'protocol.json',manifest)


def initialize():
    models=first.Models()
    spec=read(OUT/'protocol.json')
    assert spec['runner_sha']==ev.sha(Path(__file__)) and models.signature==spec['first_protocol']
    original=torch.load(spec['parent']['file'],map_location='cpu',weights_only=False,mmap=True)
    models.net.load_state_dict(original['renderer_state_dict'])
    models.spec=spec
    models.signature=flow.digest(spec)
    return models


def materialize():
    records=read(OUT/'contracts.json')
    upstream=read(OUT/'upstream.json');teacher=read(OUT/'teacher.json')
    assert flow.digest(records)==upstream['contracts_sha']==teacher['contracts_sha']==read(OUT/'protocol.json')['contracts_sha']
    assert set(upstream['rows'])==set(teacher['rows'])==set(records['rows'])
    return {k:dict(prefix=r['source'],extra=upstream['rows'][k],virtual=r['virtual'],causal=r['causal'],
                   target=r['full']) for k,r in records['rows'].items()},teacher['rows'],records


def read_at_layers(m,cache,x,positions):
    """Record the per-head weighted value sum just before each selected attention output projection."""
    states={};handles=[]
    for index in m.spec['attention_layers']:
        proj=m.receiver.model.layers[index].self_attn.o_proj
        def capture(module,inputs,layer=index):
            states[layer]=inputs[0][0].index_select(0,positions)
        handles.append(proj.register_forward_pre_hook(capture))
    try:
        last=m.receiver.model(input_ids=x,past_key_values=cache,use_cache=True).last_hidden_state[0].index_select(0,positions)
    finally:
        for handle in handles:handle.remove()
    assert sorted(states)==m.spec['attention_layers']
    return last,states


def loss_fn(m,entry,suffix,trajectory,gold_start=None):
    source=m.upstream(entry)
    student=m.converted(entry,source)
    native=m.native(entry)
    kv=first.kv_error(native,student,m.receiver.config.num_hidden_layers,len(entry['prefix'])+len(entry['extra']))
    n=len(trajectory);l=len(suffix)
    positions,weights=first.active_positions(n,l)
    at=(n//2 if gold_start is None else min(gold_start,n-1))
    more=torch.linspace(at,n-1,min(32,n-at),device='cuda').round().long()+l-1
    positions=torch.unique(torch.cat([positions,more]),sorted=True)
    rel=positions-l+1
    weights=torch.where(rel<0,.25,torch.where(rel<8,2.,torch.where(rel>=at,1.5,1.)))
    x=h.input_ids(suffix+trajectory[:-1])
    with torch.no_grad():
        target,teacher_heads=read_at_layers(m,native,x,positions)
        target_log=m.receiver.lm_head(target).float().log_softmax(-1)
    actual,student_heads=read_at_layers(m,student,x,positions)
    student_log=m.receiver.lm_head(actual).float().log_softmax(-1)
    kl=((target_log.exp()*(target_log-student_log)).sum(-1)*weights).sum()/weights.sum()
    hidden=(actual.float()-target.float()).square().mean()/target.float().square().mean().clamp_min(1e-6)
    errors=[]
    for i in m.spec['attention_layers']:
        tar=teacher_heads[i].float().view(len(positions),-1,m.receiver.config.head_dim)
        got=student_heads[i].float().view_as(tar)
        scale=tar.square().mean((0,2)).clamp_min(1e-5)
        errors.append(((got-tar).square().mean(-1)/scale).mean())
    attention=torch.stack(errors).mean()
    ce=torch.zeros((),device='cuda')
    if gold_start is not None:
        keep=rel>=0
        labels=h.input_ids(trajectory)[0].index_select(0,rel[keep])
        hard_weight=torch.where(rel[keep]>=at,1.,.12)
        ce=-(student_log[keep].gather(1,labels[:,None]).squeeze(1)*hard_weight).sum()/hard_weight.sum()
    objective=kl+m.spec['kv_weight']*kv+m.spec['hidden_weight']*hidden+m.spec['attention_weight']*attention+m.spec['gold_ce_weight']*ce
    return objective,dict(kl=kl.item(),attention=attention.item(),kv=kv.item(),ce=ce.item())


@torch.no_grad()
def validate(m,entries,teacher,records,step):
    path=OUT/f'validation_{step}.json'
    if path.exists():
        data=read(path)
        assert data['protocol']==m.signature
        return data
    m.net.eval();rows={}
    for k in records['valid']:
        r=records['rows'][k];e=entries[k]
        pred=first.answer(m,m.converted(e,m.upstream(e)),records['suffix'])
        rec=dict(test=r['tests'],entry_point=r['name'])
        pred['execution']=h.score(rec,r['prefix'],pred['prediction'],m.probe)
        native=m.tok.decode([i for i in teacher[k] if i not in m.ends],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        native_result=h.score(rec,r['prefix'],native,m.probe)
        _,stats=loss_fn(m,e,records['suffix'],teacher[k])
        rows[k]=dict(student=pred,native_pass=native_result['pass@1'],**stats)
    data=dict(protocol=m.signature,step=step,rows=rows,eligible=len(rows),passed=sum(int(r['student']['execution']['pass@1']) for r in rows.values()),
              native_pass=sum(int(r['native_pass']) for r in rows.values()),mean_kl=sum(r['kl'] for r in rows.values())/len(rows))
    write(path,data);m.verify_frozen()
    print('Validation',step,data['passed'],data['native_pass'],data['mean_kl'],flush=True)
    return data


def train(deadline):
    m=initialize();entries,teacher,records=materialize()
    old=read(first.TRAIN/'data.json');old_labels=read(first.TRAIN/'teacher_trajectories.json')['rows']
    assert old['suffix']==records['suffix']
    rng=random.Random(SEED)
    def schedule(keys):
        items=[]
        while len(items)<max(POINTS):
            ids=list(keys);rng.shuffle(ids);items.extend(ids)
        return iter(items)
    shape_keys,old_keys=schedule(records['train']),schedule(old['train'])
    schedule_steps=[(next(shape_keys) if i%10<8 else next(old_keys),i%10) for i in range(max(POINTS))]
    body_start={k:len(m.tok.encode('\x60\x60\x60python\n'+r['prefix'],add_special_tokens=False)) for k,r in records['rows'].items()}
    opt=torch.optim.AdamW(m.net.parameters(),lr=m.spec['learning_rate'],weight_decay=.001,fused=True)
    assert not set(map(id,m.frozen)) & set(map(id,m.net.parameters()))
    last=0;resume=OUT/'resume.pt'
    if resume.exists():
        j=torch.load(resume,map_location='cpu',mmap=True,weights_only=False);assert j['protocol']==m.signature
        last=j['step'];m.net.load_state_dict(j['net']);opt.load_state_dict(j['opt']);del j
    def save(step):first.atomic_torch(resume,dict(protocol=m.signature,step=step,net=m.net.state_dict(),opt=opt.state_dict()))
    def evaluate(step):
        data=validate(m,entries,teacher,records,step)
        path=OUT/'selection.json';rank=(data['passed'],-data['mean_kl'],-step)
        if not path.exists() or rank>tuple(read(path)['rank']):
            if step:first.atomic_torch(OUT/f'selected_{step}.pt',dict(net=m.net.state_dict(),protocol=m.signature,step=step))
            write(path,dict(step=step,protocol=m.signature,rank=rank))
        m.net.train()
    if last in POINTS:evaluate(last)
    for step in range(last+1,max(POINTS)+1):
        if time.time()>deadline-150:save(step-1);raise TimeoutError('reservation closing')
        k,mode=schedule_steps[step-1]
        e=entries[k] if mode<8 else old['rows'][k];gold=None
        if mode in (3,4,5):trajectory=e['target'];gold=body_start[k]
        elif mode in (6,7):
            with torch.no_grad():
                c=m.converted(e,m.upstream(e))
                f=h.forward(m.receiver,records['suffix'],c)
                ids,_,reason=h.greedy(m.receiver,f,m.ends,192)
                trajectory=ids+([m.tok.eos_token_id] if reason=='eos' else [])
            if not trajectory:trajectory=teacher[k]
        else:trajectory=teacher[k] if mode<8 else old_labels[k]
        opt.param_groups[0]['lr']=m.spec['learning_rate']*min(1.,step/20)*(.4+.6*(1+math.cos(math.pi*step/max(POINTS)))/2)
        opt.zero_grad(set_to_none=True)
        loss,stats=loss_fn(m,e,records['suffix'],trajectory,gold)
        if not torch.isfinite(loss):raise ValueError((step,k,stats))
        loss.backward();torch.nn.utils.clip_grad_norm_(m.net.parameters(),1.,error_if_nonfinite=True);opt.step()
        del loss
        if step==1 or step%25==0:
            m.verify_frozen();write(OUT/'status.json',dict(step=step,mode=mode,**stats))
            print('Step',step,'KL',round(stats['kl'],4),flush=True)
        if step in POINTS:save(step);evaluate(step)
    m.verify_frozen()
    write(OUT/'complete.json',dict(steps=max(POINTS),selection=read(OUT/'selection.json'),unchanged_parameter_tensors=len(m.frozen)))


@torch.no_grad()
def test(shard,shards,deadline):
    sel=read(OUT/'complete.json')['selection'];m=initialize()
    assert sel['protocol']==m.signature
    parent_net=copy.deepcopy(m.net).eval().requires_grad_(False)
    if sel['step']:
        pack=torch.load(OUT/f"selected_{sel['step']}.pt",map_location='cpu',mmap=True,weights_only=False)
        assert pack['protocol']==m.signature and pack['step']==sel['step'];m.net.load_state_dict(pack['net']);del pack
    m.net.eval()
    prompts=read(flow.FIRST/'prompts.json');records=ev.records();regions=read(mixed.OUT/'regions.json')['aligned']
    for i in range(shard,164,shards):
        path=EVAL/'tasks'/f'{i}.json'
        if path.exists():
            assert read(path)['protocol']==m.signature and read(path)['step']==sel['step'];continue
        if time.time()>deadline-80:raise TimeoutError('reservation closing')
        p=prompts[i];saved=read(flow.FIRST/'humaneval'/f'{i}.json')
        e=dict(prefix=p['sender_ids'],extra=saved['sender_generated_ids'],virtual=p['virtual'],causal=p['causal'])
        assert flow.digest(e['prefix'])==regions[str(i)]['prefix_digest'] and flow.digest(e['extra'])==regions[str(i)]['generation_digest']
        source=m.upstream(e,incremental=True)
        ans=first.answer(m,m.converted(e,source),p['receiver_ids'])
        ans['execution']=h.score(records[i],h.source_prompt(records[i]),ans['prediction'],m.probe)
        ref=read(first.EVAL/'tasks'/f'{i}.json');control=None
        if i in (0,1,2,3,4,5,79):
            cache=h.convert(m.sender,m.receiver,parent_net,source,e['prefix']+e['extra'],e['virtual'],e['causal'])[0]
            rep=first.answer(m,cache,p['receiver_ids'])
            control=rep['answer_ids']==ref['student']['answer_ids']
            assert control,(i,'parent replay disagreement')
        write(path,dict(protocol=m.signature,step=sel['step'],task_id=records[i]['task_id'],student=ans,
                        original_pass=ref['original_pass'],native_pass=ref['native_pass'],v1_pass=ref['student']['execution']['pass@1'],parent_replay=control))
        if i//shards%8==0:print('Evaluated',i,flush=True)
    m.verify_frozen()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','train','test'));parser.add_argument('--deadline',type=float)
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    if args.mode=='prepare':prepare()
    elif args.mode=='train':train(args.deadline)
    else:test(args.shard,args.shards,args.deadline)
